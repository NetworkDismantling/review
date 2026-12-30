"""Crash-safe storage of dismantling runs.

A :class:`RunStore` is a directory of immutable Parquet files ("parts"). Every call to
:meth:`RunStore.append` publishes one complete part, atomically: after a crash or a power loss the
only runs that can be missing are those of the call in progress, and no existing file can be damaged
because none is ever modified. Any number of processes can append to the same store without locks.

Many small parts are slow to read, hence :meth:`RunStore.compact`. The name of the files says if they
come from a compaction; those list in their metadata the parts that they replace, which readers
ignore. This keeps the content correct even if a compaction is interrupted at any point.
"""
import fcntl
import json
import logging
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple, Union

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from network_dismantling.common.removal import Removal, RemovalsList
from network_dismantling.common.storage.run_identity import canonical_json, make_run_id

logger = logging.getLogger(__name__)

_IDENTITY_FIELDS = [
    pa.field("run_id", pa.string(), nullable=False),
    pa.field("network", pa.string(), nullable=False),
    pa.field("network_hash", pa.string(), nullable=False),
    pa.field("method", pa.string(), nullable=False),
    pa.field("threshold", pa.float64(), nullable=False),
    pa.field("parameters", pa.string(), nullable=False),  # Canonical JSON
    pa.field("reinsertion", pa.string()),
    pa.field("seed", pa.int64()),
]
_RESULT_FIELDS = [
    pa.field("network_size", pa.int64(), nullable=False),
    pa.field("r_auc", pa.float64(), nullable=False),
    pa.field("rem_num", pa.int64(), nullable=False),
    pa.field("slcc_peak_at", pa.int64()),
    pa.field("lcc_size_at_peak", pa.int64()),
    pa.field("slcc_size_at_peak", pa.int64()),
    pa.field("prediction_time", pa.float64()),
    pa.field("dismantle_time", pa.float64()),
    pa.field("source_run_id", pa.string()),  # E.g. the grid candidate, or the run before reinsertion
    pa.field("provenance", pa.string()),  # JSON
]
# One list per quantity: they compress much better than a list of structs. The number of the removal
# is its position, starting from 1.
_REMOVAL_FIELDS = [
    pa.field("removal_ids", pa.list_(pa.int64()), nullable=False),
    pa.field("removal_predictions", pa.list_(pa.float64()), nullable=False),
    pa.field("removal_lcc_sizes", pa.list_(pa.int64()), nullable=False),
    pa.field("removal_slcc_sizes", pa.list_(pa.int64()), nullable=False),
]

RUN_SCHEMA = pa.schema(_IDENTITY_FIELDS + _RESULT_FIELDS + _REMOVAL_FIELDS)
REMOVAL_COLUMNS = [field.name for field in _REMOVAL_FIELDS]
METRIC_COLUMNS = [name for name in RUN_SCHEMA.names if name not in REMOVAL_COLUMNS]

_WRITE_OPTIONS = {
    "compression": "zstd",
    "use_dictionary": METRIC_COLUMNS,
    "column_encoding": {
        "removal_ids.list.element": "DELTA_BINARY_PACKED",
        "removal_predictions.list.element": "BYTE_STREAM_SPLIT",
        "removal_lcc_sizes.list.element": "DELTA_BINARY_PACKED",
        "removal_slcc_sizes.list.element": "DELTA_BINARY_PACKED",
    },
}

_PART_PREFIX = "part-"
_COMPACTED_PREFIX = "compacted-"
_REPLACES_KEY = b"replaces"


class CorruptPartError(RuntimeError):
    """A published part cannot be read, e.g. because of a disk failure."""


def _sync(path: Path) -> None:
    """Force the content of a file or of a directory to the disk."""
    descriptor = os.open(path, os.O_RDONLY)
    try:
        if hasattr(fcntl, "F_FULLFSYNC"):
            # On macOS `fsync` does not flush the cache of the drive
            try:
                fcntl.fcntl(descriptor, fcntl.F_FULLFSYNC)
                return
            except OSError:
                pass  # Not supported by some file systems
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _read_part(part: Path, columns: Optional[Sequence[str]] = None) -> pa.Table:
    """Read a part, all its columns by default.

    Raises:
        CorruptPartError: If it is unreadable.
        FileNotFoundError: If it does not exist, e.g. because it was compacted.
    """
    try:
        return pq.read_table(part, columns=columns, schema=RUN_SCHEMA)
    except FileNotFoundError:
        raise
    except (pa.ArrowException, OSError) as e:
        raise CorruptPartError(f"{part} is unreadable: {e}") from e


def _merge_small_tables(tables: Iterable[pa.Table], target_size: int = 64 * 1024 ** 2) -> Iterator[pa.Table]:
    """Concatenate the tables up to about *target_size* bytes in memory.

    Every table written becomes a row group, and many small ones are slow to read.
    """
    buffer: List[pa.Table] = []
    buffer_size = 0
    for table in tables:
        buffer.append(table)
        buffer_size += table.nbytes
        if buffer_size >= target_size:
            yield pa.concat_tables(buffer)
            buffer, buffer_size = [], 0

    if buffer:
        yield pa.concat_tables(buffer)


def _run_to_row(run: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a run and convert it to the layout on disk."""
    row = dict(run)
    removals: RemovalsList = list(row.pop("removals"))

    for position, removal in enumerate(removals, start=1):
        if removal.removal_num != position:
            raise ValueError(f"Removal {position} is numbered {removal.removal_num}")

    parameters = row.pop("parameters", None)
    provenance = row.pop("provenance", None)
    row["run_id"] = make_run_id(
        network_hash=row["network_hash"],
        method=row["method"],
        threshold=row["threshold"],
        parameters=parameters,
        reinsertion=row.get("reinsertion"),
        seed=row.get("seed"),
    )
    row["parameters"] = canonical_json(parameters)
    row["provenance"] = None if provenance is None else canonical_json(provenance)

    row["removal_ids"] = [removal.node_id for removal in removals]
    row["removal_predictions"] = [removal.prediction for removal in removals]
    row["removal_lcc_sizes"] = [removal.lcc_size for removal in removals]
    row["removal_slcc_sizes"] = [removal.slcc_size for removal in removals]

    unknown = set(row) - set(RUN_SCHEMA.names)
    if unknown:
        raise ValueError(f"Unknown fields: {sorted(unknown)}")

    missing = [field.name for field in RUN_SCHEMA if not field.nullable and row.get(field.name) is None]
    if missing:
        raise ValueError(f"Missing fields: {missing}")

    return row


def removals_from_row(row: Mapping[str, Any]) -> RemovalsList:
    """Rebuild the removals of a row read with the :data:`REMOVAL_COLUMNS`."""
    columns = (row[name] for name in REMOVAL_COLUMNS)

    return [
        Removal(position, int(node_id), float(prediction), int(lcc_size), int(slcc_size))
        for position, (node_id, prediction, lcc_size, slcc_size)
        in enumerate(zip(*columns, strict=True), start=1)
    ]


class RunStore:
    """A crash-safe, append-only table of runs.

    Args:
        path: Directory of the store. Created by the first :meth:`append`.
    """

    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)

    def append(self, runs: Iterable[Mapping[str, Any]]) -> List[str]:
        """Publish some runs as a new part. When this returns, they are on the disk.

        Args:
            runs: Mappings with the columns of :data:`RUN_SCHEMA`, except that ``removals`` is a list
                of :class:`Removal`, ``parameters`` and ``provenance`` are mappings, and ``run_id`` is
                computed.

        Returns:
            The IDs of the runs.

        Raises:
            ValueError: If a field is missing or unknown. Nothing is written in that case.
        """
        rows = [_run_to_row(run) for run in runs]
        if rows:
            self._publish([pa.Table.from_pylist(rows, schema=RUN_SCHEMA)], _PART_PREFIX)

        return [row["run_id"] for row in rows]

    def read(
            self,
            columns: Optional[Sequence[str]] = None,
            filter: Optional[pc.Expression] = None,
            skip_corrupt: bool = False,
    ) -> pd.DataFrame:
        """Read the runs.

        Args:
            columns: Columns to read. By default, all but the removals, which are much larger.
            filter: Rows to read, e.g. ``pyarrow.compute.field("method") == "GDM"``.
            skip_corrupt: Log and ignore unreadable parts instead of raising.

        Raises:
            CorruptPartError: If a part is unreadable.
        """
        columns = list(METRIC_COLUMNS if columns is None else columns)

        # A concurrent compaction may delete the files after they are listed, or while they are being
        # listed. In the second case some runs would silently be missing: reading is valid only if
        # no compaction was published in the meantime.
        for _ in range(10):
            compacted_parts = self._list_parts(_COMPACTED_PREFIX)
            try:
                parts, _ = self._scan_parts(skip_corrupt=skip_corrupt)
                table = self._read_parts(parts, columns, filter, skip_corrupt)
            except FileNotFoundError:
                logger.debug(f"Some parts of {self.path} were compacted while reading, trying again")
                continue

            if self._list_parts(_COMPACTED_PREFIX) == compacted_parts:
                return table.to_pandas()

        raise RuntimeError(f"The parts of {self.path} keep changing")

    @staticmethod
    def _read_parts(
            parts: Iterable[Path], columns: Sequence[str], filter: Optional[pc.Expression], skip_corrupt: bool,
    ) -> pa.Table:
        def read(paths: Iterable[Path]) -> pa.Table:
            dataset = ds.dataset([str(path) for path in paths], schema=RUN_SCHEMA, format="parquet")
            return dataset.to_table(columns=columns, filter=filter)

        try:
            return read(parts)
        except FileNotFoundError:
            raise
        except (pa.ArrowException, OSError):
            # The content of a part may be damaged even if its metadata are not. The error does not say which one
            readable = []
            for part in parts:
                try:
                    _read_part(part, columns)
                except CorruptPartError as e:
                    if not skip_corrupt:
                        raise
                    logger.error(f"Ignoring a part: {e}")
                else:
                    readable.append(part)
            if len(readable) == len(parts):
                raise  # They are not the reason, e.g. the filter is not valid

        return read(readable)

    def completed_run_ids(self) -> Set[str]:
        """Return the IDs of the stored runs. Unreadable parts are ignored, so their runs are redone."""
        return set(self.read(columns=["run_id"], skip_corrupt=True)["run_id"])

    def compact(self, target_size: int = 256 * 1024 ** 2, min_parts: int = 2) -> int:
        """Merge the parts smaller than *target_size* bytes into larger ones.

        It can run while other processes read and append. Only one compaction runs at a time: if there
        is another one, this does nothing.

        Args:
            target_size: Approximate size of the new parts.
            min_parts: Do nothing if the store has fewer parts than this.

        Returns:
            The number of parts that were merged.
        """
        if len(self._list_parts(_PART_PREFIX, _COMPACTED_PREFIX)) < min_parts:
            return 0

        with self._compaction_lock() as is_locked:
            if not is_locked:
                logger.info(f"{self.path} is already being compacted")
                return 0

            # First complete the compactions that were interrupted before deleting their sources
            live_parts, replaced_parts = self._scan_parts()
            self._delete(replaced_parts)

            merged = 0
            for group in self._group_parts(live_parts, target_size):
                tables = (_read_part(part) for part in group)
                self._publish(tables, _COMPACTED_PREFIX, replaces=[part.name for part in group])
                self._delete(group)
                merged += len(group)

            return merged

    def _list_parts(self, *prefixes: str) -> List[Path]:
        return sorted(path for prefix in prefixes for path in self.path.glob(f"{prefix}*.parquet"))

    def _scan_parts(self, skip_corrupt: bool = False) -> Tuple[List[Path], List[Path]]:
        """List the parts to read, and those already replaced by a compacted one."""
        parts = []
        replaced: Set[str] = set()
        for part in self._list_parts(_PART_PREFIX, _COMPACTED_PREFIX):
            try:
                metadata = pq.read_schema(part).metadata or {}
            except FileNotFoundError:
                raise
            except (pa.ArrowException, OSError) as e:
                if not skip_corrupt:
                    raise CorruptPartError(f"{part} is unreadable: {e}") from e
                logger.error(f"Ignoring {part}, which is unreadable: {e}")
                continue

            parts.append(part)
            replaced.update(json.loads(metadata.get(_REPLACES_KEY, b"[]")))

        return (
            [part for part in parts if part.name not in replaced],
            [part for part in parts if part.name in replaced],
        )

    @staticmethod
    def _group_parts(parts: Iterable[Path], target_size: int) -> Iterator[List[Path]]:
        """Split the small parts into groups of about *target_size* bytes."""
        group: List[Path] = []
        group_size = 0
        for part in parts:
            size = part.stat().st_size
            if size >= target_size:
                continue
            if group_size + size > target_size and len(group) > 1:
                yield group
                group, group_size = [], 0
            group.append(part)
            group_size += size

        if len(group) > 1:
            yield group

    def _publish(self, tables: Iterable[pa.Table], prefix: str, replaces: Sequence[str] = ()) -> Path:
        """Write a new part, and make it visible only when it is complete and on the disk."""
        self.path.mkdir(parents=True, exist_ok=True)
        name = f"{prefix}{time.time_ns()}-{uuid.uuid4().hex[:12]}.parquet"
        temporary_path = self.path / f".{name}.tmp"
        schema = RUN_SCHEMA.with_metadata({_REPLACES_KEY: json.dumps(list(replaces))} if replaces else None)

        try:
            with pq.ParquetWriter(temporary_path, schema, **_WRITE_OPTIONS) as writer:
                for table in _merge_small_tables(tables):
                    writer.write_table(table.replace_schema_metadata(schema.metadata))
            _sync(temporary_path)
            os.replace(temporary_path, self.path / name)
            _sync(self.path)
        finally:
            temporary_path.unlink(missing_ok=True)

        return self.path / name

    @staticmethod
    def _delete(parts: Iterable[Path]) -> None:
        for part in parts:
            part.unlink(missing_ok=True)

    @contextmanager
    def _compaction_lock(self) -> Iterator[bool]:
        """Try to get the lock. The operating system releases it even if the process is killed."""
        with open(self.path / ".compaction.lock", "w") as lock_file:
            try:
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
            else:
                yield True
