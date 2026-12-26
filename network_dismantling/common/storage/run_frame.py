"""Read a :class:`RunStore` with the columns that the plots and the tables expect."""
import json
from pathlib import Path
from typing import Iterable, List, Tuple, Union

import pandas as pd
import pyarrow.compute as pc

from network_dismantling.common.storage.run_store import REMOVAL_COLUMNS, RunStore, removals_from_row
from network_dismantling.registry import dismantling_methods, find_result, make_variant_key

_FRAME_COLUMNS = [
    "network",
    "network_size",
    "heuristic",
    "slcc_peak_at",
    "lcc_size_at_peak",
    "slcc_size_at_peak",
    "removals",
    "static",
    "r_auc",
    "rem_num",
    "prediction_time",
    "dismantle_time",
    "threshold",
]


def _variant_names(row) -> Tuple[str, str]:
    """Return the names of the method and of the run: they differ if the method is the best of a grid.

    Args:
        row: Tuple with ``method``, ``parameters`` and ``reinsertion``.
    """
    parameters = json.loads(row.parameters)
    key = make_variant_key(row.method, parameters, row.reinsertion)
    try:
        variant = find_result(row.method, parameters, row.reinsertion)
    except KeyError:
        # The method may have been renamed, or need a missing package
        return key, key

    name = variant.alias or variant.key

    return name, key if len(variant.parameters) < len(parameters) else name


def _is_static(method_key: str, parameters: str) -> bool:
    if json.loads(parameters).get("dynamic"):
        # Only in the imported runs, see `import_results.py`
        return False

    # Methods that need a missing package are not registered
    method = dismantling_methods.get(method_key)

    return method is None or not method.dynamic


def read_run_frame(
        paths: Union[str, Path, Iterable[Union[str, Path]]],
        include_removals: bool = False,
        all_candidates: bool = False,
) -> pd.DataFrame:
    """Read the runs of one or more stores, one row each.

    Args:
        paths: Directories of the stores.
        include_removals: Add the ``removals`` column, with a list of mappings for each run.
        all_candidates: Keep all the runs of the methods that are the best of a grid, as GDM, named
            with their parameters. By default, only the best one for each network is kept: the
            lowest AUC, then the fewest removals.

    Raises:
        FileNotFoundError: If there are no results in a directory.
    """
    paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
    columns = [name for name in _FRAME_COLUMNS if name not in {"heuristic", "removals", "static"}]
    columns += ["run_id", "network_hash", "method", "parameters", "reinsertion", "seed"]

    frames = []
    for path in paths:
        if not Path(path).is_dir():
            raise FileNotFoundError(f"{path} is not a directory of results. Files of the previous versions can be "
                                    f"imported with network_dismantling/utils/import_results.py")
        frame = RunStore(path).read(columns=columns)
        if frame.empty:
            raise FileNotFoundError(f"No results found in {path}")
        frames.append(frame)

    # Two processes that work at the same time may both do a run
    df = pd.concat(frames, ignore_index=True).drop_duplicates("run_id", ignore_index=True)

    # Missing values are None or NaN, according to the other rows
    df["reinsertion"] = df["reinsertion"].astype(object).where(df["reinsertion"].notna(), None)

    names = {
        row: _variant_names(row)
        for row in df[["method", "parameters", "reinsertion"]].drop_duplicates().itertuples(index=False, name="Run")
    }
    rows = df[["method", "parameters", "reinsertion"]].itertuples(index=False, name="Run")
    method_names, run_names = zip(*(names[row] for row in rows))
    df["heuristic"] = run_names if all_candidates else method_names
    if not all_candidates:
        best = df.sort_values(["r_auc", "rem_num", "parameters"], kind="stable").drop_duplicates(
            ["network", "network_hash", "threshold", "heuristic", "seed"]
        )
        df = df.loc[sorted(best.index)].reset_index(drop=True)

    df["static"] = [_is_static(*row) for row in zip(df["method"], df["parameters"])]
    if include_removals:
        df["removals"] = _read_removals(paths, df["run_id"])

    return df[[name for name in _FRAME_COLUMNS if name in df.columns]]


def check_threshold(df: pd.DataFrame) -> None:
    """Check that the runs can be compared.

    Raises:
        ValueError: If they have different thresholds: the higher ones would seem better.
    """
    thresholds = sorted(df["threshold"].unique())
    if len(thresholds) > 1:
        raise ValueError(f"The runs have different thresholds ({', '.join(map(str, thresholds))}). "
                         f"Choose one, e.g. with the query 'threshold == {thresholds[0]}'")


def _read_removals(paths: Iterable[Union[str, Path]], run_ids: pd.Series) -> List[List[dict]]:
    is_selected = pc.field("run_id").isin(run_ids.tolist())
    rows = pd.concat([RunStore(path).read(columns=["run_id", *REMOVAL_COLUMNS], filter=is_selected) for path in paths])
    rows = rows.drop_duplicates("run_id").set_index("run_id").loc[run_ids]

    return [
        [
            {
                "removal_num": removal.removal_num,
                "id": removal.node_id,
                "prediction": removal.prediction,
                "lcc_size": removal.lcc_size,
                "slcc_size": removal.slcc_size,
            }
            for removal in removals_from_row(row)
        ]
        for row in rows.to_dict("records")
    ]
