"""Read a :class:`RunStore` with the columns that the plots and the tables expect."""
import json
from pathlib import Path
from typing import Union

import pandas as pd

from network_dismantling.common.storage.run_store import REMOVAL_COLUMNS, RunStore, removals_from_row
from network_dismantling.registry import dismantling_methods, find_variant, make_variant_key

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


def _variant_name(row) -> str:
    """Return the name of a variant if it has one, otherwise its key."""
    key = make_variant_key(row.method, json.loads(row.parameters), row.reinsertion)
    try:
        return find_variant(key).alias or key
    except KeyError:
        # The method may need a missing package, or have been renamed
        return key


def _is_static(method_key: str) -> bool:
    # Methods that need a missing package are not registered
    method = dismantling_methods.get(method_key)

    return method is None or not method.dynamic


def read_run_frame(path: Union[str, Path], include_removals: bool = False) -> pd.DataFrame:
    """Read the runs of a store, one row each.

    Args:
        path: Directory of the store.
        include_removals: Add the ``removals`` column, with a list of mappings for each run.

    Raises:
        FileNotFoundError: If there are no results in the directory.
    """
    columns = [name for name in _FRAME_COLUMNS if name not in {"heuristic", "removals", "static"}]
    columns += ["run_id", "method", "parameters", "reinsertion"]
    if include_removals:
        columns += REMOVAL_COLUMNS

    # Two processes that work at the same time may both do a run
    df = RunStore(path).read(columns=columns).drop_duplicates("run_id", ignore_index=True)
    if df.empty:
        raise FileNotFoundError(f"No results found in {path}")

    # Missing values are None or NaN, according to the other rows
    df["reinsertion"] = df["reinsertion"].astype(object).where(df["reinsertion"].notna(), None)
    df["heuristic"] = [_variant_name(row) for row in df[["method", "parameters", "reinsertion"]].itertuples()]
    df["static"] = df["method"].map(_is_static)
    if include_removals:
        df["removals"] = [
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
            for row in df[REMOVAL_COLUMNS].to_dict("records")
        ]

    return df[[name for name in _FRAME_COLUMNS if name in df.columns]]
