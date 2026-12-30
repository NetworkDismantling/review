"""Read a :class:`RunStore` with the columns that the plots and the tables expect."""
import json
from pathlib import Path
from typing import Iterable, List, Tuple, Union

import pandas as pd
import pyarrow.compute as pc

from network_dismantling.common.storage.run_store import REMOVAL_COLUMNS, RunStore, removals_from_row
from network_dismantling.registry import dismantling_methods, find_result, find_variant, make_variant_key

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
    "average_dmg",
    "prediction_time",
    "dismantle_time",
    "threshold",
    "network_hash",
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
    try:
        run_name = find_variant(key).short_key
    except KeyError:
        # E.g. the weights of the model are no longer available
        run_name = key

    return variant.short_key, run_name


def _is_static(method_key: str) -> bool:
    # Methods that need a missing package are not registered
    method = dismantling_methods.get(method_key)

    return method is None or not method.dynamic


def _read_runs(paths: List[Union[str, Path]]) -> pd.DataFrame:
    """Read all the runs, with the names of the method (``heuristic``) and of the candidate of its grid."""
    computed = {"heuristic", "removals", "static", "average_dmg"}
    columns = [name for name in _FRAME_COLUMNS if name not in computed]
    columns += ["run_id", "method", "parameters", "reinsertion", "seed"]

    frames = []
    for path in paths:
        if not Path(path).is_dir():
            raise FileNotFoundError(f"{path} is not a directory of results. Files of the previous versions can be "
                                    f"imported with 'ndbench import'")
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
    df["heuristic"], df["candidate"] = zip(*(names[row] for row in rows))
    df["static"] = df["method"].map(_is_static)
    # Fraction of the network outside the LCC, for each removal up to the peak of the SLCC
    df["average_dmg"] = (1 - df["lcc_size_at_peak"] / df["network_size"]) / df["slcc_peak_at"]

    return df


def _as_list(paths: Union[str, Path, Iterable[Union[str, Path]]]) -> List[Union[str, Path]]:
    return [paths] if isinstance(paths, (str, Path)) else list(paths)


def read_run_frame(
        paths: Union[str, Path, Iterable[Union[str, Path]]],
        include_removals: bool = False,
        all_candidates: bool = False,
        metric: str = "r_auc",
        descending: bool = False,
) -> pd.DataFrame:
    """Read the runs of one or more stores, one row each.

    Args:
        paths: Directories of the stores.
        include_removals: Add the ``removals`` column, with a list of mappings for each run.
        all_candidates: Keep all the runs of the methods that are the best of a grid, as GDM, named
            with their parameters. By default, only the best one for each network is kept, see
            :func:`best_candidates`.
        metric: What the best one is chosen on.
        descending: Whether the highest value is the best.

    Raises:
        FileNotFoundError: If there are no results in a directory.
    """
    paths = _as_list(paths)
    df = _read_runs(paths)
    df = df.assign(heuristic=df["candidate"]) if all_candidates else best_candidates(df, metric, descending)
    if include_removals:
        df["removals"] = _read_removals(paths, df["run_id"])

    return df[[name for name in _FRAME_COLUMNS if name in df.columns]]


def read_candidates(paths: Union[str, Path, Iterable[Union[str, Path]]]) -> pd.DataFrame:
    """Read all the runs, one row each, to choose among the candidates of a grid later.

    They have the name of their method, and one more column, ``candidate``, with that of the run. They are the
    same for the methods that are not the best of a grid.

    Raises:
        FileNotFoundError: If there are no results in a directory.
    """
    df = _read_runs(_as_list(paths))

    return df[[name for name in [*_FRAME_COLUMNS, "candidate", "parameters", "seed", "run_id"]
               if name in df.columns]]


def selection_metric(metric: str, descending: bool) -> Tuple[str, bool]:
    """Return what the candidates of a grid are chosen on, to compare the methods on *metric*.

    It is the same metric, so that each method is at its best. The exception are the times: the fastest model may
    be a bad one, hence they are those of the run with the lowest AUC.
    """
    return ("r_auc", False) if metric in {"prediction_time", "dismantle_time"} else (metric, descending)


def best_candidates(df: pd.DataFrame, metric: str = "r_auc", descending: bool = False) -> pd.DataFrame:
    """Return the best run of each method on each network. If some are equal, the lowest AUC, then the fewest removals.

    Args:
        df: Output of :func:`read_candidates`.
        metric: Column that the methods are compared on. See :func:`selection_metric`.
        descending: Whether the highest value is the best.
    """
    metric, descending = selection_metric(metric, descending)
    order = {"r_auc": True, "rem_num": True, "parameters": True}
    order = {metric: not descending, **{name: up for name, up in order.items() if name != metric}}
    best = df.sort_values(list(order), ascending=list(order.values()), kind="stable").drop_duplicates(
        ["network", "network_hash", "threshold", "heuristic", "seed"]
    )

    return df.loc[sorted(best.index)].reset_index(drop=True)


def check_threshold(df: pd.DataFrame) -> None:
    """Check that the runs can be compared.

    Raises:
        ValueError: If they have different thresholds: the higher ones would seem better.
    """
    thresholds = sorted(df["threshold"].unique())
    if len(thresholds) > 1:
        raise ValueError(f"The runs have different thresholds ({', '.join(map(str, thresholds))}). "
                         f"Choose one, e.g. with the query 'threshold == {thresholds[0]}'")


def check_networks(df: pd.DataFrame) -> None:
    """Check that the runs on each network are on the same version of it.

    Raises:
        ValueError: If two networks have the same name but different edges, e.g. because one has self-loops.
    """
    versions = df.groupby("network")["network_hash"].unique()
    versions = versions[versions.map(len) > 1]
    if len(versions) > 0:
        raise ValueError(f"The runs on {', '.join(versions.index)} are on networks with the same name but different "
                         f"edges, e.g. with and without self-loops. Keep their results in different directories, or "
                         f"exclude some with the query, e.g. \"network_hash != '{versions.iloc[0][0]}'\"")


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
