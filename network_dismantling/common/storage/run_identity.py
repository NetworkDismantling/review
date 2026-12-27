"""Identity and provenance of a dismantling run.

The identity says *which* experiment a row describes, and is what a restarted job uses to skip the
work already done. The provenance says *how* it was produced (code and library versions): it is not
part of the identity, but it tells apart results that should be equal and are not.
"""
import hashlib
import json
import subprocess
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from graph_tool import Graph

from network_dismantling.common.reinsertion import NO_REINSERTION

DEFAULT_PROVENANCE_PACKAGES = ("numpy", "scipy", "graph_tool")


def _to_builtin(value: Any) -> Any:
    """Convert NumPy scalars and arrays, so that equal parameters give equal JSON."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()

    raise TypeError(f"Parameter value {value!r} of type {type(value).__name__} is not supported")


def canonical_json(parameters: Optional[Mapping[str, Any]]) -> str:
    """Serialise *parameters* so that the order of the keys does not matter."""
    return json.dumps(
        dict(parameters or {}),
        sort_keys=True,
        separators=(",", ":"),
        default=_to_builtin,
        allow_nan=False,
    )


def network_hash(network: Graph) -> str:
    """Hash the number of nodes and the undirected edges, expressed with the static node IDs.

    The name of the file, the order of the edges and their direction do not matter. Parallel edges
    and self-loops do.
    """
    edges = network.get_edges().astype(np.int64, copy=False)[:, :2]
    if "static_id" in network.vertex_properties:
        edges = network.vertex_properties["static_id"].a.astype(np.int64)[edges]

    edges = np.sort(edges, axis=1)
    edges = edges[np.lexsort((edges[:, 1], edges[:, 0]))]

    digest = hashlib.sha256(str(network.num_vertices()).encode())
    digest.update(np.ascontiguousarray(edges, dtype="<i8").tobytes())

    return digest.hexdigest()


def make_run_id(
        network_hash: str,
        method: str,
        threshold: float,
        parameters: Optional[Mapping[str, Any]] = None,
        reinsertion: Optional[str] = None,
        seed: Optional[int] = None,
) -> str:
    """Return the ID of the run with this identity.

    Args:
        network_hash: Output of :func:`network_hash`.
        method: Registry key of the dismantling method.
        threshold: Target LCC size, as a fraction of the network size.
        parameters: Parameters of the method. Any JSON-compatible value.
        reinsertion: Key of the reinsertion with its parameters, if any. See
            :attr:`network_dismantling.registry.MethodVariant.reinsertion_key`. The ID of a run
            without it does not depend on whether the reinsertion is part of the method.
        seed: Random seed, if the method depends on it and it is not one of its parameters.
    """
    identity = canonical_json({
        "network_hash": network_hash,
        "method": method,
        "threshold": float(threshold),
        "parameters": canonical_json(parameters),
        "reinsertion": None if reinsertion == NO_REINSERTION else reinsertion,
        "seed": seed,
    })

    return hashlib.sha256(identity.encode()).hexdigest()[:32]


@lru_cache(maxsize=None)
def _code_version() -> Optional[str]:
    """Return the Git commit of the package, marked if there are local changes."""
    try:
        result = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None

    return result.stdout.strip()


def collect_provenance(packages: Sequence[str] = DEFAULT_PROVENANCE_PACKAGES) -> dict[str, Optional[str]]:
    """Return the version of the code and of the given packages (import names)."""
    provenance = {"commit": _code_version()}
    for package in packages:
        # E.g. graph-tool reports "4.6 (commit ...)"
        provenance[package] = str(import_module(package).__version__).split(" ")[0]

    return provenance
