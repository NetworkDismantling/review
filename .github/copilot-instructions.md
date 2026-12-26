# Copilot Instructions — Network Dismantling Framework

## Project Overview

Library for the *"Robustness and resilience of complex networks"* Nature Reviews Physics paper.
Integrates 14+ dismantling algorithms (GND, CoreHD, CI, GDM, EGND, EI, FINDER, Min-Sum, VE, NE, heuristics…) behind a **unified Python interface**, with C++ backends compiled via CMake.
Published for the research community: code quality, clarity, and correctness are paramount.

## Architecture

```
dismantler.py (CLI)  →  @dismantling_method registry (auto-discovered)
                     →  common/static_dismantlers.py (order known in advance), common/dismantlers.py (step by step)
                     →  src/core/ (C++ core, module network_dismantling._core, nanobind)
                     →  common/evaluation.py (metrics of a removal sequence)
                     →  greedy_reinsertion/ (reinsertion methods, usable after any dismantling method)
                     →  common/storage/run_store.py (RunStore, one Parquet part per run)
```

- **Each algorithm lives in its own folder** (e.g., `network_dismantling/GND/`) with a `python_interface.py` written for interoperability. C++ algorithms are invoked via `subprocess` or compiled extensions.
- **Auto-discovery**: `network_dismantling/__init__.py` imports the `python_interface` and `reinsertion_interface` modules of every direct sub-package, triggering `@dismantling_method` / `@reinsertion_method` decorators that populate the global `dismantling_methods` and `reinsertion_methods` dicts. A missing third-party package makes a method unavailable (see `unavailable_modules`); any other import failure is logged as an error with its traceback.
- **Registries**: `dismantling_methods`, `reinsertion_methods` and `named_variants` in `registry.py`. Each entry stores metadata (name, short_name, method_type, citation, etc.) in a `DismantlingMethod` or `ReinsertionMethod` instance respectively. Both classes are callable (delegate to their `.function`).
- **`method_type`**: optional string on `DismantlingMethod` — e.g. `"heuristic"` for node-metric heuristics, `None` for ML/optimisation algorithms. Used for filtering and categorisation.
- **`@dismantler_wrapper`** (in `common/dismantlers.py`) transforms a scoring function into a full orchestrator: calls the predictor, runs the dismantler strategy, computes the metrics with `evaluate_removals`, and returns a result dict.
- **Heuristics integration**: node-metric heuristics (degree, eigenvector centrality, PageRank, betweenness, random) are registered via `heuristics/python_interface.py` using `@dismantling_method(method_type="heuristic")` + `@dismantler_wrapper`. The scoring functions live in `heuristics/sorters.py`.
- **Graphs**: always `graph_tool.Graph`, undirected, with `vertex_properties["static_id"]` (int, original index) and `graph_properties["filename"]`. Directed graphs are auto-converted with a warning.
- **Removal**: frozen `dataclass` with slots (`removal_num`, `node_id`, `prediction`, `lcc_size`, `slcc_size`). Values are **absolute counts**, not fractions.
- **Storage**: `common/storage/run_store.py`. A `RunStore` is a directory of immutable Parquet parts published atomically, safe for concurrent writers; `compact()` merges the small ones. `common/storage/run_identity.py` defines the run ID (network hash, method, parameters, threshold, reinsertion, seed) and the provenance. `dismantler.py` writes to it (default `results/runs/`, ignored by git). Never put results inside the package.
- **Reading the results**: `read_run_frame()` (`common/storage/run_frame.py`) gives the runs of a `RunStore` with the columns of the legacy DataFrames. `df_reader()` uses it when the path is a directory, so plots and tables read both formats.
- **Legacy storage**: `ParquetDataFrameWriter` (`common/storage/pandas/parquet.py`), still used by GDM, CoreGDM and `heuristics/dismantler.py`; to be replaced by `RunStore`. The `removals` column is `list<struct<…>>`, NOT JSON strings. Use it only as a context manager, not with the deprecated `start_df_writer` or manual `.start()` / `.close()`.
- **Variants** (`registry.py`): what is run and stored is a `MethodVariant`, i.e. a method, the value of its parameters and an optional reinsertion with its own. The decorators declare the grid (`parameters={"l": [1, 2, 3]}`): one run for each combination, never "the best" (that is a query on the results). Text form: `CollectiveInfluence:l=2`, `GND+smallest_component:order=degree`. `method.add_variant("GNDR", ...)` gives a variant a name, labels and colour; it does not change its identity.
- **Reinsertion**: `@reinsertion_method` functions only choose which nodes to put back; `common/reinsertion.py` then orders the nodes left (parameter `order`). They start from the stored run of the method without reinsertion. `greedy_reinsertion/` has the three criteria R1, R2 and R3, compiled in `src/core/reinsertion.cpp`. Do not write reinsertions inside the interface of a method.

## Environment & Setup

- **Pixi** manages the environment (conda deps including `graph-tool`, Boost, CMake).
- PyTorch/PyG are only in the `gdl` environment (`pixi run -e gdl ...`), needed by GDM and CoreGDM. Pixi picks the CUDA or CPU build from the platforms declared in `pixi.toml`.
- Local package: `pixi run install-local` (editable, scikit-build-core, requires activated env for `CONDA_PREFIX`). Run it again after changing C++ code, or after moving or deleting Python modules: the list of the modules is a snapshot.
- After upgrading the environment, run `pixi run clean-build` and install again: compiled files keep pointing to the old libraries.
- Tests: `pixi run test` (pytest).

## Development Conventions

- **Language**: English in all code, docstrings, comments, and commit messages.
- **Indentation**: 4 spaces. Named parameters for functions with >2 params.
- **Delegate to libraries**: use well-enstablished libraries instead of reimplementing functionality. For example, use `argparse` for CLI parsing, `pathlib` for path handling, `graph_tool` for graph operations, `numpy`/`scipy` for numerical work, `pandas`/`pyarrow` for data storage. Check `common/`, existing code, and available libraries before writing new utilities. For graph operations, prefer built-in `graph_tool` methods (e.g., `graph.to_undirected()`) over manual implementations (e.g., filtering edges).
- **Parametric code**: avoid hardcoded values for features, layer sizes, thresholds, relationship types. Use arguments or configuration.
- **Modular, low-coupling design**: small functions with single responsibility. Follow software engineering best practices (SRP, DRY, low coupling).
- **Prefer simple solutions**: use state-of-the-art techniques only when simpler approaches are demonstrably insufficient.
- **No monkeypatching**: avoid modifying imported modules or classes at runtime. Use subclassing or composition instead.
- **Code from notebooks → .py**: validated notebook code gets consolidated into `.py` modules for performance and clarity.
- **Avoid mutating shared state**: do not modify lists/dicts passed by reference from callers (e.g., `expected_columns += [...]` mutates the caller's list). Use `.copy()` or create new lists.
- **pandas ≥ 2.0 required**: use `pd.concat([df, new])` instead of the removed `df.append()`.
- **When uncertain on architectural or data decisions, ask for clarification before implementing** — do not guess on design choices that affect correctness or interoperability.
- **Information integrity**: never fabricate numbers, benchmark results, or code behavior. Every quantitative claim must come from the actual code, data, or an explicit user statement. If unsure, flag with a placeholder and ask.
- **Deprecation decorator**: use `@deprecated` from `network_dismantling.common.deprecation` (Python 3.13+ native with fallback for older versions).
- **Logging**: use the `logging` module for all output, never `print()`. For subprocesses, use `LogPipe` to capture stdout/stderr.
- **File placement**: new modules should be placed in the most specific existing package (e.g., `common/`, `utils/`) or a new subpackage if warranted. Avoid creating new top-level packages unless necessary. Also avoid placing general utilities in non-general packages (e.g., don't put a general CSV→Parquet converter in `GDM/`). Chose carefully between `common/` (for code shared across multiple algorithms) and `utils/` (for standalone scripts/utilities that are not imported by the main codebase).

## Testing

- Framework: **pytest**, test files in `tests/`.
- Critical features require **extensive tests** by default.
- Use `tempfile.TemporaryDirectory` for file-based tests.
- Test naming: `test_<module>_<behavior>.py`. `tests/test_dismantlers.py` checks the dismantlers against an independent reference on varied graph topologies (disconnected, complete, star, random): follow the same pattern for compiled code.

## Storage Migration (In Progress)

- **CSV → Parquet → `RunStore`**: `dismantler.py` uses `RunStore`; GDM and CoreGDM still use the single Parquet files. There is no importer of the old results yet. CSV reader exists as legacy (`common/storage/pandas/csv.py`).
- Migration utilities in `network_dismantling/utils/`: `migrate_to_parquet.py` for converting old CSV files to Parquet.
- DataFrame columns: `network`, `network_size`, `heuristic`, `slcc_peak_at`, `lcc_size_at_peak`, `slcc_size_at_peak`, `removals`, `static`, `r_auc`, `rem_num`, `prediction_time`, `dismantle_time`, `threshold`.
- Removals schema: `list<struct<removal_num:uint32, id:uint32, prediction:float32, lcc_size:uint32, slcc_size:uint32>>`.
- **`idx` and `file` columns**: synthetic, added at read-time by `read_without_columns()` for internal tracking. They must NOT be written to Parquet or leaked into the output schema. Always drop them before writing.
- **Old format compatibility**: legacy CSV stored `lcc_size / network_size` (fraction) instead of absolute `lcc_size`. The `network_size` column was stored separately. New format stores absolute counts; a mapping `network → network_size` is needed for old-format conversion.

## C++ Integration Patterns

- **Subprocess pattern** (CoreHD, CI, EI, EGND, Decycler): writes graph to temp file → invokes compiled binary → reads result from temp file. Compilation triggered on-the-fly via CMake (or `make` for legacy algorithms). Use `logging` module and `LogPipe` (never `print()`) for subprocess output. For temporary files, use `tempfile.NamedTemporaryFile` with `delete=False` (Windows compatibility) and ensure cleanup.
- **Compiled core** (`src/core/`, nanobind): `Graph` (immutable adjacency), `Components` (LCC and SLCC while nodes are removed, one at a time) and `lcc_threshold_dismantler` (whole sequence in one call). Python uses it through `common/core.py`; node IDs are the 0-based vertex indices, and filtered graphs are rejected.
- **Dismantlers**: `threshold_dismantler` removes the nodes in the given order, `lcc_threshold_dismantler` skips those outside the LCC. The choice belongs to each method, as its authors defined it: do not change it to compare the methods. Both exist for orders known in advance (`common/static_dismantlers.py`) and computed step by step (`common/dismantlers.py`).
- **Compiled extension — reinsertion** (`greedy_reinsertion/`): CMake → `libreinsertion_gt.so` (graph-tool Boost.Python module) + `reinsertion` subprocess binary. Two targets in one `CMakeLists.txt`. The graph-tool extension operates in-process on `graph_tool.Graph` objects; the binary is the fallback.
- **Migration target**: port the subprocess-based C++ algorithms to nanobind modules, one at a time, listed in the root `CMakeLists.txt`. Requires extensive testing against the current results: behavior must not change (unless fixing bugs).
- **Node indexing**: Python is 0-indexed; many C++ extensions use 1-indexed — watch for `+1`/`-1` at boundaries.
- The root `CMakeLists.txt` compiles the core and `greedy_reinsertion/`. The algorithms with a Makefile are still compiled at the first use.
- `graph-tool` integration: the libraries is written in C++ and exposes a Python interface via Boost.Python. For C++ extensions that use `graph-tool`, the recommended approach is to compile them as Boost.Python modules that can be imported directly in Python (like `libreinsertion_gt.so`), rather than using subprocesses. This allows direct manipulation of `graph_tool.Graph` objects without serialization overhead. If subprocesses are necessary (e.g., for legacy code), ensure that the graph is written to disk in a format that preserves all necessary properties (e.g., using `graph_tool.save_graph()`) and read back correctly.

## Known Issues & Workarounds

- **OpenMP on macOS**: PyTorch import can fail due to OpenMP conflict with NumPy. Workaround: `import numpy` before `import torch`. With the official PyTorch wheels the import order does not help: graph-tool and PyTorch abort in the same process, hence the conda-forge build.
- **PyG and `flow`**: since version 2.5 PyG reads a `(left, right)` tuple given to `propagate` as `(_j, _i)` whatever `flow` is. Pass separate tensors instead (see `GATConv.forward` in `GDM/models/layers/gat_conv.py`), or the published weights give different predictions.
- **`OMP_NUM_THREADS`**: currently commented out in `dismantler.py` — may need re-enabling for reproducibility on multi-core systems.
- **Multiprocessing**: uses `spawn` start method (required for CUDA compatibility). Uses `deadpool.Deadpool` if available, else `ProcessPoolExecutor`.
- **FINDER**: requires TensorFlow 1.15 (no longer available in modern environments). Integration pending; may require rewrite to TF2/PyTorch.
- **Reinsertion subprocess sort bug**: the `reinsertion` binary's `sort_nodes_by_degree` function has off-by-one errors (`degree(i+1, g)` and `W[nodes[i]-1]`) because the BGL graph with `vecS` is 0-indexed. Affects sort ORDER only (strategy ≠ 0), not the SET of selected nodes. The graph-tool C++ extension (`libreinsertion_gt.so`) does NOT have this bug.

## Future Directions

- **Bond percolation (edge dismantling)**: current framework supports site percolation (node removal) only. `edge_dismantling/` (CoreHS, eGDM, heuristics) is WIP for bond percolation support. `common/from_node_to_edge.py` provides the transformation decorator.
- **C++ extension migration**: replace the subprocess-based C++ integrations with nanobind modules, eliminating temp-file I/O overhead. Requires per-algorithm regression tests against the subprocess version.
- **Storage migration completion**: move GDM, CoreGDM and `heuristics/dismantler.py` to `RunStore`, with grids in `results/grids/<method>/<experiment>/`, and import the old results.
- **Old storage format conversion**: build a converter for legacy CSV files where LCC was stored as fraction (`lcc_size / network_size`) to new absolute-count format.
- **FINDER modernization**: port from TensorFlow 1.15 to a supported framework.
- **Reinsertion subprocess bug fix**: fix the `sort_nodes_by_degree` off-by-one in `greedy_reinsertion/reinsertion.cpp` (use `degree(i, g)` and `W[nodes[i]]`). Requires regression tests.
- **Legacy reinsertion cleanup**: the old per-algorithm `reinsertion/` folders (GDM, multiscale, vertex) and their `reinsert.py` wrappers are now dead code — all algorithms import from `greedy_reinsertion/`. These folders can be removed once confirmed unused.

## Documentation Policy

- Maintain **one primary doc file** (this `copilot-instructions.md` for AI agents; `README.md` for users, `CHANGES.md` as changelog). Do NOT create additional markdown files unless targeting a distinct audience.
- Update this file when discovering new patterns, conventions, workarounds, issues or useful information during development. This is the single source of truth for AI agents, along with the code itself, user statements and (if any) user conventions, preferences and instructions.
- For user-facing documentation (e.g., `README.md`, docstrings), maintain a clear distinction between user-facing content (how to use the library, explanations of algorithms, etc.) and developer-facing content (implementation details, architectural decisions, etc.). The former goes in `README.md` and docstrings; the latter goes in `copilot-instructions.md`. Avoid mixing the two audiences in the same document.

## Key File Reference

| Purpose | Path |
|---|---|
| CLI entry point | `network_dismantling/dismantler.py` |
| Algorithm registry & auto-discovery | `network_dismantling/__init__.py` |
| Decorator definitions | `network_dismantling/_sorters.py` |
| Step-by-step dismantlers + wrapper | `network_dismantling/common/dismantlers.py` |
| Dismantlers for a known order | `network_dismantling/common/static_dismantlers.py` |
| Metrics of a removal sequence | `network_dismantling/common/evaluation.py` |
| Removal dataclass | `network_dismantling/common/removal.py` |
| Results storage | `network_dismantling/common/storage/run_store.py`, `run_identity.py`, `run_frame.py` |
| Legacy Parquet storage | `network_dismantling/common/storage/pandas/parquet.py` |
| Graph loading | `network_dismantling/common/loaders.py`, `common/dataset_providers.py` |
| Compiled core | `src/core/`, `network_dismantling/common/core.py` |
| Greedy reinsertion (canonical) | `network_dismantling/greedy_reinsertion/` |
| Reinsertion backward-compat shim | `network_dismantling/common/reinsertion/` |
| Heuristics (auto-registered) | `network_dismantling/heuristics/python_interface.py` |
| Heuristic scoring functions | `network_dismantling/heuristics/sorters.py` |
| Node→edge transform | `network_dismantling/common/from_node_to_edge.py` |
| Deprecation decorator | `network_dismantling/common/deprecation.py` |
| Migration tool (CSV→Parquet) | `network_dismantling/utils/migrate_to_parquet.py` |
| Dataset files | `dataset/` |
| Tests | `tests/` |
| Plot/table scripts | `network_dismantling/plot.py`, `table_output*.py` |
