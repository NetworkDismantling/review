# Copilot Instructions — Network Dismantling Framework

## Project Overview

Library for the *"Robustness and resilience of complex networks"* Nature Reviews Physics paper.
Integrates 14+ dismantling algorithms (GND, CoreHD, CI, GDM, EGND, EI, FINDER, Min-Sum, VE, NE, heuristics…) behind a **unified Python interface**, with C++ backends compiled via CMake.
Published for the research community: code quality, clarity, and correctness are paramount.

## Architecture

```
dismantler.py (CLI)  →  @dismantling_method registry (auto-discovered)
                     →  common/static_dismantlers.py (order known in advance), common/dismantlers.py (step by step)
                     →  src/core/ (C++ library `ndbench_core`, module network_dismantling._core, nanobind)
                     →  <method>/native/ (C++ of a method, module network_dismantling.<method>._native)
                     →  common/evaluation.py (metrics of a removal sequence)
                     →  greedy_reinsertion/ (reinsertion methods, usable after any dismantling method)
                     →  common/storage/run_store.py (RunStore, one Parquet part per run)
```

- **Each algorithm lives in its own folder** (e.g., `network_dismantling/GND/`) with a `python_interface.py` written for interoperability. C++ algorithms are compiled modules.
- **Auto-discovery**: `network_dismantling/__init__.py` imports the `python_interface` and `reinsertion_interface` modules of every direct sub-package, triggering `@dismantling_method` / `@reinsertion_method` decorators that populate the global `dismantling_methods` and `reinsertion_methods` dicts. A missing third-party package makes a method unavailable (see `unavailable_modules`); any other import failure is logged as an error with its traceback. Then it imports the modules declared by other installed packages with the entry points `ndbench.methods` (template: `examples/external_method`).
- **Registries**: `dismantling_methods`, `reinsertion_methods` and `named_variants` in `registry.py`. Each entry stores metadata (name, short_name, method_type, citation, etc.) in a `DismantlingMethod` or `ReinsertionMethod` instance respectively. Both classes are callable (delegate to their `.function`).
- **`method_type`**: optional string on `DismantlingMethod` — e.g. `"heuristic"` for node-metric heuristics, `None` for ML/optimisation algorithms. Used for filtering and categorisation.
- **`@dismantler_wrapper`** (in `common/dismantlers.py`) transforms a scoring function into a full orchestrator: calls the predictor, runs the dismantler strategy, computes the metrics with `evaluate_removals`, and returns a result dict.
- **Heuristics integration**: node-metric heuristics (degree, eigenvector centrality, PageRank, betweenness, random) are registered via `heuristics/python_interface.py` using `@dismantling_method(method_type="heuristic")` + `@dismantler_wrapper`. The scoring functions live in `heuristics/sorters.py`. The `*_dynamic` methods compute the scores again after each removal, in C++ (`heuristics/native/`).
- **Graphs**: always `graph_tool.Graph`, undirected, with `vertex_properties["static_id"]` (int, original index) and `graph_properties["filename"]`. Directed graphs are auto-converted with a warning.
- **Removal**: frozen `dataclass` with slots (`removal_num`, `node_id`, `prediction`, `lcc_size`, `slcc_size`). Values are **absolute counts**, not fractions.
- **Storage**: `common/storage/run_store.py`. A `RunStore` is a directory of immutable Parquet parts published atomically, safe for concurrent writers; `compact()` merges the small ones. `common/storage/run_identity.py` defines the run ID (network hash, method, parameters, threshold, reinsertion, seed) and the provenance. `dismantler.py` writes to it (default `results/runs/`, ignored by git). Never put results inside the package.
- **Reading the results**: `read_run_frame()` (`common/storage/run_frame.py`) gives the runs of one or more `RunStore` as a DataFrame, and chooses the best candidate of the grids. Plots and tables use it, then `check_threshold()`: runs with different thresholds cannot be compared.
- **Old results**: `python -m network_dismantling.utils.import_results` copies the CSV and Parquet files of the previous versions in a `RunStore`, after removing the nodes again to check the LCC sizes. No other code reads those files.
- **Variants** (`registry.py`): what is run and stored is a `MethodVariant`, i.e. a method, the value of its parameters and an optional reinsertion with its own. The decorators declare the grid (`parameters={"l": [1, 2, 3]}`): one run for each combination, never "the best" (that is a query on the results). Use `Parameter(values, choices=..., minimum=..., maximum=...)` for the values accepted: they are checked when the text is parsed and when a variant is created. Text form: `CollectiveInfluence:l=2`, `GND+smallest_component:order=degree`. `variants=[Variant("GNDR", ...)]` gives a variant a name, labels and colour; it does not change its identity. `reinsertion=smallest_component.variant(...)` declares a reinsertion that is part of the method (CoreGDM): the name alone then includes it, `CoreGDM+none` leaves it out, and the results without it say `none`. Everything about a method is in one declaration; the decorators only create and register a `DismantlingMethod` or a `ReinsertionMethod`.
- **Reinsertion**: `@reinsertion_method` functions only choose which nodes to put back; `common/reinsertion.py` then orders the nodes left (parameter `order`). They start from the stored run of the method without reinsertion. `greedy_reinsertion/` has the three criteria R1, R2 and R3, compiled in `greedy_reinsertion/native/`. Do not write reinsertions inside the interface of a method. The exceptions are CoreHD and `MSR`, that call `greedy_reinsertion` themselves (`includes_reinsertion=True`): their authors start from a set of nodes that is not in the stored run.

- **GDM and CoreGDM** (`GDM/`, `CoreGDM/`): the fields of `ModelConfig` are the parameters, `combinations` lists the models whose weights are available, and `best_of` in the decorator makes the result the best one for each network. All the candidates are stored. `GDM/inference.py` only computes the scores; `GDM/dataset_generator.py` (training targets, compiled brute force) and `GDM/train.py` create new models. `GDM_MODELS_FOLDER` replaces the folder of the weights: the run ID contains the hyperparameters only, hence other weights with the same ones need another store.

## Environment & Setup

- **Pixi** manages the environment (conda deps including `graph-tool`, Boost, CMake).
- PyTorch/PyG are only in the `gdl` environment (`pixi run -e gdl ...`), needed by GDM and CoreGDM. Pixi picks the CUDA or CPU build from the platforms declared in `pixi.toml`.
- Local package: `pixi run install-local` (editable, scikit-build-core, requires activated env for `CONDA_PREFIX`). Run it again after changing C++ code, or after moving or deleting Python modules: the list of the modules is a snapshot.
- After upgrading the environment, run `pixi run clean-build` and install again: compiled files keep pointing to the old libraries.
- Tests: `pixi run test` (pytest). `.github/workflows/tests.yml` runs them on Linux and macOS, in both environments, from a clean clone: only the tracked files are there. It also runs `utils/compare_originals.py` on random networks.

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
- **Deprecation decorator**: use `warnings.deprecated` of the standard library.
- **Logging**: use the `logging` module for all output, never `print()`. For subprocesses, use `LogPipe` to capture stdout/stderr.
- **File placement**: new modules should be placed in the most specific existing package (e.g., `common/`, `utils/`) or a new subpackage if warranted. Avoid creating new top-level packages unless necessary. Also avoid placing general utilities in non-general packages (e.g., don't put a general CSV→Parquet converter in `GDM/`). Chose carefully between `common/` (for code shared across multiple algorithms) and `utils/` (for standalone scripts/utilities that are not imported by the main codebase).

## Testing

- Framework: **pytest**, test files in `tests/`.
- Critical features require **extensive tests** by default.
- Use `tempfile.TemporaryDirectory` for file-based tests.
- Test naming: `test_<module>_<behavior>.py`. `tests/test_dismantlers.py` checks the dismantlers against an independent reference on varied graph topologies (disconnected, complete, star, random): follow the same pattern for compiled code.

## Old Result Files

- They only have the name of the network, and the LCC as a fraction (CSV) or as a count (Parquet): `utils/import_results.py` handles both. New formats must not be added elsewhere.
- An imported run has the same ID as a new one with the same method, parameters and network, hence it is not repeated in the same store. Use separate stores to compare old and new results. The runs of GDM whose model was not saved are stored without its parameters. Old runs of GND are stored with `seed=1`, their seed, and not with the default one: the random engine was another.

## C++ Integration Patterns

- **Subprocess pattern** (only for the code of the authors, in `original/`): writes graph to temp file → invokes compiled binary → reads result from temp file. Compilation triggered on-the-fly via CMake (or `make` for legacy algorithms). Use `logging` module and `LogPipe` (never `print()`) for subprocess output. For temporary files, use `tempfile.NamedTemporaryFile` with `delete=False` (Windows compatibility) and ensure cleanup.
- **The core must not know any method.** Put in `src/core/` only what several methods use; everything else goes in the `native/` folder of the method.
- **Compiled core** (`src/core/`): a static library whose public headers are in `src/core/include/ndbench/`. `Graph` (immutable adjacency; `simplified()` drops loops and parallel edges), `Components` (LCC and SLCC while nodes are removed, one at a time), `GrowingComponents` (union-find, for the nodes that are added; `visit_joined` gives the size of each component that a node would join), `lcc_threshold_dismantler` (whole sequence in one call) and its version that removes the cycles first (CoreGDM), `tree_breaking_order`, and `python.hpp` with the helpers for the bindings. Python uses it through `common/core.py`; node IDs are the 0-based vertex indices, and filtered graphs are rejected.
- **Dismantlers**: `threshold_dismantler` removes the nodes in the given order, `lcc_threshold_dismantler` skips those outside the LCC. The choice belongs to each method, as its authors defined it: do not change it to compare the methods. Both exist for orders known in advance (`common/static_dismantlers.py`) and computed step by step (`common/dismantlers.py`).
- **Programs of other authors**: write them again as nanobind modules, found by the root `CMakeLists.txt`, which does not have to be changed. Requires extensive testing against the current results: behavior must not change (unless fixing bugs). Collective Influence is the model to follow: `native/` has the algorithm, that returns the order of removal, and `module.cpp` with its bindings; the interface calls `removal_scores`; the previous code moves to `original/`, whose `ORIGINALS` lets `utils/compare_originals.py` compare the two. Do not port a method without that comparison on random and real networks. Keep the license and the citation in the folder of the method.
- **Licenses**: a port made from the code of the authors keeps their license. Min-Sum is GPLv2 only, which cannot be linked with the core (GPLv3): its module does not include or link anything of `ndbench` and exchanges only NumPy arrays. A method like this defines the target `<method>_native` in `native/CMakeLists.txt`; the root file adds it. What needs the core, as breaking the trees left, is in its `python_interface.py`.
- **Modules exchange C++ objects**: they are compiled with the domain `NDBENCH_DOMAIN`, a digest of the public headers. After changing a header all the modules must be compiled again, those in other repositories included: otherwise they raise a `TypeError`.
- **Floating point**: the modules are compiled without fused multiply-add, so that the rounding does not depend on the processor. Min-Sum calls `std::fma` where the program that gave the published results used it: a different rounding changes some of the nodes.
- **Node indexing**: Python is 0-indexed; many C++ extensions use 1-indexed — watch for `+1`/`-1` at boundaries.
- The root `CMakeLists.txt` compiles the core and every `<method>/native/`, with the `CMakeLists.txt` of the folder if there is one. The programs of the authors, in `original/`, are compiled with their Makefile when they are compared.
- `graph-tool` integration: the libraries is written in C++ and exposes a Python interface via Boost.Python. For C++ extensions that use `graph-tool`, the recommended approach is to compile them as Boost.Python modules that can be imported directly in Python (like `libreinsertion_gt.so`), rather than using subprocesses. This allows direct manipulation of `graph_tool.Graph` objects without serialization overhead. If subprocesses are necessary (e.g., for legacy code), ensure that the graph is written to disk in a format that preserves all necessary properties (e.g., using `graph_tool.save_graph()`) and read back correctly.

## Known Issues & Workarounds

- **OpenMP on macOS**: PyTorch import can fail due to OpenMP conflict with NumPy. Workaround: `import numpy` before `import torch`. With the official PyTorch wheels the import order does not help: graph-tool and PyTorch abort in the same process, hence the conda-forge build.
- **PyG and `flow`**: since version 2.5 PyG reads a `(left, right)` tuple given to `propagate` as `(_j, _i)` whatever `flow` is. Pass separate tensors instead (see `GATConv.forward` in `GDM/models/layers/gat_conv.py`), or the published weights give different predictions.
- **`OMP_NUM_THREADS`**: currently commented out in `dismantler.py` — may need re-enabling for reproducibility on multi-core systems.
- **Multiprocessing**: uses `spawn` start method (required for CUDA compatibility). Uses `deadpool.Deadpool` if available, else `ProcessPoolExecutor`.
- **FINDER**: requires TensorFlow 1.15 (no longer available in modern environments). Integration pending; may require rewrite to TF2/PyTorch.

## Future Directions

- **Bond percolation (edge dismantling)**: current framework supports site percolation (node removal) only. `edge_dismantling/` (CoreHS, eGDM, heuristics) is WIP for bond percolation support. `common/from_node_to_edge.py` provides the transformation decorator.
- **FINDER modernization**: port from TensorFlow 1.15 to a supported framework.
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
| Importer of the old results | `network_dismantling/utils/import_results.py` |
| Graph loading | `network_dismantling/common/loaders.py`, `common/dataset_providers.py` |
| Compiled core | `src/core/`, `network_dismantling/common/core.py` |
| C++ of the methods | `network_dismantling/<method>/native/` |
| Comparison with the original code | `network_dismantling/<method>/original/`, `utils/compare_originals.py` |
| Method in another repository | `examples/external_method/` |
| Greedy reinsertion (canonical) | `network_dismantling/greedy_reinsertion/` |
| Reinsertion backward-compat shim | `network_dismantling/common/reinsertion/` |
| Heuristics (auto-registered) | `network_dismantling/heuristics/python_interface.py` |
| Heuristic scoring functions | `network_dismantling/heuristics/sorters.py` |
| Node→edge transform | `network_dismantling/common/from_node_to_edge.py` |
| Dataset files | `dataset/` |
| Tests | `tests/` |
| Plot/table scripts | `network_dismantling/plot.py`, `table_output*.py` |
