# Changelog — Network Dismantling Framework

## Pixi Environment Overhaul

### Environments
- Updated to Python 3.14 and graph-tool 4.6.
- PyTorch and PyG come from conda-forge, in the separate `gdl` environment needed only by GDM and CoreGDM. Pixi chooses the CUDA or CPU build for the machine.
- `pixi.lock` is tracked, so that everyone gets the same versions.

### Build
- The local package is compiled in a separate step, after the environment is activated: `pixi run install-local`, or `pixi run -e gdl install-local` with PyTorch.
- `pyproject.toml` (scikit-build-core and CMake) replaces `setup.py` and the setup hooks. The package is installed as `network-dismantling-bench`; the import name is still `network_dismantling`.
- **After updating an existing checkout, run `pixi run install-local` again.**

### Removed
- `setup_pytorch.py`, `SETUP_GUIDE.md`, and the `setup-pytorch` and `setup-all` tasks.
- Multiple Pixi features (`cpu`, `cuda-12-8`, `rocm`) and hardcoded PyTorch/PyG URLs.
- `setup.py`, `_setup_hook.py` and the `setup_hook.py` files.
- The compiled `greedy_reinsertion/reinsertion` binary, which was tracked by mistake.

## Compiled Core and Dismantlers

- New compiled core (`src/core/`, module `network_dismantling._core`), based on nanobind. It keeps the connected components up to date while the nodes are removed, by visiting only the smaller fragments of the component that breaks. It replaces `common/external_dismantlers/` and the bundled robin-map.
- The two dismantlers have the same names everywhere: `threshold_dismantler` removes the nodes in the given order, `lcc_threshold_dismantler` skips those outside the largest connected component (LCC). Import them from `common/static_dismantlers.py` for an order known in advance, or from `common/dismantlers.py` for one computed step by step.
- `evaluate_removals` (`common/evaluation.py`) computes the AUC and the peak of the second largest component (SLCC) of every run. Before, each method had its own copy of the code.
- Removed nodes no longer count as components of size 1: the SLCC is 0, and not 1, when only one component is left. Nodes removed, LCC and AUC do not change.
- `lcc_threshold_dismantler`: if more components tie as the largest, the next node in the order that belongs to any of them is removed. Before, the choice depended on the internal state.
- Removed `kcore_lcc_threshold_dismantler`, which was unused and did not work.

## Parameters and Reinsertion

- Methods declare their parameters in the decorator, e.g. `parameters={"l": [1, 2, 3]}`. Every combination is a separate run. Values can be chosen on the command line, e.g. `-H CollectiveInfluence:l=2,4`.
- Any method can be followed by any reinsertion, e.g. `-H GND+smallest_lcc`. The previous names (`CollectiveInfluenceL2`, `GNDR`, `network_entanglement_small`, ...) still work, and identify the same runs.
- The reinsertion was rewritten in the compiled core, with three criteria: `smallest_component` (Braunstein et al., the one used so far), `fewest_components` (Morone et al.) and `smallest_lcc` (Mugisha and Zhou). It replaces five copies of the previous code.
- The nodes put back are the same as before. In the +R methods that sort by degree (GND, Network Entanglement, Vertex Entanglement), nodes with the same degree are now sorted by index, while their order used to be arbitrary: the number of removals does not change, the AUC may slightly change. The degree counts the distinct neighbors.
- An unknown method, parameter or value is reported before anything is run.

## Results of GDM and CoreGDM

- The custom GAT layer works again with PyG >= 2.5, which silently swapped the two attention vectors.
- GDM+R and CoreGDM+R keep the order chosen by the model, as in the 2023 results. Since June 2024 the nodes were sorted by degree.

## Results of Explosive Immunization

- Explosive Immunization (EI) follows the removal order computed by the algorithm. Before, the nodes were removed in decreasing order of ID, and the output of the second phase (sigma 2) was not used.

## Results Directory

- `dismantler.py` saves the results in a directory (`-o`, default `results/runs/`) instead of a single file. Every run is written as soon as it ends, so that an interruption never damages the results. Paths to `.csv` and `.parquet` files are rejected.
- Runs are identified by the content of the network, the method with its parameters and reinsertion, and the threshold. Networks with the same name are no longer mixed up.
- Every run stores the versions of the software used and, for the reinsertion, the run it started from.
- A method that fails does not stop the others. The exit code is 1 if any method failed.
- If GDM finds more than one equally good run, only the first is stored.
- `plot.py` and `table_output*.py` read the results directory as well as the previous Parquet files.
- GDM and CoreGDM still save their grids in the previous format.

### Bug Fixes
- Interrupted executions can be resumed: runs without removals no longer stop the program.
- `table_output.py` no longer fails when a label is renamed (e.g. Degree).

## Storage Migration: CSV → Parquet

### Parquet as Primary Storage
- `ParquetDataFrameWriter` (context manager) replaces `start_df_writer` (deprecated).
- `removals` column stored as `list<struct<...>>` (efficient columnar format), not JSON strings.
- Values (`lcc_size`, `slcc_size`) are absolute counts, not fractions.
- Supports within-session incremental append and cross-session append.
- Compression: Snappy.

### Bug Fixes
- Fixed `expected_columns` list mutation in `df_reader()` (adding `idx`/`file` in-place corrupted the caller's list).
- Fixed `ffrom` syntax error in `table_output_lfr.py`.
- Replaced `df.append()` (removed in pandas 2.0) with `pd.concat()` in `table_output.py`, `table_output_synth.py`.
- Fixed `itemgetter("id")` on tuple (should be `itemgetter(1)`) in `reorder_heuristics()`.
- Removed dead `literal_eval` import from `plot.py`.
- Migrated all `start_df_writer` usages to `ParquetDataFrameWriter` (GDM, CoreGDM, tests).

### Documentation Consolidation
- Removed redundant `utils/CROSS_SESSION_APPEND.md` and `utils/PARQUET_STRUCT_VERIFICATION.md` (content merged into `copilot-instructions.md`).
- Translated `CHANGES.md` to English.
