# Changelog — Network Dismantling Framework

## Pixi Environment Overhaul

### Environments
- Updated to Python 3.14 and graph-tool 4.6.
- PyTorch and PyG come from conda-forge, in the separate `gdl` environment needed only by GDM and CoreGDM. Pixi chooses the CUDA or CPU build for the machine.
- `pixi.lock` is tracked, so that everyone gets the same versions.

### Build
- The local package is compiled in a separate step, after the environment is activated: `pixi run install-local`, or `pixi run -e gdl install-local` with PyTorch.

### Removed
- `setup_pytorch.py`, `SETUP_GUIDE.md`, and the `setup-pytorch` and `setup-all` tasks.
- Multiple Pixi features (`cpu`, `cuda-12-8`, `rocm`) and hardcoded PyTorch/PyG URLs.

## Results of GDM and CoreGDM

- The custom GAT layer works again with PyG >= 2.5, which silently swapped the two attention vectors.
- GDM+R and CoreGDM+R keep the order chosen by the model, as in the 2023 results. Since June 2024 the nodes were sorted by degree.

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
