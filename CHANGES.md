# Changelog — Network Dismantling Framework

What changed since the code released with the review, that is in the
[main branch](https://github.com/NetworkDismantling/review/tree/main). That code is the reference for the results of the review.
Some results of this version are different, for the reasons given below for each method: do not mix the two in one comparison.

## Command Line

- One command, `ndbench`, replaces the scripts: `run`, `methods`, `plot`, `table`, `best`, `convert`, `import` and `compare`. See the
  [usage](docs/usage.md).

| Before | Now |
|---|---|
| `python network_dismantling/dismantler.py -H GND -l ...` | `ndbench run -m GND -l ...` |
| `python network_dismantling/plot.py -f ... -s r_auc -sa` | `ndbench plot -r ... --metric r_auc --descending` |
| `python network_dismantling/table_output.py -f ...` | `ndbench table -r ...` |
| `table_output_synth.py`, `table_output_lfr.py` | `ndbench table --layout synthetic`, `--layout lfr` |
| `python network_dismantling/converter.py -i ... -ei el -eo gt` | `ndbench convert ... --from el --to gt` |

- `ndbench methods` lists the methods, with their parameters, license and citation. The website of the documentation has a page for each
  of them, see [CONTRIBUTING.md](CONTRIBUTING.md#before-opening-a-pull-request).
- Runs can be made in parallel (`--jobs`), with a time limit (`--timeout`). A run that crashes or takes too long does not stop
  the others. Ctrl-C stops them at once, and the same command makes those left.
- Each run uses one thread, unless `--threads` says otherwise. The number of threads changes the rounding: with betweenness, and
  before also with Vertex Entanglement, some of the nodes removed could depend on the number of processors.
- Compressed networks (e.g. `.gt.xz`) are read directly.
- The `random` heuristic has a seed, 0 by default. Before, every run was different.
- In the figures of `ndbench plot`, each method always has the same color, line and marker. Before, those without a color of their own
  changed with the other methods in the figure. The colors can be told apart also with a color vision deficiency, each reinsertion
  has its marker, and with few curves their names are next to them. `--palette` chooses other colors.
- `ndbench table --statistics` compares the methods over many networks: average ranks with confidence intervals, tests, and ranks for each
  domain of the review. See the [usage](docs/usage.md#statistics).
- GDM and CoreGDM have the best model for the metric that is compared. Before, it was always the one with the lowest AUC, so their
  number of removals in `ndbench table --metric rem_num` could be higher than that of another model. `--fixed-parameters` uses the
  model that is the best on the other networks.
- `ndbench best` keeps the best results known for each network, with the nodes that prove them, and `ndbench table --best-known` compares
  the methods with them. See the [usage](docs/usage.md#the-best-results-known).
- Messages are written to the standard error, so that the output of a command can be saved.

## Networks

- **Self-loops and parallel edges are ignored when a network is loaded.** They do not matter for the connected components, but before
  they counted in the degree and in most of the scores. Results change on the networks that have them: of the 70 of the review, 17
  have self-loops, and none has parallel edges. They are advogato, arenas-meta, cfinder-google, cit-HepPh, citeseer,
  dblp-cite, econ-wm1, email-EuAll, linux, maayan-foodweb, maayan-Stelzl, maayan-vidal, moreno_propro, power-eris1176, route-views,
  slashdot-threads and web-NotreDame.
- Runs on the same network with and without them have different IDs, so nothing that is already stored is mistaken for a new run.
  `ndbench table` and `ndbench plot` refuse to compare them. `ndbench import` keeps the old results as made on the network with its
  self-loops.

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

- Methods declare their parameters in the decorator, e.g. `parameters={"l": [1, 2, 3]}`. Every combination is a separate run. Values can be chosen on the command line, e.g. `-m CollectiveInfluence:l=2,4`.
- Any method can be followed by any reinsertion, e.g. `-m GND+smallest_lcc`. The previous names (`CollectiveInfluenceL2`, `GNDR`, `network_entanglement_small`, ...) still work, and identify the same runs.
- The name of a method means the whole algorithm, as its authors made it. If the reinsertion is part of it, as in CoreGDM, `CoreGDM+none` leaves it out. The names of the variants are declared with the method.
- The reinsertion was rewritten in C++, with three criteria: `smallest_component` (Braunstein et al., the one used so far), `fewest_components` (Morone et al.) and `smallest_lcc` (Mugisha and Zhou). It replaces five copies of the previous code.
- The nodes put back are the same as before. In the +R methods that sort by degree (GND, Network Entanglement, Vertex Entanglement), nodes with the same degree are now sorted by index, while their order used to be arbitrary: the number of removals does not change, the AUC may slightly change. The degree counts the distinct neighbors.
- An unknown method, parameter or value is reported before anything is run. A method can also declare the range of its parameters, or the values that they accept.
- A parameter with a single default value is not written in the names shown in plots and tables, unless another value is chosen. It is always stored.

## Modularity

- The compiled core (`src/core/`) is a C++ library that does not know any method: graph, components, dismantlers. Every algorithm written in C++, the reinsertion included, has its sources in the `native/` folder of the method, and is compiled as a module of its own.
- Methods can be in other packages, with the entry points `ndbench.methods`, and compile their C++ code against the installed library. See `examples/external_method`.
- `ndbench compare` compares a method with the code of its authors, which stays in the `original/` folder.

## Dynamic Heuristics

- Degree, eigenvector centrality, PageRank and betweenness computed again after each removal are methods like the others: `degree_dynamic`, `eigenvector_centrality_dynamic`, `pagerank_dynamic` and `betweenness_centrality_dynamic`. `-m all` includes them.
- They are compiled. Only the component of the removed node is scored again, starting from the previous scores.
- Nodes whose scores only differ by the rounding error are tied, and the first is removed. The result does not depend on the number of threads.

## Optimal Dismantling

- `exact_search` finds the fewest nodes that dismantle a small network, to compare the other methods with the optimum. See the
  [usage](docs/usage.md#optimal-dismantling).
- A method can say the size of the largest network that it accepts (`max_nodes`): it is skipped on the others.

## Collective Influence

- Collective Influence (CI) is a compiled module, and no longer a separate program that is built at every run. The removals are the same as those of the original C code, ties included.
- It is faster, most of all with large `l`: only the nodes within `l / 2` of the removed one are visited again.

## CoreHD

- CoreHD is a compiled module, and no longer a separate program. It removes the same nodes as the original C++ code, ties included. The only exception is when that one does not count some nodes while putting them back: it is rare, and the number of removals changes slightly.

## DomiRank

- DomiRank (`domirank`) is a new method, that was not in the review. It was written from the formula of the paper, and removes the nodes
  in the order of the scores computed once on the whole network.
- Its parameter `sigma` is the competition between the nodes, as a fraction of the highest one for which the scores exist. As its
  authors do, 100 values are tried on each network, and the result is the best of them. `domirank:sigma=0.5` runs only one.
- The scores are the exact solution of the equation of the paper. The program of the authors, that is in `original/` for `ndbench compare`,
  follows the dynamics for a limited number of steps, with single precision numbers. The best results are nearly the same: on the 46
  networks of the review with up to 60,000 nodes and a threshold of 0.1, the lowest AUC differs by less than 0.5%, and the lowest
  number of removals by less than 1.4%. With the same `sigma` some nodes are often swapped, and over 0.9 the program may be far from the
  solution, since it stops too early.

## Generalized Network Dismantling

- Generalized Network Dismantling (GND) is a compiled module, and no longer a separate program. It removes the same nodes as the original C++ code, ties included.
- Ensemble GND (EGND) uses the same module, with all the processors, and keeps the shortest removal of its 1000 runs, as intended by its authors. Before, it kept the last one.
- The random engine of GND is `std::mt19937`, that its authors require to reproduce the results of their paper. Before, it was the default of the compiler, and the results on macOS were different from those on Linux. The number of removals of a network can change in both directions, with no difference on average.
- If a component cannot be split, GND reports an error. Before, the target was reached by removing other nodes by index. It happens when the target is of a few nodes.
- The seed of GND is a parameter, e.g. `-m GND:seed=1,2,3`, and so are the seed of EGND, from which those of its runs are drawn, and the number of these runs, e.g. `-m EGND:runs=100:seed=1`. The default values are those of the authors. The old results of GND are imported as `GND:seed=1`: they used that seed, with the old random engine.

## Min-Sum

- Min-Sum (MS) is a compiled module, and no longer three separate programs. It removes the same nodes as the original code, with and without the reinsertion (`MSR`).
- The random numbers and the rounding are those of the published results, computed on Linux and on processors with fused multiply-add. Before, they depended on the computer, and some of the nodes with them.
- The seed is a parameter, e.g. `-m MS:seed=1,2,3`. The default is 1, that the original program uses without choosing it: the old results are imported as `MS:seed=1` and `MSR:seed=1`.
- `MSR` puts back the nodes starting from all those chosen by Min-Sum, as its authors do. `MS+smallest_component` is another method: it starts from the run of `MS`, that ends when the target is reached.
- If the algorithm does not find a network without cycles, the run fails with an error.
- The compiled module of Min-Sum is GPLv2 only, as the code it derives from. It is independent of the C++ core, which is GPLv3 and breaks the remaining trees with its own implementation.

## Network Entanglement

- Network Entanglement (NE) computes the eigenvalues of the network once, and from them the exact change due to each node. Before,
  it computed all of them again without each node. It takes seconds instead of hours on networks with a few thousand nodes, and
  the scores are the same but for the rounding, on networks without self-loops.
- Nodes whose scores only differ by the rounding error are tied, and sorted by index. Their order used to be arbitrary, and the
  number of removals can change slightly.
- Self-loops are ignored. Before, they gave a wrong Laplacian matrix: **run NE again on the networks with self-loops**. The number of
  removals can change a lot, in both directions (e.g. from 392 to 78 on arenas-meta, from 281 to 378 on power-eris1176, with beta 0.33).
- It can use more threads (`--threads`), with the same result.
- The code of the authors is in `original/`, for `ndbench compare`.

## Vertex Entanglement

- Vertex Entanglement (VE) was written again from its definition, and is about ten times faster. The scores are the same as before,
  but for the rounding, on networks without self-loops. Nodes with nearly the same score may be swapped.
- Self-loops are ignored. Before, they were counted among the neighbors, and the nodes that have them got wrong scores: **run VE again
  on the networks with self-loops**, where it can remove far fewer nodes than before (e.g. 130 instead of 326 on arenas-meta). The
  numerical warnings had the same cause.
- Isolated nodes have score 0. Before, they had none.

## Results of GDM and CoreGDM

- The custom GAT layer works again with PyG >= 2.5, which silently swapped the two attention vectors.
- GDM+R and CoreGDM+R keep the order chosen by the model, as in the 2023 results. Since June 2024 the nodes were sorted by degree.
- They are computed like those of any other method, in about ten seconds for each model on the networks with a million nodes. The removals do not change, except among equally good nodes.
- All the models are saved, and the best for each network is chosen when the results are read. The reinsertion is applied to every model, and no longer to the best 15 only: GDM+R and CoreGDM+R can only be equal or better.
- The hyperparameters of the models are parameters of the methods: e.g. `GDM:heads=5_5` is the best of the models with those heads, and `GDM:conv_layers=50_50:heads=5_5:fc_layers=40_40_40` is one model.
- `GDM_MODELS_FOLDER` sets another folder for the weights.
- The prediction time includes the features of the nodes.
- `GDM/dataset_generator.py` and `GDM/train.py` compute the training targets and train the models. The brute force is compiled, and gives the published targets. `brute_force/` was removed.

## Results of Explosive Immunization

- Explosive Immunization (EI) follows the removal order computed by the algorithm. Before, the nodes were removed in decreasing order of ID, and the output of the second phase (sigma 2) was not used.
- It is a compiled module, and no longer a separate program. The removals are the same as those of the original C code with the same random numbers, ties included.
- With `sigma=2`, the second score replaces the first when the LCC has more than sqrt(N) nodes, as in the program of the authors. Before, it did at the dismantling target. The results with `sigma=1` do not depend on it.
- The seed is a parameter, e.g. `-m ExplosiveImmunization:seed=1,2,3`, as well as `sigma` and `candidates`. Before, it was the current time, and every run was different. The random engine is `std::mt19937`, the same on every system.
- The original program sometimes read out of its arrays, with one random number out of 2^31. With 1000 candidates, it is expected about once in four runs on a network with 100 thousand nodes, and more often on larger ones. That number is now skipped.
- The old results are imported without the seed, which was not saved.

## Results Directory

- `ndbench run` saves the results in a directory (`-o`, default `results/runs/`) instead of a single file. Every run is written as soon as it ends, so that an interruption never damages the results. Paths to `.csv` and `.parquet` files are rejected.
- Runs are identified by the content of the network, the method with its parameters and reinsertion, and the threshold. Networks with the same name are no longer mixed up.
- Every run stores the versions of the software used and, for the reinsertion, the run it started from.
- A method that fails does not stop the others. The exit code is 1 if any method failed.
- Plots and tables read the results directory only.
- `ndbench import` imports the CSV and Parquet files of the previous versions, after checking the size of the LCC at each removal.

### Removed
- The storage in single CSV and Parquet files (`common/storage/pandas/`, `common/df_helpers.py`) and `utils/migrate_to_parquet.py`, replaced by the importer.
- `heuristics/dismantler.py`: the heuristics are methods like the others, also those computed again after each removal.
- The early stopping of the step-by-step dismantlers, and other unused helpers. `dill` is no longer needed.

### Bug Fixes
- Interrupted executions can be resumed: runs without removals no longer stop the program.
- The table no longer fails when a label is renamed (e.g. Degree).
- `ndbench plot --show-first` limits the number of curves.
- The average damage (`average_dmg`) divides the size of the LCC by that of the network.
- Plots and tables refuse to mix runs with different thresholds.
- The tables of the synthetic and of the LFR networks work again.
