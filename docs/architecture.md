# Architecture

How the parts of the framework fit together, and the reasons behind them. To use it, see the [usage](usage.md). To add an algorithm,
[adding a method](adding-a-method.md) is enough.

## From a command to a result

```
ndbench run                      cli.py, dismantler.py       command line
  select_variants                registry.py                 "GND+smallest_component" -> variants
  run_grid                       runner.py                   what is missing, in which order, in which process
    MethodVariant.run            registry.py                 one variant on one network
      the method                 <method>/python_interface   scores of the nodes
      the dismantler             common/static_dismantlers   removals, size of the components after each
      evaluate_removals          common/evaluation.py        metrics
    RunStore.append              common/storage/run_store    a Parquet file
ndbench table, plot              read_run_frame              best run of each method
  compare_methods                comparison.py               ranks and tests over many networks
```

Every method goes through the same steps. A method only gives the scores: it does not remove nodes, compute metrics, or write
results.

## Methods and variants

`registry.py` has the only description of what can be run.

- A **method** (`DismantlingMethod`) is an algorithm, with everything that is known about it in one declaration: parameters, the
  reinsertion that is part of it, names, citation. The decorators in `_sorters.py` only create and register it.
- A **reinsertion method** (`ReinsertionMethod`) chooses which of the removed nodes to put back. `common/reinsertion.py` then
  orders the nodes left.
- A **variant** (`MethodVariant`) is what is run and stored: a method, a value for each of its parameters and an optional
  reinsertion. A `Variant` in a declaration gives a name to one of them, and does not change its identity.

`network_dismantling/__init__.py` imports the `python_interface` and `reinsertion_interface` modules of the direct sub-packages, and
those that other packages declare with the entry points `ndbench.methods`. A missing package makes a method unavailable
(`unavailable_modules`). Any other error is logged with its traceback, since it is a bug.

Two rules keep the comparison fair:

- **A method is what its authors published.** The rule for the removals (all the nodes, or only those in the LCC), the reinsertion and
  the defaults are theirs. If the paper and the program of the authors differ, the program is followed, since it gave their results.
- **All the candidates of a grid are stored.** Which one is the best is decided by those who read the results. GDM, CoreGDM and
  DomiRank declare `best_of`: their result is the best model, or value of `sigma`, on each network, for the metric that is
  compared (`best_candidates`), or the one that is the best on the other networks (`fixed_candidates`).

## Running

`run_grid` is the only process that decides what to run and writes the results. The runs of `ndbench run` are made by worker
processes ([Deadpool](https://github.com/cjrh/deadpool)):

- Processes and not threads: a method that crashes does not stop the others, and one that takes too long can be stopped.
- Also with one job: Python handles a signal, e.g. Ctrl-C, only when a compiled function returns. The main process has none to wait for.
- They end with the main process, even if it is killed.
- From Python, with one job and no time limit there are none, unless `separate_processes` is set. It is easier to debug.
- They are started with `spawn`. A copy made with `fork` would inherit the locks of the threads, and does not work with CUDA.
- A worker receives the name of the variant and the path of the network. It checks that the file has not changed.
- One thread for each run by default. The number of threads changes the rounding, hence the order of the nodes with nearly the same
  score.

A reinsertion starts from the stored run of its method, that is made first if it is missing (`with_dependencies`), and
`source_run_id` links the two. CoreHD, Collective Influence and `MSR` are the exceptions (`includes_reinsertion=True`): their authors
start from nodes that are not in the stored run, so the function does everything.

## Results

`RunStore` is a directory of immutable Parquet files. Each call to `append` publishes one, atomically: an interruption can only lose
the run in progress, and processes can write together without locks. `compact` merges the small files.

`run_identity.py` defines the ID of a run: the content of the network, the method, its parameters, the reinsertion and the threshold.
It does not include the version of the code, which is stored as provenance: results made by different versions with the same ID
must be kept in different directories. The weights of GDM are not in the ID either, only the hyperparameters.

Sizes are always stored as numbers of nodes, never as fractions. `run_frame.py` is the only reader for plots and tables, and
`check_threshold` rejects the comparisons between different thresholds.

The records of `best_known.py` are runs in a `RunStore` of their own, so they need no other format. Nothing is trusted: the network is
recognised by its content, and sizes and metrics are computed again. Old records stay, since the readers take the lowest value.

The files of the previous versions are only read by `utils/import_results.py`. They identify a network by its name, so the importer
removes the nodes again and checks the size of the LCC. The old runs of GND are imported with `seed=1`, the seed that they used,
and not with the default one, because the random engine was another. The runs of GDM whose model was not recorded are imported without
its parameters.

## Dismantlers

There are two rules, and each has two implementations with the same name:

| | Order known in advance: `common/static_dismantlers.py` | Order computed step by step: `common/dismantlers.py` |
|---|---|---|
| Remove the nodes wherever they are | `threshold_dismantler` | `threshold_dismantler` |
| Skip the nodes outside the LCC | `lcc_threshold_dismantler` | `lcc_threshold_dismantler` |

The first implementation does the whole sequence in one call and is much faster. `two_core_threshold_dismantler` is for CoreGDM: it
removes the cycles first, and then breaks the trees.

## C++

`src/core/` is a static library, `ndbench_core`, with its Python module `network_dismantling._core`:

| Header in _src/core/include/ndbench_ | Content |
|---|---|
| `graph.hpp` | `Graph`, immutable. Self-loops and parallel edges are accepted, `simplified()` drops them |
| `components.hpp` | `Components`: sizes of the LCC and of the SLCC while nodes are removed |
| `growing_components.hpp` | `GrowingComponents`: the same while nodes are added (union-find) |
| `dismantlers.hpp` | Whole sequences of removals in one call |
| `forest.hpp` | `tree_breaking_order`: how to break the trees that are left |
| `python.hpp` | Helpers for the bindings |

The headers say what each part does, the _.cpp_ with the same name how. To read them for the first time, this order needs nothing from
the next steps:

1. `graph.hpp`. Everything else receives a `Graph` and never changes it. Which nodes are removed is kept by who removes them.
2. `components.hpp`, then `Components::remove` in `components.cpp`: the searches from the neighbors of the removed node advance together,
   and the largest part is not visited. Most of the speed comes from here.
3. `lcc_threshold_dismantler`, at the end of `dismantlers.cpp`, is the main loop: a queue chooses the node, `Components` removes it. The
   queues are the classes above it.
4. `bindings.cpp`: what Python sees. It only converts and checks the arguments.

A method is easier to follow from Python, for example Collective Influence in [CI](../network_dismantling/CI):

```
python_interface.py                  to_core_graph(network): from graph-tool to Graph
  native/module.cpp                  binding, releases the lock of Python (without_gil)
    native/collective_influence.cpp  the algorithm, that uses GrowingComponents for its reinsertion
  removal_scores                     from the order of the nodes to the scores that the dismantler needs
```

`tests/test_dismantlers.py` has the simplest implementation of the same rules, that computes all the components again after each removal.
It is the reference when something is not clear.

**The core does not know any method.** It only has what several methods use. The code of a method is in `<method>/native/`, compiled as
`network_dismantling.<method>._native`. The root `CMakeLists.txt` finds these folders by itself.

**Modules exchange C++ objects**, e.g. the graph. They are compiled with a nanobind domain, `NDBENCH_DOMAIN`, that depends on the
content of the headers. After changing a header all the modules must be compiled again, those in other repositories included:
otherwise Python raises a `TypeError`, instead of reading an object with another layout.

**Rounding.** The modules are compiled without fused multiply-add, so that the results do not depend on the processor. Min-Sum calls
`std::fma` where the program that gave the published results used it.

**Licenses.** A module made from the code of the authors keeps their license. Min-Sum is GPLv2 only, which cannot be linked with
the core, that is GPLv3. Its module does not include or link anything of `ndbench`, and only exchanges NumPy arrays. What needs the
core is in its `python_interface.py`.

### The code of the authors

The algorithms were written again as modules, and the previous programs are in `<method>/original/`, only used by `ndbench compare`.
A port is accepted if it removes the same nodes in the same order, on random and on real networks: random networks have many equal
scores, that show differences in how ties are broken. The known differences are in the [changes](../CHANGES.md).
A program that only approximates its solution is listed in `APPROXIMATE`, in `original/__init__.py`: it is DomiRank, where the exact
solution is as easy to compute, and does not depend on when the program stops. The scores are compared in its tests.

The programs are compiled with their Makefile when they are compared, except those of Network Entanglement and DomiRank, which are
in Python. The one of DomiRank is called directly. For the others, each function in `original/__init__.py` writes the network to a
temporary file, runs the program with `LogPipe` for its output, and reads the nodes, or their scores.

## Environments

[Pixi](https://pixi.sh) installs everything, since graph-tool is only on conda-forge. `default` has all the methods but GDM and
CoreGDM. `gdl` adds PyTorch and PyTorch Geometric, from conda-forge: the official wheels have their own OpenMP, and the process
aborts on macOS when graph-tool is loaded too.

The package is compiled in a second step (`pixi run install-local`), with the compilers of the environment.

GitHub Actions runs the tests on Linux and macOS, in both environments, and `ndbench compare` on random networks: see
[tests.yml](../.github/workflows/tests.yml).

## Known limits

- **PyTorch Geometric.** Since version 2.5, `propagate` reads a pair of tensors as (`_j`, `_i`) whatever the direction of the
  messages is. `GDM/models/layers/gat_conv.py` passes separate tensors: otherwise the published weights give other predictions.
- **Vertex Entanglement** approximates the eigenvalues of each perturbed network to the first order, as its authors do. When many
  eigenvectors have the same eigenvalue, the approximation depends on which of them LAPACK returns: other processors or versions of the
  library may give other scores. The number of threads has no effect.
- **FINDER** needs TensorFlow 1.15, that is no longer available for the current versions of Python. Only its weights are here.
- **Edges.** Only nodes can be removed. `common/from_node_to_edge.py` is a start for the removal of edges, and is not used yet.
