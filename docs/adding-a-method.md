# Adding a method

A method is a Python function that gives a score to each node of a network: the nodes with the highest scores are removed first.
The framework does the rest: removals, metrics, storage, command line, plots and tables.

## An example

Create a folder in _network_dismantling/_ with an empty _\_\_init\_\_.py_ and a _python_interface.py_:

```python
"""Remove first the nodes with many neighbors that are not connected to each other."""
import numpy as np
from graph_tool import Graph
from graph_tool.clustering import local_clustering

from network_dismantling import dismantler_wrapper
from network_dismantling._sorters import dismantling_method
from network_dismantling.registry import Parameter


@dismantling_method(
    name="Unclustered Degree",
    short_name="UD",
    parameters={"exponent": Parameter([1.0, 2.0], minimum=0)},
    source="https://example.com/repository",
    citation="The paper, as in the references of an article",
)
@dismantler_wrapper
def unclustered_degree(network: Graph, exponent: float, **kwargs) -> np.ndarray:
    degree = network.degree_property_map("total").a
    clustering = local_clustering(network).a

    return degree * (1 - clustering) ** exponent
```

The method is found automatically:

```bash
ndbench methods unclustered_degree
ndbench run -m unclustered_degree unclustered_degree:exponent=3.0+smallest_component -l dataset/test_review -F corruption
```

With an installation made by `pixi run install-local`, run that command again after adding files: the list of the modules is made
when the package is installed.

## What the function receives and returns

- `network` is a `graph_tool.Graph`, undirected. The vertices are numbered from 0, and may have been numbered in another way in
  the original data: that number is in the vertex property `static_id`.
- The parameters are passed by name. Only those declared in the decorator are stored with the results, and can be chosen by the
  user.
- `stop_condition` is the target size of the LCC, as a number of nodes. Use it only if the algorithm needs it.
- `num_threads` is the number of threads that it can use, 1 by default. The numerical libraries are already limited.
- `logger` is the logger for the messages. Do not use `print`: the runs may be in another process.
- Accept `**kwargs`, because other arguments may be added.

It returns an array with the score of each vertex, by index. Among equal scores, the vertex with the lowest index is removed
first. If the algorithm gives a list of nodes instead, convert it with `removal_scores(network, removed, reinserted=[],
order="original")`, of `network_dismantling.common.reinsertion`.

The nodes are removed until the LCC has the target size, wherever they are. If the authors skip the nodes outside the LCC, use
`@dismantler_wrapper(dismantler=lcc_threshold_dismantler)`, from `network_dismantling.common.static_dismantlers`, and
`lcc_only=True` in the decorator of the method, so that it also applies after a reinsertion.

Implement the method as its authors made it. Variations that they did not publish are welcome as other values of a parameter, or as
another method, so that the results always say what was run.

## What can be declared

**Parameters.** Every combination of the values is a separate run. A list is enough, e.g. `parameters={"depth": [1, 2, 3]}`: the
values on the command line must have the same type. `Parameter` also sets a minimum and a maximum, or the `choices`.

**Random numbers.** Declare the seed as a parameter, e.g. `"seed": Parameter([0], minimum=0)`. Otherwise the results cannot be
reproduced.

**Reinsertion.** All the reinsertion methods can already follow any method. If one is part of the algorithm, say it: the name alone
will include it, and `+none` will leave it out.

```python
from network_dismantling.greedy_reinsertion.reinsertion_interface import smallest_component

reinsertion=smallest_component.variant(ties="index", order="degree", target="threshold")
```

**Names.** Combinations that are often used can have a name, that works on the command line and in the plots:

```python
from network_dismantling.registry import Variant

variants=[Variant("UD2", parameters={"exponent": 2.0}, short_name="UD (2)")]
```

**Color.** In the figures, a new method gets a color and a line that depend on its name, and never change. `plot_color="#7a5195"`
chooses the color. The methods of this repository have theirs in [plot_theme.py](../network_dismantling/plot_theme.py) instead,
with a color for each palette.

**Packages.** If the method needs a package that is not always installed, use `required_imports=["torch"]`: without it, the method is
listed as not available.

**Size.** `max_nodes=256` says which networks are too large for the method. It is not run on them.

The class `DismantlingMethod`, in [registry.py](../network_dismantling/registry.py), describes all the arguments.

## A reinsertion method

It goes in a file named _reinsertion_interface.py_, with the decorator `@reinsertion_method`. The function receives the vertices
that were removed, in order, and returns those to put back. It can then follow every method. See
[greedy_reinsertion](../network_dismantling/greedy_reinsertion/reinsertion_interface.py).

## C++ code

Put the sources in the _native_ folder of the method, with the Python bindings ([nanobind](https://nanobind.readthedocs.io)) in
_native/module.cpp_. `pixi run install-local` compiles them as the module `_native` of that folder, without changing any other
file.

They can use the C++ library in [src/core](../src/core/include/ndbench): graph, connected components while the nodes are removed or
added, and dismantlers. [CI](../network_dismantling/CI) is a small example of the whole.

If the license of the algorithm is not compatible with the GPLv3 of that library, the module must not use it:
[decycler](../network_dismantling/decycler) (Min-Sum, GPLv2 only) shows how.

### Algorithms that already have a program

Do not run the program from the interface. Write the algorithm again as a module, and keep the code of the authors, with its license,
in the _original_ folder: _original/\_\_init\_\_.py_ defines `ORIGINALS`, with a function that compiles and runs it. Then check that both
remove the same nodes, in the same order:

```bash
ndbench compare -m MyMethod --random 100 -l dataset/test_review --max-nodes 5000 -o comparisons.csv
```

If the program only gives an approximate solution, `APPROXIMATE` in the same file says why the nodes may be different.

## In a repository of your own

A method can stay in its own package, with its license and dependencies. Once it is installed in the same environment, it is found like
the others. Its _pyproject.toml_ says which modules define the methods:

```toml
[project.entry-points."ndbench.methods"]
my_method = "my_package.python_interface"
```

Its C++ code is compiled against the installed library, and this package does not have to be compiled again. Start from
[examples/external_method](../examples/external_method).

## Before a pull request

- Add the tests in _tests/_, and run them all with `pixi run test`.
- Add the algorithm to the table in the [README](../README.md) and its paper to [CITATIONS.md](../CITATIONS.md).
- Keep the license of the authors in the folder of the method.
