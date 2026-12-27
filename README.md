# Robustness and resilience of complex networks

This repository contains the scripts and data from the "Robustness and resilience of complex networks" Nature Review Physics paper by Oriol Artime, Marco Grassia, Manlio De Domenico, James P. Gleeson, Hernán A. Makse, Giuseppe Mangioni, Matjaž Perc and Filippo Radicchi.


## Citations

### How to cite the paper

> Artime, O., Grassia, M., De Domenico, M. et al. Robustness and resilience of complex networks. Nat Rev Phys (2024). https://doi.org/10.1038/s42254-023-00676-y

BibTex:
```bibtex
@article{artime2024robustness,
	abstract = {Complex networks are ubiquitous: a cell, the human brain, a group of people and the Internet are all examples of interconnected many-body systems characterized by macroscopic properties that cannot be trivially deduced from those of their microscopic constituents. Such systems are exposed to both internal, localized, failures and external disturbances or perturbations. Owing to their interconnected structure, complex systems might be severely degraded, to the point of disintegration or systemic dysfunction. Examples include cascading failures, triggered by an initially localized overload in power systems, and the critical slowing downs of ecosystems which can be driven towards extinction. In recent years, this general phenomenon has been investigated by framing localized and systemic failures in terms of perturbations that can alter the function of a system. We capitalize on this mathematical framework to review theoretical and computational approaches to characterize robustness and resilience of complex networks. We discuss recent approaches to mitigate the impact of perturbations in terms of designing robustness, identifying early-warning signals and adapting responses. In terms of applications, we compare the performance of the state-of-the-art dismantling techniques, highlighting their optimal range of applicability for practical problems, and provide a repository with ready-to-use scripts, a much-needed tool set.},
	author = {Artime, Oriol and Grassia, Marco and De Domenico, Manlio and Gleeson, James P. and Makse, Hern{\'a}n A. and Mangioni, Giuseppe and Perc, Matja{\v z} and Radicchi, Filippo},
	date = {2024/01/08},
	date-added = {2024-01-09 08:22:35 +0100},
	date-modified = {2024-01-09 08:23:03 +0100},
	doi = {10.1038/s42254-023-00676-y},
	id = {Artime2024},
	isbn = {2522-5820},
	journal = {Nature Reviews Physics},
	title = {Robustness and resilience of complex networks},
	url = {https://doi.org/10.1038/s42254-023-00676-y},
	year = {2024},
	bdsk-url-1 = {https://doi.org/10.1038/s42254-023-00676-y}
}
```

RIS:
```ris
TY  - JOUR
AB  - Complex networks are ubiquitous: a cell, the human brain, a group of people and the Internet are all examples of interconnected many-body systems characterized by macroscopic properties that cannot be trivially deduced from those of their microscopic constituents. Such systems are exposed to both internal, localized, failures and external disturbances or perturbations. Owing to their interconnected structure, complex systems might be severely degraded, to the point of disintegration or systemic dysfunction. Examples include cascading failures, triggered by an initially localized overload in power systems, and the critical slowing downs of ecosystems which can be driven towards extinction. In recent years, this general phenomenon has been investigated by framing localized and systemic failures in terms of perturbations that can alter the function of a system. We capitalize on this mathematical framework to review theoretical and computational approaches to characterize robustness and resilience of complex networks. We discuss recent approaches to mitigate the impact of perturbations in terms of designing robustness, identifying early-warning signals and adapting responses. In terms of applications, we compare the performance of the state-of-the-art dismantling techniques, highlighting their optimal range of applicability for practical problems, and provide a repository with ready-to-use scripts, a much-needed tool set.
AU  - Artime, Oriol
AU  - Grassia, Marco
AU  - De Domenico, Manlio
AU  - Gleeson, James P.
AU  - Makse, Hernán A.
AU  - Mangioni, Giuseppe
AU  - Perc, Matjaž
AU  - Radicchi, Filippo
DO  - 10.1038/s42254-023-00676-y
ID  - Artime2024
SN  - 2522-5820
T2  - Nature Reviews Physics
TI  - Robustness and resilience of complex networks
UR  - https://doi.org/10.1038/s42254-023-00676-y
PY  - 2024
ER  - 
```

Also, please cite the original papers of the [algorithms](#algorithms),
of the [Dataset](#dataset), and of the libraries you use (see the [Setup](#setup) section).

### How to cite this repository
If you use the code, please cite the paper as described [here](#how-to-cite-the-paper).

## License

The code implemented for the review (that is, the wrappers, the dismantlers and the output scripts) available in this
repository is released under the GPLv3 License.
See the LICENSE file for more information.
However, **please note that the code of the specific integrated algorithms is redistributed from their original
repositories and may be
subject to different licenses**.
Thus, the GPLv3 License may not apply to them and to the code in their folders.
If you wish to use them, please refer to their original LICENSE files (in the respective folders), and to the original
authors.

## Algorithms

This library integrates and provides a common interface to the following algorithms:

- [Collective Influence (CI)](https://github.com/makselab/Collective-Influence):  [reference](CITATIONS.md#collective-influence-ci)
- CoreGDM: [reference](CITATIONS.md#coregdm)
- CoreHD: [reference](CITATIONS.md#corehd)
- [Ensemble GND (EGND)](https://github.com/renxiaolong/2019-Ensemble-approach-for-generalized-network-dismantling): [reference](CITATIONS.md#ensemble-gnd-egnd)
- [Explosive Immunization (EI)](https://github.com/pclus/explosive-immunization): [reference](CITATIONS.md#explosive-immunization-ei)
- [FINDER](https://github.com/FFrankyy/FINDER): [reference](CITATIONS.md#finder)
- Generalized Network Dismantling (GND): [reference](CITATIONS.md#generalized-network-dismantling-gnd)
- [Graph Dismantling Machine (GDM)](https://github.com/NetworkScienceLab/GDM/): [reference](CITATIONS.md#graph-dismantling-machine-gdm)
- [Min-Sum](https://github.com/abraunst/decycler/): [reference](CITATIONS.md#min-sum-ms--greedy-reinsertion-algorithm)
- NetworkEntanglement: [reference](CITATIONS.md#network-entanglement-ne)
- [VertexEntanglement](https://github.com/Yiminghh/VertexEntanglement): [reference](CITATIONS.md#vertex-entanglement-ve)
- Node heuristics
    - Degree
    - Betweenness
    - Eigenvector centrality
    - PageRank
    - Random

The node heuristics, except Random, can also be computed again after each removal: add `_dynamic` to the name, e.g.
`-H degree_dynamic betweenness_centrality_dynamic`.

The removals of any algorithm can be reduced with a **reinsertion**: some of the removed nodes are put back, one at a
time, while the components remain smaller than the target. Three criteria are available for the choice of the node:

| Name | Short name | Node put back first | Proposed by |
|---|---|---|---|
| `smallest_component` | R1 | The one that ends up in the smallest component | [Braunstein et al. (2016)](https://doi.org/10.1073/pnas.1605083113) |
| `fewest_components` | R2 | The one that joins the fewest components | [Morone et al. (2016)](https://doi.org/10.1038/srep30062) |
| `smallest_lcc` | R3 | The one that gives the smallest LCC | [Mugisha and Zhou (2016)](https://doi.org/10.1103/PhysRevE.94.012305) |

See [Parameters and reinsertion](#parameters-and-reinsertion) for their use. The +R versions of GND, GDM, CoreGDM,
Network Entanglement and Vertex Entanglement use `smallest_component`.

**If you use any of these algorithms, please also cite the original papers.
See the [Citations file](CITATIONS.md) for more information.**

## Setup

> **NEW: Simplified Setup with Pixi (Recommended)**  
> We now use [Pixi](https://pixi.sh/) for environment management, which simplifies the setup significantly.

**Quick Start:**
```bash
# Install Pixi (if not already): https://pixi.sh/latest/#installation
curl -fsSL https://pixi.sh/install.sh | bash

# Clone and setup
cd review
pixi run install-local          # Install the dependencies and compile the C++ code
pixi run -e gdl install-local   # Same, with PyTorch: only needed by GDM and CoreGDM
```

**Why Pixi?**
- ✅ PyTorch build (CUDA or CPU) chosen by Pixi for the machine
- ✅ Proper handling of build dependencies (Boost, CMake, graph-tool)
- ✅ Single command setup (no multiple conda environments)
- ✅ Cross-platform support (Linux, macOS, Windows WSL)

> The compilation takes less than a minute. The rest of the time depends on the download of the dependencies.

---

<details>
<summary><b>Legacy Setup (Manual Conda - Click to Expand)</b></summary>

> ⚠️ **Note**: These instructions refer to the code released with the review. The current version requires Python 3.14 and is only tested with Pixi.  
> The main issues with the old approach:
> - Requires multiple environments for different algorithms
> - Hardcoded PyTorch/CUDA versions
> - Manual compilation steps
> - Build failures due to missing dependencies
>
> If you're starting fresh, we strongly recommend using Pixi (see above).

### Legacy: Expected time for this step: 30m - 1h

This package is written in Python (tested with version 3.9), and uses graph-tool[1] for the graph processing.
The bundled scripts should take cake of building and setting up the included algorithms.
However, the users may need to manually install some dependencies, see [Requirements](#requirements) for more information.

Regarding the Python environment, we recommend you to use Conda environments and avoid installing any package in your main Python environment in order to avoid conflicts or issues with your operating system.
This step is crucial, since some of the algorithms depend (directly and/or indirectly) on different libraries version (e.g., pytorch and tensorflow with different library version requirements).

### Requirements

This package includes many C/C++ algorithms, which require a C++ compiler and some libraries.
Make sure you have the following libraries installed on your system:

- GCC (tested with version 12.x)
- Build essentials (e.g., make, cmake, etc.)
- OpenMP
- Boost
- CMake

In an Ubuntu system, you can install them with the following command:

```bash
sudo apt install build-essential gcc-12 g++-12 cmake libboost-all-dev libomp-dev
```

While in a Fedora system, you can use the following command:

```bash
sudo dnf install development-tools gcc gcc-c++ make cmake boost-devel libomp-devel
```

To install Conda, please refer to the [miniconda official documentation](https://docs.conda.io/en/latest/miniconda.html), or to the full [Anaconda distribution](https://www.anaconda.com/).

### Building your own environment

In this section, we will show how to build the Conda environments with the required dependencies for the various algorithms.
Remember to switch to the right environment before running the algorithms.
If you have any issues, please refer to the official documentation of the specific algorithms.
You can find them in their sub-folders.

#### All algorithms except FINDER and GDM

```bash
conda create -n dismantling python=3.9 boost boost-cpp graph-tool dill tqdm numpy scipy pandas seaborn matplotlib -c anaconda -c conda-forge

conda activate dismantling
```

#### GDM

Create an environment like the generic one, but also install [PyTorch](https://pytorch.org/) and [PyTorch Geometric (PyG)](https://pytorch-geometric.readthedocs.io/).

Please refer to the [PyTorch installation matrix](https://pytorch.org/get-started/locally/) and to the [PyG documentation](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) to choose the right configuration.

Just as an example, if your host machine supports CUDA (11.8), the command should look like the following:
```bash
conda create --name gdm boost boost-cpp graph-tool dill tqdm numpy scipy pandas seaborn matplotlib python pytorch torchvision torchaudio pytorch-cuda=11.8 pyg -c pyg -c pytorch -c nvidia -c conda-forge -c anaconda

conda activate gdm
```

Should you experience any issues with the installation, please refer to the respective documentation first.

NOTE: the models were updated to be compatible with PyG > 1.1.2, however they might provide slightly different results than the original implementation.

#### FINDER

```bash
# If you have a CUDA compatible GPU
conda create --name finder cython==0.29.13 networkx==2.3 numpy==1.17.3 pandas==0.25.2 scipy==1.3.1 tensorflow==1.14.0 tqdm==4.36.1 dill graph-tool -c conda-forge

# Otherwise, the models will be run on the CPU
conda create --name finder cython==0.29.13 networkx==2.3 numpy==1.17.3 pandas==0.25.2 scipy==1.3.1 tensorflow-cpu==1.14.0 tqdm==4.36.1 dill graph-tool -c conda-forge
```

### Common

After creating (or unpacking) the environment, you can install the package as follows:

```bash
conda activate <ENVIRONMENT_NAME>

cd review

pip install -e .
```

The '-e' flag installs the package in development mode, and will keep the installed package in sync with the directory.

FINDER also requires the following additional steps, due to the use of Cython:
Please make sure to use the GCC-8 compiler, as the code is not compatible with GCC-9 right now.

```bash
# Ubuntu
sudo apt install gcc-8 g++-8

# Fedora
sudo dnf install gcc-8 g++-8
```

```bash
cd network_dismantling/FINDER/

export CC=/usr/bin/gcc-8
export GCC=/usr/bin/gcc-8

python setup.py clean
python setup.py build
````

</details>

---

## Dataset

### Data used in the paper

This repository contains the datasets used in the experiments.
We refer the Reader to the [Read-me](dataset/README.md) in the dataset folder for more information about the data sources, citations, licenses, etc.

### New data

If you wish to use this code to dismantle your own networks, you can do so as follows:

1. First, convert your networks to the GT/GraphML formats.

    ```bash
    python -u network_dismantling/converter.py -i <INPUT_FOLDER> -o <OUTPUT_FOLDER> -e <INPUT_FORMAT>
    
    # Example
    python -u network_dismantling/converter.py -i dataset/MY_FOLDER/ -o dataset/MY_FOLDER/dataset/ -e el
    ```

   Arguments:
    - -h, --help show this help message and exit
    - -i, --input INPUT Location of the input networks (directory)
    - -o, --output OUTPUT Location of the output directory
    - -nw, --no_weights Discard weights
    - -ei, --input_ext [EXT(s)]   Input extension(s) without dot
    - -eo, --output_ext EXT Output file extension without dot (e.g., gt, graphml, ...)

3. After converting (or, if you already have networks in such formats), you can run the dismantler script as detailed in
   section [Running the dismantler](#running-the-dismantler).

## Running the dismantler

To run the dismantler, you first need to set up the environment as detailed in section [Setup](#setup).
If you use Pixi (recommended), simply prefix commands with `pixi run`:

```bash
pixi run python network_dismantling/dismantler.py -l <DATASET_FOLDER> -H <ALGORITHM(s)> -t <THRESHOLD>
```

<details>
<summary><b>Legacy: manual conda environment activation</b></summary>

After that, you should activate the right environment, depending on the algorithm you want to run.
For example, to run the GDM algorithm, you should run:

```bash
conda activate gdm
```

Or, to run the FINDER algorithm, you should run:

```bash
conda activate finder
```

A similar command should be used for the other algorithms.

```bash
conda activate dismantling
```

Please note that a script that takes care of switching to the right environment is provided in currently in the works.

</details>

Then, you can run the dismantler script as follows:
[//]: # (3. you can add the node features and other info required via:)

```bash
cd review

python network_dismantling/dismantler.py -l <DATASET_FOLDER> -H <DISMANTLING_ALGORITHM(s)> -t <DISMANTLING_THRESHOLD> [-o <RESULTS_FOLDER>] [-i <OTHER_RESULTS_FOLDER(s)>] [-F <DATA_FILTER>]
```

The script will run all the algorithms and save the results in Parquet format, by default in the _results/runs/_ folder.
The folder contains the results of all the algorithms, and will be used by the plotting scripts.

Each result is saved as soon as it is available. If the script is interrupted, run the same command again: the runs
already in the folder are skipped. A run is identified by the content of the network, the algorithm with its
parameters and reinsertion, and the threshold.
If any algorithm fails, the others still run, and the script ends with exit code 1.

The parameters are as follows:

- --location, -l: the folder containing the datasets in the GT/GraphML format.
- --heuristics, -H: the dismantling algorithm(s) to run, or `all`. See the [Algorithms](#algorithms) and the
  [Parameters and reinsertion](#parameters-and-reinsertion) sections for more information.
- --threshold, -t: the dismantling threshold to use for the dismantling algorithm(s): $t \in [0, 1]$, represents
  the target fraction of the Largest Connected Component Size.
- --output, -o: the folder where the results are saved. The default is _results/runs/_.
- --input, -i: other folder(s) with results. The runs that they contain are not repeated.
- --filter, -F: the filter to use to select the networks to run the algorithms on. The filter is a string that
  will be used to match the network names. The default is "*", which will run the algorithms on all the networks
  in the folder.
- --jobs, -j: number of parallel jobs to run. The default is 1. NOT YET IMPLEMENTED IN THIS VERSION.

Example usage:

```bash
# Run the dismantler on all the networks in the dataset/test_review folder, using the GND, the MS and the CI l2 algorithms with threshold 0.1
python network_dismantling/dismantler.py -l dataset/test_review/ -t 0.1 -H GND MS CollectiveInfluenceL2

# As above, but only on the networks whose name contains the string "corruption"
python network_dismantling/dismantler.py -l dataset/test_review/ -t 0.1 -H GND MS CollectiveInfluenceL2 -F "*corruption*"

# As above, but also scans the dataset/test_review_lfr folder for networks (without filtering)
python network_dismantling/dismantler.py -l dataset/test_review/ dataset/test_review_lfr/ -t 0.1 -H CoreHD GND

# As the first one, but saves the results in another folder
python network_dismantling/dismantler.py -l dataset/test_review/ -t 0.1 -H GND MS CollectiveInfluenceL2 -o results/my_runs/
```

### Parameters and reinsertion

Some algorithms have parameters. By default, every combination of the declared values is run, and is stored as a
separate result. Values are chosen after the name of the algorithm, and a reinsertion is added with `+`:

```bash
# Collective Influence with l = 1, 2, 3
... -H CollectiveInfluence
# Only with l = 2 and 4: values that are not declared are accepted too
... -H CollectiveInfluence:l=2,4
# GND with other random seeds. By default, that of its authors
... -H GND:seed=1,2,3
# GND followed by a reinsertion. GND is also run, if its result is not available yet
... -H GND+smallest_lcc:ties=last_removed:order=original
```

Names, types and values are checked before anything is run: `CollectiveInfluence:l=-1` is an error.

All the reinsertions have three parameters:

- `ties`: which node is put back if more are equally good. The one with the lowest index (`index`) or the last one that
  was removed (`last_removed`).
- `order`: how the nodes left are removed. By descending degree (`degree`) or in the order of the algorithm
  (`original`). It changes the AUC, but not the number of removals.
- `target`: the size that the LCC can reach again. The one set by the threshold (`threshold`, the default) or the one that
  the algorithm reached (`reached`), as in the papers of GDM and CoreGDM.

The name of an algorithm means the whole method, as its authors made it. In CoreGDM the reinsertion is part of it: use
`CoreGDM+none` to leave it out, and e.g. `CoreGDM+fewest_components` to try another one.

The most common combinations have a name, e.g. `CollectiveInfluenceL2` for `CollectiveInfluence:l=2` and `GNDR` for
`GND+smallest_component:order=degree:ties=index`. Their other parameters can still be set, e.g. `GNDR:seed=1`.

### GDM and CoreGDM

GDM and CoreGDM run all the available models, and their result is the best one for each network. The results of all the
models are saved. The hyperparameters of the models are parameters too: e.g. `-H GDM:heads=5_5` is the best of the models
with those heads.
See the [Read-me of GDM](network_dismantling/GDM/README.md) for the models included here and for the training.

### Importing the results of the previous versions

The CSV and Parquet files of the previous versions can be imported into a results folder. The networks are needed too:
the nodes are removed again, and a run is imported only if the sizes of the LCC are those in the file.

```bash
python -m network_dismantling.utils.import_results -f <OLD_FILE(s)> -l <DATASET_FOLDER(s)> -o <RESULTS_FOLDER> -t 0.1
```

The imported runs count as already done. To compare them with new ones, import them in a folder of their own. The old
files are not modified, and the script ends with exit code 1 if any run is rejected.

### Adding an algorithm

Create a folder in _network_dismantling/_ with a _python_interface.py_ file: it is found automatically. The function
returns a score for each node, and the nodes with the highest scores are removed first:

```python
from network_dismantling import dismantler_wrapper
from network_dismantling._sorters import dismantling_method


@dismantling_method(name="My Algorithm", short_name="MA", parameters={"depth": [1, 2, 3]})
@dismantler_wrapper
def my_algorithm(network, depth, stop_condition, **kwargs):
    ...
```

The values given on the command line must have the same type. Use `Parameter` to accept only some of them:

```python
from network_dismantling.registry import Parameter

parameters={"depth": Parameter([1, 2, 3], minimum=1), "mode": Parameter(["fast"], choices=["fast", "exact"])}
```

If a reinsertion is part of the algorithm, declare it with `reinsertion`. If some combinations are often used, give them a
name, that also works on the command line, with `variants`:

```python
from network_dismantling.greedy_reinsertion.reinsertion_interface import smallest_component
from network_dismantling.registry import Variant

@dismantling_method(
    name="My Algorithm",
    short_name="MA",
    parameters={"depth": [1, 2, 3]},
    reinsertion=smallest_component.variant(ties="index", order="degree", target="threshold"),
    variants=[Variant("MyAlgorithmFast", parameters={"depth": 1}, short_name="MA fast")],
)
```

The other arguments are described in the class `DismantlingMethod` (_registry.py_), which can also be used without the
decorator.

A reinsertion algorithm goes in a _reinsertion_interface.py_ file, with the `@reinsertion_method` decorator. It receives
the removed nodes and returns those to put back. It can then be combined with every algorithm.

If a part is in C++, put its sources in the _native/_ folder of the algorithm, with the Python bindings in
_native/module.cpp_: they are compiled by `pixi run install-local` as the module `_native` of that folder. They can use the
graph, the components and the dismantlers of the C++ library in _src/core/_, which does not have to be changed. See
_network_dismantling/CI/_ for an example.
If the license of the algorithm does not allow linking that library, see _network_dismantling/decycler/_.

### Algorithms in another repository

An algorithm can also stay in its own package, with its own license and dependencies: once installed, it is found like
the others. Its _pyproject.toml_ says which modules to import:

```toml
[project.entry-points."ndbench.methods"]
my_algorithm = "my_package.python_interface"
```

C++ code is compiled there against the installed library, without compiling this package again. Start from
[examples/external_method](examples/external_method).

### Comparing with the original code

The algorithms written again for this package must remove the same nodes as the code of their authors, in the same order.
That code is kept in the _original/_ folder of the algorithm, and this script runs both:

```bash
# On 100 random networks, and on those in a folder. It never overwrites the output
python -m network_dismantling.utils.compare_originals -H CollectiveInfluence -r 100 -l <DATASET_FOLDER(s)> -o <OUTPUT>.csv
```

The exit code is 1 if there is any difference.

## Result visualization

### Plotting

We provide a script to plot the results of the dismantling algorithms.
In particular, the _plot.py_ script will produce a plot for each network, showing the dismantling curve of the
algorithms.

```bash
python network_dismantling/plot.py -f <RESULTS_FOLDER(s)> [-q <QUERY>] [-sf <MAX>] [-o <OUTPUT>] [-s <COLUMN>] [-sa]
```

Flags:

- -h, --help Shows the help message and exit
- -f, --file FOLDER(s) Folder(s) with the results
- -q, --query QUERY Provides a way to query the DataFrame.
  See [pandas.DataFrame.query](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.query.html)
  for the syntax.
- -sf, --show_first MAX Shows at most the first MAX dismantling curves (the best). The default is 15
- -o, --output OUTPUT Output plot location
- -s, --sort_column COLUMN DataFrame column used to sort the entries
- -sa, --sort_descending Sorting the entries in descending order

Example usage:

```bash
# Plot the results of the dismantling algorithms stored in the results/runs/ folder, uses the out/plot/ folder as root for the output plots
python network_dismantling/plot.py -f results/runs/ -o out/plot/

# Same as above, but shows only the first 5 dismantling curves (the best) according to the area under the curve (lower is better)
python network_dismantling/plot.py -f results/runs/ -o out/plot/ -sf 5 -s r_auc

# Same as above, but only for the networks whose name is "corruption"
python network_dismantling/plot.py -f results/runs/ -o out/plot/ -sf 5 -s r_auc -q 'network=="corruption"'

# Same as above, but only for the networks whose name contains the string "corruption"
python network_dismantling/plot.py -f results/runs/ -o out/plot/ -sf 5 -s r_auc -q 'network.str.contains("corruption")'
```

Runs with different thresholds cannot be compared: if a folder contains more than one, choose it with the query, e.g.
`-q 'threshold==0.1'`. The same applies to the tables.

### Tables

The result tables are generated by the _table\_output.py_ script.
The script will generate a .csv file containing the results of the algorithms in tabular form, along with the same data
in .tex format.

The script can be run as follows:

```bash
python network_dismantling/table_output.py -f <RESULTS_FOLDER(s)> [-q <QUERY>] [-o <OUTPUT>] [-s <COLUMN>] [-sa]
```

Flags:

- -h, --help Shows the help message and exit
- -f, --file FOLDER(s) Folder(s) with the results
- -q, --query QUERY Provides a way to query the DataFrame.
  See [pandas.DataFrame.query](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.query.html)
  for the syntax.
- -o, --output OUTPUT Output plot location
- -s, --sort_column COLUMN Column values to display in the table
- -sa, --sort_descending Sorting descending
- -i, --index INDEX DataFrame column used as table rows
- -c, --columns COLUMNS DataFrame columns used as table columns
- -P, --pivot Transpose x and y axes (convenience flag for leaving -i and -c as defaults)
- -rn, --row_nan Drop any row with NaN values
- -cn, --col_nan Drop any column with NaN values

```bash
# Generate the table for the results of the dismantling algorithms stored in the results/runs/ folder, uses the out/table/ folder as root for the output tables
python network_dismantling/table_output.py -f results/runs/ -o out/table/

# Same as above, but shows the area under the curve and pivots the table
python network_dismantling/table_output.py -f results/runs/ -o out/table/ -s r_auc -P

# Same as above, but only for the networks used in the review
python network_dismantling/table_output.py -f results/runs/ -o out/table/ -s r_auc -P -q 'network in @review_networks'
```

We have similar scripts for the synthetic networks, which use the same syntax.
Specifically, the _table\_output_lfr.py_ and the _table\_output_synth.py_ scripts will generate the tables for the LFR
and for the other synthetic networks, respectively.

All the table scripts will produce a .csv output along with a table in .tex format.

It is worth mentioning that the -P flag (--pivot) will pivot the table.

## Testing

Run the full test suite with:

```bash
pixi run test
```

This executes `pytest` on the `tests/` directory, which includes tests for the C++ core, the reinsertion, the method registry, the Parquet storage, and heuristic scoring functions.
GitHub Actions runs it on Linux and macOS at every push and pull request, and also checks that the methods written again
in C++ remove the same nodes as the programs of their authors: see _.github/workflows/tests.yml_.

## Issues

If you find any issue with the code after reading this file carefully, please feel free to submit an Issue in the GitHub repository.

Please provide information about your system, your environment, the traceback of the exception (if any), the script where the issue appeared, the input parameters and any other useful information.

## [WIP] Contributing

This repository is meant to be a collaborative project, where new dismantling algorithms can be easily integrated and benchmarked.
To do so, we have built a simple framework that allows to easily integrate new algorithms and compare them with the existing ones.
New algorithms can be integrated by implementing a simple function that takes as input an undirected graph-tool graph and returns a list of nodes to remove.
The function should then be registered using the `@dismantling_method` decorator.

[//]: # (You can integrate a new algorithm just by providing a function)
If you wish to contribute to this project, please feel free to submit a Pull Request in the GitHub repository.
**Keep in mind that this project is still under development, so please contact the authors before starting to work on a new feature.**
In fact, we are currently planning to polish the integration of algorithms, and also on a better way to handle the output.

### More info will be added, also about edge dismantling

[1]: https://graph-tool.skewed.de/
[2]: https://www.anaconda.com/products/individual
