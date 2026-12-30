# Usage

All the commands start with `ndbench`. With Pixi, write `pixi run ndbench ...`, or open a shell with `pixi shell` first. GDM and
CoreGDM are only in the `gdl` environment: `pixi run -e gdl ndbench ...`.

| Command | What it does |
|---|---|
| [`run`](#running-the-methods) | Dismantle networks and store the results |
| [`methods`](#choosing-the-methods) | List the methods and their parameters |
| [`table`](#tables-and-plots) | Compare the methods in a table |
| [`plot`](#tables-and-plots) | Plot the dismantling curves |
| [`best`](#the-best-results-known) | Keep the best results known for each network, and check them |
| [`convert`](#your-own-networks) | Convert networks from other formats |
| [`import`](#results-of-the-previous-versions) | Import the results of the previous versions |
| [`compare`](#comparing-with-the-original-code) | Compare the methods with the code of their authors |

Add `--help` for all the options. Tables and lists are written to the standard output, messages to the standard error. The exit
code is 0 only if everything succeeded.

## Running the methods

```bash
ndbench run -m GND CoreHD -l dataset/test_review -t 0.1
```

- `-m`, `--methods`: the [methods](#choosing-the-methods), or `all`.
- `-l`, `--location`: files of networks, or directories that contain them. Sub-directories are not searched.
- `-F`, `--filter`: only the networks of the directories whose name matches, e.g. `-F 'moreno_*' corruption`.
- `--max-nodes`: skip the larger networks. Network Entanglement and Vertex Entanglement use dense matrices with
  a row and a column for each node: the memory grows with the square of the number of nodes, and the time with its cube.
- `-t`, `--threshold`: the target size of the largest connected component (LCC), as a fraction of the nodes of the network. The
  default is 0.1.
- `-o`, `--output`: the directory of the results. The default is _results/runs_.
- `-i`, `--input`: other directories of results, whose runs are not repeated.
- `--dry-run`: only list the runs, and whether they are already stored.

Every run is written as soon as it ends. Runs that are already stored are skipped, so the same command resumes the work if it is
interrupted. If a run fails, the others continue, and the failures are listed at the end.

A run is identified by the content of the network, the method with its parameters and reinsertion, and the threshold. Changing the
name of the file of a network does not repeat its runs. A new version of the code does not either: use another output
directory to run them again.

### Parallel runs

```bash
ndbench run -m all -l dataset/test_review --max-nodes 5000 -j 8 --timeout 3600
```

- `-j`, `--jobs`: how many runs to make at the same time. Each is in a process of its own, with its copy of the network, so the
  memory is the limit with large networks. The results do not depend on it.
- `--timeout`: the time limit for each run, in seconds. A run that takes longer is stopped and counted as failed.
- `--threads`: how many threads each run can use. The default is 1, because the rounding of the numerical libraries depends on the
  number of threads: some methods, e.g. betweenness, may then swap nodes with nearly the same score.
  Use the same value for all the results that you compare.

A process that crashes, e.g. because it runs out of memory, only fails its own run. Ctrl-C stops all of them at once: the runs that
ended are stored, and the same command makes the others. The times stored with the results are affected
by the other runs: use one job to measure them.

## Choosing the methods

`ndbench methods` lists them, and `ndbench methods GND` describes one: parameters, source, license and citation.

The name of a method alone is the method as its authors published it. Values of its parameters follow a colon, and a
reinsertion follows a plus sign:

| Text | Runs |
|---|---|
| `CollectiveInfluence` | One for each default value: `l` = 1, 2 and 3 |
| `CollectiveInfluence:l=2` | One |
| `CollectiveInfluence:l=2,4` | Two. Values that are not a default can be used too |
| `ExplosiveImmunization:sigma=1:seed=1,2` | Two, with two parameters chosen |
| `GND+smallest_component` | GND followed by each variant of that reinsertion |
| `GND+smallest_component:ties=index:order=degree` | GND followed by one of them |
| `CoreGDM+none` | CoreGDM without the reinsertion that is part of it |
| `GNDR` | The common name of a combination, see `ndbench methods GND` |
| `GNDR:seed=1` | The same, with another value |

Names, types and values are checked before anything is run. In plots and tables, a parameter with a single default value is shown
only if another one was chosen.

### Reinsertion

A dismantling usually removes some nodes that turn out not to be necessary. A reinsertion puts them back one at a time, while the
components remain smaller than the target. The methods differ in the node that they choose:

| Name | Puts back first the node that | Proposed by |
|---|---|---|
| `smallest_component` | ends up in the smallest component | [Braunstein et al. (2016)](https://doi.org/10.1073/pnas.1605083113) |
| `fewest_components` | joins the fewest components | [Morone et al. (2016)](https://doi.org/10.1038/srep30062) |
| `smallest_lcc` | gives the smallest LCC | [Mugisha and Zhou (2016)](https://doi.org/10.1103/PhysRevE.94.012305) |

They have the same parameters:

- `ties`: which node is chosen if more are equally good, the one with the lowest index (`index`) or the last one that was removed
  (`last_removed`).
- `order`: how the nodes left are removed, by descending degree (`degree`) or in the order of the method (`original`). It
  changes the area under the curve, but not the number of removals.
- `target`: the size that the LCC can reach again, that is the one set by the threshold (`threshold`, the default) or the one that the
  method reached (`reached`, as in the papers of GDM and CoreGDM).

A reinsertion starts from the run of the method alone, that is never repeated: `GNDR` uses the stored run of `GND`, or makes and
stores it first. CoreHD, Collective Influence and `MSR` do their own reinsertion inside the algorithm, as their authors do.

### Optimal dismantling

`exact_search` finds the fewest nodes that reach the target, to know how far the other methods are from the optimum. It gives the
same number as the brute force, but it only tries the combinations that may work.

The time grows exponentially with the number of removals, and dense networks are harder. With a threshold of 0.1, a network of 64
nodes that needs 16 removals takes a few seconds. After `max_steps` steps the search is given up, and the error says how many removals
are needed at least: that is proven too. Networks with more than 256 nodes are skipped.

Only the number of removals is optimal (`rem_num`). There may be many solutions with as many nodes and only one is returned, so the
area under the curve (`r_auc`) of another method can be lower.

### GDM and CoreGDM

They run all the trained models that are available, and store each result. Their result in plots and tables is the best model for
each network. The hyperparameters of the models are parameters like the others: `GDM:heads=5_5` is the best of the models with those
heads. See the [read-me of GDM](../network_dismantling/GDM/README.md) for the models included here and for the training.

## Your own networks

The networks are read from the graph-tool (`.gt`) and GraphML formats, also compressed with xz, gzip, bzip2 or zstd. Other
formats must be converted:

```bash
ndbench convert my_networks/ --from el -o my_networks/gt
ndbench run -m GND -l my_networks/gt
```

`ndbench convert --help` lists the formats. Directions and weights are ignored.

Self-loops and parallel edges are ignored too, when a network is loaded: they do not change which nodes are connected, but they would
count in the degree and in most of the scores. The files are not modified. Results on a network with them and on the same network
without them are not compared.

The results identify the nodes with the vertex property `static_id`. If the file does not have it, it is the index of the
vertex.

## Tables and plots

```bash
# Area under the dismantling curve, as a percentage of the best method on each network
ndbench table -q 'network in @review_networks' -o out/tables
# Number of removals, with the methods on the rows
ndbench table --metric rem_num --pivot
# Average ranks, with confidence intervals and tests
ndbench table --metric rem_num --statistics
# One figure for each network, with the best 5 methods
ndbench plot -o out/plots --show-first 5
# For slides with a dark background
ndbench plot -o out/plots --palette dark
```

- `-r`, `--results`: the directories of the results. The default is _results/runs_.
- `-q`, `--query`: which results to use, with the
  [syntax of pandas](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.query.html). E.g.
  `'network.str.startswith("moreno")'` or `'threshold == 0.1 and network_size < 1000'`. `@review_networks` are the networks
  of the review, and `domain` is the column with their domain: `biological`, `information`, `social` or `technological`.
- `--metric`: what to compare, by default the area under the curve (`r_auc`). Lower is better, unless `--descending` is added.

Runs with different thresholds cannot be compared: if there are more, choose one with the query.

The table is written to the standard output, and with `-o` also to CSV and LaTeX files. With `--layout synthetic` or `--layout lfr`
it has a row for each model of synthetic networks instead of one for each network. `--drop-incomplete networks` leaves out the
networks where some method has no result, that would make the averages not comparable.

### Methods that are the best of a grid

GDM and CoreGDM have many trained models, DomiRank many values of `sigma`, and all their runs are stored. Tables and plots show
the best one for each network, **on the metric that is compared**: the model with the lowest AUC is often not the one with the
fewest removals. The times are those of the run with the lowest AUC.

The best model for a network is only known after trying all of them on it. With `--fixed-parameters`, `ndbench table` uses instead,
for each network, the parameters with the best average on the other ones. When a method with a grid is compared with methods
without parameters, it is fair to report both.

### Statistics

`--statistics` compares the methods over all the networks, instead of one by one. AUC and number of removals often give different
rankings: look at both.

| Column | Meaning |
|---|---|
| `Rank` | Average rank over the networks: 1 for a method that is always the best |
| `Low`, `High` | Its 95% confidence interval, if the networks were others of the same kind (bootstrap) |
| `Groups` | Two methods that share a letter are not significantly different |
| `Best`, `Within 105`, `Within 120` | Percentage of the networks where the method is the best, or at most 5% and 20% worse than the best |
| `Median` | Median of the percentages of the best method, that has 100 |
| `Fixed` | The rank, if the methods with a grid had `--fixed-parameters` |
| `Social (25)`, ... | Average rank on the networks of a domain, and how many they are. `Other` are those that are not in the review |

- The tests are signed-rank tests of Wilcoxon on the relative differences, at the 5% level, with the correction of Holm for the number of
  pairs. With few networks no difference can be significant: this does not mean that the methods are equal.
- Some networks represent the same system, e.g. two snapshots of the Internet. They are averaged and count as one. They are listed in
  [networks.py](../network_dismantling/networks.py).
- The ranks depend on which methods are compared.
- All the methods need a result for all the networks. Otherwise, `--drop-incomplete` chooses what to leave out.

### The best results known

100 is the best of the methods that are in the table, which may all be far from the optimum. The optimum can only be computed for
small networks, with `exact_search`. For the others, `ndbench best` keeps the best results found so far:

```bash
ndbench best -r results/runs -l dataset/test_review -o results/best_known
ndbench table -r results/runs --best-known results/best_known --metric rem_num
```

The first command compares the runs with the records in the output directory, and adds those that are better. There is a record for
each network and threshold, both for `r_auc` and for `rem_num`. It has the nodes, in order: they are removed again from the network
before they are added, and a run that does not give the stored sizes is rejected. So the results of others can be used too, and with
a new output directory the command only checks them.

With `--best-known`, 100 in the table is the record of each network. A method below 100 has a better result than the record. With
`--statistics`, `Best`, `Within` and `Median` refer to the records, while the ranks are the same. It also accepts
any other directory of results: the best run in it is used.

A record is not the optimum: the distance of a method from it is the least that its distance from the optimum can be.

### Styles and palettes

A method is drawn in the same way in all the figures. Similar methods share the color and have different lines. Heuristics have
muted colors: dotted lines if the scores are computed once, dashed if they are computed again after each removal. With at most 6
curves, their names are also written next to them.

| Marker | Reinsertion |
|---|---|
| Square | None |
| Plus | A step of the algorithm itself, e.g. Collective Influence |
| Circle | `smallest_component` |
| Triangle | `fewest_components` |
| Diamond | `smallest_lcc` |

The marker is solid with `ties=index:order=degree`, empty with `ties=last_removed:order=degree`, and filled only on a half with
`order=original`.

`--palette` only changes the colors:

| Palette | |
|---|---|
| `default` | Any two methods can be told apart, also with a color vision deficiency |
| `dark` | The same, for slides with a dark background |
| `okabe-ito` | The well-known colors of Okabe and Ito, with two more. Some have a low contrast with the background |
| `tableau` | The colors of Matplotlib. Not suitable for color vision deficiencies |

Heuristics, and methods that share a color, are only told apart by their lines: when there are many curves, choose those that matter
with `--query` or `--show-first`. Styles and palettes are in [plot_theme.py](../network_dismantling/plot_theme.py).

## Results

The directory of the results contains Parquet files, that any tool can read. The files are never modified, only added, hence an
interruption cannot damage them, and several processes can write in the same directory.

From Python, one row for each run:

```python
from network_dismantling.common.storage.run_frame import read_run_frame

runs = read_run_frame("results/runs")
print(runs[["network", "heuristic", "rem_num", "r_auc"]])
```

`include_removals=True` adds the nodes removed, in order, with the size of the components after each removal.
`all_candidates=True` keeps all the models of GDM and CoreGDM, and all the values of `sigma` of DomiRank. All the columns of the
files are read by `RunStore(path).read()`, in `network_dismantling.common.storage.run_store`.

| Column | Meaning |
|---|---|
| `heuristic` | The method, as written on the command line |
| `rem_num` | Number of nodes removed to reach the target |
| `r_auc` | Area under the curve of the size of the LCC during the removals, in nodes |
| `slcc_peak_at` | Number of the removal after which the second largest component (SLCC) is the largest |
| `lcc_size_at_peak`, `slcc_size_at_peak` | Sizes of the two components after that removal |
| `prediction_time`, `dismantle_time` | Seconds to choose the nodes, and to remove them |

### Identifiers

Two of the columns read by `RunStore(path).read()` identify a result, wherever its file is:

- `network_hash`: the nodes and the links of the network. Two files with the same one have the same network, also with another name, format
  or order of the links. It is another one if the nodes are numbered in another way.
- `run_id`: that network, with the method, its parameters, the reinsertion and the threshold. Who repeats the run gets the same ID. It
  does not include the version of the code, that is in the column `provenance`.

After many runs, merge the small files to read them faster. It is safe while other processes write:

```python
from network_dismantling.common.storage.run_store import RunStore

RunStore("results/runs").compact()
```

## Running from Python

```python
from pathlib import Path

import network_dismantling
from network_dismantling.common.dataset_providers import find_networks
from network_dismantling.common.storage.run_store import RunStore
from network_dismantling.registry import select_variants
from network_dismantling.runner import run_grid, with_dependencies

if __name__ == "__main__":  # Needed with other processes, that import this file again
    failures = run_grid(
        network_paths=find_networks([Path("dataset/test_review")], ["corruption"]),
        variants=with_dependencies(select_variants("GNDR")),
        threshold=0.1,
        output_store=RunStore("results/runs"),
        jobs=2,
    )
```

With `jobs=1` the runs are made in the same process, where a debugger can follow them. A compiled function cannot be interrupted there:
`separate_processes=True` does as the command line, that always uses other processes.

## Results of the previous versions

The CSV and Parquet files of the previous versions can be imported in a directory of results. The networks are needed too: the
nodes are removed again, and a run is imported only if the LCC has the sizes written in the file.

```bash
ndbench import old_results.csv -l dataset/test_review -t 0.1 -o results/old
```

An imported run counts as done, and is not repeated in the same directory. To compare old and new results, import the old ones in
a directory of their own. The old files are only read.

## Comparing with the original code

Most algorithms were written again in C++ for this version. They must remove the same nodes as the code of their authors, in the
same order. That code is in the _original_ folder of the method, and this command runs both:

```bash
# On 100 random networks, and on the small ones of the review
ndbench compare -m CollectiveInfluence GND --random 100 -l dataset/test_review --max-nodes 5000 -o comparisons.csv
```

The exit code is 1 if any comparison finds a difference or fails.

DomiRank is the exception: the program of its authors stops before the exact solution, that `ndbench` computes, and nodes with close
scores may be swapped. These differences are reported as `approximate`, with a warning, and do not change the exit code. See the
[changes](../CHANGES.md#domirank) for how large they are.
