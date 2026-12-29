# Network Dismantling Bench

A benchmark of network dismantling algorithms: they look for the smallest set of nodes whose removal breaks a network
into small components. The algorithms of many authors run here with one command, on the same networks, and are evaluated in
the same way.

It comes from the review [*Robustness and resilience of complex networks*](https://doi.org/10.1038/s42254-023-00676-y)
(Nature Reviews Physics, 2024) by Oriol Artime, Marco Grassia, Manlio De Domenico, James P. Gleeson, Hernán A. Makse,
Giuseppe Mangioni, Matjaž Perc and Filippo Radicchi.

> This version is under development. The code released with the review is in the
> [main branch](https://github.com/NetworkDismantling/review/tree/main). See the [changes](CHANGES.md).

## Quick start

[Pixi](https://pixi.sh/latest/installation/) installs all the dependencies, compilers included, in the folder of the project.
Linux (x86-64) and macOS (Apple silicon) are supported.

```bash
git clone --branch v2 https://github.com/NetworkDismantling/review.git
cd review
pixi run install-local
```

Dismantle a network with two algorithms, until its largest connected component (LCC) has 10% of the nodes. Then compare
them:

```bash
pixi run ndbench run -m GND CoreHD -l dataset/test_review -F corruption -t 0.1
pixi run ndbench table
pixi run ndbench plot -o out/plots
```

The results are in _results/runs_. A run that is already there is not repeated, so the same command also resumes one that was
interrupted.

GDM and CoreGDM need PyTorch, which is in another environment. Pixi picks the build for the GPU, if there is one:

```bash
pixi run -e gdl install-local
pixi run -e gdl ndbench run -m GDM -l dataset/test_review -F corruption -t 0.1
```

## Documentation

- [Usage](docs/usage.md): methods and parameters, your own networks, parallel runs, results, plots and tables.
- [Adding a method](docs/adding-a-method.md), here or in a repository of your own.
- [Architecture](docs/architecture.md): how the parts fit together, and why. For those who change the framework.
- [Networks](dataset/README.md) of the review, with their sources.
- [Changes](CHANGES.md) since the code of the review.

`ndbench COMMAND --help` describes the options of each command. Coding agents start from [AGENTS.md](AGENTS.md).

## Algorithms

| Algorithm | Name in `ndbench` |
|---|---|
| [Collective Influence](CITATIONS.md#collective-influence-ci) | `CollectiveInfluence` |
| [CoreGDM](CITATIONS.md#coregdm) | `CoreGDM` |
| [CoreHD](CITATIONS.md#corehd) | `CoreHD` |
| [DomiRank](CITATIONS.md#domirank) | `domirank` |
| [Ensemble GND](CITATIONS.md#ensemble-gnd-egnd) | `EGND` |
| [Explosive Immunization](CITATIONS.md#explosive-immunization-ei) | `ExplosiveImmunization` |
| [Generalized Network Dismantling](CITATIONS.md#generalized-network-dismantling-gnd) | `GND` |
| [Graph Dismantling Machine](CITATIONS.md#graph-dismantling-machine-gdm) | `GDM` |
| [Min-Sum](CITATIONS.md#min-sum-ms--greedy-reinsertion-algorithm) | `MS`, and `MSR` with its reinsertion |
| [Network Entanglement](CITATIONS.md#network-entanglement-ne) | `network_entanglement` |
| [Vertex Entanglement](CITATIONS.md#vertex-entanglement-ve) | `vertex_entanglement` |
| Degree, betweenness, eigenvector centrality, PageRank | `degree`, `betweenness_centrality`, `eigenvector_centrality`, `pagerank` |
| The same, computed again after each removal | `degree_dynamic`, `betweenness_centrality_dynamic`, ... |
| Random order | `random` |
| [Optimal dismantling](docs/usage.md#optimal-dismantling), only for small networks | `exact_search` |

Any of them can be followed by a [reinsertion](docs/usage.md#reinsertion), that puts back the nodes that did not have to be
removed.

[FINDER](CITATIONS.md#finder) was part of the review, but it needs TensorFlow 1 and does not run in this version.

## Citation

If you use this repository, please cite the review, and the original papers of the [algorithms](CITATIONS.md#algorithms), of the
[networks](dataset/README.md) and of the [libraries](CITATIONS.md#libraries) that you use.

> Artime, O., Grassia, M., De Domenico, M. et al. Robustness and resilience of complex networks. Nat Rev Phys (2024).
> https://doi.org/10.1038/s42254-023-00676-y

The BibTeX and RIS entries are in [CITATIONS.md](CITATIONS.md).

To let others find exactly what you compared, also report the commit of this repository and the `network_hash` and `run_id` of the
[results](docs/usage.md#identifiers). They do not depend on the names of the files.

## License

The code written for this project is released under the [GPLv3 license](LICENSE), or any later version. The algorithms that
come from the code of other authors keep the license in their folder, that may be different: e.g. Min-Sum is GPLv2 only, and
Collective Influence is Apache 2.0. If there is no license in the folder, refer to the repository and to the authors.

## Issues and contributions

Please report problems in the [issues](https://github.com/NetworkDismantling/review/issues), with the command, the complete
error message, and the output of `pixi run info`. See [CONTRIBUTING.md](CONTRIBUTING.md) to propose a change or an algorithm.
