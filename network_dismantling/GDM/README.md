# GDM: Graph Dismantling with Machine learning

This repository contains the scripts and data from the "Machine learning dismantling and early-warning signals of
disintegration in complex systems" paper by M. Grassia, M. De Domenico and G. Mangioni, available
at [Nature Communications](https://rdcu.be/cwqp3).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.5105912.svg)](https://doi.org/10.5281/zenodo.5105912)

## How to cite the paper

> Grassia, M., De Domenico, M. & Mangioni, G. Machine learning dismantling and early-warning signals of disintegration
> in complex systems. Nat Commun 12, 5190 (2021). https://doi.org/10.1038/s41467-021-25485-8

BibTex:

```bib
@article{grassia2021machine,
  author   = {Grassia, Marco
and De Domenico, Manlio
and Mangioni, Giuseppe},
  title    = {Machine learning dismantling and early-warning signals of disintegration in complex systems},
  journal  = {Nature Communications},
  year     = {2021},
  month    = {Aug},
  day      = {31},
  volume   = {12},
  number   = {1},
  pages    = {5190},
  abstract = {From physics to engineering, biology and social science, natural and artificial systems are characterized by interconnected topologies whose features -- e.g., heterogeneous connectivity, mesoscale organization, hierarchy -- affect their robustness to external perturbations, such as targeted attacks to their units. Identifying the minimal set of units to attack to disintegrate a complex network, i.e. network dismantling, is a computationally challenging (NP-hard) problem which is usually attacked with heuristics. Here, we show that a machine trained to dismantle relatively small systems is able to identify higher-order topological patterns, allowing to disintegrate large-scale social, infrastructural and technological networks more efficiently than human-based heuristics. Remarkably, the machine assesses the probability that next attacks will disintegrate the system, providing a quantitative method to quantify systemic risk and detect early-warning signals of system's collapse. This demonstrates that machine-assisted analysis can be effectively used for policy and decision-making to better quantify the fragility of complex systems and their response to shocks.},
  issn     = {2041-1723},
  doi      = {10.1038/s41467-021-25485-8},
  url      = {https://doi.org/10.1038/s41467-021-25485-8}
}
```

RIS:

```ris
TY  - JOUR
AU  - Grassia, Marco
AU  - De Domenico, Manlio
AU  - Mangioni, Giuseppe
PY  - 2021
DA  - 2021/08/31
TI  - Machine learning dismantling and early-warning signals of disintegration in complex systems
JO  - Nature Communications
SP  - 5190
VL  - 12
IS  - 1
AB  - From physics to engineering, biology and social science, natural and artificial systems are characterized by interconnected topologies whose features – e.g., heterogeneous connectivity, mesoscale organization, hierarchy – affect their robustness to external perturbations, such as targeted attacks to their units. Identifying the minimal set of units to attack to disintegrate a complex network, i.e. network dismantling, is a computationally challenging (NP-hard) problem which is usually attacked with heuristics. Here, we show that a machine trained to dismantle relatively small systems is able to identify higher-order topological patterns, allowing to disintegrate large-scale social, infrastructural and technological networks more efficiently than human-based heuristics. Remarkably, the machine assesses the probability that next attacks will disintegrate the system, providing a quantitative method to quantify systemic risk and detect early-warning signals of system’s collapse. This demonstrates that machine-assisted analysis can be effectively used for policy and decision-making to better quantify the fragility of complex systems and their response to shocks.
SN  - 2041-1723
UR  - https://doi.org/10.1038/s41467-021-25485-8
DO  - 10.1038/s41467-021-25485-8
ID  - Grassia2021
ER  - 
```

## How to cite this repository

> Marco Grassia, Manlio De Domenico, & Giuseppe Mangioni. (2021, July 19). Machine learning dismantling and
> early-warning signals of disintegration in complex systems (Version 1.0). Nature Communications.
> Zenodo. http://doi.org/10.5281/zenodo.5105912

```
@software{marco_grassia_2021_5105912,
  author       = {Grassia, Marco and
                  De Domenico, Manlio and
                  Mangioni, Giuseppe},
  title        = {{Machine learning dismantling and early-warning 
                   signals of disintegration in complex systems}},
  month        = jul,
  year         = 2021,
  publisher    = {Zenodo},
  version      = {1.0},
  doi          = {10.5281/zenodo.5105912},
  url          = {https://doi.org/10.5281/zenodo.5105912}
}
```

## Differences from the original repository

This folder contains the GDM code used in the review, updated to the current versions of PyTorch and PyTorch Geometric.
The [original repository](https://github.com/NetworkScienceLab/GDM/) has the code released with the paper, its results,
the training networks and the scripts for the early-warning signal.

The GAT layer included here gives the published models the predictions of the version of PyTorch Geometric they were
trained with (1.1.2). The one of the current versions does not.

## Setup

Follow the [main README](../../README.md#setup). PyTorch is in the `gdl` environment, that also runs on CPU:

```bash
pixi run -e gdl install-local
```

## Dismantling

GDM runs like any other algorithm. Add `GDMR` for the version with the reinsertion, and `CoreGDM` for CoreGDM, which
always includes it (`CoreGDM+none` leaves it out):

```bash
pixi run -e gdl python network_dismantling/dismantler.py -l dataset/test_review/ -t 0.1 -H GDM GDMR
```

See the [main README](../../README.md#running-the-dismantler) for the options, the results, the plots and the tables.

All the models are run, and the result is the best one for each network. The time for the prediction includes the features
of the nodes.

The hyperparameters of the models are parameters of GDM and CoreGDM: `conv_layers`, `heads` and `fc_layers` (the sizes of
the convolutional layers, their heads and the sizes of the fully connected layers), `features`, `seed`, `learning_rate`,
`weight_decay` and `num_epochs`. Those that are not set are chosen on each network, among the available models:

```bash
# The best of the models with these heads
... -H GDM:heads=5_5
# The best for each value: two results
... -H GDM:heads=1_1,5_5
# One model
... -H GDM:conv_layers=50_50:heads=5_5:fc_layers=40_40_40
```

They can be set for `GDMR` too, e.g. `GDMR:heads=5_5`. If no available model has the selected values, it is an error and
nothing is run. The tables and the plots show as `GDM` the best of all the models in the results folder.

### Models

The papers use the best of 612 models. This repository includes 59 of them, so the results may be worse than the
published ones. To use other models, e.g. those that you have trained, set their folder:

```bash
GDM_MODELS_FOLDER=<MODELS_FOLDER> pixi run -e gdl python network_dismantling/dismantler.py ... -o <RESULTS_FOLDER>
```

The results record the hyperparameters of the model, but not its weights. Use another results folder for models with the
same hyperparameters but different weights, e.g. those trained on other networks, otherwise their runs are considered as
already done.

## Training

The models learn how often each node is in the best attacks to small networks. All the combinations of nodes are tried,
so these networks can only have a few tens of nodes (64 at most).

First, compute the target. It is saved in a copy of the networks:

```bash
pixi run -e gdl python -m network_dismantling.GDM.dataset_generator -l <NETWORKS_FOLDER> -o <TRAINING_FOLDER> -t 0.18 -j 8
```

Then, train the models: one for each combination of the values. By default, they are the 612 of the papers. Those already
in the output folder are skipped:

```bash
pixi run -e gdl python -m network_dismantling.GDM.train -l <TRAINING_FOLDER> -o <MODELS_FOLDER> \
    --conv_layers 10_10 40_30 --heads 5_5 --fc_layers 100_100
```

The options have the names of the parameters above. `--target`, `--num_epochs`, `--learning_rate`, `--weight_decay` and
`--seed` have the values of the paper as default. See `--help` for the details.

## Issues

If you find any issue with the code after reading this file carefully, please feel free to submit an Issue in the GitHub
repository.
Please provide information about your system, your environment, the traceback of the exception (if any), the script
where the issue appeared, the input parameters and any other useful information.
