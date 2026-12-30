# Python interface

What is needed to run the methods from Python, to read the results and to add a method. See also the example in the
[usage](docs/usage.md#running-from-python), and [adding a method](docs/adding-a-method.md).

## Run the methods

::: network_dismantling.registry.select_variants

::: network_dismantling.runner.with_dependencies

::: network_dismantling.runner.run_grid

::: network_dismantling.runner.dismantle

::: network_dismantling.runner.read_network_file

## Networks

::: network_dismantling.common.dataset_providers.find_networks

::: network_dismantling.common.dataset_providers.load_network

## Results

::: network_dismantling.common.storage.run_store.RunStore

::: network_dismantling.common.storage.run_frame.read_run_frame

::: network_dismantling.common.storage.run_frame.best_candidates

::: network_dismantling.comparison.compare_methods

## Declare a method

::: network_dismantling._sorters.dismantling_method

::: network_dismantling._sorters.reinsertion_method

::: network_dismantling.registry.DismantlingMethod
    options:
      members: false

::: network_dismantling.registry.Parameter

::: network_dismantling.registry.Variant

::: network_dismantling.common.dismantlers.dismantler_wrapper

::: network_dismantling.common.reinsertion.removal_scores

## Remove the nodes

::: network_dismantling.common.static_dismantlers.threshold_dismantler

::: network_dismantling.common.static_dismantlers.lcc_threshold_dismantler
