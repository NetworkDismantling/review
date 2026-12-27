import logging
from subprocess import CalledProcessError, run
from tempfile import NamedTemporaryFile

import numpy as np
from graph_tool import Graph

from network_dismantling import dismantler_wrapper
from network_dismantling._sorters import dismantling_method
from network_dismantling.common.logging.pipe import LogPipe
from network_dismantling.greedy_reinsertion.reinsertion_interface import smallest_component
from network_dismantling.registry import Variant

folder = "network_dismantling/GND/"
cd_cmd = f"cd {folder} && "
executable = "GND"


method_info = {
    "source": "https://github.com/renxiaolong/Generalized-Network-Dismantling",
}


@dismantling_method(
    name="Generalized Network Dismantling",
    # display_name="GND",
    short_name="GND",
    plot_color="#ffbb78",
    variants=[
        Variant(
            "GNDR",
            # The authors remove the nodes left after the reinsertion by descending degree
            reinsertion=smallest_component.variant(ties="index", order="degree", target="threshold"),
            plot_color="#ff7f0e",
        ),
    ],
    **method_info,
)
@dismantler_wrapper
def GND(network: Graph,
        stop_condition: int,
        remove_strategy: int = 3,
        logger=logging.getLogger("dummy"),
        **kwargs,
        ):
    static_id = network.vertex_properties["static_id"]

    nodes = []
    output = np.zeros(network.num_vertices())

    with (
        NamedTemporaryFile("w+") as network_fd,
        NamedTemporaryFile("r+") as broken_fd,
        LogPipe(logger=logger,
                level=logging.INFO,
                ) as stdout_pipe,
        LogPipe(logger=logger,
                level=logging.ERROR,
                ) as stderr_pipe
    ):
        network_path = network_fd.name
        broken_path = broken_fd.name

        for edge in network.edges():
            network_fd.write(
                f"{static_id[edge.source()] + 1} {static_id[edge.target()] + 1}\n"
            )

        network_fd.flush()

        cmds = [
            "make",
            f"./{executable} "
            f"--NetworkFile {network_path} "
            f'--IDFile "{broken_path}" '
            f"--NodeNum {network.num_vertices()} "
            f"--TargetSize {stop_condition} "
            f"--RemoveStrategy {remove_strategy} ",
        ]

        for cmd in cmds:
            try:
                logger.debug(f"Running command: {cd_cmd + cmd}")
                run(cd_cmd + cmd,
                    shell=True,
                    stdout=stdout_pipe,
                    stderr=stderr_pipe,
                    text=True,
                    check=True,
                    )
            except CalledProcessError as e:
                logger.error(f"ERROR while running GND: {e}", exc_info=True)
                raise RuntimeError(f"ERROR! {e}")
            except Exception as e:
                raise RuntimeError("ERROR! {}".format(e))

        broken_fd.seek(0)
        for line in broken_fd.readlines():
            node = line.strip()

            nodes.append(node)

        if len(nodes) == 0:
            raise RuntimeError("No removals found!")

    for n, p in zip(nodes, list(reversed(range(1, len(nodes) + 1)))):
        output[int(n) - 1] = p

    return output
