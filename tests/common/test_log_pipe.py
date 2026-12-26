import logging
import os
import subprocess
import threading

from network_dismantling.common.logging.pipe import LogPipe

logger = logging.getLogger("test_log_pipe")


def test_all_lines_are_logged_when_the_block_ends(caplog):
    with caplog.at_level(logging.INFO, logger=logger.name):
        with LogPipe(logger, logging.INFO) as pipe:
            subprocess.run("for i in 1 2 3; do echo line $i; done", shell=True, stdout=pipe, check=True)

        assert caplog.messages == ["line 1", "line 2", "line 3"]


def test_no_thread_or_descriptor_is_left_open():
    threads = threading.active_count()
    descriptors = len(os.listdir("/dev/fd"))

    for _ in range(10):
        with LogPipe(logger):
            pass

    assert threading.active_count() == threads
    assert len(os.listdir("/dev/fd")) == descriptors
