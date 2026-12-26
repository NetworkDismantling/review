import logging
import os
import threading


class LogPipe(threading.Thread):
    """Forward everything written to a pipe to a logger, one record per line.

    Use it as a context manager and pass it as ``stdout``/``stderr`` of a subprocess.
    Leaving the block closes the write end and waits for the reader, so that every line
    has been logged and neither the thread nor its descriptors outlive the block.
    """

    def __init__(self, logger: logging.Logger, level: int = logging.INFO):
        super().__init__(name="LogPipe", daemon=True)
        self.level = level
        self.logger = logger
        read_fd, self._write_fd = os.pipe()
        self._reader = os.fdopen(read_fd, errors="replace")
        self.start()

    def fileno(self) -> int:
        """Return the write file descriptor of the pipe."""
        return self._write_fd

    def run(self):
        """Log every line until all the write ends are closed."""
        with self._reader:
            for line in self._reader:
                self.logger.log(self.level, line.rstrip("\n"))

    def close(self):
        """Close the write end and wait for the pending lines to be logged."""
        if self._write_fd is None:
            return
        os.close(self._write_fd)
        self._write_fd = None
        self.join()

    def __enter__(self) -> "LogPipe":
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
