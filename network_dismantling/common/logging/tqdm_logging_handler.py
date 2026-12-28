import logging
import sys

from tqdm.asyncio import tqdm


class TqdmLoggingHandler(logging.Handler):
    """Write the messages on the standard error, above the progress bars."""

    def __init__(self, level=logging.NOTSET):
        super().__init__(level)

    def emit(self, record):
        try:
            msg = self.format(record)
            tqdm.write(msg, file=sys.stderr)
            self.flush()

        except Exception:
            self.handleError(record)
