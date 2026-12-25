"""
Entry point of the worker process.

The main process imports this module to name the target of the process. This module imports the heavy worker code
only inside the new process, so the main process stays small.
"""

from __future__ import annotations

import logging
import signal
from typing import TYPE_CHECKING

from .log import set_up_logging

if TYPE_CHECKING:
    from multiprocessing.connection import Connection

    from .config import Settings

LOG = logging.getLogger(__name__)


def run(conn: Connection, settings: Settings) -> None:
    """Answer the requests of the main process until it sends "exit" or closes the pipe."""
    set_up_logging(settings.log_level, "worker ")
    # Ctrl-C in a terminal reaches this process too, and the main process stops the worker
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # the server gives the known words in its own way, so the warning of flashctc about missing words is wrong
    logging.getLogger("flashctc").setLevel(max(logging.ERROR, logging.getLogger().level))

    from .memory import LOAD_MMAP_THRESHOLD, set_mmap_threshold

    # the imports and the model loads below must not leave freed buffers in the heap
    set_mmap_threshold(LOAD_MMAP_THRESHOLD)
    from .worker import Worker

    worker = Worker(settings)
    while True:
        try:
            message = conn.recv()
        except EOFError, OSError:
            LOG.info("The main process closed the pipe, the worker stops")
            return

        if message[0] == "exit":
            return

        try:
            result = ("ok", worker.handle(message))
        except Exception as e:
            LOG.exception("The worker failed to run %r", message[0])
            result = ("error", f"{type(e).__name__}: {e}")

        try:
            conn.send(result)
        except EOFError, OSError:
            return
