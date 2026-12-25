"""Log setup that the main process and the worker process share."""

from __future__ import annotations

import logging


def set_up_logging(level: str, process: str = "") -> None:
    """Write the log to stderr. ``process`` marks the lines of a process that is not the main one."""
    logging.basicConfig(level=level, format=f"%(asctime)s %(levelname)s {process}%(name)s: %(message)s")
    # one line for each HTTP request of a model download or of the web page library hides the useful lines
    for name in ("httpx", "httpx2"):
        logging.getLogger(name).setLevel(max(logging.WARNING, logging.getLogger().level))
