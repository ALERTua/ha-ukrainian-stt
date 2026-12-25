"""Start the OpenAI-compatible HTTP API and the Wyoming server in one process."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
from functools import partial
from importlib.metadata import version
from typing import TYPE_CHECKING

import uvicorn
from wyoming.server import AsyncTcpServer

from .config import Settings, SettingsError
from .constants import DISTRIBUTION_NAME, PROGRAM_NAME
from .log import set_up_logging
from .openai_api import create_app
from .transcriber import Transcriber
from .wyoming_server import SttEventHandler

if TYPE_CHECKING:
    from collections.abc import Generator

LOG = logging.getLogger(PROGRAM_NAME)
# an open web page never closes its connection by itself
CLOSE_TIMEOUT_SECONDS = 3


class _HttpServer(uvicorn.Server):
    """Uvicorn server that leaves the stop signals to ``main``, which stops both servers."""

    @contextlib.contextmanager
    def capture_signals(self) -> Generator[None]:
        yield


async def main(settings: Settings) -> None:
    """Run both servers until a stop signal."""
    if not settings.http_port and not settings.wyoming_port:
        msg = "HTTP_PORT and WYOMING_PORT are both 0, so the server has nothing to serve."
        raise SettingsError(msg)

    transcriber = Transcriber(settings)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop.set)

    # the stack stops each part that started, also when another part cannot start or stop
    async with contextlib.AsyncExitStack() as stack:
        stack.push_async_callback(transcriber.stop)
        if settings.wyoming_port:
            wyoming = AsyncTcpServer(settings.wyoming_host, settings.wyoming_port)
            await wyoming.start(partial(SttEventHandler, transcriber=transcriber, version=version(DISTRIBUTION_NAME)))
            stack.push_async_callback(wyoming.stop)
            LOG.info("Wyoming server listens on %s:%s", settings.wyoming_host, settings.wyoming_port)

        if settings.http_port:
            config = uvicorn.Config(
                create_app(transcriber),
                host=settings.http_host,
                port=settings.http_port,
                log_level=settings.log_level.lower(),
                access_log=False,
                timeout_graceful_shutdown=CLOSE_TIMEOUT_SECONDS,
            )
            # a port in use ends the server here, and not inside the task; uvicorn logs the address or the error
            listener = config.bind_socket()
            http = _HttpServer(config)
            http_task = asyncio.create_task(http.serve(sockets=[listener]), name="http")
            http_task.add_done_callback(lambda _: stop.set())
            stack.push_async_callback(_stop_http, http, http_task)

        # a model load starts only after both ports are open, because it can be a long download
        transcriber.start()
        await stop.wait()
        LOG.info("Stopping")


async def _stop_http(server: uvicorn.Server, task: asyncio.Task[None]) -> None:
    server.should_exit = True
    await task


def run() -> None:
    """Console entry point."""
    try:
        settings = Settings.from_env()
    except SettingsError as e:
        raise SystemExit(str(e)) from e

    set_up_logging(settings.log_level)
    LOG.info("Settings: %s", settings)
    try:
        asyncio.run(main(settings))
    except SettingsError as e:
        raise SystemExit(str(e)) from e


if __name__ == "__main__":
    run()
