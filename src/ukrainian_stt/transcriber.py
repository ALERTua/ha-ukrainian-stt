"""
Main-process side of the worker: start it, send it requests one at a time, unload its models after idle time.

An idle worker drops its models and gives their memory back to the system, but it keeps the imported libraries.
The next request loads the models again. A stopped worker gives all of its memory back.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import multiprocessing
import threading
import time
from typing import TYPE_CHECKING, Any

from . import worker_entry
from .constants import MODEL_PARTS, SAMPLE_RATE
from .transcript import Word, to_text

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable
    from multiprocessing.connection import Connection
    from multiprocessing.process import BaseProcess

    import numpy as np

    from .config import Settings

LOG = logging.getLogger(__name__)
IDLE_CHECK_SECONDS = 5.0
# Docker kills a container 10 s after the stop signal, and the HTTP server needs a part of that time
STOP_TIMEOUT_SECONDS = 5.0
# a hung worker must not hold the lock forever; "load_part" can download a large model, so it has no limit
REPLY_TIMEOUT_SECONDS = {"detect": 600.0, "recognize": 600.0, "status": 10.0, "unload": 10.0}


class TranscriptionError(RuntimeError):
    """The worker could not recognize the speech."""


class Transcriber:
    """Async interface to the worker process."""

    def __init__(
        self,
        settings: Settings,
        worker_target: Callable[[Connection, Settings], None] = worker_entry.run,
    ) -> None:
        self.settings = settings
        self._worker_target = worker_target
        self._context = multiprocessing.get_context("spawn")
        self._process: BaseProcess | None = None
        self._conn: Connection | None = None
        self._lock = asyncio.Lock()
        self._last_used = time.monotonic()
        self._idle_task: asyncio.Task[None] | None = None
        self._warm_up_task: asyncio.Task[None] | None = None
        # the exchange of a cancelled request that did not end well; its thread may still read the pipe
        self._abandoned: asyncio.Future[tuple[str, Any]] | None = None
        # requests that run or wait for the lock
        self._requests = 0
        # set after an idle unload, cleared by any request, so an idle worker gets one "unload" and not one per check
        self._unloaded = False

    @property
    def worker_running(self) -> bool:
        """Tell if a worker process runs now."""
        return self._process is not None and self._process.is_alive()

    def start(self) -> None:
        """Start the idle timer and the warm-up, when the settings ask for them."""
        if self.settings.unload_after_seconds:
            self._idle_task = asyncio.create_task(self._unload_when_idle(), name="unload idle worker")

        if self.settings.preload:
            self.request_warm_up()

    async def stop(self) -> None:
        """Stop the idle timer, the warm-up and the worker. A worker that is still busy after a short time gets killed."""
        # a model load can take minutes, and a cancelled request waits for its reply
        kill = asyncio.get_running_loop().call_later(STOP_TIMEOUT_SECONDS, self._kill_worker)
        try:
            for task in (self._idle_task, self._warm_up_task):
                if task is not None:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task

            async with self._lock:
                await self._end_abandoned_exchange()
                await asyncio.to_thread(self._stop_worker)
        finally:
            kill.cancel()

    def request_warm_up(self) -> bool:
        """Start to load the models in the background. Return False when a warm-up already runs."""
        if self._warm_up_task is not None and not self._warm_up_task.done():
            return False

        self._warm_up_task = asyncio.create_task(self._warm_up(), name="warm up worker")
        return True

    async def status(self) -> dict[str, Any]:
        """State of the worker and its models. This call does not start a stopped worker."""
        if not self.worker_running:
            return {"worker": "stopped"}

        if self._requests or self._lock.locked():
            # a health check must not wait for a long recognition
            return {"worker": "busy"}

        async with self._lock:
            await self._end_abandoned_exchange()
            if not self.worker_running:
                return {"worker": "stopped"}

            status = await self._send("status")

        return {"worker": "running", **status}

    async def transcribe(self, audio: np.ndarray) -> AsyncGenerator[list[Word]]:
        """Yield the words of each span of speech in 16-bit mono ``audio`` at SAMPLE_RATE."""
        began = time.monotonic()
        words: list[Word] = []
        # each model loads through "load_part", because a download must not meet the time limit of the other requests
        await self._request("load_part", "detector")
        spans = await self._request("detect", audio)
        for part in ("acoustic", "language") if spans else ():
            await self._request("load_part", part)

        for start, end in spans:
            # The lock covers one span of speech, so a short voice command gets through while a long file runs
            offset = start / SAMPLE_RATE
            recognized = await self._request("recognize", audio[start:end])
            span = [Word(text, offset + first, offset + last) for text, first, last in recognized]
            words += span
            yield span

        LOG.info(
            "Transcribed %.1f s of sound in %.1f s: %r",
            len(audio) / SAMPLE_RATE,
            time.monotonic() - began,
            to_text(words),
        )

    async def words(self, audio: np.ndarray) -> list[Word]:
        """Return all words of ``audio``. A caller that can lose its client uses ``transcribe``."""
        async with contextlib.aclosing(self.transcribe(audio)) as spans:
            return [word async for span in spans for word in span]

    async def _warm_up(self) -> None:
        # one request for each model, so another request that waits for the lock runs between two loads
        status = None
        for part in MODEL_PARTS:
            try:
                status = await self._request("load_part", part)
            except Exception:
                # a warm-up is only a hint: the next request loads the models again and reports the error
                LOG.exception("Failed to load the %s model in advance", part)
                return

        LOG.info("Models are loaded in advance: %s", status)

    async def _request(self, command: str, *args: Any) -> Any:
        self._requests += 1
        try:
            async with self._lock:
                try:
                    return await self._send(command, *args)
                finally:
                    self._last_used = time.monotonic()
                    # the request may have loaded the models again
                    self._unloaded = False
        finally:
            self._requests -= 1

    async def _send(self, command: str, *args: Any) -> Any:
        """
        Send one request and wait for its reply. The caller holds the lock.

        A cancelled caller still waits for the reply, else the next request would read this reply from the pipe.
        """
        await self._end_abandoned_exchange()
        exchange = asyncio.ensure_future(asyncio.to_thread(self._exchange, (command, *args)))
        try:
            # a cancel ends only this wait, and the thread goes on
            await asyncio.wait({exchange})
            status, value = exchange.result()
        except asyncio.CancelledError:
            # a second cancel stops this wait; the next request then ends the exchange before it uses the worker
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait({exchange})

            if not exchange.done() or exchange.cancelled() or exchange.exception() is not None:
                self._abandoned = exchange
                exchange.add_done_callback(_retrieve_exception)

            raise
        except Exception as e:
            # after any failure of the pipe its state is unknown, so the next request gets a new worker
            LOG.exception("The worker process failed while it ran %r", command)
            await asyncio.to_thread(self._stop_worker)
            msg = "The worker process stopped unexpectedly. Read the log of the container."
            raise TranscriptionError(msg) from e

        if status != "ok":
            raise TranscriptionError(value)

        return value

    async def _end_abandoned_exchange(self) -> None:
        """
        Wait until the thread of an abandoned exchange ends, then stop its worker. The caller holds the lock.

        A thread that reads a closed pipe can take the reply of the next request, so the pipe closes after the thread.
        """
        abandoned = self._abandoned
        if abandoned is None:
            return

        LOG.warning("A cancelled request left the worker in an unknown state, stopping the worker")
        # the worker gets as much time to finish the cancelled request as a stop gives it
        while not (await asyncio.wait({abandoned}, timeout=STOP_TIMEOUT_SECONDS))[0]:
            LOG.warning("The worker did not finish the cancelled request in %s s, killing it", STOP_TIMEOUT_SECONDS)
            # the blocking read of the abandoned exchange ends only when its worker ends
            self._kill_worker()

        await asyncio.to_thread(self._stop_worker)
        # cleared only now, so a caller cancelled above leaves the same work to the next request
        self._abandoned = None

    def _exchange(self, message: tuple[Any, ...]) -> tuple[str, Any]:
        conn = self._ensure_worker()
        timeout = REPLY_TIMEOUT_SECONDS.get(message[0])
        if timeout is None:
            conn.send(message)
            return conn.recv()

        # a big message blocks too when the worker does not read, and the end of the worker ends both calls
        timer = threading.Timer(timeout, self._kill_hung_worker, (message[0], timeout))
        timer.start()
        try:
            conn.send(message)
            return conn.recv()
        finally:
            timer.cancel()

    def _kill_hung_worker(self, command: str, timeout: float) -> None:
        LOG.error("The worker did not answer %r in %s s, killing it", command, timeout)
        self._kill_worker()

    def _kill_worker(self) -> None:
        if self._process is not None:
            self._process.kill()

    def _ensure_worker(self) -> Connection:
        if self.worker_running and self._conn is not None:
            return self._conn

        self._stop_worker()
        LOG.info("Starting the worker process")
        parent_conn, child_conn = self._context.Pipe()
        process = self._context.Process(
            target=self._worker_target,
            args=(child_conn, self.settings),
            name="ukrainian-stt-worker",
            daemon=True,
        )
        process.start()
        child_conn.close()
        self._process, self._conn = process, parent_conn
        return parent_conn

    def _stop_worker(self) -> None:
        process, conn = self._process, self._conn
        self._process = self._conn = None
        if conn is not None:
            with contextlib.suppress(EOFError, OSError):
                conn.send(("exit",))
            conn.close()

        if process is not None:
            process.join(STOP_TIMEOUT_SECONDS)
            if process.is_alive():
                LOG.warning("The worker did not stop in %s s, killing it", STOP_TIMEOUT_SECONDS)
                process.kill()
                process.join()

    async def _unload_when_idle(self) -> None:
        timeout = self.settings.unload_after_seconds
        while True:
            await asyncio.sleep(IDLE_CHECK_SECONDS)
            if self._lock.locked() or not self._is_idle(timeout):
                continue

            async with self._lock:
                # a request may have run while this check waited for the lock
                if not self._is_idle(timeout):
                    continue

                LOG.info("Unloading the models after %s s without requests to free their memory", timeout)
                # set before the exchange, so a worker that answers with an error does not get a request at each check
                self._unloaded = True
                try:
                    status = await self._send("unload")
                except TranscriptionError:
                    LOG.exception("Failed to unload the models")
                else:
                    LOG.info("The models are unloaded: %s", status)

    def _is_idle(self, timeout: float) -> bool:
        """Tell if a running worker that still has its models got no request for ``timeout`` seconds."""
        return self.worker_running and not self._unloaded and time.monotonic() - self._last_used >= timeout


def _retrieve_exception(future: asyncio.Future[Any]) -> None:
    # nobody awaits an abandoned exchange, and its error is expected after the worker stops
    if not future.cancelled():
        future.exception()
