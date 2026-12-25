"""The real entry point of the worker in its own process. None of these requests loads a model."""

import multiprocessing
import os
import signal
import sys

import pytest

from tests.conftest import make_settings
from ukrainian_stt import worker_entry

REPLY_SECONDS = 60


@pytest.fixture
def worker():
    context = multiprocessing.get_context("spawn")
    conn, child = context.Pipe()
    process = context.Process(target=worker_entry.run, args=(child, make_settings()), daemon=True)
    process.start()
    child.close()
    yield process, conn
    process.kill()
    process.join()
    conn.close()


def ask(conn, *message):
    conn.send(message)
    assert conn.poll(REPLY_SECONDS)
    return conn.recv()


def test_worker_answers_goes_on_after_an_error_and_exits(worker):
    process, conn = worker
    status, state = ask(conn, "status")
    assert (status, state["detector"], state["acoustic"], state["language"]) == ("ok", False, False, False)
    assert ask(conn, "sing") == ("error", "ValueError: Unknown worker command 'sing'")
    assert ask(conn, "status")[0] == "ok"
    conn.send(("exit",))
    process.join(REPLY_SECONDS)
    assert process.exitcode == 0


@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot send Ctrl-C to one process")
def test_ctrl_c_leaves_the_stop_to_the_main_process(worker):
    process, conn = worker
    assert ask(conn, "status")[0] == "ok"
    os.kill(process.pid, signal.SIGINT)
    assert ask(conn, "status")[0] == "ok"


def test_worker_ends_when_the_main_process_is_gone(worker):
    process, conn = worker
    assert ask(conn, "status")[0] == "ok"
    conn.close()
    process.join(REPLY_SECONDS)
    assert process.exitcode == 0
