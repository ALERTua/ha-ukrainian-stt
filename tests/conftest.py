import asyncio
import contextlib
import dataclasses
import os

import pytest

from tests import fake_worker
from ukrainian_stt import transcriber as transcriber_module
from ukrainian_stt.config import Settings
from ukrainian_stt.transcriber import Transcriber

# gradio reads it at its import, and the tests must not send telemetry
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"


def make_settings(**overrides):
    return dataclasses.replace(Settings(), **{"preload": False, **overrides})


@contextlib.asynccontextmanager
async def running(worker_target=fake_worker.run, **overrides):
    """A transcriber with a fake worker, which stops at the end."""
    transcriber = Transcriber(make_settings(**overrides), worker_target=worker_target)
    try:
        yield transcriber
    finally:
        async with asyncio.timeout(20):
            await transcriber.stop()


@pytest.fixture(autouse=True)
def short_stop_timeout(monkeypatch):
    """A hung fake worker gets killed after 0.5 s, not after the 10 s of production."""
    monkeypatch.setattr(transcriber_module, "STOP_TIMEOUT_SECONDS", 0.5)


@pytest.fixture
async def transcriber():
    async with running() as transcriber:
        yield transcriber
