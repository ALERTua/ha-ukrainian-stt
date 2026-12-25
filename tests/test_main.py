import asyncio
import os
import signal
import socket
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path

import httpx
import pytest
from wyoming.client import AsyncTcpClient
from wyoming.info import Describe, Info

from tests import fake_worker
from tests.conftest import make_settings
from ukrainian_stt import __main__ as entry
from ukrainian_stt.config import SettingsError
from ukrainian_stt.constants import DISTRIBUTION_NAME, PROGRAM_NAME
from ukrainian_stt.transcriber import Transcriber


def test_distribution_name_is_the_name_in_pyproject():
    pyproject = Path(__file__).parent.parent / "pyproject.toml"
    assert tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["name"] == DISTRIBUTION_NAME
    assert DISTRIBUTION_NAME != PROGRAM_NAME


async def test_server_with_both_ports_off_refuses_to_start():
    with pytest.raises(SettingsError, match="nothing to serve"):
        await entry.main(make_settings(http_port=0, wyoming_port=0))


def test_wrong_setting_stops_the_start_with_its_name(monkeypatch):
    monkeypatch.setenv("DEVICE", "tpu")
    with pytest.raises(SystemExit, match="DEVICE='tpu'"):
        entry.run()


def free_port():
    with socket.create_server(("127.0.0.1", 0)) as server:
        return server.getsockname()[1]


async def test_both_servers_answer_and_a_stop_of_the_http_server_stops_all(monkeypatch):
    servers = []
    http_server = entry._HttpServer

    def remember(config):
        servers.append(http_server(config))
        return servers[0]

    monkeypatch.setattr(entry, "_HttpServer", remember)
    http_port, wyoming_port = free_port(), free_port()
    settings = make_settings(
        http_host="127.0.0.1", http_port=http_port, wyoming_host="127.0.0.1", wyoming_port=wyoming_port
    )
    async with asyncio.timeout(20):
        server = asyncio.create_task(entry.main(settings))
        while not (servers and servers[0].started):
            await asyncio.sleep(0.05)

        async with httpx.AsyncClient() as client:
            health = await client.get(f"http://127.0.0.1:{http_port}/health")

        assert health.json() == {"status": "ok", "worker": "stopped"}
        async with AsyncTcpClient("127.0.0.1", wyoming_port) as client:
            await client.write_event(Describe().event())
            info = Info.from_event(await client.read_event())

        assert info.asr[0].version == version(DISTRIBUTION_NAME)
        servers[0].should_exit = True
        await server


@pytest.fixture
def transcribers(monkeypatch):
    """The transcribers that ``main`` makes. Each one has a fake worker."""
    made = []

    def make(settings):
        made.append(Transcriber(settings, worker_target=fake_worker.run))
        return made[-1]

    monkeypatch.setattr(entry, "Transcriber", make)
    return made


def local_settings(**overrides):
    ports = {"http_port": free_port(), "wyoming_port": free_port()}
    return make_settings(http_host="127.0.0.1", wyoming_host="127.0.0.1", preload=True, **{**ports, **overrides})


@pytest.mark.skipif(sys.platform == "win32", reason="the event loop of Windows takes no signal handler")
async def test_stop_signal_stops_all_while_a_web_page_is_open(transcribers, monkeypatch):
    monkeypatch.setattr(entry, "CLOSE_TIMEOUT_SECONDS", 1)
    settings = local_settings(web_ui=True)
    url = f"http://127.0.0.1:{settings.http_port}"
    async with asyncio.timeout(40), httpx.AsyncClient() as client:
        server = asyncio.create_task(entry.main(settings))
        while not (transcribers and transcribers[0].worker_running):
            await asyncio.sleep(0.05)

        process = transcribers[0]._process
        # an open page keeps this request open
        async with client.stream("GET", f"{url}/web/gradio_api/heartbeat/page") as heartbeat:
            assert heartbeat.status_code == 200
            os.kill(os.getpid(), signal.SIGTERM)
            await server

    assert not process.is_alive()


@pytest.mark.parametrize(
    ("port", "error"),
    [
        pytest.param(
            "http_port",
            SystemExit,
            marks=pytest.mark.skipif(sys.platform == "win32", reason="Windows lets uvicorn share a port in use"),
        ),
        ("wyoming_port", OSError),
    ],
)
async def test_port_in_use_stops_the_start_before_a_model_loads(transcribers, port, error):
    with socket.create_server(("127.0.0.1", 0)) as other, pytest.raises(error):
        await asyncio.wait_for(entry.main(local_settings(**{port: other.getsockname()[1]})), 20)

    assert not transcribers[0].worker_running
    assert transcribers[0]._warm_up_task is None
    assert [task.get_name() for task in asyncio.all_tasks() if task.get_name() == "http"] == []
