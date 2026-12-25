import asyncio
import contextlib
import io
import logging
import wave
from types import SimpleNamespace
from typing import Never

import httpx
import numpy as np
import pytest
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.event import Event
from wyoming.info import Describe, Info
from wyoming.server import AsyncTcpServer

from tests import fake_worker
from tests.conftest import running
from tests.fake_worker import FAIL, SLOW, SLOW_SECONDS, sound
from ukrainian_stt.openai_api import create_app
from ukrainian_stt.wyoming_server import SttEventHandler

URL = "/v1/audio/transcriptions"


def wav(samples, rate=16000, channels=1):
    file = io.BytesIO()
    with wave.open(file, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(samples.astype("<i2").tobytes())

    return file.getvalue()


@contextlib.asynccontextmanager
async def http_client_of(transcriber):
    transport = httpx.ASGITransport(app=create_app(transcriber))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.fixture
async def http(transcriber):
    async with http_client_of(transcriber) as client:
        yield client


async def test_transcription_returns_json_by_default(http):
    response = await http.post(URL, files={"file": ("a.wav", wav(sound(4, 5)))})
    assert response.status_code == 200
    assert response.json() == {"text": "4 5"}


async def test_transcription_accepts_the_fields_of_openai_that_it_does_not_use(http):
    data = {
        "model": "whisper-1",
        "language": "uk",
        "prompt": "Лампа",
        "temperature": "0",
        "keywords": "a",
        "response_format": "json",
    }
    response = await http.post(URL, data=data, files={"file": ("a.wav", wav(sound(4)))})
    assert response.json() == {"text": "4"}


async def test_transcription_as_text(http):
    response = await http.post(URL, data={"response_format": "text"}, files={"file": ("a.wav", wav(sound(4)))})
    assert response.headers["content-type"] == "text/plain; charset=utf-8"
    assert response.text == "4"


async def test_transcription_as_subtitles(http):
    response = await http.post(URL, data={"response_format": "srt"}, files={"file": ("a.wav", wav(sound(4)))})
    assert response.text == "1\n00:00:00,000 --> 00:00:00,100\n4\n"


async def test_transcription_of_a_wav_that_a_client_writes_while_it_records(http):
    # such a client does not know the length yet, so both length fields of the header hold the highest value
    whole = wav(sound(4, 5))
    header = whole[:4] + b"\xff" * 4 + whole[8:40] + b"\xff" * 4

    async def body():
        yield b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n' + header
        for start in range(44, len(whole), 1000):
            yield whole[start : start + 1000]

        yield b"\r\n--b--\r\n"

    response = await http.post(URL, content=body(), headers={"Content-Type": "multipart/form-data; boundary=b"})
    assert response.json() == {"text": "4 5"}


@pytest.mark.parametrize(
    ("data", "file", "message"),
    [
        ({"response_format": "vtt"}, wav(sound(1)), "json, text, srt"),
        ({}, b"this is no sound", "cannot read"),
        ({}, b"", "cannot read"),
    ],
)
async def test_transcription_refuses_an_unknown_format_and_a_file_without_sound(http, data, file, message):
    response = await http.post(URL, data=data, files={"file": ("a.wav", file)})
    assert response.status_code == 400
    assert message in response.json()["detail"]


async def test_transcription_reports_a_worker_error(http):
    response = await http.post(URL, files={"file": ("a.wav", wav(sound(1, action=FAIL)))})
    assert response.status_code == 500
    assert "bad sound" in response.json()["detail"]


async def test_transcription_stops_when_the_client_leaves(transcriber):
    body = b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n%b\r\n--b--\r\n'
    messages = [{"type": "http.request", "body": body % wav(sound(1, 2, 3)), "more_body": False}]
    sent = []

    async def receive():
        return messages.pop(0) if messages else {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "path": URL,
        "raw_path": URL.encode(),
        "query_string": b"",
        "headers": [(b"content-type", b"multipart/form-data; boundary=b")],
        "scheme": "http",
        "server": ("test", 80),
        "client": ("127.0.0.1", 1),
        "root_path": "",
    }
    await create_app(transcriber)(scope, receive, send)
    assert sent[0]["status"] == 499
    # the client left while the first span of speech ran, and that span may finish
    assert (await transcriber.status())["log"].count("recognize") == 1


async def test_models_are_listed_and_each_name_exists(http):
    models = (await http.get("/v1/models")).json()
    assert [model["id"] for model in models["data"]] == ["w2v-bert-v6"]
    for name in ("w2v-bert-v6", "whisper-1", "openai/whisper-large-v3"):
        assert (await http.get(f"/v1/models/{name}")).json()["id"] == name


async def test_health_tells_the_state_of_the_worker(http, transcriber):
    assert (await http.get("/health")).json() == {"status": "ok", "worker": "stopped"}
    await transcriber.words(sound(1))
    health = (await http.get("/health")).json()
    assert (health["worker"], health["acoustic"]) == ("running", True)


async def test_warmup_answers_at_once_while_the_worker_is_busy(http, transcriber):
    # the held lock stops each load of the warm-up, so an answer here proves that the endpoint does not wait for them
    async with transcriber._lock:
        first = await asyncio.wait_for(http.post("/v1/warmup"), 5)
        second = await asyncio.wait_for(http.post("/v1/warmup"), 5)

    assert (first.status_code, first.json()) == (202, {"status": "started"})
    assert (second.status_code, second.json()) == (202, {"status": "running"})


@contextlib.asynccontextmanager
async def wyoming_client_of(transcriber):
    server = AsyncTcpServer("127.0.0.1", 0)
    await server.start(lambda reader, writer: SttEventHandler(reader, writer, transcriber=transcriber, version="1.2.3"))
    port = server._server.sockets[0].getsockname()[1]
    try:
        async with AsyncTcpClient("127.0.0.1", port) as client:
            yield client
    finally:
        await server.stop()


@pytest.fixture
async def wyoming(transcriber):
    async with wyoming_client_of(transcriber) as client:
        yield client


async def say(client, samples, rate=16000, channels=1, chunk=1000):
    """Send a voice command as Home Assistant does and return the answer."""
    await client.write_event(Transcribe(language="uk").event())
    await client.write_event(AudioStart(rate=rate, width=2, channels=channels).event())
    pcm = samples.astype("<i2").tobytes()
    for start in range(0, len(pcm), chunk):
        await client.write_event(
            AudioChunk(rate=rate, width=2, channels=channels, audio=pcm[start : start + chunk]).event()
        )

    await client.write_event(AudioStop().event())
    return await asyncio.wait_for(client.read_event(), 30)


async def test_wyoming_describe(wyoming):
    await wyoming.write_event(Describe().event())
    (program,) = Info.from_event(await wyoming.read_event()).asr
    assert (program.version, program.installed) == ("1.2.3", True)
    assert [model.languages for model in program.models] == [["uk", "ru", "en"]]


async def test_wyoming_transcribes_each_recording_of_a_connection(wyoming):
    for numbers in ((4, 5), (6,)):
        event = await say(wyoming, sound(*numbers))
        assert Transcript.from_event(event).text == " ".join(map(str, numbers))


async def test_wyoming_converts_stereo_sound(wyoming):
    event = await say(wyoming, np.repeat(sound(4), 2), channels=2)
    assert Transcript.from_event(event).text == "4"


async def test_wyoming_converts_the_rate_of_the_sound(wyoming, transcriber, monkeypatch):
    lengths = []
    transcribe = transcriber.transcribe

    def remember(audio):
        lengths.append(len(audio))
        return transcribe(audio)

    monkeypatch.setattr(transcriber, "transcribe", remember)
    await say(wyoming, np.zeros(48000, dtype=np.int16), rate=48000)
    assert lengths == [pytest.approx(16000, abs=20)]


async def test_wyoming_recognition_stops_when_the_client_leaves(transcriber):
    # the connection closes while the first span of speech runs, and that span may finish
    async with wyoming_client_of(transcriber) as client:
        await transcriber.words(sound(1))
        await client.write_event(AudioStart(rate=16000, width=2, channels=1).event())
        pcm = sound(1, 2, 3, 4, action=SLOW).tobytes()
        await client.write_event(AudioChunk(rate=16000, width=2, channels=1, audio=pcm).event())
        await client.write_event(AudioStop().event())
        await asyncio.sleep(SLOW_SECONDS / 2)
        await client.disconnect()
        await asyncio.sleep(SLOW_SECONDS * 5)
        assert (await transcriber.status())["log"].count("recognize") < 1 + 4


async def test_wyoming_silence_gives_an_empty_text(wyoming):
    assert Transcript.from_event(await say(wyoming, sound())).text == ""


async def test_wyoming_starts_the_warm_up_before_the_sound(wyoming, transcriber):
    await wyoming.write_event(Transcribe().event())
    async with asyncio.timeout(10):
        while transcriber._warm_up_task is None:
            await asyncio.sleep(0.01)


async def test_wyoming_error_event():
    async with running(fake_worker.refusing_worker) as transcriber, wyoming_client_of(transcriber) as client:
        event = await say(client, sound(1))

    assert event.type == "error"
    assert "no load_part" in event.data["text"]


@pytest.mark.parametrize("closing", [True, False])
async def test_wyoming_handler_failure_is_quiet_only_when_the_client_is_gone(transcriber, caplog, closing):
    handler = SttEventHandler(None, SimpleNamespace(is_closing=lambda: closing), transcriber=transcriber, version="1")
    written = []

    async def fail(_event) -> Never:
        raise ConnectionResetError

    async def write_event(event):
        written.append(event.type)

    handler._handle = fail
    handler.write_event = write_event
    with caplog.at_level(logging.INFO, logger="ukrainian_stt.wyoming_server"):
        assert await handler.handle_event(Event(type="audio-stop")) is False

    errors = [record for record in caplog.records if record.levelno >= logging.ERROR]
    # a client that is gone gets no error event and no traceback in the log
    assert (len(errors), written) == ((0, []) if closing else (1, ["error"]))
    assert ("disconnected during audio-stop" in caplog.text) is closing
