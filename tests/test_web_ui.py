import asyncio
import json
import subprocess
import sys

import gradio as gr
import httpx
import pytest
from fastapi.testclient import TestClient

from tests.conftest import make_settings, running
from tests.fake_worker import FAIL, run, sound
from tests.test_servers import wav
from ukrainian_stt.openai_api import create_app
from ukrainian_stt.transcriber import Transcriber
from ukrainian_stt.web_ui import create_ui, transcribe


def test_heavy_libraries_stay_out_of_the_main_process():
    code = (
        "import sys\n"
        "from ukrainian_stt import __main__\n"
        "from ukrainian_stt.config import Settings\n"
        "from ukrainian_stt.openai_api import create_app\n"
        "from ukrainian_stt.transcriber import Transcriber\n"
        "create_app(Transcriber(Settings.from_env({})))\n"
        "print([name for name in ('gradio', 'onnxruntime', 'flashctc', 'kenlm', 'torch') if name in sys.modules])\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"


async def test_web_page_is_served_at_web_and_the_api_stays():
    async with running(web_ui=True) as transcriber:
        transport = httpx.ASGITransport(app=create_app(transcriber))
        async with httpx.AsyncClient(transport=transport, base_url="http://test", follow_redirects=True) as client:
            page = await client.get("/web/")
            assert page.status_code == 200
            assert "gradio" in page.text.lower()
            assert (await client.get("/health")).json()["status"] == "ok"


async def test_web_page_is_not_served_when_the_web_ui_is_off(transcriber):
    transport = httpx.ASGITransport(app=create_app(transcriber))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.get("/web/")).status_code == 404


async def test_page_has_no_button_that_sends_the_recording_to_hugging_face(transcriber):
    (audio,) = [block for block in create_ui(transcriber).blocks.values() if isinstance(block, gr.Audio)]
    assert audio.buttons == ["download"]


@pytest.fixture
def recording(tmp_path):
    def write(content):
        file = tmp_path / "a.wav"
        file.write_bytes(content)
        return str(file)

    return write


async def test_transcribe_returns_the_text_and_the_subtitles(transcriber, recording):
    text, subtitles = await transcribe(transcriber, recording(wav(sound(4))))
    assert text == "4"
    assert subtitles == "1\n00:00:00,000 --> 00:00:00,100\n4\n"


async def test_transcribe_shows_each_failure_as_a_gradio_error(transcriber, recording):
    with pytest.raises(gr.Error, match="Choose a sound file"):
        await transcribe(transcriber, None)

    with pytest.raises(gr.Error, match="cannot read"):
        await transcribe(transcriber, recording(b"no sound"))

    with pytest.raises(gr.Error, match="bad sound"):
        await transcribe(transcriber, recording(wav(sound(1, action=FAIL))))


def test_button_of_the_page_completes_with_the_text():
    transcriber = Transcriber(make_settings(web_ui=True), worker_target=run)
    with TestClient(create_app(transcriber)) as client:
        (path,) = client.post("/web/gradio_api/upload", files={"files": ("a.wav", wav(sound(4)))}).json()
        body = {"data": [{"path": path, "meta": {"_type": "gradio.FileData"}}]}
        call = client.post("/web/gradio_api/call/transcribe", json=body)
        result = client.get(f"/web/gradio_api/call/transcribe/{call.json()['event_id']}")
        assert "event: complete" in result.text
        assert json.loads(result.text.split("data: ", 1)[1])[0] == "4"
        asyncio.run(transcriber.stop())
