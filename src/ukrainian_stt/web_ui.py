"""Gradio web page of the server. ``create_app`` mounts it at ``/web`` when ``WEB_UI`` is on."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

import gradio as gr

from .audio import UnreadableAudioError, decode
from .transcriber import TranscriptionError
from .transcript import to_srt, to_text

if TYPE_CHECKING:
    from fastapi import FastAPI

    from .transcriber import Transcriber

WEB_PATH = "/web"
# each recording stays in the temp folder of gradio; the page deletes the files older than an hour, hourly
CACHE_CHECK_SECONDS = 3600
CACHE_MAX_AGE_SECONDS = 3600


async def transcribe(transcriber: Transcriber, file: str | None) -> tuple[str, str]:
    """Return the text and the subtitles of a sound file, made the same way as for the HTTP API."""
    if not file:
        msg = "Choose a sound file or record your voice first."
        raise gr.Error(msg)

    try:
        audio = await asyncio.to_thread(lambda: decode(Path(file).read_bytes()))
        words = await transcriber.words(audio)
    except (UnreadableAudioError, TranscriptionError) as e:
        raise gr.Error(str(e)) from e

    if not words:
        gr.Info("The server found no speech in this recording.")

    return to_text(words), to_srt(words)


def create_ui(transcriber: Transcriber) -> gr.Blocks:
    """Build the page around ``transcriber``."""

    async def handle_transcribe(file: str | None) -> tuple[str, str]:
        return await transcribe(transcriber, file)

    with gr.Blocks(title="Ukrainian STT", delete_cache=(CACHE_CHECK_SECONDS, CACHE_MAX_AGE_SECONDS)) as ui:
        # the default "share" button uploads the recording to huggingface.co
        recording = gr.Audio(label="Recording", type="filepath", sources=["upload", "microphone"], buttons=["download"])
        button = gr.Button("Transcribe", variant="primary")
        text = gr.Textbox(label="Text", lines=5, buttons=["copy"])
        subtitles = gr.Textbox(label="Subtitles (SRT)", lines=8, buttons=["copy"])
        button.click(handle_transcribe, inputs=recording, outputs=[text, subtitles], api_name="transcribe")

    return ui


def mount(app: FastAPI, transcriber: Transcriber) -> None:
    """Serve the page of ``transcriber`` at ``WEB_PATH`` of ``app``."""
    gr.mount_gradio_app(app, create_ui(transcriber), path=WEB_PATH)
