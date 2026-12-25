"""
OpenAI-compatible transcription API, for the integrations of Home Assistant that send a sound file.

https://platform.openai.com/docs/api-reference/audio/createTranscription
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import TYPE_CHECKING, Annotated, Any, Literal

# FastAPI reads the annotations of the endpoints at run time
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel

from .audio import UnreadableAudioError, decode
from .constants import MODEL_NAME, MODEL_OWNER, PROGRAM_NAME
from .transcriber import TranscriptionError
from .transcript import to_srt, to_text

if TYPE_CHECKING:
    from .transcriber import Transcriber
    from .transcript import Word

LOG = logging.getLogger(__name__)
FORMATS = ("json", "text", "srt")
# the status that nginx logs for a client that closed the connection first; nobody reads it
CLIENT_CLOSED_REQUEST = 499


class WarmUpResponse(BaseModel):
    """Body of ``POST /v1/warmup``."""

    status: Literal["started", "running"]


def _model(name: str) -> dict[str, Any]:
    return {"id": name, "object": "model", "created": 0, "owned_by": MODEL_OWNER}


def create_app(transcriber: Transcriber) -> FastAPI:
    """Build the HTTP application around ``transcriber``."""
    app = FastAPI(
        title=PROGRAM_NAME,
        description="Ukrainian speech recognition with an OpenAI-compatible API",
    )

    @app.post("/v1/audio/transcriptions", response_class=Response)
    async def create_transcription(
        request: Request,
        file: Annotated[UploadFile, File(description="Sound or video in any format that FFmpeg reads.")],
        response_format: Annotated[str, Form(description=f"One of: {', '.join(FORMATS)}.")] = "json",
    ) -> Response:
        """Return the text of the speech. The server ignores the other fields of the OpenAI API."""
        if response_format not in FORMATS:
            raise HTTPException(
                status_code=400,
                detail=f"response_format {response_format!r} is not supported. Use one of: {', '.join(FORMATS)}.",
            )

        try:
            audio = await asyncio.to_thread(decode, await file.read())
        except UnreadableAudioError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

        words: list[Word] = []
        try:
            async with contextlib.aclosing(transcriber.transcribe(audio)) as spans:
                async for span in spans:
                    words += span
                    # the next span of speech must not start for a client that left
                    if await request.is_disconnected():
                        LOG.info("The client disconnected, so the recognition stops")
                        return Response(status_code=CLIENT_CLOSED_REQUEST)
        except TranscriptionError as e:
            raise HTTPException(status_code=500, detail=str(e)) from e

        if response_format == "text":
            return PlainTextResponse(to_text(words))

        if response_format == "srt":
            return PlainTextResponse(to_srt(words))

        return JSONResponse({"text": to_text(words)})

    @app.post("/v1/warmup", status_code=202)
    async def warm_up() -> WarmUpResponse:
        # async, so the warm-up task starts in the event loop
        return WarmUpResponse(status="started" if transcriber.request_warm_up() else "running")

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {"object": "list", "data": [_model(MODEL_NAME)]}

    @app.get("/v1/models/{name:path}")
    async def get_model(name: str) -> dict[str, Any]:
        # a request can name any model, for example "whisper-1", so each name exists
        return _model(name)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", **await transcriber.status()}

    if transcriber.settings.web_ui:
        # the import is lazy, so a server without the web page does not load gradio
        from .web_ui import mount

        mount(app, transcriber)

    return app
