"""
Wyoming speech-to-text server for Home Assistant.

``transcribe``, ``audio-start``, ``audio-chunk`` and ``audio-stop`` come in, and one ``transcript`` goes out.
"""

from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING

import numpy as np
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioChunkConverter, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.info import AsrModel, AsrProgram, Attribution, Describe, Info
from wyoming.server import AsyncEventHandler

from .constants import LANGUAGES, MODEL_NAME, MODEL_OWNER, MODEL_URL, PROGRAM_NAME, SAMPLE_RATE
from .transcript import to_text

if TYPE_CHECKING:
    import asyncio

    from wyoming.event import Event

    from .transcriber import Transcriber
    from .transcript import Word

LOG = logging.getLogger(__name__)
SAMPLE_WIDTH = 2
ATTRIBUTION = Attribution(name=MODEL_OWNER, url=MODEL_URL)


def build_info(version: str) -> Info:
    """Describe the program and its model for Home Assistant."""
    model = AsrModel(
        name=MODEL_NAME,
        description="Ukrainian, Russian and English, also mixed in one recording",
        attribution=ATTRIBUTION,
        installed=True,
        version=None,
        languages=list(LANGUAGES),
    )
    program = AsrProgram(
        name=PROGRAM_NAME,
        description="Ukrainian speech recognition",
        attribution=ATTRIBUTION,
        installed=True,
        version=version,
        models=[model],
    )
    return Info(asr=[program])


class SttEventHandler(AsyncEventHandler):
    """One Home Assistant connection."""

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        transcriber: Transcriber,
        version: str,
    ) -> None:
        super().__init__(reader, writer)
        self.transcriber = transcriber
        self.version = version
        self._start_recording()

    def _start_recording(self) -> None:
        self._recording = bytearray()
        self._converter = AudioChunkConverter(rate=SAMPLE_RATE, width=SAMPLE_WIDTH, channels=1)

    async def handle_event(self, event: Event) -> bool:
        """Answer one event of the client."""
        try:
            await self._handle(event)
        except Exception as e:
            if self.writer.is_closing():
                LOG.info("The Wyoming client disconnected during %s", event.type)
                return False

            LOG.exception("Failed to handle the Wyoming event %s", event.type)
            with contextlib.suppress(ConnectionError, RuntimeError):
                await self.write_event(Error(text=str(e), code=type(e).__name__).event())

            return False

        return True

    async def _handle(self, event: Event) -> None:
        if Describe.is_type(event.type):
            await self.write_event(build_info(self.version).event())
        elif Transcribe.is_type(event.type):
            # The models load while the person speaks. The language of the event does not matter to the model
            self.transcriber.request_warm_up()
        elif AudioStart.is_type(event.type):
            self._start_recording()
        elif AudioChunk.is_type(event.type):
            self._recording += self._converter.convert(AudioChunk.from_event(event)).audio
        elif AudioStop.is_type(event.type):
            audio = np.frombuffer(bytes(self._recording), dtype="<i2")
            self._start_recording()
            words: list[Word] = []
            async with contextlib.aclosing(self.transcriber.transcribe(audio)) as spans:
                async for span in spans:
                    words += span
                    # the next span of speech must not start for a client that left
                    if self.reader.at_eof():
                        LOG.info("The Wyoming client disconnected, so the recognition stops")
                        return

            await self.write_event(Transcript(text=to_text(words)).event())
