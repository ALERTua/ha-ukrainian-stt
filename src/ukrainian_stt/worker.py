"""
Worker process: it holds the voice detector, the acoustic model and the language model.

The main process starts the worker and talks to it through a pipe. The heavy libraries (ONNX Runtime, PyTorch, KenLM)
live only here, so the main process stays small.
"""

from __future__ import annotations

import logging
import sys
from typing import TYPE_CHECKING, Any

import psutil

from .acoustic import AcousticModel, load_acoustic_model
from .constants import MODEL_PARTS, SAMPLE_RATE
from .decoder import WordDecoder
from .detector import SpeechDetector
from .features import speech_features
from .memory import model_loading, release_free_memory

if TYPE_CHECKING:
    import numpy as np

    from .config import Settings

LOG = logging.getLogger(__name__)


class Worker:
    """Load each model on first use and run the requests of the main process."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._detector: SpeechDetector | None = None
        self._acoustic: AcousticModel | None = None
        self._language: WordDecoder | None = None

    @property
    def detector(self) -> SpeechDetector:
        """Voice detector."""
        if self._detector is None:
            with model_loading():
                self._detector = SpeechDetector(self.settings.threads)

        return self._detector

    @property
    def acoustic(self) -> AcousticModel:
        """Acoustic model."""
        if self._acoustic is None:
            with model_loading():
                self._acoustic = load_acoustic_model(self.settings.device, self.settings.threads)

        return self._acoustic

    @property
    def language(self) -> WordDecoder:
        """Beam search with the language model."""
        if self._language is None:
            with model_loading():
                self._language = WordDecoder.load()

        return self._language

    def load_part(self, name: str) -> None:
        """Load one model of MODEL_PARTS now instead of on the first request."""
        if name not in MODEL_PARTS:
            msg = f"Unknown model {name!r}"
            raise ValueError(msg)

        getattr(self, name)

    def unload(self) -> None:
        """Drop the three models. The next request loads them again."""
        self._detector = self._acoustic = self._language = None
        release_free_memory()
        torch = sys.modules.get("torch")
        if torch is not None:
            torch.cuda.empty_cache()

    def recognize(self, audio: np.ndarray) -> list[tuple[str, float, float]]:
        """Return the words of one span of speech with their times in seconds from the start of ``audio``."""
        features = speech_features(audio)
        if not len(features):
            return []

        scores = self.acoustic.scores(features)
        seconds = len(audio) / SAMPLE_RATE / len(scores)
        return [(word, start * seconds, end * seconds) for word, start, end in self.language.decode(scores)]

    def status(self) -> dict[str, Any]:
        """Which models are in memory, and the memory of this process."""
        return {
            **{name: getattr(self, f"_{name}") is not None for name in MODEL_PARTS},
            "rss_mb": round(psutil.Process().memory_info().rss / 2**20),
        }

    def handle(self, message: tuple[Any, ...]) -> Any:
        """Run one request of the main process."""
        command, *args = message
        if command == "detect":
            return self.detector.detect(*args)

        if command == "recognize":
            words = self.recognize(*args)
            # each request leaves freed buffers of the models behind
            release_free_memory()
            return words

        if command == "load_part":
            self.load_part(*args)
            return self.status()

        if command == "unload":
            LOG.info("Unloading the models")
            self.unload()
            return self.status()

        if command == "status":
            return self.status()

        msg = f"Unknown worker command {command!r}"
        raise ValueError(msg)
