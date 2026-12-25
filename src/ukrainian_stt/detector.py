"""
Voice detector: it finds the speech in a recording, so the server recognizes only the speech.

The model is Frame VAD MarbleNet, tuned on Ukrainian, Russian and English. It gives one probability for each 20 ms.
The thresholds are the values that the authors of w2v-bert-v6 chose for this detector.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from huggingface_hub import hf_hub_download

from .constants import SAMPLE_RATE
from .features import HOP, detector_features
from .sessions import cpu_session

if TYPE_CHECKING:
    from collections.abc import Iterator

DETECTOR_REPO = "speech-uk/frame-vad-marblenet-v2.0-ft-uk-ru-en"
DETECTOR_FILE = "frame_vad_marblenet_v2.0_ft_uk_ru_en.onnx"
# A retrained detector moves the ends of the speech, so the server pins the file it was tested with
DETECTOR_REVISION = "fe09b34ffcac81af9cdcddd03cc934cf8c65f34e"

# one probability covers two frames of the features
STEP = 2 * HOP
STEPS_PER_SECOND = SAMPLE_RATE // STEP
# a long recording goes through in pieces, and the detector also hears the context on both sides of a piece
PIECE_STEPS = 120 * STEPS_PER_SECOND
CONTEXT_STEPS = 10 * STEPS_PER_SECOND

THRESHOLD = 0.3
PADDING = STEPS_PER_SECOND // 5
SHORTEST_PAUSE = STEPS_PER_SECOND // 5
# the acoustic model learned from clips shorter than 45 s, and longer ones cost accuracy
LONGEST = 30 * STEPS_PER_SECOND
# a cut stays this far from the ends of the speech, and it goes into the quietest half second
CUT_MARGIN = STEPS_PER_SECOND
SMOOTHING = STEPS_PER_SECOND // 2


def _split(start: int, end: int, smooth: np.ndarray) -> Iterator[tuple[int, int]]:
    """Cut a long span at its quietest place until each part is shorter than LONGEST."""
    waiting = [(start, end)]
    while waiting:
        start, end = waiting.pop()
        if end - start < LONGEST:
            yield start, end
            continue

        low = start + CUT_MARGIN
        window = smooth[low : end - CUT_MARGIN]
        quietest = np.flatnonzero(window == window.min())
        # the middle one of equal places, so even speech does not fall into many short parts
        cut = low + int(quietest[len(quietest) // 2])
        waiting += [(cut, end), (start, cut)]


def speech_spans(probabilities: np.ndarray) -> list[tuple[int, int]]:
    """Return the start and the end of each span of speech, in steps of the detector. The last end can be too high."""
    edges = np.flatnonzero(np.diff(probabilities > THRESHOLD, prepend=False, append=False))
    joined: list[tuple[int, int]] = []
    for first, last in edges.reshape(-1, 2).tolist():
        start, end = max(0, first - PADDING), last + PADDING
        if joined and start - joined[-1][1] < SHORTEST_PAUSE:
            joined[-1] = (joined[-1][0], end)
        else:
            joined.append((start, end))

    if not joined:
        return []

    smooth = np.convolve(probabilities, np.full(SMOOTHING, 1 / SMOOTHING), mode="same")
    return [part for start, end in joined for part in _split(start, end, smooth)]


class SpeechDetector:
    """The detector in ONNX Runtime. It is small, so it runs on the CPU in both images."""

    def __init__(self, threads: int = 0) -> None:
        self._session = cpu_session(hf_hub_download(DETECTOR_REPO, DETECTOR_FILE, revision=DETECTOR_REVISION), threads)

    def detect(self, audio: np.ndarray) -> list[tuple[int, int]]:
        """Return the first and the last sample of each span of speech in 16-bit ``audio``."""
        spans = speech_spans(self.probabilities(audio))
        return [(start * STEP, min(end * STEP, len(audio))) for start, end in spans]

    def probabilities(self, audio: np.ndarray) -> np.ndarray:
        """Return the speech probability of each step of ``audio``."""
        pieces = [np.zeros(0, dtype=np.float32)]
        for first in range(0, len(audio) // STEP, PIECE_STEPS):
            start = max(0, first - CONTEXT_STEPS)
            piece = self._run(audio[start * STEP : (first + PIECE_STEPS + CONTEXT_STEPS) * STEP])
            pieces.append(piece[first - start :][:PIECE_STEPS])

        return np.concatenate(pieces)

    def _run(self, audio: np.ndarray) -> np.ndarray:
        features = detector_features(audio)[None]
        length = np.array([features.shape[2]], dtype=np.int64)
        (probabilities,) = self._session.run(["probs"], {"features": features, "length": length})
        return np.asarray(probabilities).reshape(-1)
