"""
The numbers that the two neural models hear, made from 16 kHz sound with NumPy.

- ``detector_features``: the log-mel spectrogram of NeMo for the voice detector.
- ``speech_features``: the Kaldi filter banks of the SeamlessM4T extractor for w2v-bert.
"""

from __future__ import annotations

import numpy as np

from .constants import SAMPLE_RATE

FRAME = 400
HOP = 160
FFT = 512
BANDS = 80
PRE_EMPHASIS = 0.97
# two neighbor frames make one row for w2v-bert
STACKED = 2
ROW_SIZE = BANDS * STACKED
FULL_SCALE = 32768.0
DETECTOR_FLOOR = 2.0**-24
SPEECH_FLOOR = 1.192092955078125e-07
VARIANCE_FLOOR = 1e-7
# the extractor fills the missing half of the last row with this value
ROW_PADDING = 1.0


def _triangles(edges: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Return one triangular filter for each inner edge as (points, filters)."""
    rising = (points[:, None] - edges[:-2]) / (edges[1:-1] - edges[:-2])
    falling = (edges[2:] - points[:, None]) / (edges[2:] - edges[1:-1])
    return np.maximum(0, np.minimum(rising, falling))


def _slaney_filters() -> np.ndarray:
    """Mel filters of librosa: straight sides in hertz, equal area, from 0 Hz."""
    linear_step = 200.0 / 3
    log_start = 1000.0
    log_start_mel = log_start / linear_step
    log_step = np.log(6.4) / 27
    top = log_start_mel + np.log(SAMPLE_RATE / 2 / log_start) / log_step
    mels = np.linspace(0, top, BANDS + 2)
    edges = np.where(mels < log_start_mel, mels * linear_step, log_start * np.exp(log_step * (mels - log_start_mel)))
    return _triangles(edges, np.fft.rfftfreq(FFT, 1 / SAMPLE_RATE)) * 2 / (edges[2:] - edges[:-2])


def _kaldi_filters() -> np.ndarray:
    """Mel filters of Kaldi: straight sides on the mel scale, from 20 Hz."""

    def mel(hertz: np.ndarray) -> np.ndarray:
        return 1127 * np.log(1 + hertz / 700)

    low, high = mel(np.array([20.0, SAMPLE_RATE / 2]))
    return _triangles(np.linspace(low, high, BANDS + 2), mel(np.fft.rfftfreq(FFT, 1 / SAMPLE_RATE)))


_HANN = np.hanning(FRAME)
_DETECTOR_WINDOW = _HANN.astype(np.float32)
_DETECTOR_FILTERS = _slaney_filters().astype(np.float32)
_SPEECH_WINDOW = _HANN**0.85
_SPEECH_FILTERS = _kaldi_filters()


def _frames(sound: np.ndarray) -> np.ndarray:
    """Return a view of the overlapping frames of ``sound`` as (frames, samples)."""
    return np.lib.stride_tricks.sliding_window_view(sound, FRAME)[::HOP]


def _power(frames: np.ndarray) -> np.ndarray:
    spectrum = np.fft.rfft(frames, FFT)
    return spectrum.real**2 + spectrum.imag**2


def detector_features(audio: np.ndarray) -> np.ndarray:
    """Return the features of 16-bit ``audio`` for the voice detector as (bands, frames), one frame for each 10 ms."""
    count = len(audio) // HOP
    if not count:
        return np.zeros((BANDS, 0), dtype=np.float32)

    # each frame has its time in the middle, so the first frames begin before the sound does
    half = FRAME // 2
    padded = np.zeros(len(audio) + FRAME, dtype=np.float32)
    sound = padded[half:-half]
    sound[:] = audio
    sound /= FULL_SCALE
    sound[1:] -= PRE_EMPHASIS * sound[:-1].copy()
    power = _power(_frames(padded)[:count] * _DETECTOR_WINDOW)
    return np.log(power @ _DETECTOR_FILTERS + DETECTOR_FLOOR).T.astype(np.float32)


def speech_features(audio: np.ndarray) -> np.ndarray:
    """Return the features of 16-bit ``audio`` for w2v-bert as (rows, ROW_SIZE), one row for each 20 ms."""
    if len(audio) < FRAME:
        return np.zeros((0, ROW_SIZE), dtype=np.float32)

    # the model learned from sound with no constant offset and with the loudest sample at full scale
    sound = audio - audio.mean(dtype=np.float64)
    sound *= FULL_SCALE / max(np.abs(sound).max(), 1e-8)
    frames = _frames(sound)
    frames = frames - frames.mean(axis=1, keepdims=True)
    # the first sample of a frame has no sample before it, so Kaldi uses the first sample itself
    frames -= PRE_EMPHASIS * np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    bands = np.log(np.maximum(_power(frames * _SPEECH_WINDOW) @ _SPEECH_FILTERS, SPEECH_FLOOR))
    variance = bands.var(axis=0, ddof=min(1, len(bands) - 1))
    bands = (bands - bands.mean(axis=0)) / np.sqrt(variance + VARIANCE_FLOOR)
    missing = -len(bands) % STACKED
    bands = np.pad(bands, ((0, missing), (0, 0)), constant_values=ROW_PADDING)
    return bands.reshape(-1, ROW_SIZE).astype(np.float32)
