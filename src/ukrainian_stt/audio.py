"""Read the sound of a file in any format that FFmpeg knows, also from a video. PyAV brings its own FFmpeg."""

from __future__ import annotations

import io
import logging

import av
import numpy as np

from .constants import SAMPLE_RATE

LOG = logging.getLogger(__name__)


class UnreadableAudioError(ValueError):
    """The file has no sound that the server can read."""


def _samples(resampler: av.AudioResampler | None, frame: av.AudioFrame | None) -> list[np.ndarray]:
    """Return the converted samples of ``frame``, or the last samples of ``resampler`` when there is no frame."""
    return [part.to_ndarray()[0] for part in resampler.resample(frame)] if resampler else []


def decode(data: bytes) -> np.ndarray:
    """Return the first audio stream of the file ``data`` as 16-bit mono samples at SAMPLE_RATE."""
    resampler = None
    resampler_format = None
    parts: list[np.ndarray] = []
    broken = 0
    try:
        with av.open(io.BytesIO(data), mode="r") as container:
            if not container.streams.audio:
                msg = "The file has no sound."
                raise UnreadableAudioError(msg)

            for packet in container.demux(audio=0):
                try:
                    frames = packet.decode()
                except av.InvalidDataError:
                    # one broken packet must not lose the rest of the recording
                    broken += 1
                    continue

                for frame in frames:
                    # the sound of a joined file can change its format, and a resampler takes only one format
                    frame_format = (frame.format.name, frame.layout.name, frame.sample_rate)
                    if frame_format != resampler_format:
                        parts += _samples(resampler, None)
                        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
                        resampler_format = frame_format

                    # the samples follow each other, and a wrong time in the file must not stop the resampler
                    frame.pts = None
                    parts += _samples(resampler, frame)

        parts += _samples(resampler, None)
    except av.FFmpegError as e:
        msg = f"The server cannot read the file as sound: {e.strerror}."
        raise UnreadableAudioError(msg) from e

    if broken:
        LOG.warning("The file has %d broken packet(s), and their sound is missing", broken)

    if broken and not parts:
        msg = "The server cannot read the file as sound: each packet is broken."
        raise UnreadableAudioError(msg)

    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)
