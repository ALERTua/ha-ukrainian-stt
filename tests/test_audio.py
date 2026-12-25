import io

import av
import numpy as np
import pytest

from ukrainian_stt.audio import UnreadableAudioError, decode

RATE = 16000


def tone(seconds=1.0, rate=RATE, amplitude=12000):
    return (amplitude * np.sin(2 * np.pi * 440 * np.arange(int(seconds * rate)) / rate)).astype(np.int16)


def encode(samples, container, codec, rate=RATE, layout="mono"):
    """Make a sound file with PyAV. ``samples`` has one row for each channel."""
    file = io.BytesIO()
    with av.open(file, mode="w", format=container) as out:
        stream = out.add_stream(codec, rate=rate, layout=layout)
        frame = av.AudioFrame.from_ndarray(samples.T.reshape(1, -1).copy(), format="s16", layout=layout)
        frame.rate = rate
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            out.mux(packet)

    return file.getvalue()


def loudest_frequency(samples):
    return np.fft.rfftfreq(len(samples), 1 / RATE)[np.abs(np.fft.rfft(samples)).argmax()]


def test_wav_at_the_rate_of_the_model_comes_back_unchanged():
    samples = tone()
    assert np.array_equal(decode(encode(samples[None], "wav", "pcm_s16le")), samples)


@pytest.mark.parametrize(
    ("container", "codec", "rate"),
    [
        ("wav", "pcm_s16le", 44100),
        ("mp3", "libmp3lame", 44100),
        ("ogg", "libopus", 48000),
        ("flac", "flac", 8000),
        ("mp4", "aac", 48000),
        ("webm", "libopus", 48000),
    ],
)
def test_each_format_gives_mono_sound_at_the_rate_of_the_model(container, codec, rate):
    samples = decode(encode(np.stack([tone(rate=rate)] * 2), container, codec, rate=rate, layout="stereo"))
    assert samples.dtype == np.int16
    # an encoder adds a short silence at the ends
    assert len(samples) == pytest.approx(RATE, abs=0.1 * RATE)
    assert loudest_frequency(samples) == pytest.approx(440, abs=2)
    assert np.abs(samples).max() == pytest.approx(12000, rel=0.1)


def test_stereo_is_mixed_to_mono():
    left = tone()
    samples = decode(encode(np.stack([left, np.zeros_like(left)]), "wav", "pcm_s16le", layout="stereo"))
    assert np.abs(samples).max() == pytest.approx(6000, abs=2)


@pytest.mark.parametrize(("rate", "layout"), [(22050, "mono"), (44100, "stereo")])
def test_joined_file_that_changes_its_format_gives_all_of_its_sound(rate, layout):
    first = encode(tone(2, rate=44100)[None], "mp3", "libmp3lame", rate=44100)
    channels = 2 if layout == "stereo" else 1
    second = encode(np.stack([tone(2, rate=rate)] * channels), "mp3", "libmp3lame", rate=rate, layout=layout)
    samples = decode(first + second)
    assert len(samples) == pytest.approx(4 * RATE, abs=0.3 * RATE)
    assert loudest_frequency(samples[-RATE:]) == pytest.approx(440, abs=2)


def test_broken_part_of_a_file_does_not_lose_the_rest():
    whole = bytearray(encode(tone(6)[None], "flac", "flac"))
    middle = len(whole) // 2
    whole[middle : middle + 2000] = np.random.default_rng(3).bytes(2000)
    assert len(decode(bytes(whole))) > 4 * RATE


def test_cut_file_gives_the_sound_before_the_cut():
    whole = encode(tone(4)[None], "mp3", "libmp3lame")
    assert len(decode(whole[: len(whole) // 2])) == pytest.approx(2 * RATE, abs=0.2 * RATE)


@pytest.mark.parametrize("data", [b"", b"no sound", b"\x00" * 5000], ids=["empty", "text", "zeros"])
def test_file_without_sound_is_refused(data):
    with pytest.raises(UnreadableAudioError):
        decode(data)


def test_video_without_sound_is_refused():
    file = io.BytesIO()
    with av.open(file, mode="w", format="mp4") as out:
        stream = out.add_stream("mpeg4", rate=10)
        stream.codec_context.width = stream.codec_context.height = 64
        frame = av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), dtype=np.uint8), format="rgb24")
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            out.mux(packet)

    with pytest.raises(UnreadableAudioError, match="no sound"):
        decode(file.getvalue())
