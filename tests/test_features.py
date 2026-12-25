import numpy as np
import pytest

from ukrainian_stt.features import BANDS, FRAME, HOP, ROW_SIZE, detector_features, speech_features

T = np.arange(8160) / 16000
# two tones, one of them rising, with a constant offset and noise
TONES = 8000 * np.sin(2 * np.pi * (200 * T + 1500 * T**2)) + 1000 * np.sin(2 * np.pi * 3100 * T)
SOUND = (TONES + 300 + np.random.default_rng(7).integers(-500, 500, len(T))).astype(np.int16)

# each 20th value of a row, from the package asr_features that prepared the training data of w2v-bert-v6
SPEECH_ROWS = {
    0: [0.6860, -0.4754, -0.6106, -0.8207, 0.9906, -0.2954, 0.1726, -1.2793],
    10: [-1.0120, 0.0648, -1.1612, -0.1753, -0.2146, -0.0279, 0.2706, -2.3384],
    # the sound has an odd number of frames, so the second half of the last row is padding
    -1: [-1.7619, -0.5441, 2.9054, -0.6658, 1.0, 1.0, 1.0, 1.0],
}
# each 10th value of a frame, from the preprocessor of NeMo that prepared the training data of the detector
DETECTOR_FRAMES = {
    0: [-7.480, -7.331, -9.235, -9.461, -9.213, -7.625, -7.162, -7.523],
    25: [-10.486, -13.378, -9.372, -9.994, -8.251, -9.066, -7.613, -7.586],
    50: [-10.407, -10.944, -11.241, -10.997, 1.456, -8.200, -7.432, -6.511],
}


def test_speech_features_equal_the_features_of_the_training():
    rows = speech_features(SOUND)
    assert (rows.shape, rows.dtype) == ((25, ROW_SIZE), np.float32)
    for row, values in SPEECH_ROWS.items():
        assert rows[row, ::20] == pytest.approx(values, abs=3e-4)


def test_detector_features_equal_the_features_of_the_training():
    frames = detector_features(SOUND)
    assert (frames.shape, frames.dtype) == ((BANDS, len(SOUND) // HOP), np.float32)
    for frame, values in DETECTOR_FRAMES.items():
        assert frames[::10, frame] == pytest.approx(values, abs=2e-3)


@pytest.mark.parametrize(
    ("samples", "rows"), [(0, 0), (FRAME - 1, 0), (FRAME, 1), (FRAME + HOP, 1), (FRAME + 2 * HOP, 2)]
)
def test_number_of_speech_rows(samples, rows):
    assert speech_features(SOUND[:samples]).shape == (rows, ROW_SIZE)


@pytest.mark.parametrize(("samples", "frames"), [(0, 0), (HOP - 1, 0), (HOP, 1), (2 * HOP, 2)])
def test_number_of_detector_frames(samples, frames):
    assert detector_features(SOUND[:samples]).shape == (BANDS, frames)


def test_silence_gives_finite_features():
    silence = np.zeros(1600, dtype=np.int16)
    assert np.isfinite(speech_features(silence)).all()
    assert np.isfinite(detector_features(silence)).all()


def test_loudness_and_offset_do_not_change_the_speech_features():
    louder = (SOUND.astype(np.int32) * 2 + 100).astype(np.int16)
    assert np.abs(speech_features(louder) - speech_features(SOUND)).max() < 1e-3
