import numpy as np
import pytest

from ukrainian_stt import detector
from ukrainian_stt.detector import (
    CONTEXT_STEPS,
    LONGEST,
    PADDING,
    PIECE_STEPS,
    SHORTEST_PAUSE,
    STEP,
    SpeechDetector,
    speech_spans,
)


def speech(count, *spans):
    """Return ``count`` probabilities that are high in each span."""
    probabilities = np.zeros(count, dtype=np.float32)
    for start, end in spans:
        probabilities[start:end] = 0.9

    return probabilities


def test_silence_has_no_spans():
    assert speech_spans(speech(100)) == []
    assert speech_spans(speech(0)) == []


def test_span_gets_padding_on_both_sides_but_does_not_start_before_the_sound():
    assert speech_spans(speech(200, (50, 80))) == [(50 - PADDING, 80 + PADDING)]
    assert speech_spans(speech(200, (3, 80))) == [(0, 80 + PADDING)]


@pytest.mark.parametrize(("pause", "spans"), [(SHORTEST_PAUSE - 1, 1), (SHORTEST_PAUSE, 2)])
def test_short_pause_after_the_padding_joins_two_spans(pause, spans):
    second = 80 + 2 * PADDING + pause
    assert len(speech_spans(speech(400, (50, 80), (second, second + 50)))) == spans


def test_long_span_is_cut_at_its_quietest_place():
    probabilities = speech(2 * LONGEST, (100, 100 + LONGEST + 200))
    probabilities[700:740] = 0.4
    (first, second) = speech_spans(probabilities)
    assert first[0] == 100 - PADDING
    assert 700 < first[1] < 740
    assert second == (first[1], 100 + LONGEST + 200 + PADDING)


def test_each_part_of_very_long_speech_is_shorter_than_the_limit():
    count = 10 * LONGEST
    spans = speech_spans(np.random.default_rng(7).uniform(0.5, 1, count).astype(np.float32))
    assert all(0 < end - start < LONGEST for start, end in spans)
    # the parts follow each other, so no sound is lost
    assert [end for _, end in spans[:-1]] == [start for start, _ in spans[1:]]
    assert (spans[0][0], spans[-1][1]) == (0, count + PADDING)


def test_even_speech_of_two_hours_is_cut_into_long_parts():
    spans = speech_spans(np.full(240 * LONGEST, 0.9, dtype=np.float32))
    assert all(LONGEST / 4 < end - start < LONGEST for start, end in spans)


class LoudnessSession:
    """A stand-in for the model: the probability of a step tells if its features are loud."""

    def __init__(self):
        self.lengths = []

    def run(self, _outputs, inputs):
        features = inputs["features"][0]
        assert inputs["length"].tolist() == [features.shape[1]]
        self.lengths.append(features.shape[1])
        return [(features.max(axis=0)[::2] > 0).astype(np.float32)[None]]


@pytest.fixture
def loudness(monkeypatch):
    session = LoudnessSession()
    monkeypatch.setattr(detector, "cpu_session", lambda path, threads: session)
    monkeypatch.setattr(detector, "hf_hub_download", lambda *args, **kwargs: "model.onnx")
    return session


def tone(seconds):
    return (12000 * np.sin(2 * np.pi * 440 * np.arange(int(seconds * 16000)) / 16000)).astype(np.int16)


def test_detect_returns_samples_that_do_not_pass_the_end(loudness):
    audio = np.concatenate([np.zeros(16000, dtype=np.int16), tone(1)])
    ((start, end),) = SpeechDetector().detect(audio)
    assert start == pytest.approx(16000 - PADDING * STEP, abs=2 * STEP)
    assert end == len(audio)


@pytest.mark.parametrize("samples", [0, 1, STEP - 1, STEP, 500])
def test_detect_of_a_very_short_sound(loudness, samples):
    assert SpeechDetector().detect(np.zeros(samples, dtype=np.int16)) == []


def test_long_sound_goes_through_in_pieces_with_the_same_result(loudness, monkeypatch):
    audio = np.concatenate([tone(3), np.zeros(32000, dtype=np.int16), tone(2), np.zeros(24000, dtype=np.int16)])
    whole = SpeechDetector().probabilities(audio)
    assert len(loudness.lengths) == 1
    monkeypatch.setattr(detector, "PIECE_STEPS", 100)
    monkeypatch.setattr(detector, "CONTEXT_STEPS", 10)
    pieces = SpeechDetector().probabilities(audio)
    assert len(loudness.lengths) == 1 + 5
    assert len(pieces) == len(audio) // STEP
    assert np.array_equal(pieces, whole)


def test_pieces_are_much_longer_than_their_context():
    assert PIECE_STEPS > 5 * CONTEXT_STEPS
