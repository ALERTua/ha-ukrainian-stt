import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tests.conftest import make_settings
from ukrainian_stt import acoustic, detector, memory, sessions, worker
from ukrainian_stt.constants import MODEL_PARTS, SAMPLE_RATE
from ukrainian_stt.features import ROW_SIZE


@pytest.fixture
def models(monkeypatch):
    """The list of the models that the worker built. Each model is a stand-in."""
    built = []

    def speech_detector(threads):
        built.append(("detector", threads))
        return SimpleNamespace(detect=lambda audio: [(0, len(audio))])

    def acoustic_model(device, threads):
        built.append(("acoustic", device, threads))
        return SimpleNamespace(scores=lambda features: np.zeros((len(features) // 2, 3), dtype=np.float32))

    class Language:
        @staticmethod
        def load():
            built.append(("language",))
            return SimpleNamespace(decode=lambda scores: [("Так.", 0, 1), ("Ні.", len(scores) - 1, len(scores))])

    monkeypatch.setattr(worker, "SpeechDetector", speech_detector)
    monkeypatch.setattr(worker, "load_acoustic_model", acoustic_model)
    monkeypatch.setattr(worker, "WordDecoder", Language)
    return built


def loaded(status):
    return [part for part in MODEL_PARTS if status[part]]


@pytest.mark.parametrize("name", MODEL_PARTS)
def test_load_part_loads_only_the_named_model(models, name):
    assert loaded(worker.Worker(make_settings()).handle(("load_part", name))) == [name]
    assert [model[0] for model in models] == [name]


def test_load_part_and_an_unknown_command_are_refused(models):
    w = worker.Worker(make_settings())
    with pytest.raises(ValueError, match="Unknown model 'settings'"):
        w.handle(("load_part", "settings"))

    with pytest.raises(ValueError, match="Unknown worker command 'sing'"):
        w.handle(("sing",))


def test_models_get_the_device_and_the_threads_of_the_settings(models):
    w = worker.Worker(make_settings(device="cuda", threads=3))
    w.handle(("detect", np.zeros(10, dtype=np.int16)))
    w.handle(("load_part", "acoustic"))
    assert models == [("detector", 3), ("acoustic", "cuda", 3)]


def test_words_have_their_times_in_seconds(models, monkeypatch):
    freed = []
    monkeypatch.setattr(worker, "release_free_memory", lambda: freed.append(1))
    w = worker.Worker(make_settings())
    words = w.handle(("recognize", np.ones(2 * SAMPLE_RATE, dtype=np.int16)))
    (first, second) = words
    assert first[:2] == ("Так.", 0)
    assert second[0] == "Ні."
    assert second[2] == pytest.approx(2)
    assert freed


def test_sound_shorter_than_a_frame_has_no_words_and_loads_no_model(models):
    assert worker.Worker(make_settings()).recognize(np.ones(399, dtype=np.int16)) == []
    assert models == []


def test_unload_drops_the_models_and_the_next_request_loads_them_again(models, monkeypatch):
    emptied = []
    torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: emptied.append(1)))
    monkeypatch.setitem(sys.modules, "torch", torch)
    w = worker.Worker(make_settings())
    for part in MODEL_PARTS:
        status = w.handle(("load_part", part))

    assert loaded(status) == list(MODEL_PARTS)
    assert loaded(w.handle(("unload",))) == []
    assert emptied == [1]
    w.handle(("recognize", np.ones(SAMPLE_RATE, dtype=np.int16)))
    assert loaded(w.handle(("status",))) == ["acoustic", "language"]


def test_model_loading_restores_the_run_threshold_after_an_error(monkeypatch):
    seen = []
    monkeypatch.setattr(memory, "set_mmap_threshold", seen.append)
    with pytest.raises(RuntimeError), memory.model_loading():
        raise RuntimeError

    assert seen == [memory.LOAD_MMAP_THRESHOLD, memory.RUN_MMAP_THRESHOLD]


def test_models_come_from_the_tested_revisions(monkeypatch):
    asked = []
    monkeypatch.setattr(acoustic, "hf_hub_download", lambda *args, **kwargs: asked.append((args, kwargs)))
    monkeypatch.setattr(detector, "hf_hub_download", lambda *args, **kwargs: asked.append((args, kwargs)))
    monkeypatch.setattr(detector, "cpu_session", lambda path, threads: None)
    acoustic.model_file("a.txt")
    detector.SpeechDetector()
    assert asked == [
        ((acoustic.MODEL_REPO, "a.txt"), {"revision": acoustic.MODEL_REVISION}),
        ((detector.DETECTOR_REPO, detector.DETECTOR_FILE), {"revision": detector.DETECTOR_REVISION}),
    ]


def test_session_gets_the_threads_and_no_memory_arena(monkeypatch):
    opened = []
    monkeypatch.setattr(sessions.ort, "InferenceSession", lambda path, options, providers: opened.append(options))
    sessions.cpu_session("model.onnx", 3)
    assert (opened[0].intra_op_num_threads, opened[0].enable_cpu_mem_arena) == (3, False)


def test_cpu_model_gives_the_scores_of_one_recording(monkeypatch):
    def run(outputs, inputs):
        assert outputs == ["logits"]
        assert inputs["input_features"].shape == (1, 8, ROW_SIZE)
        return [np.ones((1, 4, 5), dtype=np.float32)]

    opened = []
    monkeypatch.setattr(acoustic, "model_file", lambda name: name)
    monkeypatch.setattr(acoustic, "cpu_session", lambda *args: opened.append(args) or SimpleNamespace(run=run))
    model = acoustic.load_acoustic_model("cpu", 2)
    assert opened == [(acoustic.CPU_MODEL_FILE, 2)]
    assert model.scores(np.zeros((8, ROW_SIZE), dtype=np.float32)).shape == (4, 5)
