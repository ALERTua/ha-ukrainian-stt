import asyncio
import contextlib
import gc
import time

import pytest

from tests import fake_worker
from tests.conftest import running
from tests.fake_worker import CRASH, FAIL, HANG, LONG_LOAD_SECONDS, SLOW, SPAN_SECONDS, sound
from ukrainian_stt import transcriber as transcriber_module
from ukrainian_stt.constants import MODEL_PARTS
from ukrainian_stt.transcriber import TranscriptionError
from ukrainian_stt.transcript import Word, to_text

# the time for a request to reach the worker; two of them end before a SLOW request does
REQUEST_PAUSE_SECONDS = fake_worker.SLOW_SECONDS / 5
CHECK_SECONDS = 0.05
LONG_IDLE_SECONDS = 100


async def text_of(transcriber, *numbers, action=fake_worker.SPEAK):
    return to_text(await transcriber.words(sound(*numbers, action=action)))


async def test_words_get_their_times_in_the_whole_recording(transcriber):
    spans = [span async for span in transcriber.transcribe(sound(5, 6))]
    assert spans == [[Word("5", 0.0, SPAN_SECONDS)], [Word("6", SPAN_SECONDS, 2 * SPAN_SECONDS)]]


async def test_sound_without_speech_has_no_words(transcriber):
    assert await transcriber.words(sound()) == []


async def test_long_recording_does_not_block_other_requests(transcriber):
    spans = transcriber.transcribe(sound(1, 2))
    try:
        await anext(spans)
        # the first recording has one more span of speech; a second request must get through
        assert await asyncio.wait_for(text_of(transcriber, 7), 10) == "7"
    finally:
        await spans.aclose()


async def test_cancelled_request_does_not_leave_its_reply_in_the_pipe(transcriber):
    await text_of(transcriber, 1)
    first = (await transcriber.status())["pid"]
    task = asyncio.create_task(text_of(transcriber, 2, action=SLOW))
    await asyncio.sleep(REQUEST_PAUSE_SECONDS)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task

    assert await text_of(transcriber, 3) == "3"
    # one cancel does not cost the loaded models
    assert (await transcriber.status())["pid"] == first


async def test_hung_worker_times_out_and_restarts(transcriber, monkeypatch):
    # the short limit covers only the hung request: neither the start of the first worker nor the start of the next one
    await text_of(transcriber, 1)
    reply_timeouts = transcriber_module.REPLY_TIMEOUT_SECONDS
    monkeypatch.setattr(transcriber_module, "REPLY_TIMEOUT_SECONDS", {"recognize": 0.3})
    with pytest.raises(TranscriptionError, match="stopped unexpectedly"):
        await text_of(transcriber, 2, action=HANG)

    monkeypatch.setattr(transcriber_module, "REPLY_TIMEOUT_SECONDS", reply_timeouts)
    assert not transcriber.worker_running
    assert await text_of(transcriber, 3) == "3"


async def test_worker_that_does_not_read_a_long_recording_is_killed(monkeypatch):
    monkeypatch.setattr(transcriber_module, "REPLY_TIMEOUT_SECONDS", {"detect": 1.0})
    async with running(fake_worker.deaf_worker) as transcriber:
        with pytest.raises(TranscriptionError, match="stopped unexpectedly"):
            # more than the pipe holds, so the send itself blocks
            await asyncio.wait_for(transcriber._request("detect", sound(*range(1000))), 15)


async def test_models_load_before_the_requests_with_a_time_limit(transcriber):
    await text_of(transcriber, 1)
    assert (await transcriber.status())["log"] == ["load_part", "detect", "load_part", "load_part", "recognize"]


async def test_status_is_busy_while_a_request_waits_for_the_lock(transcriber):
    await text_of(transcriber, 1)
    async with transcriber._lock:
        task = asyncio.create_task(text_of(transcriber, 2))
        await asyncio.sleep(0)

    # the lock is free, but the waiting request gets it next
    assert not transcriber._lock.locked()
    assert await transcriber.status() == {"worker": "busy"}
    await task


async def test_status_does_not_wait_for_a_busy_worker(transcriber):
    await text_of(transcriber, 1)
    task = asyncio.create_task(text_of(transcriber, 2, action=SLOW))
    await asyncio.sleep(REQUEST_PAUSE_SECONDS)
    assert await asyncio.wait_for(transcriber.status(), 0.2) == {"worker": "busy"}
    await task


async def test_worker_error_becomes_a_transcription_error(transcriber):
    with pytest.raises(TranscriptionError, match="bad sound"):
        await text_of(transcriber, 1, action=FAIL)

    assert await text_of(transcriber, 2) == "2"


async def test_worker_crash_starts_a_new_worker(transcriber):
    await text_of(transcriber, 1)
    first = (await transcriber.status())["pid"]
    with pytest.raises(TranscriptionError, match="stopped unexpectedly"):
        await text_of(transcriber, 2, action=CRASH)

    assert not transcriber.worker_running
    assert await text_of(transcriber, 3) == "3"
    assert (await transcriber.status())["pid"] != first


async def test_status_does_not_start_a_stopped_worker(transcriber):
    assert await transcriber.status() == {"worker": "stopped"}
    assert not transcriber.worker_running


async def test_preload_loads_each_model_with_its_own_request():
    async with running(preload=True) as transcriber:
        transcriber.start()
        await transcriber._warm_up_task
        assert (await transcriber.status())["log"] == ["load_part"] * len(MODEL_PARTS)


async def test_request_during_a_warm_up_does_not_wait_for_all_models():
    async with running(preload=True) as transcriber:
        transcriber.start()
        # the warm-up takes the lock for its first model
        await asyncio.sleep(0)
        await transcriber._request("detect", sound(1))
        await transcriber._warm_up_task
        assert (await transcriber.status())["log"] == ["load_part", "detect", "load_part", "load_part"]


async def test_second_warm_up_does_not_start_while_the_first_one_runs(transcriber):
    assert transcriber.request_warm_up() is True
    assert transcriber.request_warm_up() is False
    await transcriber._warm_up_task
    assert transcriber.request_warm_up() is True


async def test_failed_warm_up_is_logged_and_the_server_goes_on(caplog):
    async with running(fake_worker.refusing_worker) as transcriber:
        transcriber.request_warm_up()
        await transcriber._warm_up_task
        assert "Failed to load the detector model" in caplog.text
        assert transcriber.worker_running


@contextlib.asynccontextmanager
async def idle_transcriber(monkeypatch, worker_target=fake_worker.run, **overrides):
    """A started transcriber with a fast idle check."""
    monkeypatch.setattr(transcriber_module, "IDLE_CHECK_SECONDS", CHECK_SECONDS)
    async with running(worker_target, **{"unload_after_seconds": 1, **overrides}) as transcriber:
        transcriber.start()
        yield transcriber


def make_idle(transcriber):
    """Act as if the transcriber got no request for a long time."""
    transcriber._last_used -= LONG_IDLE_SECONDS


async def wait_for_unloads(transcriber, count):
    async with asyncio.timeout(10):
        while (await transcriber.status()).get("unloads") != count:
            await asyncio.sleep(CHECK_SECONDS)


async def test_idle_worker_unloads_its_models_once_and_keeps_running(monkeypatch):
    async with idle_transcriber(monkeypatch) as transcriber:
        await text_of(transcriber, 1)
        first = await transcriber.status()
        assert first["acoustic"] is True
        make_idle(transcriber)
        await wait_for_unloads(transcriber, 1)

        # more checks go by, and nothing happened since the unload
        await asyncio.sleep(CHECK_SECONDS * 6)
        after = await transcriber.status()
        assert (after["unloads"], after["acoustic"], after["pid"]) == (1, False, first["pid"])

        # a new request allows the next unload
        assert await text_of(transcriber, 2) == "2"
        make_idle(transcriber)
        await wait_for_unloads(transcriber, 2)


async def test_no_unload_while_a_request_holds_the_lock(monkeypatch):
    async with idle_transcriber(monkeypatch) as transcriber:
        await text_of(transcriber, 1)
        make_idle(transcriber)
        # the recognition holds the lock longer than one check; its end sets the time of the last request
        await text_of(transcriber, 2, action=SLOW)
        await asyncio.sleep(CHECK_SECONDS * 6)
        assert (await transcriber.status())["unloads"] == 0


async def test_failed_unload_is_not_repeated_and_does_not_stop_the_idle_timer(monkeypatch, caplog):
    async with idle_transcriber(monkeypatch, fake_worker.refusing_worker) as transcriber:
        with pytest.raises(TranscriptionError):
            await text_of(transcriber, 1)

        make_idle(transcriber)
        await wait_for_unloads(transcriber, 1)
        await asyncio.sleep(CHECK_SECONDS * 6)
        assert (await transcriber.status())["unloads"] == 1
        assert not transcriber._idle_task.done()


async def test_zero_unload_after_seconds_keeps_the_models_loaded(monkeypatch):
    async with idle_transcriber(monkeypatch, unload_after_seconds=0) as transcriber:
        await text_of(transcriber, 1)
        make_idle(transcriber)
        await asyncio.sleep(CHECK_SECONDS * 6)
        assert (await transcriber.status())["unloads"] == 0


async def test_idle_check_does_not_start_a_stopped_worker(monkeypatch):
    async with idle_transcriber(monkeypatch) as transcriber:
        make_idle(transcriber)
        await asyncio.sleep(CHECK_SECONDS * 6)
        assert not transcriber.worker_running


async def test_stop_stops_the_worker_process(transcriber):
    await text_of(transcriber, 1)
    process = transcriber._process
    await transcriber.stop()
    assert not transcriber.worker_running
    assert not process.is_alive()


async def test_stop_does_not_wait_for_a_long_model_load(loop_errors):
    async with running(fake_worker.slow_loading_worker, preload=True) as transcriber:
        transcriber.start()
        while not transcriber.worker_running:
            await asyncio.sleep(0.01)

        process = transcriber._process
        began = time.monotonic()
        await transcriber.stop()
        assert time.monotonic() - began < LONG_LOAD_SECONDS / 2
        assert not process.is_alive()
        gc.collect()
        assert loop_errors == []


@pytest.fixture
async def loop_errors():
    """Contexts that reach the exception handler of the event loop, such as "Task exception was never retrieved"."""
    loop = asyncio.get_running_loop()
    errors = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: errors.append(context))
    yield errors
    loop.set_exception_handler(previous)


async def cancel_twice(task, pause):
    await asyncio.sleep(pause)
    task.cancel()
    await asyncio.sleep(pause)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


async def test_second_cancel_of_a_hung_request_ends_its_worker(transcriber):
    await text_of(transcriber, 1)
    process = transcriber._process
    await cancel_twice(asyncio.create_task(text_of(transcriber, 1, action=HANG)), REQUEST_PAUSE_SECONDS)
    assert await asyncio.wait_for(transcriber.status(), 10) == {"worker": "stopped"}
    assert not process.is_alive()
    assert await text_of(transcriber, 2) == "2"


async def test_requests_after_a_second_cancel_get_their_own_replies(transcriber, loop_errors):
    await text_of(transcriber, 1)
    first = (await transcriber.status())["pid"]
    for _ in range(3):
        await cancel_twice(asyncio.create_task(text_of(transcriber, 1, action=SLOW)), REQUEST_PAUSE_SECONDS)
        # the thread of the cancelled request still waits for its slow reply while these requests start
        assert await asyncio.gather(text_of(transcriber, 2), text_of(transcriber, 3)) == ["2", "3"]

    assert (await transcriber.status())["pid"] != first
    gc.collect()
    assert [context["message"] for context in loop_errors] == []
