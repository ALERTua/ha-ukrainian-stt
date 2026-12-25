"""
Worker processes without models, for the tests of the transcriber and the servers.

The sound tells the fake worker what to do. Each SPAN samples are one span of speech: the first sample is an action,
and the second one is the number that the worker returns as the word.
"""

import os
import time

import numpy as np

from ukrainian_stt.constants import MODEL_PARTS, SAMPLE_RATE

SPAN = 1600
SPAN_SECONDS = SPAN / SAMPLE_RATE
SPEAK, CRASH, SLOW, HANG, FAIL = range(5)
# a SLOW request must outlast two pauses of a test, so a test can cancel it twice while the worker still runs it
SLOW_SECONDS = 0.25
LOAD_SECONDS = 0.1
LONG_LOAD_SECONDS = 30


def sound(*numbers, action=SPEAK):
    """Return the sound of one span of speech for each number."""
    spans = np.zeros((len(numbers), SPAN), dtype=np.int16)
    spans[:, 0] = action
    spans[:, 1] = numbers
    return spans.reshape(-1)


def recognize(audio):
    action, number = audio[:2].tolist()
    if action == CRASH:
        os._exit(1)

    if action == SLOW:
        time.sleep(SLOW_SECONDS)

    if action == HANG:
        time.sleep(30)

    if action == FAIL:
        return ("error", "ValueError: bad sound")

    return ("ok", [(str(number), 0.0, len(audio) / SAMPLE_RATE)])


def run(conn, settings):
    loaded = set()
    unloads = 0
    log = []
    while True:
        try:
            command, *args = conn.recv()
        except EOFError:
            return

        if command == "exit":
            return

        if command != "status":
            log.append(command)

        state = {"acoustic": "acoustic" in loaded, "pid": os.getpid(), "unloads": unloads, "log": log}
        if command == "status":
            result = ("ok", state)
        elif command == "detect":
            (audio,) = args
            result = ("ok", [(start, start + SPAN) for start in range(0, len(audio), SPAN)])
        elif command == "recognize":
            loaded |= {"acoustic", "language"}
            result = recognize(*args)
        elif command == "load_part" and args[0] in MODEL_PARTS:
            if args[0] not in loaded:
                time.sleep(LOAD_SECONDS)

            loaded.add(args[0])
            result = ("ok", {**state, "acoustic": "acoustic" in loaded})
        elif command == "unload":
            loaded.clear()
            unloads += 1
            result = ("ok", {**state, "acoustic": False, "unloads": unloads})
        else:
            result = ("error", f"unknown command {command} {args}")

        conn.send(result)


def slow_loading_worker(conn, settings):
    """A fake worker whose model load does not end in the time of a test, as a download on a slow line."""
    conn.recv()
    time.sleep(LONG_LOAD_SECONDS)


def deaf_worker(conn, settings):
    """A fake worker that never reads its pipe."""
    time.sleep(LONG_LOAD_SECONDS)


def refusing_worker(conn, settings):
    """A fake worker that answers each command except ``status`` with an error, as a worker whose model cannot load."""
    unloads = 0
    while True:
        try:
            command, *_args = conn.recv()
        except EOFError:
            return

        if command == "exit":
            return

        unloads += command == "unload"
        conn.send(("ok", {"unloads": unloads}) if command == "status" else ("error", f"RuntimeError: no {command}"))
