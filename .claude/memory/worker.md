---
name: worker
description: Read this file before you change the worker process, the lock, the warm-up, the idle unload or a cancel path.
metadata:
  type: project
---

- One spawned worker process holds the voice detector, the acoustic model and the beam search with the language model. The main process never imports ONNX Runtime, PyTorch, flashctc or kenlm. A test makes sure of it.
- `Transcriber._request` holds the lock for one exchange only: one model load, the voice detection of the whole recording, or one span of speech of at most 30 s. A short voice command then gets through while a long file runs.
- The warm-up sends one `load_part` request for each model. `asyncio.Lock` wakes the waiters in order, so a request that waits goes between two loads, and it loads the missing models itself.
- `transcribe` sends `load_part` before `detect` and before the first `recognize`. Only `load_part` has no time limit, and huggingface_hub starts a stopped download from zero. If a limited command loads a model, a slow line never finishes the first download.
- Docker kills a container 10 s after the stop signal. `CLOSE_TIMEOUT_SECONDS` of the HTTP server and `STOP_TIMEOUT_SECONDS` of the worker must fit into it together. An open web page holds its connection until the first limit, and a model load holds the worker until the second one.
- A cancelled caller still waits for its reply, because the next request would read that reply from the pipe. After a second cancel, `_send` keeps the exchange in `_abandoned`. The next exchange waits until the abandoned thread ends, stops the worker, and only then opens a new pipe. If the new pipe opens first, the old thread takes the reply of the next request.
- The idle unload drops the models and keeps the process with its libraries. Check that the worker is still idle after you get the lock, because a request can end while the idle task waits.
- A worker target that a test module defines makes the spawned child import the whole test module. Put each fake worker into `tests/fake_worker.py`.
