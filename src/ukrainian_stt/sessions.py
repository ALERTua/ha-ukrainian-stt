"""ONNX Runtime sessions on the CPU."""

from __future__ import annotations

import onnxruntime as ort


def cpu_session(path: str, threads: int) -> ort.InferenceSession:
    """Open the model file ``path``. 0 threads means one for each core."""
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = threads
    # the arena keeps the buffers of the longest request
    options.enable_cpu_mem_arena = False
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
