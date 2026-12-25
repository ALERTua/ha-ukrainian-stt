"""
Acoustic model w2v-bert-v6: speech features in, one score for each word piece and each 40 ms out.

The CPU runs the int8 model of the author in ONNX Runtime. An NVIDIA GPU runs the full model in PyTorch.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

import numpy as np
from huggingface_hub import hf_hub_download

from .constants import MODEL_NAME, MODEL_OWNER
from .features import ROW_SIZE
from .sessions import cpu_session

LOG = logging.getLogger(__name__)
MODEL_REPO = f"{MODEL_OWNER}/{MODEL_NAME}"
# The author publishes better checkpoints in the same repository, so the server pins the files it was tested with
MODEL_REVISION = "6e4fb43bb5859b42adf4575e38cb426a9fe52226"
CPU_MODEL_FILE = "onnx/model.int8.onnx"
GPU_MODEL_FILE = "model.safetensors"
GPU_CONFIG_FILE = "config.json"
# one second of features for the test run on the GPU
TEST_ROWS = 50


def model_file(name: str) -> str:
    """Return the path of a file of the model repository. The first call downloads it."""
    return hf_hub_download(MODEL_REPO, name, revision=MODEL_REVISION)


class AcousticModel(Protocol):
    """What the worker asks of the acoustic model."""

    def scores(self, features: np.ndarray) -> np.ndarray:
        """Return the scores of ``features`` (rows, ROW_SIZE) as (frames, word pieces)."""
        ...


class CpuModel:
    """The int8 model in ONNX Runtime."""

    def __init__(self, threads: int = 0) -> None:
        self._session = cpu_session(model_file(CPU_MODEL_FILE), threads)

    def scores(self, features: np.ndarray) -> np.ndarray:
        """Return the scores of ``features`` (rows, ROW_SIZE) as (frames, word pieces)."""
        (scores,) = self._session.run(["logits"], {"input_features": features[None]})
        return np.asarray(scores)[0]


class CudaModel:
    """The full model in PyTorch on an NVIDIA GPU."""

    def __init__(self) -> None:
        # only the CUDA image has PyTorch
        import torch
        from transformers import AutoModelForCTC
        from transformers.utils import logging as transformers_logging

        if not torch.cuda.is_available():
            msg = "DEVICE=cuda, but PyTorch cannot use a GPU. Check the container GPU."
            raise RuntimeError(msg)

        transformers_logging.disable_progress_bar()
        # an older GPU only emulates bfloat16, which is slow
        self._dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float32
        model_file(GPU_CONFIG_FILE)
        folder = Path(model_file(GPU_MODEL_FILE)).parent
        model = AutoModelForCTC.from_pretrained(folder, dtype=self._dtype, local_files_only=True)
        self._torch = torch
        self._model = model.to("cuda").eval()
        # a GPU that this build of PyTorch does not support fails here and not in a request
        self.scores(np.zeros((TEST_ROWS, ROW_SIZE), dtype=np.float32))
        LOG.info("The acoustic model runs on %s with %s", torch.cuda.get_device_name(), self._dtype)

    def scores(self, features: np.ndarray) -> np.ndarray:
        """Return the scores of ``features`` (rows, ROW_SIZE) as (frames, word pieces)."""
        batch = self._torch.from_numpy(features[None]).to("cuda", self._dtype)
        with self._torch.inference_mode():
            return self._model(batch).logits[0].float().cpu().numpy()


def load_acoustic_model(device: str, threads: int) -> AcousticModel:
    """Load the acoustic model for a value of the setting DEVICE."""
    LOG.info("Loading the acoustic model %s on %s", MODEL_NAME, device)
    return CudaModel() if device == "cuda" else CpuModel(threads)
