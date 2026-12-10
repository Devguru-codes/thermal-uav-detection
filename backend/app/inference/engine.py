"""The detector: one ONNX Runtime session on the provider chosen in .env (cpu, cuda or tensorrt)."""

from __future__ import annotations

import ast
import hashlib
import logging
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

from ..config import Settings
from .processing import LetterboxMeta, postprocess, preprocess
from .types import Detection

log = logging.getLogger(__name__)

ORT_NAMES = {"tensorrt": "TensorrtExecutionProvider", "cuda": "CUDAExecutionProvider", "cpu": "CPUExecutionProvider"}
CHAIN = ["tensorrt", "cuda", "cpu"]  # fallback order


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _prepare_gpu_libraries(trt_lib_dir: Path | None) -> None:
    """Make CUDA/cuDNN (from pip packages or torch) and TensorRT DLLs findable before the session is created."""
    import onnxruntime as ort

    dirs = [trt_lib_dir] if trt_lib_dir else []
    try:
        import tensorrt_libs  # pip install tensorrt

        dirs.append(Path(tensorrt_libs.__file__).parent)
    except ImportError:
        pass
    for d in dirs:
        if d and d.is_dir():
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(d))
            os.environ["PATH"] = f"{d}{os.pathsep}{os.environ.get('PATH', '')}"
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception as e:  # noqa: BLE001 - the session creation below reports the real failure
            log.debug("preload_dlls: %s", e)


class Detector:
    def __init__(self, model_path: Path, classes: list[str], input_size: int, provider: str = "cpu",
                 precision: str = "fp32", trt_cache_dir: Path | None = None, trt_workspace_mb: int = 1024,
                 trt_lib_dir: Path | None = None, cpu_threads: int = 0, fallback: bool = False,
                 nms_iou: float = 0.7, max_det: int = 300):
        import onnxruntime as ort

        if not model_path.is_file():
            raise FileNotFoundError(f"MODEL_PATH {model_path} does not exist (see models/README.md to download it)")
        if provider not in ORT_NAMES:
            raise ValueError(f"unknown provider {provider!r}")
        self.model_path, self.input_size, self.nms_iou, self.max_det = model_path, input_size, nms_iou, max_det
        self.requested_provider = provider
        self.metrics = None  # set by the app: records inference time
        self._lock = threading.Lock()
        if provider != "cpu":
            _prepare_gpu_libraries(trt_lib_dir)

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if cpu_threads:
            so.intra_op_num_threads = cpu_threads
        so.log_severity_level = 3

        tried = CHAIN[CHAIN.index(provider):] if fallback else [provider]
        errors: list[str] = []
        self.session = None
        for p in tried:
            try:
                sess = ort.InferenceSession(str(model_path), sess_options=so,
                                            providers=self._providers(p, precision, trt_cache_dir, trt_workspace_mb))
            except Exception as e:  # noqa: BLE001
                errors.append(f"{p}: {e}")
                continue
            if sess.get_providers()[0] == ORT_NAMES[p]:  # ORT silently drops providers it cannot load
                self.session, self.provider_in_use = sess, p
                break
            errors.append(f"{p}: ONNX Runtime could not load {ORT_NAMES[p]} (got {sess.get_providers()})")
        if self.session is None:
            hint = "" if fallback else " Set PROVIDER_FALLBACK=true to fall back to the next provider."
            raise RuntimeError("could not start the model on " + "; ".join(errors) + hint)
        if self.provider_in_use != provider:
            log.warning("provider %s unavailable, fell back to %s: %s", provider, self.provider_in_use, errors)
        self.precision = precision if self.provider_in_use == "tensorrt" else "fp32"
        if precision == "fp16" and self.precision == "fp32":
            log.warning("PRECISION=fp16 applies to tensorrt only; running %s in fp32", self.provider_in_use)

        inp = self.session.get_inputs()[0]
        self._input_name = inp.name
        self._input_dtype = np.float16 if "float16" in inp.type else np.float32
        shape = inp.shape
        if isinstance(shape[2], int) and shape[2] != input_size:
            raise ValueError(f"model input is {shape[2]} px but MODEL_INPUT_SIZE={input_size}")
        meta = self.session.get_modelmeta().custom_metadata_map
        names = ast.literal_eval(meta["names"]) if "names" in meta else None
        if names is not None and [names[i] for i in sorted(names)] != list(classes):
            raise ValueError(f"MODEL_CLASSES {classes} do not match the model's classes {names}")
        self.classes = list(classes)
        self.sha256 = _sha256(model_path)
        self.warmup_ms: float | None = None
        log.info("model %s on %s (%s), sha256 %s", model_path.name, self.provider_in_use, self.precision,
                 self.sha256[:12])

    @staticmethod
    def _providers(p: str, precision: str, cache: Path | None, workspace_mb: int) -> list:
        if p == "cpu":
            return ["CPUExecutionProvider"]
        if p == "cuda":
            return [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]
        opts = {"trt_fp16_enable": precision == "fp16", "trt_max_workspace_size": workspace_mb << 20}
        if cache:
            cache.mkdir(parents=True, exist_ok=True)
            opts |= {"trt_engine_cache_enable": True, "trt_engine_cache_path": str(cache),
                     "trt_timing_cache_enable": True, "trt_timing_cache_path": str(cache)}
        # CUDA runs any node TensorRT cannot take
        return [("TensorrtExecutionProvider", opts), "CUDAExecutionProvider", "CPUExecutionProvider"]

    @classmethod
    def from_settings(cls, s: Settings) -> Detector:
        return cls(s.model_path, s.model_classes, s.model_input_size, s.provider, s.precision, s.trt_cache_dir,
                   s.trt_workspace_mb, s.trt_lib_dir, s.cpu_threads, s.provider_fallback, s.nms_iou, s.max_det)

    def warmup(self, runs: int) -> float:
        """Dummy forward passes (the first TensorRT run builds or loads the engine). Returns total ms."""
        t = time.perf_counter()
        x = np.zeros((1, 3, self.input_size, self.input_size), self._input_dtype)
        for _ in range(runs):
            with self._lock:
                self.session.run(None, {self._input_name: x})
        self.warmup_ms = round((time.perf_counter() - t) * 1000, 1)
        return self.warmup_ms

    def detect(self, frame: np.ndarray, conf: float, classes: set[int] | None = None) -> tuple[list[Detection], float]:
        """Boxes on one frame (uint8/uint16, grey or BGR) and the forward-pass time in ms. Thread-safe."""
        return self.infer(self.prepare(frame), conf, classes)

    def prepare(self, frame: np.ndarray) -> tuple[np.ndarray, LetterboxMeta]:
        """CPU pre-processing only, so a video reader thread can run it while the GPU works on the previous frame."""
        return preprocess(frame, self.input_size, self._input_dtype)

    def infer(self, prepared: tuple[np.ndarray, LetterboxMeta], conf: float,
              classes: set[int] | None = None) -> tuple[list[Detection], float]:
        """Forward pass and post-processing of a prepare() result. Thread-safe."""
        x, meta = prepared
        with self._lock:
            t = time.perf_counter()
            out = self.session.run(None, {self._input_name: x})[0]
            ms = (time.perf_counter() - t) * 1000
        if self.metrics is not None:
            self.metrics.inference.add(ms)
        return postprocess(out.astype(np.float32, copy=False), meta, conf, self.nms_iou, self.max_det, classes), ms

    def gpu_memory_mb(self) -> float | None:
        """Device-wide used memory via torch if it is already loaded (it is, for the tracker); None on CPU."""
        torch = sys.modules.get("torch")
        if self.provider_in_use == "cpu" or torch is None or not torch.cuda.is_available():
            return None
        free, total = torch.cuda.mem_get_info()
        return round((total - free) / 2**20, 1)
