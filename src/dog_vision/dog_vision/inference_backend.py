"""Abstract inference backend interface supporting ONNX Runtime and RKNN Runtime (RK3588)."""

from abc import ABC, abstractmethod
import logging
import os
from typing import Any, List, Optional, Tuple
import numpy as np


logger = logging.getLogger('dog_vision.inference')


class BaseInferenceBackend(ABC):
    """Abstract base class for vision model inference backends."""

    def __init__(self, model_path: str):
        self.model_path = model_path
        self.is_ready = False
        self.input_shape: Tuple[int, int] = (640, 640)

    @abstractmethod
    def load(self) -> bool:
        """Load and initialize model runtime. Returns True if successful."""
        pass

    @abstractmethod
    def forward(self, input_tensor: np.ndarray) -> Optional[np.ndarray]:
        """Execute forward pass.

        Args:
            input_tensor: Preprocessed image tensor [1, 3, H, W] float32 in [0, 1].

        Returns:
            Output tensor [1, 5, 8400] or None on failure.
        """
        pass


class ONNXBackend(BaseInferenceBackend):
    """CPU/GPU execution using ONNX Runtime (Standard PC and container baseline)."""

    def __init__(self, model_path: str):
        super().__init__(model_path)
        self.session = None
        self.input_name = None
        self.output_name = None

    def load(self) -> bool:
        if not os.path.exists(self.model_path):
            logger.error(f"[ONNXBackend] Model file not found: {self.model_path}")
            return False

        try:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            self.session = ort.InferenceSession(
                self.model_path, opts, providers=['CPUExecutionProvider']
            )
            self.input_name = self.session.get_inputs()[0].name
            shape = self.session.get_inputs()[0].shape
            if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
                self.input_shape = (shape[2], shape[3])
            self.output_name = self.session.get_outputs()[0].name
            self.is_ready = True
            logger.info(f"[ONNXBackend] Loaded {self.model_path} successfully. Input shape: {self.input_shape}")
            return True
        except Exception as e:
            logger.error(f"[ONNXBackend] Failed to initialize onnxruntime: {e}")
            self.is_ready = False
            return False

    def forward(self, input_tensor: np.ndarray) -> Optional[np.ndarray]:
        if not self.is_ready or self.session is None:
            return None
        try:
            outputs = self.session.run([self.output_name], {self.input_name: input_tensor})
            return outputs[0]
        except Exception as e:
            logger.error(f"[ONNXBackend] Forward execution error: {e}")
            return None


class RKNNBackend(BaseInferenceBackend):
    """NPU acceleration for Rockchip RK3588/RK3588S using RKNNLite2 / RKNN."""

    def __init__(self, model_path: str):
        super().__init__(model_path)
        self.rknn = None
        self.target_platform = 'rk3588'

    def load(self) -> bool:
        """Attempt to load RKNN model onto RK3588 NPU."""
        # Check model file extension
        if not self.model_path.endswith('.rknn'):
            rknn_candidate = os.path.splitext(self.model_path)[0] + '.rknn'
            if os.path.exists(rknn_candidate):
                self.model_path = rknn_candidate

        if not os.path.exists(self.model_path):
            logger.warning(
                f"[RKNNBackend] RKNN model file not found: {self.model_path}. "
                "RKNN model must be converted using rknn-toolkit2 on PC before deployment."
            )
            return False

        try:
            # On target ARM64 board, rknnlite is typically used
            from rknnlite.api import RKNNLite
            self.rknn = RKNNLite()
            ret = self.rknn.load_rknn(self.model_path)
            if ret != 0:
                logger.error(f"[RKNNBackend] Failed to load RKNN model: {ret}")
                return False
            # Init runtime with NPU core mask (RK3588 has 3 NPU cores, 0=auto/core0)
            ret = self.rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO)
            if ret != 0:
                logger.error(f"[RKNNBackend] Failed to init RKNN runtime: {ret}")
                return False
            self.is_ready = True
            logger.info(f"[RKNNBackend] RK3588 NPU runtime initialized with {self.model_path}")
            return True
        except ImportError:
            logger.warning("[RKNNBackend] rknnlite module not available in this environment. Falling back to ONNX.")
            return False
        except Exception as e:
            logger.error(f"[RKNNBackend] Error initializing RKNN runtime: {e}")
            return False

    def forward(self, input_tensor: np.ndarray) -> Optional[np.ndarray]:
        if not self.is_ready or self.rknn is None:
            return None
        try:
            # RKNN expects uint8 or float32 NHWC depending on model quantization
            # If input is NCHW float32, transpose to NHWC if needed
            nhwc = np.transpose(input_tensor, (0, 2, 3, 1))
            outputs = self.rknn.inference(inputs=[nhwc])
            if outputs and len(outputs) > 0:
                return outputs[0]
            return None
        except Exception as e:
            logger.error(f"[RKNNBackend] RKNN forward execution error: {e}")
            return None


def create_inference_backend(model_path: str, backend_type: str = 'onnx') -> BaseInferenceBackend:
    """Factory creating appropriate inference backend with automatic fallback."""
    if backend_type.lower() == 'rknn':
        rknn_backend = RKNNBackend(model_path)
        if rknn_backend.load():
            return rknn_backend
        logger.warning("[create_inference_backend] RKNN backend unavailable; attempting ONNX fallback.")

    onnx_backend = ONNXBackend(model_path)
    onnx_backend.load()
    return onnx_backend
