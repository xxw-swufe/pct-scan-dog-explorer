"""Unit tests for inference backend abstraction (ONNX and RKNN)."""

import os
import numpy as np
from pathlib import Path
import pytest
from dog_vision.inference_backend import (
    BaseInferenceBackend,
    ONNXBackend,
    RKNNBackend,
    create_inference_backend,
)


def get_default_model_path() -> str:
    pkg_model = Path(__file__).resolve().parents[1] / 'models' / 'orange_box_yolov8n.onnx'
    if pkg_model.exists():
        return str(pkg_model)
    return '/home/w/dog_explorer_ws/src/dog_vision/models/orange_box_yolov8n.onnx'


def test_onnx_backend_loading():
    model_path = get_default_model_path()
    assert os.path.exists(model_path)

    backend = create_inference_backend(model_path, backend_type='onnx')
    assert backend.is_ready is True
    assert backend.input_shape == (640, 640)

    # Test dummy inference forward pass
    dummy_input = np.zeros((1, 3, 640, 640), dtype=np.float32)
    output = backend.forward(dummy_input)
    assert output is not None
    # YOLOv8 output shape is [1, 5, 8400]
    assert len(output.shape) == 3
    assert output.shape[0] == 1
    assert output.shape[1] == 5
    assert output.shape[2] == 8400


def test_rknn_backend_fallback_on_pc():
    # On board without rknnlite, RKNN should fail load gracefully or fallback cleanly
    backend = RKNNBackend('nonexistent_model.onnx')
    assert backend.load() is False
    assert backend.is_ready is False

    # Factory should fall back to ONNX
    model_path = get_default_model_path()
    auto_backend = create_inference_backend(model_path, backend_type='rknn')
    assert auto_backend.is_ready is True
    assert isinstance(auto_backend, ONNXBackend)
