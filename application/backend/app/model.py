
"""ONNX-backed WasteClassifier wrapper for FastAPI integration testing."""

from pathlib import Path

from .onnx_classifier import (
    ONNXWasteClassifier,
    EXPECTED_ONNX_SHA256,
    EXPECTED_EXTERNAL_DATA_SHA256,
)

# candidate_project/application/backend/app/model.py
# parents[3] resolves to candidate_project.
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]

ONNX_MODEL_PATH = (
    REPOSITORY_ROOT
    / "models"
    / "efficientnet_b0_transfer_v1_opset18.onnx"
)


class WasteClassifier(ONNXWasteClassifier):
    """Preserve the existing FastAPI WasteClassifier interface."""

    def __init__(self):
        super().__init__(
            onnx_path=ONNX_MODEL_PATH,
            expected_sha256=EXPECTED_ONNX_SHA256,
            expected_external_sha256=EXPECTED_EXTERNAL_DATA_SHA256,
        )
