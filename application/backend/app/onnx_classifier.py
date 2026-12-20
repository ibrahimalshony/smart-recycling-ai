
"""ONNX Runtime classifier candidate for Smart Recycling."""

from pathlib import Path
import hashlib
import math
import time

import numpy as np
import onnxruntime as ort

from PIL import Image


EXPECTED_CLASSES = (
    "Plastic",
    "Paper",
    "Metal",
    "Glass",
    "Organic",
)

EXPECTED_PARAMETER_COUNT = 4_013_953

MODEL_NAME = "EfficientNet-B0 Transfer V1"

EXPECTED_ONNX_FILENAME = (
    "efficientnet_b0_transfer_v1_opset18.onnx"
)

EXPECTED_EXTERNAL_DATA_FILENAME = (
    "efficientnet_b0_transfer_v1_opset18.onnx.data"
)

EXPECTED_ONNX_BYTES = 682_071

EXPECTED_ONNX_SHA256 = (
    "46a7f029bf8037f31e34483bed68919a631389d33be8df627b23bc9aa264deda"
)

EXPECTED_EXTERNAL_DATA_BYTES = 15_969_280

EXPECTED_EXTERNAL_DATA_SHA256 = (
    "7795cf7db152a3eac6a4043c1c04e65983a94b160321c140aa1ff05bff41c253"
)

INPUT_NAME = "images"
OUTPUT_NAME = "logits"

INPUT_SHAPE = (1, 3, 224, 224)
OUTPUT_SHAPE = (1, 5)

RESIZE_SHORT_EDGE = 256
CROP_SIZE = 224

IMAGENET_MEAN = np.asarray(
    [0.485, 0.456, 0.406],
    dtype=np.float32,
).reshape(1, 3, 1, 1)

IMAGENET_STD = np.asarray(
    [0.229, 0.224, 0.225],
    dtype=np.float32,
).reshape(1, 3, 1, 1)


def calculate_sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def verify_artifact(
    path: Path,
    expected_bytes: int,
    expected_sha256: str,
    label: str,
) -> str:

    if not path.is_file():
        raise FileNotFoundError(
            f"{label} not found: {path}"
        )

    actual_bytes = path.stat().st_size

    if actual_bytes != expected_bytes:
        raise RuntimeError(
            f"{label} size mismatch. "
            f"Expected {expected_bytes}, got {actual_bytes}."
        )

    actual_sha256 = calculate_sha256(path)

    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            f"{label} SHA-256 mismatch. "
            "ONNX loading was refused."
        )

    return actual_sha256


def preprocess_image(image: Image.Image) -> np.ndarray:
    """
    Reproduce the original torchvision evaluation preprocessing:

      Resize(256, BICUBIC, antialias=True)
      CenterCrop((224, 224))
      ToTensor()
      Normalize(ImageNet mean/std)

    The original classifier receives RGB PIL images from FastAPI.
    """

    if not isinstance(image, Image.Image):
        raise TypeError(
            "Input must be a PIL Image."
        )

    image = image.convert("RGB")

    original_width, original_height = image.size

    if original_width <= 0 or original_height <= 0:
        raise ValueError(
            "Input image has invalid dimensions."
        )

    # Match torchvision Resize(256) for a scalar shorter-edge size.
    if original_width <= original_height:

        resized_width = RESIZE_SHORT_EDGE

        resized_height = int(
            RESIZE_SHORT_EDGE
            * original_height
            / original_width
        )

    else:

        resized_height = RESIZE_SHORT_EDGE

        resized_width = int(
            RESIZE_SHORT_EDGE
            * original_width
            / original_height
        )

    if (
        resized_width < CROP_SIZE
        or resized_height < CROP_SIZE
    ):
        raise RuntimeError(
            "Resize produced dimensions smaller than the center crop."
        )

    resized = image.resize(
        (resized_width, resized_height),
        resample=Image.Resampling.BICUBIC,
    )

    # Match torchvision CenterCrop rounding.
    left = int(
        round(
            (resized_width - CROP_SIZE) / 2.0
        )
    )

    top = int(
        round(
            (resized_height - CROP_SIZE) / 2.0
        )
    )

    cropped = resized.crop(
        (
            left,
            top,
            left + CROP_SIZE,
            top + CROP_SIZE,
        )
    )

    # PIL uint8 HWC -> float32 HWC -> CHW.
    pixel_array = np.asarray(
        cropped,
        dtype=np.float32,
    )

    if pixel_array.shape != (224, 224, 3):
        raise RuntimeError(
            "Preprocessing returned an unexpected image shape: "
            f"{pixel_array.shape}"
        )

    tensor = pixel_array.transpose(
        (2, 0, 1)
    )

    tensor = tensor[np.newaxis, ...]

    # Match torchvision ToTensor scaling.
    tensor = tensor / np.float32(255.0)

    # Match torchvision Normalize.
    tensor = (
        tensor - IMAGENET_MEAN
    ) / IMAGENET_STD

    tensor = np.ascontiguousarray(
        tensor,
        dtype=np.float32,
    )

    if tensor.shape != INPUT_SHAPE:
        raise RuntimeError(
            f"Unexpected tensor shape: {tensor.shape}"
        )

    if not np.isfinite(tensor).all():
        raise RuntimeError(
            "Preprocessed tensor contains non-finite values."
        )

    return tensor


class ONNXWasteClassifier:
    """
    CPU-only EfficientNet-B0 classifier compatible with the existing
    FastAPI WasteClassifier-facing interface.

    The server supplies a fixed trusted ONNX path.
    HTTP requests never select model paths.
    """

    def __init__(
        self,
        onnx_path,
        expected_sha256=EXPECTED_ONNX_SHA256,
        expected_external_sha256=EXPECTED_EXTERNAL_DATA_SHA256,
    ):

        self.onnx_path = Path(onnx_path).resolve()

        if self.onnx_path.name != EXPECTED_ONNX_FILENAME:
            raise RuntimeError(
                "Unexpected ONNX filename: "
                f"{self.onnx_path.name}"
            )

        self.external_data_path = (
            self.onnx_path.parent
            / EXPECTED_EXTERNAL_DATA_FILENAME
        )

        self.device = "cpu"

        self.classes = list(EXPECTED_CLASSES)

        self.model_name = MODEL_NAME

        self.parameter_count = EXPECTED_PARAMETER_COUNT

        self.graph_sha256 = verify_artifact(
            self.onnx_path,
            EXPECTED_ONNX_BYTES,
            expected_sha256,
            "ONNX graph",
        )

        self.external_data_sha256 = verify_artifact(
            self.external_data_path,
            EXPECTED_EXTERNAL_DATA_BYTES,
            expected_external_sha256,
            "ONNX external weights",
        )

        session_options = ort.SessionOptions()

        # Keep runtime configuration deterministic and CPU-oriented.
        session_options.execution_mode = (
            ort.ExecutionMode.ORT_SEQUENTIAL
        )

        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )

        active_providers = self.session.get_providers()

        if active_providers != ["CPUExecutionProvider"]:
            raise RuntimeError(
                "ONNX Runtime did not initialize exclusively on CPU: "
                f"{active_providers}"
            )

        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()

        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError(
                "Unexpected ONNX input/output count."
            )

        if inputs[0].name != INPUT_NAME:
            raise RuntimeError(
                f"Unexpected input name: {inputs[0].name}"
            )

        if outputs[0].name != OUTPUT_NAME:
            raise RuntimeError(
                f"Unexpected output name: {outputs[0].name}"
            )

        if tuple(inputs[0].shape) != INPUT_SHAPE:
            raise RuntimeError(
                f"Unexpected ONNX input shape: {inputs[0].shape}"
            )

        if tuple(outputs[0].shape) != OUTPUT_SHAPE:
            raise RuntimeError(
                f"Unexpected ONNX output shape: {outputs[0].shape}"
            )

    @staticmethod
    def preprocess(image: Image.Image) -> np.ndarray:
        return preprocess_image(image)

    def predict(self, image: Image.Image) -> dict:
        """
        Return the original EfficientNet classifier response contract.

        Probability records are sorted by descending probability.
        """

        if not isinstance(image, Image.Image):
            raise TypeError(
                "Input must be a PIL Image."
            )

        image = image.convert("RGB")

        original_width, original_height = image.size

        start_time = time.perf_counter()

        image_tensor = preprocess_image(image)

        logits = self.session.run(
            [OUTPUT_NAME],
            {INPUT_NAME: image_tensor},
        )[0]

        logits = np.asarray(
            logits,
            dtype=np.float32,
        )

        if logits.shape != OUTPUT_SHAPE:
            raise RuntimeError(
                "Unexpected model output shape: "
                f"{logits.shape}"
            )

        if not np.isfinite(logits).all():
            raise RuntimeError(
                "Model logits contain non-finite values."
            )

        # Stable float32 softmax.
        shifted_logits = (
            logits - np.max(
                logits,
                axis=1,
                keepdims=True,
            )
        )

        exponentials = np.exp(
            shifted_logits
        )

        denominator = np.sum(
            exponentials,
            axis=1,
            keepdims=True,
            dtype=np.float32,
        )

        probabilities = (
            exponentials / denominator
        )[0]

        if not np.isfinite(probabilities).all():
            raise RuntimeError(
                "Model probabilities contain non-finite values."
            )

        probability_sum = float(
            probabilities.sum(dtype=np.float32)
        )

        if not math.isclose(
            probability_sum,
            1.0,
            rel_tol=1e-6,
            abs_tol=1e-6,
        ):
            raise RuntimeError(
                f"Invalid probability sum: {probability_sum}"
            )

        predicted_index = int(
            np.argmax(probabilities)
        )

        predicted_class = EXPECTED_CLASSES[
            predicted_index
        ]

        confidence = float(
            probabilities[predicted_index]
        )

        inference_time_ms = (
            time.perf_counter() - start_time
        ) * 1000.0

        probability_records = []

        for index, class_name in enumerate(EXPECTED_CLASSES):

            probability = float(
                probabilities[index]
            )

            probability_records.append({
                "class_name": class_name,
                "probability": probability,
                "percentage": probability * 100.0,
            })

        probability_records.sort(
            key=lambda item: item["probability"],
            reverse=True,
        )

        result = {
            "model": self.model_name,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "confidence_percent": confidence * 100.0,
            "probabilities": probability_records,
            "inference_time_ms": float(inference_time_ms),
            "image_width": int(original_width),
            "image_height": int(original_height),
            "device": self.device,
        }

        return result
