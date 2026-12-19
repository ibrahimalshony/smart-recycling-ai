from pathlib import Path
from collections.abc import Mapping
import hashlib
import time

import torch
from torch import nn
from PIL import Image
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode


EXPECTED_CLASSES = (
    "Plastic",
    "Paper",
    "Metal",
    "Glass",
    "Organic",
)

EXPECTED_CLASS_TO_IDX = {
    name: index
    for index, name in enumerate(EXPECTED_CLASSES)
}

EXPECTED_CHECKPOINT_SHA256 = (
    "f193db25e039aeb4ed3513c63caeede41bf9a4daf577776f07d5722bdb99ee83"
)

EXPECTED_PARAMETER_COUNT = 4_013_953

MODEL_NAME = "EfficientNet-B0 Transfer V1"


def calculate_sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def build_inference_transform():
    """
    Reproduce the frozen EfficientNet-B0 evaluation preprocessing.
    """
    return transforms.Compose([
        transforms.Resize(
            256,
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        ),
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


class EfficientNetWasteClassifier:
    """
    Server-side CPU classifier for the frozen Smart Recycling candidate.

    checkpoint_path must be supplied by trusted server-side application
    configuration. It must never be accepted from an HTTP request.
    """

    def __init__(
        self,
        checkpoint_path,
        expected_sha256=EXPECTED_CHECKPOINT_SHA256,
    ):
        self.device = torch.device("cpu")
        self.checkpoint_path = Path(checkpoint_path).resolve()
        self.classes = list(EXPECTED_CLASSES)
        self.idx_to_class = {
            index: name
            for index, name in enumerate(EXPECTED_CLASSES)
        }
        self.model_name = MODEL_NAME

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"EfficientNet checkpoint not found: "
                f"{self.checkpoint_path}"
            )

        # Verify the fixed server-side artifact before deserialization.
        actual_sha256 = calculate_sha256(self.checkpoint_path)

        if actual_sha256 != expected_sha256:
            raise RuntimeError(
                "EfficientNet checkpoint SHA-256 mismatch. "
                "Model loading was refused."
            )

        self.checkpoint_sha256 = actual_sha256

        # Restricted checkpoint loading.
        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        if not isinstance(checkpoint, Mapping):
            raise TypeError(
                "Checkpoint root must be a mapping."
            )

        # Verify the checkpoint's embedded class contract.
        checkpoint_class_mapping = checkpoint.get("class_to_idx")

        if checkpoint_class_mapping != EXPECTED_CLASS_TO_IDX:
            raise RuntimeError(
                "Checkpoint class mapping does not match "
                "the canonical five-class mapping."
            )

        if "model_state_dict" not in checkpoint:
            raise KeyError(
                "Required checkpoint wrapper "
                "'model_state_dict' is missing."
            )

        state_dict = checkpoint["model_state_dict"]

        if not isinstance(state_dict, Mapping):
            raise TypeError(
                "Checkpoint model_state_dict must be a mapping."
            )

        if not all(
            torch.is_tensor(value)
            for value in state_dict.values()
        ):
            raise TypeError(
                "Checkpoint state dictionary contains "
                "non-tensor values."
            )

        # Reconstruct the documented architecture.
        self.model = models.efficientnet_b0(
            weights=None
        )

        classifier_input = self.model.classifier[1].in_features

        if classifier_input != 1280:
            raise RuntimeError(
                f"Unexpected EfficientNet classifier width: "
                f"{classifier_input}"
            )

        self.model.classifier[1] = nn.Linear(
            classifier_input,
            len(EXPECTED_CLASSES),
        )

        self.parameter_count = sum(
            parameter.numel()
            for parameter in self.model.parameters()
        )

        if self.parameter_count != EXPECTED_PARAMETER_COUNT:
            raise RuntimeError(
                "Unexpected EfficientNet parameter count: "
                f"{self.parameter_count}"
            )

        # Strict loading: no missing or unexpected parameter keys.
        load_result = self.model.load_state_dict(
            state_dict,
            strict=True,
        )

        if load_result.missing_keys:
            raise RuntimeError(
                f"Missing checkpoint keys: "
                f"{load_result.missing_keys}"
            )

        if load_result.unexpected_keys:
            raise RuntimeError(
                f"Unexpected checkpoint keys: "
                f"{load_result.unexpected_keys}"
            )

        self.model.to(self.device)
        self.model.eval()

        self.transform = build_inference_transform()

        # Discard the deserialized checkpoint objects after loading.
        del state_dict
        del checkpoint

    def predict(self, image: Image.Image) -> dict:
        """
        Return a prediction compatible with the existing FastAPI
        and SQLite prediction-record requirements.
        """
        if not isinstance(image, Image.Image):
            raise TypeError(
                "Input must be a PIL Image."
            )

        image = image.convert("RGB")

        original_width, original_height = image.size

        start_time = time.perf_counter()

        image_tensor = self.transform(image).unsqueeze(0)

        if tuple(image_tensor.shape) != (1, 3, 224, 224):
            raise RuntimeError(
                "Preprocessing produced an unexpected tensor shape: "
                f"{tuple(image_tensor.shape)}"
            )

        if not torch.isfinite(image_tensor).all():
            raise RuntimeError(
                "Preprocessed image contains non-finite values."
            )

        image_tensor = image_tensor.to(self.device)

        with torch.inference_mode():
            logits = self.model(image_tensor)

            if tuple(logits.shape) != (1, 5):
                raise RuntimeError(
                    f"Unexpected model output shape: "
                    f"{tuple(logits.shape)}"
                )

            if not torch.isfinite(logits).all():
                raise RuntimeError(
                    "Model logits contain non-finite values."
                )

            probabilities_tensor = torch.softmax(
                logits,
                dim=1,
            )[0]

            if not torch.isfinite(probabilities_tensor).all():
                raise RuntimeError(
                    "Model probabilities contain non-finite values."
                )

            predicted_index = int(
                torch.argmax(probabilities_tensor).item()
            )

        inference_time_ms = (
            time.perf_counter() - start_time
        ) * 1000.0

        predicted_class = self.idx_to_class[predicted_index]

        confidence = float(
            probabilities_tensor[predicted_index].item()
        )

        probability_records = []

        for index, class_name in enumerate(EXPECTED_CLASSES):
            probability = float(
                probabilities_tensor[index].item()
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

        return {
            "model": self.model_name,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "confidence_percent": confidence * 100.0,
            "probabilities": probability_records,
            "inference_time_ms": float(inference_time_ms),
            "image_width": int(original_width),
            "image_height": int(original_height),
            "device": str(self.device),
        }
