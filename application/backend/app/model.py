
import json
import time

from pathlib import Path

import torch
import torch.nn as nn

from PIL import Image
from torchvision import transforms


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

CHECKPOINT_PATH = (
    PROJECT_ROOT / "models" /
    "selected_validation_candidate_v2.pt"
)

CLASS_MAPPING_PATH = (
    PROJECT_ROOT / "models" /
    "class_mapping.json"
)

EXPECTED_CLASSES = [
    "Plastic",
    "Paper",
    "Metal",
    "Glass",
    "Organic"
]


# ============================================================
# 2. ORIGINAL CNN ARCHITECTURE
# Must remain identical to the trained V2 model
# ============================================================

class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(p=0.10)
        )

    def forward(self, x):

        return self.block(x)


class SmartRecyclingCNN(nn.Module):

    def __init__(self, num_classes=5):

        super().__init__()

        self.block1 = ConvBlock(3, 32)
        self.block2 = ConvBlock(32, 64)
        self.block3 = ConvBlock(64, 128)
        self.block4 = ConvBlock(128, 256)

        self.global_pool = nn.AdaptiveAvgPool2d(
            (1, 1)
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(256, 128),

            nn.ReLU(inplace=True),

            nn.Dropout(p=0.40),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        x = self.global_pool(x)

        x = self.classifier(x)

        return x


# ============================================================
# 3. CLASSIFIER SERVICE
# Loads V2 once and reuses it for all API requests
# ============================================================

class WasteClassifier:

    def __init__(self):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        if not CHECKPOINT_PATH.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {CHECKPOINT_PATH}"
            )

        if not CLASS_MAPPING_PATH.exists():
            raise FileNotFoundError(
                f"Class mapping not found: {CLASS_MAPPING_PATH}"
            )

        # ----------------------------------------------------
        # Load class mapping
        # ----------------------------------------------------
        with open(CLASS_MAPPING_PATH, "r") as f:

            mapping = json.load(f)

        self.idx_to_class = {
            int(k): v
            for k, v in mapping["idx_to_class"].items()
        }

        self.classes = [
            self.idx_to_class[i]
            for i in range(5)
        ]

        if self.classes != EXPECTED_CLASSES:

            raise ValueError(
                "The checkpoint class mapping "
                "does not match the expected order."
            )

        # ----------------------------------------------------
        # Reconstruct exact CNN
        # ----------------------------------------------------
        self.model = SmartRecyclingCNN(
            num_classes=5
        )

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=self.device,
            weights_only=False
        )

        load_result = self.model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        if load_result.missing_keys:
            raise RuntimeError(
                f"Missing model keys: {load_result.missing_keys}"
            )

        if load_result.unexpected_keys:
            raise RuntimeError(
                "Unexpected model keys: "
                f"{load_result.unexpected_keys}"
            )

        self.model = self.model.to(self.device)
        self.model.eval()

        self.parameter_count = sum(
            p.numel()
            for p in self.model.parameters()
        )

        if self.parameter_count != 1_206_757:
            raise RuntimeError(
                "Unexpected CNN parameter count."
            )

        # ----------------------------------------------------
        # Original V2 inference preprocessing
        # ----------------------------------------------------
        self.transform = transforms.Compose([

            transforms.Resize((224, 224)),

            transforms.ToTensor()
        ])

    # ========================================================
    # 4. PREDICTION METHOD
    # ========================================================

    def predict(self, image: Image.Image):

        if not isinstance(image, Image.Image):
            raise TypeError(
                "Input must be a PIL Image."
            )

        image = image.convert("RGB")

        original_width, original_height = image.size

        start_time = time.perf_counter()

        image_tensor = self.transform(
            image
        ).unsqueeze(0).to(self.device)

        with torch.inference_mode():

            logits = self.model(image_tensor)

            probabilities = torch.softmax(
                logits,
                dim=1
            )[0]

            predicted_index = int(
                torch.argmax(probabilities).item()
            )

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        inference_time_ms = (
            time.perf_counter() - start_time
        ) * 1000

        predicted_class = self.idx_to_class[
            predicted_index
        ]

        confidence = float(
            probabilities[predicted_index].item()
        )

        probability_records = []

        for index in range(5):

            class_name = self.idx_to_class[index]

            probability = float(
                probabilities[index].item()
            )

            probability_records.append({

                "class_name": class_name,

                "probability": probability,

                "percentage": probability * 100
            })

        # Sort for easier frontend presentation
        probability_records.sort(
            key=lambda item: item["probability"],
            reverse=True
        )

        return {

            "model": "CNN Augmentation V2",

            "predicted_class": predicted_class,

            "confidence": confidence,

            "confidence_percent": confidence * 100,

            "probabilities": probability_records,

            "inference_time_ms": inference_time_ms,

            "image_width": original_width,

            "image_height": original_height,

            "device": str(self.device)
        }
