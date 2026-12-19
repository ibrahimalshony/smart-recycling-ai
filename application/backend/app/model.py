"""Vercel-compatible adapter for the approved EfficientNet-B0 candidate."""

from pathlib import Path

from .efficientnet_classifier import EfficientNetWasteClassifier


# application/backend/app/model.py
# parents[3] resolves to the repository root.
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]

CHECKPOINT_PATH = (
    REPOSITORY_ROOT
    / "models"
    / "efficientnet_b0_transfer_v1"
    / "releases"
    / "efficientnet_b0_candidate_20261218T052108Z"
    / "stage2_best_macro_f1.pt"
)

EXPECTED_CHECKPOINT_SHA256 = (
    "f193db25e039aeb4ed3513c63caeede41bf9a4daf577776f07d5722bdb99ee83"
)


class WasteClassifier(EfficientNetWasteClassifier):
    """Preserve the existing FastAPI WasteClassifier interface."""

    def __init__(self):
        super().__init__(
            checkpoint_path=CHECKPOINT_PATH,
            expected_sha256=EXPECTED_CHECKPOINT_SHA256,
        )
