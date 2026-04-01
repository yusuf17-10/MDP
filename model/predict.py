from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img

log = logging.getLogger(__name__)

# ===============================
# PATHS / CONSTANTS
# ===============================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(__file__).resolve().parent

MODEL_PATH = MODEL_DIR / "crop_model.keras"
CLASS_INDICES_PATH = MODEL_DIR / "class_indices.json"

IMG_HEIGHT = 224
IMG_WIDTH = 224

# Must match the preprocessing applied during training:
#   rescale=1/127.5 then subtract 1  →  pixel in [-1, 1]
_RESCALE = 1.0 / 127.5
_OFFSET = -1.0


# ===============================
# TYPES
# ===============================


@dataclass(frozen=True)
class Prediction:
    """Single-class prediction result."""
    label: str
    confidence: float          # [0, 1]
    confidence_pct: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "confidence_pct", f"{self.confidence * 100:.2f}%")

    def __str__(self) -> str:
        return f"{self.label} ({self.confidence_pct})"


@dataclass(frozen=True)
class TopKPredictions:
    """Top-k prediction results for a single image."""
    best: Prediction
    top_k: List[Prediction]    # ordered highest → lowest confidence

    def __str__(self) -> str:
        lines = ["Top predictions:"]
        for i, p in enumerate(self.top_k, 1):
            lines.append(f"  {i}. {p}")
        return "\n".join(lines)


# ===============================
# EXCEPTIONS
# ===============================


class ModelNotLoadedError(RuntimeError):
    """Raised when inference is attempted before the model is initialised."""


# ===============================
# PREDICTOR
# ===============================


class CropDiseasePredictor:
    """Loads a trained Keras model and runs single-image inference.

    Parameters
    ----------
    model_path:
        Path to the ``.keras`` model file. Defaults to ``MODEL_PATH``.
    class_indices_path:
        Path to the ``class_indices.json`` file produced during training.
        Defaults to ``CLASS_INDICES_PATH``.
    """

    def __init__(
        self,
        model_path: Path | None = None,
        class_indices_path: Path | None = None,
    ) -> None:
        self.model_path = Path(model_path or MODEL_PATH)
        self.class_indices_path = Path(class_indices_path or CLASS_INDICES_PATH)

        self.model: tf.keras.Model | None = None
        self.idx_to_class: Dict[int, str] | None = None
        self.num_classes: int = 0

        self._load()

    # ── Private helpers ───────────────────────────────────────────────────────

    def _load(self) -> None:
        for path in (self.model_path, self.class_indices_path):
            if not path.exists():
                raise FileNotFoundError(f"Required file not found: {path}")

        self.model = load_model(self.model_path)
        log.info("Model loaded from %s", self.model_path)

        with self.class_indices_path.open("r", encoding="utf-8") as f:
            class_indices: Dict[str, int] = json.load(f)

        # Invert: {class_name: index}  →  {index: class_name}
        self.idx_to_class = {int(v): k for k, v in class_indices.items()}
        self.num_classes = len(self.idx_to_class)
        log.info("Loaded %d classes.", self.num_classes)

    def _preprocess(self, image_path: Path) -> np.ndarray:
        """Load, resize, normalise and batch a single image.

        Returns an array of shape ``(1, IMG_HEIGHT, IMG_WIDTH, 3)``
        with pixel values in ``[-1, 1]`` — matching training preprocessing.
        """
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        img = load_img(image_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
        arr = img_to_array(img)                # (H, W, 3), float32, [0, 255]
        arr = arr * _RESCALE + _OFFSET         # → [-1, 1]
        return np.expand_dims(arr, axis=0)     # → (1, H, W, 3)

    def _probs_to_predictions(self, probs: np.ndarray, top_k: int) -> List[Prediction]:
        """Convert a probability vector to a list of ``Prediction`` objects."""
        k = min(top_k, self.num_classes)
        top_indices = np.argsort(probs)[::-1][:k]
        return [
            Prediction(
                label=self.idx_to_class.get(int(idx), "unknown"),
                confidence=float(probs[idx]),
            )
            for idx in top_indices
        ]

    # ── Public API ────────────────────────────────────────────────────────────

    def predict(self, image_path: str | Path, top_k: int = 3) -> TopKPredictions:
        """Return the top-*k* predictions for *image_path*.

        Parameters
        ----------
        image_path:
            Path to the image file (JPG or PNG).
        top_k:
            Number of top predictions to return (default 3).

        Returns
        -------
        TopKPredictions
            A dataclass containing ``best`` (highest-confidence prediction)
            and ``top_k`` (list ordered by descending confidence).
        """
        if self.model is None or self.idx_to_class is None:
            raise ModelNotLoadedError("Model is not loaded. Check __init__.")

        img_batch = self._preprocess(Path(image_path))
        probs: np.ndarray = self.model.predict(img_batch, verbose=0)[0]

        predictions = self._probs_to_predictions(probs, top_k)
        return TopKPredictions(best=predictions[0], top_k=predictions)

    def predict_label(self, image_path: str | Path) -> Tuple[str, float]:
        """Convenience wrapper — returns ``(label, confidence)`` for the top class.

        Matches the old ``predict_image`` interface for backwards compatibility.
        """
        result = self.predict(image_path, top_k=1)
        return result.best.label, result.best.confidence


# ── Module-level helpers ───────────────────────────────────────────────────────

def load_default_predictor() -> CropDiseasePredictor:
    """Return a predictor using the default model and class-index paths."""
    return CropDiseasePredictor()


def try_load_default_predictor() -> tuple[Optional[CropDiseasePredictor], Optional[str]]:
    """Load the default model, or return ``(None, user-facing message)``."""
    try:
        return CropDiseasePredictor(), None
    except FileNotFoundError as exc:
        log.warning("Model files missing: %s", exc)
        return None, (
            "Trained model not found. Add model/crop_model.keras and model/class_indices.json, "
            "or run: python -m model.train"
        )
    except Exception:
        log.exception("Failed to load model")
        return None, "The model could not be loaded. Check the server logs for details."


# ── CLI entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Predict crop disease from an image.")
    parser.add_argument("image_path", type=str, help="Path to leaf image (JPG/PNG).")
    parser.add_argument(
        "--top-k", type=int, default=3, dest="top_k",
        help="Number of top predictions to display (default: 3).",
    )
    args = parser.parse_args()

    predictor = load_default_predictor()
    result = predictor.predict(args.image_path, top_k=args.top_k)
    print(result)
