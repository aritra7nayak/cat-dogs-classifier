"""Inference utilities shared by the API and the tests.

Includes a small pure function (`format_prediction`) that is trivial to unit
test, plus a `Predictor` class that loads the trained model and runs end-to-end
prediction on raw image bytes.
"""
from __future__ import annotations

import json
from typing import Dict, List

import numpy as np
import torch

from src.model import build_model
from src.data_preprocessing import preprocess_image


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis."""
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return (exp / np.sum(exp, axis=-1, keepdims=True)).astype(np.float64)


def format_prediction(logits, class_names: List[str]) -> Dict:
    """Turn raw model logits into a clean prediction dict.

    This is a pure function -> unit tested in tests/test_inference.py.
    """
    logits = np.asarray(logits, dtype=np.float64).ravel()
    if logits.shape[0] != len(class_names):
        raise ValueError("logits length must match number of classes")
    probs = softmax(logits)
    idx = int(np.argmax(probs))
    return {
        "label": class_names[idx],
        "confidence": float(probs[idx]),
        "probabilities": {c: float(p) for c, p in zip(class_names, probs)},
    }


class Predictor:
    """Loads the trained model + metadata and predicts on image bytes."""

    def __init__(self, model_path: str, metadata_path: str, device: str = "cpu"):
        with open(metadata_path) as f:
            self.metadata = json.load(f)
        self.class_names: List[str] = self.metadata["class_names"]
        self.image_size: int = self.metadata.get("image_size", 224)
        self.device = torch.device(device)

        self.model = build_model(
            num_classes=len(self.class_names), image_size=self.image_size
        )
        state = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict(self, image_bytes: bytes) -> Dict:
        arr = preprocess_image(image_bytes, self.image_size)      # (3,H,W)
        tensor = torch.from_numpy(arr).unsqueeze(0).to(self.device)
        logits = self.model(tensor).cpu().numpy()
        return format_prediction(logits, self.class_names)
