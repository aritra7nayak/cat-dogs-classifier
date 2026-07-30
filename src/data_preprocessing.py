"""Pure data-preprocessing functions.

These are deliberately framework-light (PIL + numpy) so they are fast and easy
to unit-test. They convert a raw image into the fixed-size, normalised RGB
tensor that the model expects (224x224 by default).
"""
from __future__ import annotations

import io
from typing import Tuple

import numpy as np
from PIL import Image

# ImageNet channel statistics – standard normalisation for RGB CNNs.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_image(source) -> Image.Image:
    """Load an image from a path, bytes, or file-like object as RGB."""
    if isinstance(source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(source))
    else:
        img = Image.open(source)
    return img.convert("RGB")


def resize_image(img: Image.Image, size: int = 224) -> Image.Image:
    """Resize a PIL image to (size, size)."""
    if size <= 0:
        raise ValueError("size must be a positive integer")
    return img.resize((size, size), Image.BILINEAR)


def to_normalised_array(img: Image.Image) -> np.ndarray:
    """Convert a PIL image to a CHW float32 array scaled to [0,1] then
    normalised with ImageNet statistics.

    Returns an array of shape (3, H, W).
    """
    arr = np.asarray(img, dtype=np.float32) / 255.0          # HWC in [0,1]
    if arr.ndim == 2:                                         # grayscale safety
        arr = np.stack([arr] * 3, axis=-1)
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD               # normalise
    arr = np.transpose(arr, (2, 0, 1))                       # HWC -> CHW
    return arr.astype(np.float32)


def preprocess_image(source, size: int = 224) -> np.ndarray:
    """Full pipeline: load -> resize -> normalise. Returns (3, size, size)."""
    img = load_image(source)
    img = resize_image(img, size)
    return to_normalised_array(img)


def preprocess_batch(sources, size: int = 224) -> np.ndarray:
    """Preprocess a list of sources into a batch of shape (N, 3, size, size)."""
    return np.stack([preprocess_image(s, size) for s in sources], axis=0)


def image_output_shape(size: int = 224) -> Tuple[int, int, int]:
    """Return the expected output shape (channels, height, width)."""
    return (3, size, size)
