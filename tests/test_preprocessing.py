"""Unit tests for src/data_preprocessing.py (M3 requirement: data pre-processing test)."""
import io

import numpy as np
import pytest
from PIL import Image

from src.data_preprocessing import (
    resize_image,
    to_normalised_array,
    preprocess_image,
    image_output_shape,
)


def _make_image(w=100, h=80, color=(120, 200, 50)):
    return Image.new("RGB", (w, h), color)


def test_resize_produces_square():
    img = _make_image(100, 80)
    out = resize_image(img, 224)
    assert out.size == (224, 224)


def test_resize_rejects_bad_size():
    with pytest.raises(ValueError):
        resize_image(_make_image(), 0)


def test_to_normalised_array_shape_and_dtype():
    img = resize_image(_make_image(), 224)
    arr = to_normalised_array(img)
    assert arr.shape == (3, 224, 224)          # CHW
    assert arr.dtype == np.float32


def test_preprocess_from_bytes():
    buf = io.BytesIO()
    _make_image(64, 64).save(buf, format="JPEG")
    arr = preprocess_image(buf.getvalue(), size=224)
    assert arr.shape == (3, 224, 224)
    # Values should be roughly zero-mean after ImageNet normalisation.
    assert -5.0 < float(arr.mean()) < 5.0


def test_output_shape_helper():
    assert image_output_shape(128) == (3, 128, 128)
