"""Unit tests for src/inference.py (M3 requirement: model utility/inference test)."""
import numpy as np
import pytest

from src.inference import softmax, format_prediction


def test_softmax_sums_to_one():
    out = softmax(np.array([2.0, 1.0, 0.1]))
    assert np.isclose(out.sum(), 1.0)
    assert np.all(out >= 0)


def test_softmax_is_stable_for_large_values():
    # Should not overflow.
    out = softmax(np.array([1000.0, 1000.0]))
    assert np.allclose(out, [0.5, 0.5])


def test_format_prediction_picks_argmax():
    result = format_prediction([3.0, 0.5], ["cat", "dog"])
    assert result["label"] == "cat"
    assert 0.0 <= result["confidence"] <= 1.0
    assert set(result["probabilities"].keys()) == {"cat", "dog"}
    # Probabilities sum to 1.
    assert np.isclose(sum(result["probabilities"].values()), 1.0)


def test_format_prediction_dog_wins():
    result = format_prediction([0.1, 5.0], ["cat", "dog"])
    assert result["label"] == "dog"
    assert result["probabilities"]["dog"] > result["probabilities"]["cat"]


def test_format_prediction_rejects_mismatched_length():
    with pytest.raises(ValueError):
        format_prediction([1.0, 2.0, 3.0], ["cat", "dog"])
