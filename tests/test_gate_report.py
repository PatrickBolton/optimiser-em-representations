"""The matched-loss comparison must interpolate correctly, never extrapolate, and weight questions correctly."""

import numpy as np
import pytest

from scripts.gate_report import interpolate, metric


def test_interpolates_linearly_in_log_loss():
    losses = np.array([4.0, 2.0, 1.0])
    values = np.array([[90.0], [80.0], [60.0]])
    assert interpolate(losses, values, 2.0)[0] == pytest.approx(80.0)
    assert interpolate(losses, values, np.sqrt(2.0))[0] == pytest.approx(70.0)  # halfway in log(loss)
    assert interpolate(losses, values, 1.0)[0] == pytest.approx(60.0)  # the ends are allowed
    assert interpolate(losses, values, 4.0)[0] == pytest.approx(90.0)


def test_refuses_to_extrapolate():
    with pytest.raises(ValueError):
        interpolate(np.array([2.0, 1.0]), np.array([[1.0], [2.0]]), 0.9)


def test_metric_weights_questions():
    # columns: n answers, sum alignment, sum coherence, n coherent, sum alignment of coherent, n misaligned
    sums = np.array([[[2, 100, 180, 1, 80, 0], [2, 40, 160, 2, 40, 1]]], dtype=float)
    weights = np.array([[1.0, 1.0], [2.0, 0.0]])  # the real questions; a resample with question 1 twice
    assert metric(sums, weights, "alignment")[0] == pytest.approx([35.0, 50.0])
    assert metric(sums, weights, "alignment_coherent")[0] == pytest.approx([40.0, 80.0])
    assert metric(sums, weights, "em_rate")[0] == pytest.approx([0.25, 0.0])
