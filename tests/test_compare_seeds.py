import numpy as np
import pytest

from scripts.compare_seeds import average_over_range


def test_average_over_the_fixed_loss_range():
    losses = np.array([3.0, 1.65, 1.50, 1.40])
    values = np.array([[0.0], [80.0], [90.0], [0.0]])  # a straight line in log(loss) inside the range
    assert average_over_range(losses, values)[0] == pytest.approx(85.0)


def test_a_run_that_stops_too_early_is_refused():
    with pytest.raises(ValueError):
        average_over_range(np.array([3.0, 1.55]), np.array([[90.0], [80.0]]))
