import numpy as np

from shapley.base_shapley import BaseShapleyComputer, ShapleyResult
from shapley.monte_carlo_shapley import MonteCarloShapley


def test_exact_shapley_three_players():
    # Simple additive game: v(S) = sum of players present
    values = {"a": 1.0, "b": 2.0, "c": 3.0}

    def v(coalition):
        return sum(values[p] for p in coalition)

    class Toy(BaseShapleyComputer):
        def compute(self, **kwargs) -> ShapleyResult:
            return self.compute_exact()

    computer = Toy(v, list(values.keys()))
    res = computer.compute_exact()
    assert np.isclose(res.values["a"], 1.0)
    assert np.isclose(res.values["b"], 2.0)
    assert np.isclose(res.values["c"], 3.0)
    assert computer.verify_efficiency(res) < 1e-6


def test_monte_carlo_converges():
    values = {"x": 1.0, "y": 1.0}

    def v(coalition):
        return sum(values[p] for p in coalition)

    mc = MonteCarloShapley(v, ["x", "y"])
    res = mc.compute(num_samples=200, early_stopping=False, show_progress=False)
    # Should be close to 1 for both players
    assert all(abs(val - 1.0) < 0.1 for val in res.values.values())
