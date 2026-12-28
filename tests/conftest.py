import numpy as np
import pytest


@pytest.fixture
def daily_prices():
    """Eight weeks of half-hourly prices with a clean daily cycle: cheap at night, dear at dusk."""
    rng = np.random.default_rng(0)
    t = np.arange(48 * 56)
    return 60 + 40 * np.sin(2 * np.pi * t / 48 - 2.0) + rng.normal(0, 4, len(t))
