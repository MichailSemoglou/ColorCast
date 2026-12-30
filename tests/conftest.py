"""Shared pytest configuration for the test suite."""

import random

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def seed_legacy_random_state():
    """Seed module-level random state before each test.

    Tests that use ``numpy.random.default_rng`` or Hypothesis manage their
    own generators. This fixture only makes any remaining callers of the
    legacy global ``random`` and ``numpy.random`` state reproducible.
    """
    random.seed(20260726)
    np.random.seed(20260726)
