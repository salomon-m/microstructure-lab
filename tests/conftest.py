"""Shared fixtures for MICROSTRUCTURE LAB tests (all synthetic, no network)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mlab.synthetic import simulate_bars  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_bars() -> pd.DataFrame:
    """A labelled synthetic 1s panel with a known OFI -> return relation."""
    return simulate_bars(n=2500, alpha_bps=0.6, seed=7).reset_index(drop=True)


@pytest.fixture(scope="session")
def synthetic_null() -> pd.DataFrame:
    """A labelled synthetic random-walk panel with no OFI -> return relation."""
    return simulate_bars(n=2500, alpha_bps=0.0, seed=11).reset_index(drop=True)


@pytest.fixture()
def tiny_bars() -> pd.DataFrame:
    return simulate_bars(n=400, alpha_bps=0.4, seed=3).reset_index(drop=True)


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(12345)
