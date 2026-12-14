"""Central configuration for MICROSTRUCTURE LAB."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DATA_DIR = ROOT / "data" / "processed"
ARTIFACT_DIR = ROOT / "artifacts"
EXP_DIR = ARTIFACT_DIR / "experiments"
MODEL_DIR = ARTIFACT_DIR / "models"
FIG_DIR = ARTIFACT_DIR / "figures"
REPORT_DIR = ROOT / "reports"
CONFIG_DIR = ROOT / "configs"

BASE_URL = "https://data.binance.vision/data/futures/um/daily"
SYMBOL = "BTCUSDT"

# ---------------------------------------------------------------------------
# Research design defaults (all configurable via configs/default.yaml)
# ---------------------------------------------------------------------------

@dataclass
class FeeConfig:
    maker_fee_bps: float = 2.0      # Binance USD-M VIP0 maker: 0.020%
    taker_fee_bps: float = 5.0      # Binance USD-M VIP0 taker: 0.050%
    funding_rate_8h_bps: float = 1.0  # baseline funding 0.010% / 8h


@dataclass
class ExecutionConfig:
    latency_sec: float = 1.0        # signal at t -> fill at t + latency (bars are 1s)
    extra_slippage_bps: float = 0.0
    impact_coef: float = 0.5        # bps of impact per sqrt(participation)
    order_notional_usd: float = 100_000.0
    allow_short: bool = True
    entry_threshold_bps: float = 0.0
    fee: FeeConfig = field(default_factory=FeeConfig)


@dataclass
class LabConfig:
    symbol: str = SYMBOL
    bar_sec: int = 1
    horizons_sec: list[int] = field(default_factory=lambda: [1, 5, 30, 60])
    primary_horizon_sec: int = 5
    embargo_sec: int = 60
    train_frac: float = 0.65
    val_frac: float = 0.15
    test_frac: float = 0.20
    bootstrap_reps: int = 500
    block_len_sec: int = 60
    rng_seed: int = 20240102
    n_walk_forward_folds: int = 5
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path | None = None) -> LabConfig:
    """Load YAML config overrides on top of defaults."""
    cfg = LabConfig()
    if path is None:
        path = CONFIG_DIR / "default.yaml"
    path = Path(path)
    if path.exists():
        raw = yaml.safe_load(path.read_text()) or {}
        fee = raw.pop("fees", None)
        exe = raw.pop("execution", None)
        for k, v in raw.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        if fee:
            for k, v in fee.items():
                if hasattr(cfg.execution.fee, k):
                    setattr(cfg.execution.fee, k, float(v))
        if exe:
            for k, v in exe.items():
                if hasattr(cfg.execution, k):
                    setattr(cfg.execution, k, v)
    return cfg


def ensure_dirs() -> None:
    for d in (RAW_DIR, DATA_DIR, ARTIFACT_DIR, EXP_DIR, MODEL_DIR, FIG_DIR,
              REPORT_DIR, CONFIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
