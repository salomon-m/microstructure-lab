"""Dataset manifest persisted as JSON (artifacts/data/datasets.json)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..config import ARTIFACT_DIR, ROOT

MANIFEST_PATH = ARTIFACT_DIR / "data" / "datasets.json"
QUALITY_DIR = ARTIFACT_DIR / "data"


def _read() -> list[dict[str, Any]]:
    if MANIFEST_PATH.exists():
        try:
            data = json.loads(MANIFEST_PATH.read_text())
            if isinstance(data, list):
                return data
        except Exception:  # noqa: BLE001
            pass
    return []


def list_datasets(include_synthetic: bool = True) -> list[dict[str, Any]]:
    items = _read()
    if not include_synthetic:
        items = [d for d in items if not d.get("synthetic", False)]
    return items


def upsert_dataset(entry: dict[str, Any]) -> list[dict[str, Any]]:
    items = _read()
    items = [d for d in items if d.get("id") != entry.get("id")]
    # keep real data first, sorted by start time
    items.append(entry)
    items.sort(key=lambda d: (d.get("synthetic", False), d.get("start", "")))
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(items, indent=2))
    return items


def remove_dataset(dataset_id: str) -> None:
    items = [d for d in _read() if d.get("id") != dataset_id]
    MANIFEST_PATH.write_text(json.dumps(items, indent=2))


def resolve_path(entry: dict[str, Any]) -> Path:
    p = Path(entry["path"])
    return p if p.is_absolute() else ROOT / p


def dataset_quality(date: str) -> dict[str, Any] | None:
    p = QUALITY_DIR / f"quality_{date}.json"
    if p.exists():
        return json.loads(p.read_text())
    return None
