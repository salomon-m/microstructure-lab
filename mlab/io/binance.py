"""Binance USD-M perpetual public historical data access (data.binance.vision).

Datasets used (all public, no API key):
  * bookTicker : every best bid/ask update (event time, ms). Available daily up to 2024-03-30.
  * aggTrades  : aggregated taker trades with aggressor flag.
  * bookDepth  : 30-second snapshots of aggregated depth in +/-1..5% bands.
  * metrics    : 5-minute open interest / long-short ratios.
  * klines     : 1-minute OHLCV (used as an independent price sanity check).

Large bookTicker archives are fetched as HTTP Range *prefixes* (first N bytes of the
zip). Because a ZIP deflate entry is a single stream, a prefix of the archive
decompresses to the first hours of the trading day. This is a deliberate bandwidth
control: the research window per day is the first N hours of the day (documented).
"""
from __future__ import annotations

import re
import struct
import time
import zlib
from pathlib import Path
from typing import Callable

import requests

from ..config import BASE_URL, RAW_DIR, SYMBOL

S3_LIST = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"

DATASET_FILES = {
    "bookTicker": "{sym}-bookTicker-{date}.zip",
    "aggTrades": "{sym}-aggTrades-{date}.zip",
    "bookDepth": "{sym}-bookDepth-{date}.zip",
    "metrics": "{sym}-metrics-{date}.zip",
    "klines_1m": "{sym}-1m-{date}.zip",
}
DATASET_SUBDIR = {
    "bookTicker": "bookTicker",
    "aggTrades": "aggTrades",
    "bookDepth": "bookDepth",
    "metrics": "metrics",
    "klines_1m": "klines/{sym}/1m",
}


def dataset_url(dataset: str, date: str, symbol: str = SYMBOL) -> str:
    sub = DATASET_SUBDIR[dataset].format(sym=symbol)
    fn = DATASET_FILES[dataset].format(sym=symbol, date=date)
    # klines include the symbol in the subdirectory already
    base = f"{BASE_URL}/{sub}" if "{sym}" in DATASET_SUBDIR[dataset] else f"{BASE_URL}/{sub}/{symbol}"
    return f"{base}/{fn}"


def remote_size(url: str, timeout: float = 30) -> int | None:
    try:
        r = requests.head(url, timeout=timeout, allow_redirects=True)
        if r.status_code == 200 and "Content-Length" in r.headers:
            return int(r.headers["Content-Length"])
    except Exception:
        pass
    return None


def download_resumable(url: str, dest: Path, max_bytes: int | None = None,
                       timeout: float = 60, max_stall: int = 6,
                       retries: int = 40,
                       progress: Callable[[int, int | None], None] | None = None) -> int:
    """Download `url` to `dest`, resuming after interruptions.

    If `max_bytes` is given only the first `max_bytes` bytes are fetched
    (HTTP Range prefix). Returns the number of bytes stored locally.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and max_bytes is not None:
        if dest.stat().st_size >= max_bytes:
            return dest.stat().st_size
    stalls = 0
    attempt = 0
    while attempt < retries:
        attempt += 1
        have = dest.stat().st_size if dest.exists() else 0
        if max_bytes is not None and have >= max_bytes:
            break
        end = (max_bytes - 1) if max_bytes is not None else ""
        headers = {"Range": f"bytes={have}-{end}"} if (have > 0 or max_bytes is not None) else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(15, timeout)) as r:
                if r.status_code == 404:
                    raise FileNotFoundError(f"not found: {url}")
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                if r.status_code == 200 and have > 0:
                    # Server ignored Range: restart
                    have = 0
                mode = "ab" if have > 0 else "wb"
                got = 0
                with open(dest, mode) as f:
                    for chunk in r.iter_content(chunk_size=1 << 18):
                        if not chunk:
                            continue
                        f.write(chunk)
                        got += len(chunk)
                        if progress:
                            progress(have + got, max_bytes)
                        if max_bytes is not None and have + got >= max_bytes:
                            break
                if max_bytes is not None and have + got >= max_bytes:
                    break
                # If no max_bytes, we are done only if the connection completed cleanly
                if max_bytes is None:
                    expected = remote_size(url)
                    if expected is None or (have + got) >= expected:
                        break
                stalls += 1
        except FileNotFoundError:
            raise
        except Exception as exc:  # noqa: BLE001
            stalls += 1
            last = exc
            if attempt % 5 == 0:
                print(f"  [download] retry {attempt} {dest.name}: {exc}", flush=True)
            time.sleep(min(2 + attempt * 0.5, 10))
            if stalls > retries:
                raise RuntimeError(f"download failed: {url}") from last
    size = dest.stat().st_size if dest.exists() else 0
    if max_bytes is not None and size > max_bytes:
        with open(dest, "r+b") as f:
            f.truncate(max_bytes)
        size = max_bytes
    return size


def extract_zip(zip_path: Path, csv_path: Path | None = None) -> Path:
    """Extract the first CSV member of a (possibly truncated prefix) zip archive.

    Handles both complete archives and byte-prefixes of archives: it locates the
    local file header and inflates the raw deflate stream, keeping all complete
    lines. Truncated trailing bytes are discarded.
    """
    if csv_path is None:
        csv_path = zip_path.with_suffix(".csv")
    if csv_path.exists() and csv_path.stat().st_size > 0:
        return csv_path
    head = zip_path.read_bytes()
    sig, _, flags, method, _, _, _, _, _, nl, el = struct.unpack("<IHHHHHIIIHH", head[:30])
    if sig != 0x04034B50:
        raise ValueError(f"{zip_path} is not a zip local file header")
    start = 30 + nl + el
    tmp = csv_path.with_suffix(".csv.tmp")
    if method == 8:
        dec = zlib.decompressobj(-15)
        with open(tmp, "wb") as out:
            mv = memoryview(head)
            for i in range(start, len(head), 1 << 22):
                block = mv[i:i + (1 << 22)]
                try:
                    out.write(dec.decompress(bytes(block)))
                except zlib.error:
                    break
                if dec.eof:
                    break
            try:
                out.write(dec.flush())
            except zlib.error:
                pass
    elif method == 0:
        tmp.write_bytes(head[start:])
    else:
        raise ValueError(f"unsupported zip method {method}")
    # drop last (possibly partial) line
    data = tmp.read_bytes()
    if data and not data.endswith(b"\n"):
        data = data[: data.rfind(b"\n") + 1]
    csv_path.write_bytes(data)
    tmp.unlink(missing_ok=True)
    return csv_path


def fetch_dataset(dataset: str, date: str, symbol: str = SYMBOL,
                  prefix_bytes: int | None = None, raw_dir: Path | None = None,
                  progress: Callable[[int, int | None], None] | None = None) -> Path:
    """Download (and extract to CSV) one daily dataset file. Returns the CSV path."""
    raw_dir = raw_dir or RAW_DIR
    sub = dataset
    work = raw_dir / "zips" / sub
    work.mkdir(parents=True, exist_ok=True)
    fn = DATASET_FILES[dataset].format(sym=symbol, date=date)
    url = dataset_url(dataset, date, symbol)
    zip_path = work / fn
    csv_path = raw_dir / "csv" / sub / fn.replace(".zip", ".csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists() and csv_path.stat().st_size > 0:
        return csv_path
    target = prefix_bytes
    if target is None:
        target = remote_size(url)
    download_resumable(url, zip_path, max_bytes=target, progress=progress)
    extract_zip(zip_path, csv_path)
    return csv_path


def list_available_dates(dataset: str, symbol: str = SYMBOL, subdir: str | None = None) -> list[str]:
    """List dates available on data.binance.vision for a dataset (paginated)."""
    if subdir is None:
        subdir = DATASET_SUBDIR[dataset].format(sym=symbol)
    prefix = f"data/futures/um/daily/{subdir}/{symbol}/"
    keys: list[str] = []
    token = None
    while True:
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        xml = requests.get(S3_LIST, params=params, timeout=30).text
        keys += re.findall(r"<Key>([^<]+)</Key>", xml)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            break
        token = m.group(1)
    dates = set()
    for k in keys:
        m = re.search(r"(\d{4}-\d{2}-\d{2})\.zip$", k)
        if m:
            dates.add(m.group(1))
    return sorted(dates)


def zip_csv_member_name(dataset: str, date: str, symbol: str = SYMBOL) -> str:
    return DATASET_FILES[dataset].format(sym=symbol, date=date).replace(".zip", ".csv")
