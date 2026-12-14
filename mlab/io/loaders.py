"""Parsers for Binance USD-M public historical files."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

from ..micro.orderbook import ofi_event_deltas

BOOKTICKER_COLS = ["update_id", "best_bid_price", "best_bid_qty",
                   "best_ask_price", "best_ask_qty", "transaction_time", "event_time"]
AGGTRADE_COLS = ["agg_trade_id", "price", "quantity", "first_trade_id",
                 "last_trade_id", "transact_time", "is_buyer_maker"]
KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
              "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]
METRIC_COLS = ["create_time", "symbol", "sum_open_interest", "sum_open_interest_value",
               "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
               "count_long_short_ratio", "sum_taker_long_short_vol_ratio"]


def has_header(path: str | Path) -> bool:
    with open(path, "rb") as f:
        first = f.readline().decode("utf-8", errors="ignore")
    return any(ch.isalpha() for ch in first.split(",")[0]) or first.startswith("update_id")


def timestamp_to_seconds(ts: np.ndarray) -> tuple[np.ndarray, str]:
    """Convert exchange timestamps (s/ms/us/ns) to integer UTC seconds."""
    ts = np.asarray(ts, dtype=np.int64)
    if len(ts) == 0:
        return ts, "empty"
    v = int(np.nanmedian(np.abs(ts)))
    if v > 10**17:
        return ts // 10**9, "ns"
    if v > 10**14:
        return ts // 10**6, "us"
    if v > 10**11:
        return ts // 10**3, "ms"
    return ts, "s"


def timestamp_to_ns(ts: np.ndarray) -> np.ndarray:
    ts = np.asarray(ts, dtype=np.int64)
    if len(ts) == 0:
        return ts
    v = int(np.nanmedian(np.abs(ts)))
    if v > 10**17:
        return ts
    if v > 10**14:
        return ts * 10**3
    if v > 10**11:
        return ts * 10**6
    return ts * 10**9


def _iter_csv_batches(path: str | Path, block_size: int = 1 << 23):
    read_opts = pacsv.ReadOptions(block_size=block_size, use_threads=True)
    parse_opts = pacsv.ParseOptions(newlines_in_values=False)
    convert_opts = pacsv.ConvertOptions(strings_can_be_null=True)
    reader = pacsv.open_csv(str(path), read_options=read_opts, parse_options=parse_opts,
                            convert_options=convert_opts)
    for batch in reader:
        yield batch.to_pandas()


def datetime_to_seconds(series: pd.Series) -> np.ndarray:
    """UTC datetime series -> integer epoch seconds (pandas 3-safe)."""
    dt = pd.to_datetime(series, utc=True, errors="coerce")
    ns = dt.astype("datetime64[ns, UTC]").astype("int64")
    return (ns // 10**9).to_numpy(np.int64)


def load_bookticker_seconds(path: str | Path, block_size: int = 1 << 23,
                            gap_sec: int = 120) -> tuple[pd.DataFrame, int, dict]:
    """Aggregate top-of-book events into 1-second rows.

    Some Binance Vision bookTicker archives contain rows from disjoint time
    segments interleaved inside the compressed stream (verified directly against
    the server for the sample). We therefore sort every event by
    (transaction_time, update_id), de-duplicate update ids, split the timeline at
    gaps larger than `gap_sec`, keep the longest contiguous segment, and only
    then compute event-level OFI. This also protects chunked parsing from
    boundary errors.

    Returns (per_second_frame, n_events_used, metadata).
    """
    frames = []
    for raw in _iter_csv_batches(path, block_size=block_size):
        if raw.shape[1] < 7:
            continue
        raw = raw.iloc[:, :7]
        raw.columns = BOOKTICKER_COLS
        for c in ["best_bid_price", "best_bid_qty", "best_ask_price", "best_ask_qty"]:
            raw[c] = pd.to_numeric(raw[c], errors="coerce")
        raw["transaction_time"] = pd.to_numeric(raw["transaction_time"], errors="coerce")
        raw = raw.dropna(subset=["best_bid_price", "best_ask_price", "best_bid_qty",
                                 "best_ask_qty", "transaction_time"])
        if raw.empty:
            continue
        frames.append(pd.DataFrame({
            "update_id": pd.to_numeric(raw["update_id"], errors="coerce").to_numpy(np.int64),
            "ts_ms": raw["transaction_time"].to_numpy(np.int64),
            "bid": raw["best_bid_price"].to_numpy(float),
            "ask": raw["best_ask_price"].to_numpy(float),
            "bid_qty": raw["best_bid_qty"].to_numpy(float),
            "ask_qty": raw["best_ask_qty"].to_numpy(float),
        }))
    if not frames:
        return pd.DataFrame(), 0, {"segments": [], "discarded_events": 0}
    ev = pd.concat(frames, ignore_index=True)
    n_total = len(ev)
    ev = ev.sort_values(["ts_ms", "update_id"], kind="stable")
    ev = ev.drop_duplicates("update_id", keep="last").reset_index(drop=True)
    ev["segment"] = (ev["ts_ms"].diff() > int(gap_sec) * 1000).cumsum()
    seg_meta = []
    for seg, grp in ev.groupby("segment"):
        seg_meta.append({"start_ms": int(grp["ts_ms"].min()), "end_ms": int(grp["ts_ms"].max()),
                         "events": int(len(grp))})
    best = int(max(seg_meta, key=lambda s: s["events"])["start_ms"])
    # pick the segment id owning the largest event count
    sizes = ev.groupby("segment").size()
    best_seg = int(sizes.idxmax())
    ev = ev.loc[ev["segment"] == best_seg].reset_index(drop=True)
    meta = {"segments": seg_meta, "chosen_segment_events": int(len(ev)),
            "discarded_events": int(n_total - len(ev)),
            "n_segments": len(seg_meta), "gap_threshold_sec": int(gap_sec)}
    ts = ev["ts_ms"].to_numpy(np.int64)
    sec, _ = timestamp_to_seconds(ts)
    bid = ev["bid"].to_numpy(float)
    ask = ev["ask"].to_numpy(float)
    bq = ev["bid_qty"].to_numpy(float)
    aq = ev["ask_qty"].to_numpy(float)
    deltas = ofi_event_deltas(bid, ask, bq, aq)
    crossed = (bid >= ask).astype(np.int8)
    valid = ((bid > 0) & (ask > 0) & (bq >= 0) & (aq >= 0)).astype(np.int8)
    frame = pd.DataFrame({
        "sec": sec,
        "bid": bid, "ask": ask, "bid_qty": bq, "ask_qty": aq,
        "ofi": np.nan_to_num(deltas["ofi"]),
        "bid_added": np.nan_to_num(deltas["bid_added"]),
        "bid_removed": np.nan_to_num(deltas["bid_removed"]),
        "ask_added": np.nan_to_num(deltas["ask_added"]),
        "ask_removed": np.nan_to_num(deltas["ask_removed"]),
        "crossed": crossed, "valid": valid,
        "event_time_ns": ts * 10**6,
    })
    agg = frame.groupby("sec", sort=True).agg(
        bid=("bid", "last"), ask=("ask", "last"),
        bid_qty=("bid_qty", "last"), ask_qty=("ask_qty", "last"),
        ofi_raw=("ofi", "sum"), bid_added=("bid_added", "sum"),
        bid_removed=("bid_removed", "sum"), ask_added=("ask_added", "sum"),
        ask_removed=("ask_removed", "sum"), n_quotes=("valid", "sum"),
        n_crossed=("crossed", "sum"), last_event_ns=("event_time_ns", "last"),
    )
    agg.index.name = "sec"
    return agg, len(frame), meta


def load_agg_trades(path: str | Path) -> tuple[pd.DataFrame, int]:
    """Load taker aggTrades and aggregate into 1-second rows.

    is_buyer_maker=True means the buyer was passive -> the *seller* was the
    aggressor -> signed volume is negative.
    """
    header = has_header(path)
    df = pd.read_csv(path, header=0 if header else None, low_memory=False)
    if header:
        df = df.iloc[:, :7]
        df.columns = AGGTRADE_COLS
    else:
        df = df.iloc[:, :7]
        df.columns = AGGTRADE_COLS
    for c in ["price", "quantity"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["transact_time"] = pd.to_numeric(df["transact_time"], errors="coerce")
    df = df.dropna(subset=["price", "quantity", "transact_time"])
    df["is_buyer_maker"] = df["is_buyer_maker"].astype(str).str.lower().isin(["true", "1"])
    sec, _ = timestamp_to_seconds(df["transact_time"].to_numpy(np.int64))
    df["sec"] = sec
    df["sign"] = np.where(df["is_buyer_maker"], -1.0, 1.0)
    df["notional"] = df["price"] * df["quantity"]
    df["buy_qty"] = np.where(df["sign"] > 0, df["quantity"], 0.0)
    df["sell_qty"] = np.where(df["sign"] < 0, df["quantity"], 0.0)
    df["buy_notional"] = np.where(df["sign"] > 0, df["notional"], 0.0)
    df["sell_notional"] = np.where(df["sign"] < 0, df["notional"], 0.0)
    df["sq_qty"] = df["quantity"] ** 2
    g = df.groupby("sec", sort=True).agg(
        buy_qty=("buy_qty", "sum"), sell_qty=("sell_qty", "sum"),
        buy_notional=("buy_notional", "sum"), sell_notional=("sell_notional", "sum"),
        n_trades=("quantity", "size"), trade_qty=("quantity", "sum"),
        trade_notional=("notional", "sum"), max_trade_notional=("notional", "max"),
        sum_sq_qty=("sq_qty", "sum"), trade_low=("price", "min"), trade_high=("price", "max"),
    )
    g["trade_vwap"] = g["trade_notional"] / g["trade_qty"].replace(0, np.nan)
    g.index.name = "sec"
    return g, len(df)


def load_book_depth(path: str | Path) -> tuple[pd.DataFrame, int]:
    """Load 30s aggregated depth snapshots, pivoted to +/-1..5% bands."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(subset=["timestamp"])
    df["sec"] = datetime_to_seconds(df["timestamp"])
    df["percentage"] = pd.to_numeric(df["percentage"], errors="coerce").astype("Int64")
    df["notional"] = pd.to_numeric(df["notional"], errors="coerce")
    df["depth"] = pd.to_numeric(df["depth"], errors="coerce")
    rows = {}
    for _, r in df.iterrows():
        p = int(r["percentage"])
        key = "bid" if p < 0 else "ask"
        k = abs(p)
        rows.setdefault(r["sec"], {})[f"{key}_notional_{k}"] = float(r["notional"])
        rows[r["sec"]][f"{key}_depth_{k}"] = float(r["depth"])
    wide = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    wide.index.name = "sec"
    return wide, len(df)


def load_metrics(path: str | Path) -> tuple[pd.DataFrame, int]:
    df = pd.read_csv(path)
    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
    df = df.dropna(subset=["create_time"])
    df["sec"] = datetime_to_seconds(df["create_time"])
    out = pd.DataFrame({
        "sec": df["sec"],
        "oi_value": pd.to_numeric(df.get("sum_open_interest_value"), errors="coerce"),
        "oi_qty": pd.to_numeric(df.get("sum_open_interest"), errors="coerce"),
        "taker_ls_ratio": pd.to_numeric(df.get("sum_taker_long_short_vol_ratio"), errors="coerce"),
        "top_trader_ls_ratio": pd.to_numeric(df.get("sum_toptrader_long_short_ratio"), errors="coerce"),
    }).groupby("sec", sort=True).last()
    out.index.name = "sec"
    return out, len(df)


def load_klines(path: str | Path) -> pd.DataFrame:
    header = has_header(path)
    df = pd.read_csv(path, header=0 if header else None)
    df = df.iloc[:, :12]
    df.columns = KLINE_COLS
    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["open_time", "close"])
    sec, unit = timestamp_to_seconds(df["open_time"].to_numpy(np.int64))
    df["sec"] = sec
    return df[["sec", "open", "high", "low", "close", "volume"]]
