"""Parsers and time handling for Binance public archives."""
from __future__ import annotations

import numpy as np
import pandas as pd

from mlab.io.loaders import (BOOKTICKER_COLS, datetime_to_seconds, has_header,
                             load_agg_trades, load_book_depth, load_bookticker_seconds,
                             timestamp_to_seconds)


def test_timestamp_units():
    base_ms = 1_700_000_000_000
    for arr, unit in [(np.array([1_700_000_000]), "s"),
                      (np.array([base_ms]), "ms"),
                      (np.array([base_ms * 1000]), "us"),
                      (np.array([base_ms * 1_000_000]), "ns")]:
        sec, got = timestamp_to_seconds(arr)
        assert got == unit
        assert int(sec[0]) == 1_700_000_000


def test_datetime_to_seconds_is_timezone_safe():
    s = pd.Series(pd.to_datetime(["2024-01-02T00:00:00Z", "2024-01-02T00:05:00Z"]))
    assert list(datetime_to_seconds(s)) == [1704153600, 1704153900]


def test_agg_trades_aggressor_sign_and_aggregation(tmp_path):
    p = tmp_path / "agg.csv"
    # agg_id, price, qty, first_id, last_id, time_ms, is_buyer_maker
    rows = [
        [1, 100.0, 2.0, 1, 2, 1_700_000_000_500, "False"],   # taker buy
        [2, 100.0, 1.0, 3, 3, 1_700_000_000_700, "True"],    # taker sell
        [3, 101.0, 3.0, 4, 4, 1_700_000_001_100, "False"],   # next second buy
    ]
    pd.DataFrame(rows).to_csv(p, index=False, header=False)
    assert not has_header(p)
    g, n = load_agg_trades(p)
    assert n == 3
    assert int(g.index[0]) == 1_700_000_000
    r0 = g.iloc[0]
    assert np.isclose(r0["buy_qty"], 2.0) and np.isclose(r0["sell_qty"], 1.0)
    assert np.isclose(r0["trade_qty"], 3.0)
    assert np.isclose(r0["trade_vwap"], (200.0 + 100.0) / 3.0)
    assert int(r0["n_trades"]) == 2
    r1 = g.iloc[1]
    assert np.isclose(r1["buy_qty"], 3.0) and np.isclose(r1["sell_qty"], 0.0)


def test_bookticker_segment_selection_and_ofi(tmp_path):
    p = tmp_path / "bt.csv"
    base = 1_700_000_000_000
    rows = []
    # Long early segment: 6 events, bid rises at the last event.
    for i in range(6):
        rows.append([100 + i, 100.0 + (0.1 if i == 5 else 0.0),
                     7.0 if i == 5 else 2.0, 101.0, 3.5, base + i * 200, base + i * 200])
    # Short late segment: 2 events, separated by hours.
    rows.append([200, 110.0, 1.0, 111.0, 1.0, base + 20_000_000, base + 20_000_000])
    rows.append([201, 110.0, 1.0, 111.0, 1.0, base + 20_000_500, base + 20_000_500])
    df = pd.DataFrame(rows, columns=BOOKTICKER_COLS)
    df.to_csv(p, index=False)
    agg, n_used, meta = load_bookticker_seconds(p, gap_sec=120)
    assert meta["n_segments"] == 2
    assert meta["discarded_events"] == 2
    assert n_used == 6
    assert int(agg.index.min()) == 1_700_000_000
    # The last event raises the bid with new size 7.0; the ask is unchanged.
    assert np.isclose(agg["ofi_raw"].sum(), 7.0)


def test_book_depth_pivot(tmp_path):
    p = tmp_path / "depth.csv"
    ts = "2024-01-02 00:00:00"
    rows = [
        [ts, -1, 10.0, 1000.0], [ts, 1, 12.0, 1200.0],
        [ts, -2, 20.0, 2000.0], [ts, 2, 25.0, 2500.0],
    ]
    pd.DataFrame(rows, columns=["timestamp", "percentage", "depth", "notional"]).to_csv(p, index=False)
    wide, n = load_book_depth(p)
    assert n == 4
    r = wide.iloc[0]
    assert np.isclose(r["bid_notional_1"], 1000.0)
    assert np.isclose(r["ask_notional_1"], 1200.0)
    assert np.isclose(r["bid_depth_2"], 20.0)
