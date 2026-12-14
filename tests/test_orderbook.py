"""Order-book identities and OFI sign conventions."""
from __future__ import annotations

import numpy as np
import pytest

from mlab.micro.orderbook import (L2OrderBook, depth_band_imbalance, microprice,
                                  multi_level_depth_imbalance, ofi_event_deltas,
                                  order_book_imbalance, relative_spread_bps,
                                  trade_flow_imbalance)


def test_mid_spread_microprice_identities():
    bid, ask, bq, aq = 100.0, 100.2, 3.0, 1.0
    assert np.isclose(microprice(bid, ask, bq, aq), (bid * aq + ask * bq) / (bq + aq))
    assert np.isclose(relative_spread_bps(bid, ask), (ask - bid) / 100.1 * 1e4)


def test_queue_imbalance_bounds_and_sign():
    assert np.isclose(order_book_imbalance(3.0, 1.0), 0.5)
    assert np.isclose(order_book_imbalance(0.0, 0.0), 0.0)
    assert np.isclose(trade_flow_imbalance(4.0, 1.0), 0.6)
    assert np.isclose(depth_band_imbalance(18.0, 10.0), 8.0 / 28.0)


def test_multi_level_imbalance_weights():
    v = multi_level_depth_imbalance([5.0, 5.0], [5.0, 5.0])
    assert np.isclose(v, 0.0)
    vw = multi_level_depth_imbalance([5.0, 0.0], [0.0, 5.0], weights=[1.0, 0.5])
    assert vw > 0


def test_ofi_bid_improvement_is_positive():
    out = ofi_event_deltas([100.0, 101.0], [101.0, 102.0], [10.0, 5.0], [10.0, 6.0])
    # bid up adds the new bid size; ask up adds the old ask size
    assert np.isclose(out["ofi"][1], 5.0 + 10.0)
    assert np.isnan(out["ofi"][0])


def test_ofi_size_changes_when_prices_unchanged():
    out = ofi_event_deltas([100.0, 100.0], [101.0, 101.0], [10.0, 7.0], [10.0, 8.0])
    # (7-10) - (8-10) = -1
    assert np.isclose(out["ofi"][1], -1.0)


def test_ofi_initial_previous_state():
    out = ofi_event_deltas([100.0], [101.0], [2.0], [3.0],
                           prev_bid=99.0, prev_ask=102.0, prev_bid_size=1.0,
                           prev_ask_size=4.0)
    # higher bid by 1 -> +2; lower ask by 1 -> -3; net -1
    assert np.isclose(out["ofi"][0], -1.0)


def test_l2_book_updates_and_vwap():
    book = L2OrderBook.from_snapshot(
        bids=[(100.0, 1.0), (99.0, 2.0)], asks=[(101.0, 1.0), (102.0, 2.0)])
    assert book.best_bid == 100.0 and book.best_ask == 101.0
    assert np.isclose(book.mid(), 100.5)
    assert np.isclose(book.microprice(), (100.0 * 1.0 + 101.0 * 1.0) / 2.0)
    book.apply_update("bid", 100.0, 0.0)
    assert book.best_bid == 99.0
    book.apply_diff("ask", 101.0, -0.5)
    assert np.isclose(book.best_ask_size(), 0.5)
    price, levels = book.vwap_to_fill("buy", 1.5)
    assert levels == 2
    assert np.isclose(price, (0.5 * 101.0 + 1.0 * 102.0) / 1.5)


def test_l2_book_gap_detection_and_stale_updates():
    book = L2OrderBook.from_snapshot([(100.0, 1.0)], [(101.0, 1.0)], last_update_id=10)
    assert book.apply_event("bid", 100.0, 2.0, update_id=10) is False  # stale
    assert book.apply_event("bid", 100.0, 2.0, update_id=13) is True
    assert book.n_gaps == 1
    assert np.isclose(book.best_bid_size(), 2.0)


def test_l2_insufficient_depth_returns_nan():
    book = L2OrderBook.from_snapshot([(100.0, 1.0)], [(101.0, 1.0)])
    price, levels = book.vwap_to_fill("buy", 5.0)
    assert np.isnan(price) and levels == 0
