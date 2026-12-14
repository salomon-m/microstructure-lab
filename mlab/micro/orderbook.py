"""Limit order book primitives and microstructure definitions.

Conventions
-----------
* bid : best bid price (highest price a buyer is willing to pay)
* ask : best ask price (lowest price a seller is willing to accept)
* bid_size / ask_size : resting quantity at the best bid / best ask (base asset)
* mid : (bid + ask) / 2
* All imbalance measures live in [-1, 1]; positive = bid-side (buy) pressure.

References
----------
* Cont, Kukanov & Stoikov (2014), "The Price Impact of Order Book Events",
  Journal of Financial Econometrics 12(1):47-88  -> OFI definition.
* Stoikov (2018), "The Micro-Price" -> size-weighted microprice.
* Kyle (1985); Glosten & Milgrom (1985) -> adverse selection framing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

import numpy as np

EPS = 1e-12


# ---------------------------------------------------------------------------
# Scalar / vectorised top-of-book definitions
# ---------------------------------------------------------------------------

def mid_price(bid, ask):
    """Mid-price = (bid + ask) / 2."""
    return (np.asarray(bid, dtype=float) + np.asarray(ask, dtype=float)) / 2.0


def bid_ask_spread(bid, ask):
    """Quoted spread = ask - bid."""
    return np.asarray(ask, dtype=float) - np.asarray(bid, dtype=float)


def relative_spread_bps(bid, ask, mid=None):
    """Relative spread in basis points: (ask - bid) / mid * 1e4."""
    bid = np.asarray(bid, dtype=float)
    ask = np.asarray(ask, dtype=float)
    if mid is None:
        mid = mid_price(bid, ask)
    return (ask - bid) / np.maximum(mid, EPS) * 1e4


def microprice(bid, ask, bid_size, ask_size):
    """Size-weighted microprice (Stoikov 2018).

    microprice = (bid * ask_size + ask * bid_size) / (bid_size + ask_size)

    The microprice places more weight on the side with *less* resting size: if the
    ask is thin relative to the bid, buying pressure is high and the microprice
    moves toward the ask. It equals the mid when sizes are equal.
    """
    bid = np.asarray(bid, dtype=float)
    ask = np.asarray(ask, dtype=float)
    bq = np.asarray(bid_size, dtype=float)
    aq = np.asarray(ask_size, dtype=float)
    denom = bq + aq
    w_ask = np.where(denom > EPS, bq / np.maximum(denom, EPS), 0.5)
    return ask * w_ask + bid * (1.0 - w_ask)


def order_book_imbalance(bid_size, ask_size, bid_sizes_deeper=None, ask_sizes_deeper=None):
    """Order book imbalance in [-1, 1]: (V_bid - V_ask) / (V_bid + V_ask).

    With only top-of-book sizes, pass `bid_size` / `ask_size`.
    For multi-level books pass sequences of level sizes (level 1 first) or pass
    the deeper sizes via the optional arguments; all supplied levels are summed.
    """
    if np.ndim(bid_size) == 0 and np.ndim(ask_size) == 0 and bid_sizes_deeper is None:
        bq = float(bid_size)
        aq = float(ask_size)
    else:
        b_parts = [np.atleast_1d(np.asarray(bid_size, dtype=float))]
        a_parts = [np.atleast_1d(np.asarray(ask_size, dtype=float))]
        if bid_sizes_deeper is not None:
            b_parts.append(np.atleast_1d(np.asarray(bid_sizes_deeper, dtype=float)))
        if ask_sizes_deeper is not None:
            a_parts.append(np.atleast_1d(np.asarray(ask_sizes_deeper, dtype=float)))
        bq = np.sum(np.concatenate(b_parts, axis=-1), axis=-1) if np.ndim(bid_size) else float(np.sum(b_parts))
        aq = np.sum(np.concatenate(a_parts, axis=-1), axis=-1) if np.ndim(ask_size) else float(np.sum(a_parts))
    denom = np.asarray(bq) + np.asarray(aq)
    return np.where(np.abs(denom) > EPS, (np.asarray(bq) - np.asarray(aq)) / np.maximum(np.abs(denom), EPS), 0.0)


def multi_level_depth_imbalance(bid_levels, ask_levels, weights=None):
    """Weighted multi-level depth imbalance.

    Parameters
    ----------
    bid_levels, ask_levels : 2D arrays (n_snapshots, n_levels) or 1D (n_levels,)
        Resting quantities at price levels ordered from best (level 0) outward.
        Bid and ask arrays may have different numbers of levels.
    weights : optional 1D array of length n_levels (same for both sides).
        Defaults to equal weights. Exponential distance decay can be supplied,
        e.g. ``0.5 ** np.arange(n_levels)``.
    """
    b = np.atleast_2d(np.asarray(bid_levels, dtype=float))
    a = np.atleast_2d(np.asarray(ask_levels, dtype=float))
    nb, na = b.shape[1], a.shape[1]
    if weights is None:
        wb = np.ones(nb)
        wa = np.ones(na)
    else:
        w = np.asarray(weights, dtype=float)
        wb, wa = w[:nb], w[:na]
    vb = (b * wb).sum(axis=1)
    va = (a * wa).sum(axis=1)
    out = (vb - va) / np.maximum(vb + va, EPS)
    return out[0] if np.ndim(bid_levels) == 1 or np.ndim(ask_levels) == 1 else out


def depth_band_imbalance(bid_notional, ask_notional):
    """Imbalance of aggregated notional in distance bands around the mid."""
    b = np.asarray(bid_notional, dtype=float)
    a = np.asarray(ask_notional, dtype=float)
    return (b - a) / np.maximum(np.abs(b) + np.abs(a), EPS)


def trade_flow_imbalance(buy_volume, sell_volume):
    """Trade flow imbalance (taker-initiated): (V_buy - V_sell) / (V_buy + V_sell)."""
    b = np.asarray(buy_volume, dtype=float)
    s = np.asarray(sell_volume, dtype=float)
    return (b - s) / np.maximum(b + s, EPS)


# ---------------------------------------------------------------------------
# Order Flow Imbalance (Cont, Kukanov & Stoikov 2014)
# ---------------------------------------------------------------------------

def ofi_event_deltas(bid, ask, bid_size, ask_size, prev_bid=None, prev_ask=None,
                     prev_bid_size=None, prev_ask_size=None):
    """Event-level OFI contribution for a sequence of top-of-book states.

    For event n with previous state n-1:

        e_n =  I(bid_n >= bid_{n-1}) * bid_size_n
             - I(bid_n <= bid_{n-1}) * bid_size_{n-1}
             - I(ask_n <= ask_{n-1}) * ask_size_n
             + I(ask_n >= ask_{n-1}) * ask_size_{n-1}

    In this implementation d_bid is the first two terms and d_ask is
    I(ask_n <= ask_{n-1}) * ask_size_n - I(ask_n >= ask_{n-1}) * ask_size_{n-1},
    so that e_n = d_bid - d_ask. Equivalently:
        bid improves (bid_n > bid_{n-1})       -> +bid_size_n
        bid unchanged                          -> +(bid_size_n - bid_size_{n-1})
        bid deteriorates (bid_n < bid_{n-1})   -> -bid_size_{n-1}
        ask improves (ask_n < ask_{n-1})       -> -ask_size_n
        ask unchanged                          -> -(ask_size_n - ask_size_{n-1})
        ask deteriorates (ask_n > ask_{n-1})   -> +ask_size_{n-1}

    A lower ask (more aggressive sell liquidity) and a larger resting ask both
    push OFI negative; a higher bid or larger resting bid pushes it positive.

    If `prev_*` scalars are given the first element is evaluated against that
    prior state (used for chunked streaming); otherwise the first element's
    OFI is NaN.
    """
    bid = np.asarray(bid, dtype=float)
    ask = np.asarray(ask, dtype=float)
    bq = np.asarray(bid_size, dtype=float)
    aq = np.asarray(ask_size, dtype=float)
    if len(bid) == 0:
        z = np.zeros(0)
        return {"ofi": z, "d_bid": z, "d_ask": z, "bid_added": z, "bid_removed": z,
                "ask_added": z, "ask_removed": z}
    if prev_bid is not None:
        p_bid = np.concatenate(([prev_bid], bid[:-1]))
        p_ask = np.concatenate(([prev_ask], ask[:-1]))
        p_bq = np.concatenate(([prev_bid_size], bq[:-1]))
        p_aq = np.concatenate(([prev_ask_size], aq[:-1]))
        has_prev = np.ones(len(bid), dtype=bool)
    else:
        p_bid = np.concatenate(([np.nan], bid[:-1]))
        p_ask = np.concatenate(([np.nan], ask[:-1]))
        p_bq = np.concatenate(([np.nan], bq[:-1]))
        p_aq = np.concatenate(([np.nan], aq[:-1]))
        has_prev = np.concatenate(([False], np.ones(len(bid) - 1, dtype=bool)))

    up_b = bid > p_bid
    eq_b = bid == p_bid
    dn_b = bid < p_bid
    d_bid = np.where(up_b, bq, np.where(eq_b, bq - p_bq, -p_bq))

    dn_a = ask < p_ask
    eq_a = ask == p_ask
    up_a = ask > p_ask
    d_ask = np.where(dn_a, aq, np.where(eq_a, aq - p_aq, -p_aq))

    ofi = d_bid - d_ask
    # cancellation / replenishment proxies at the top of book
    bid_added = np.where(up_b | dn_b, bq, np.maximum(bq - p_bq, 0.0))
    bid_removed = np.where(up_b | dn_b, p_bq, np.maximum(p_bq - bq, 0.0))
    ask_added = np.where(dn_a | up_a, aq, np.maximum(aq - p_aq, 0.0))
    ask_removed = np.where(dn_a | up_a, p_aq, np.maximum(p_aq - aq, 0.0))

    out = {
        "ofi": ofi, "d_bid": d_bid, "d_ask": d_ask,
        "bid_added": np.nan_to_num(bid_added), "bid_removed": np.nan_to_num(bid_removed),
        "ask_added": np.nan_to_num(ask_added), "ask_removed": np.nan_to_num(ask_removed),
    }
    if not np.all(has_prev):
        for k in out:
            out[k] = out[k].astype(float)
            out[k][~has_prev] = np.nan
    return out


def ofi_series(bid, ask, bid_size, ask_size):
    """OFI for a full top-of-book event series (first element is NaN)."""
    return ofi_event_deltas(bid, ask, bid_size, ask_size)["ofi"]


# ---------------------------------------------------------------------------
# Full L2 order book with reconstruction from incremental updates
# ---------------------------------------------------------------------------

@dataclass
class L2OrderBook:
    """Price-level order book.

    bids / asks map price -> resting quantity. Quantities are in base units.
    ``apply_update(side, price, qty)`` implements absolute-update semantics
    (qty == 0 deletes the level); ``apply_diff`` implements relative changes.
    ``last_update_id`` supports gap detection for exchange diff depth feeds.
    """
    bids: dict[float, float] = field(default_factory=dict)
    asks: dict[float, float] = field(default_factory=dict)
    last_update_id: int | None = None
    n_gaps: int = 0

    # -- construction ------------------------------------------------------
    @classmethod
    def from_snapshot(cls, bids: Iterable[tuple[float, float]],
                      asks: Iterable[tuple[float, float]],
                      last_update_id: int | None = None) -> "L2OrderBook":
        book = cls(last_update_id=last_update_id)
        for p, q in bids:
            if q > 0:
                book.bids[float(p)] = float(q)
        for p, q in asks:
            if q > 0:
                book.asks[float(p)] = float(q)
        return book

    @classmethod
    def from_depth_dict(cls, snap: Mapping[str, Iterable[Iterable[float]]],
                        last_update_id: int | None = None) -> "L2OrderBook":
        return cls.from_snapshot(snap.get("bids", []), snap.get("asks", []), last_update_id)

    # -- updates -----------------------------------------------------------
    def apply_update(self, side: str, price: float, qty: float) -> None:
        """Absolute update: set level quantity, delete when qty <= 0."""
        book = self.bids if side.lower().startswith("b") else self.asks
        price = float(price)
        qty = float(qty)
        if qty <= 0:
            book.pop(price, None)
        else:
            book[price] = qty

    def apply_diff(self, side: str, price: float, delta: float) -> None:
        """Relative update: add delta to the level, delete when quantity <= 0."""
        book = self.bids if side.lower().startswith("b") else self.asks
        price = float(price)
        new_q = book.get(price, 0.0) + float(delta)
        if new_q <= 0:
            book.pop(price, None)
        else:
            book[price] = new_q

    def apply_event(self, side: str, price: float, qty: float, update_id: int | None = None,
                    absolute: bool = True, expected_id: int | None = None,
                    first_id: int | None = None, final_id: int | None = None) -> bool:
        """Apply an exchange depth event with sequence-gap detection (Binance style).

        Returns True if the event was applied, False if it was identified as stale
        (final_id <= last_update_id). Gaps increment ``n_gaps``.
        """
        seq_id = final_id if final_id is not None else update_id
        if seq_id is not None and self.last_update_id is not None and seq_id <= self.last_update_id:
            return False
        if expected_id is not None and last_update_id is not None:
            if first_id is not None and first_id > last_update_id + 1:
                self.n_gaps += 1
        if absolute:
            self.apply_update(side, price, qty)
        else:
            self.apply_diff(side, price, qty)
        if final_id is not None:
            self.last_update_id = final_id
        elif update_id is not None:
            if self.last_update_id is not None and update_id > self.last_update_id + 1:
                self.n_gaps += 1
            self.last_update_id = update_id
        return True

    def apply_batch(self, bids: Iterable[tuple[float, float]] | None = None,
                    asks: Iterable[tuple[float, float]] | None = None,
                    absolute: bool = True) -> None:
        """Apply a batch of updates. Each item is (price, qty) or (price, qty, 'bid'/'ask')."""
        for item in bids or []:
            if len(item) == 3:
                side, price, qty = item
                (self.apply_update if absolute else self.apply_diff)(side, price, qty)
            else:
                price, qty = item
                (self.apply_update if absolute else self.apply_diff)("bid", price, qty)
        for item in asks or []:
            if len(item) == 3:
                side, price, qty = item
                (self.apply_update if absolute else self.apply_diff)(side, price, qty)
            else:
                price, qty = item
                (self.apply_update if absolute else self.apply_diff)("ask", price, qty)

    # -- analytics ---------------------------------------------------------
    def sorted_bids(self) -> list[tuple[float, float]]:
        return sorted(self.bids.items(), key=lambda x: -x[0])

    def sorted_asks(self) -> list[tuple[float, float]]:
        return sorted(self.asks.items(), key=lambda x: x[0])

    @property
    def best_bid(self) -> float:
        return max(self.bids) if self.bids else float("nan")

    @property
    def best_ask(self) -> float:
        return min(self.asks) if self.asks else float("nan")

    def best_bid_size(self) -> float:
        return self.bids.get(self.best_bid, 0.0) if self.bids else 0.0

    def best_ask_size(self) -> float:
        return self.asks.get(self.best_ask, 0.0) if self.asks else 0.0

    def mid(self) -> float:
        return (self.best_bid + self.best_ask) / 2.0

    def spread(self) -> float:
        return self.best_ask - self.best_bid

    def relative_spread_bps(self) -> float:
        m = self.mid()
        return (self.best_ask - self.best_bid) / m * 1e4 if m and np.isfinite(m) and m > 0 else float("nan")

    def microprice(self) -> float:
        bq, aq = self.best_bid_size(), self.best_ask_size()
        return float(microprice(self.best_bid, self.best_ask, bq, aq))

    def imbalance(self, levels: int = 1, weighted: bool = False) -> float:
        b = np.array([q for _, q in self.sorted_bids()[:levels]], dtype=float)
        a = np.array([q for _, q in self.sorted_asks()[:levels]], dtype=float)
        w = 0.5 ** np.arange(levels) if weighted else None
        return float(multi_level_depth_imbalance(b, a, weights=w)) if len(b) and len(a) else float("nan")

    def total_depth(self, levels: int | None = None) -> tuple[float, float]:
        b = sum(q for _, q in self.sorted_bids()[:levels])
        a = sum(q for _, q in self.sorted_asks()[:levels])
        return b, a

    def notional_depth(self, levels: int = 1) -> tuple[float, float]:
        """Resting notional (price * qty) of the top `levels` on each side."""
        b = sum(p * q for p, q in self.sorted_bids()[:levels])
        a = sum(p * q for p, q in self.sorted_asks()[:levels])
        return b, a

    def vwap_to_fill(self, side: str, quantity: float) -> tuple[float, float]:
        """Walk the book to estimate the average fill price for `quantity`.

        Returns (vwap_price, levels_consumed). For a buy, consumes asks from the
        best ask upward; for a sell, consumes bids from the best bid downward.
        Returns (nan, 0) if the book has insufficient depth.
        """
        levels = self.sorted_asks() if side.lower().startswith("b") else self.sorted_bids()
        remaining = float(quantity)
        cost = 0.0
        filled = 0.0
        used = 0
        for price, qty in levels:
            take = min(remaining, qty)
            cost += take * price
            filled += take
            remaining -= take
            used += 1
            if remaining <= 1e-12:
                break
        if remaining > 1e-9 or filled <= 0:
            return float("nan"), 0
        return cost / filled, used

    def snapshot(self, levels: int = 10) -> dict:
        return {"bids": self.sorted_bids()[:levels], "asks": self.sorted_asks()[:levels],
                "last_update_id": self.last_update_id}


def apply_depth_snapshot_to_bars(book: L2OrderBook, levels: int = 5) -> dict:
    """Flatten top-`levels` L2 analytics into a dict of scalar features."""
    bids = book.sorted_bids()[:levels]
    asks = book.sorted_asks()[:levels]
    bq = np.array([q for _, q in bids] + [0.0] * (levels - len(bids)), dtype=float)
    aq = np.array([q for _, q in asks] + [0.0] * (levels - len(asks)), dtype=float)
    bp = np.array([p for p, _ in bids] + [np.nan] * (levels - len(bids)), dtype=float)
    ap = np.array([p for p, _ in asks] + [np.nan] * (levels - len(asks)), dtype=float)
    w = 0.5 ** np.arange(levels)
    return {
        "best_bid": book.best_bid, "best_ask": book.best_ask,
        "bid_qty": bq[0], "ask_qty": aq[0],
        "mid": book.mid(), "spread": book.spread(),
        "microprice": book.microprice(),
        "imb_l1": float(order_book_imbalance(bq[:1], aq[:1])),
        "imb_l5": float(multi_level_depth_imbalance(bq, aq)),
        "imb_l5_weighted": float(multi_level_depth_imbalance(bq, aq, weights=w)),
        "bid_notional_l5": float(np.nansum(bp * bq)), "ask_notional_l5": float(np.nansum(ap * aq)),
        "bid_qty_l5": float(bq.sum()), "ask_qty_l5": float(aq.sum()),
    }
