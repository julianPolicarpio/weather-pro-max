"""Maker favourites fill study, Phase 1 (spec an internal design note).

Pure logic, no I/O: which favourite buckets get a simulated resting YES bid, whether the trade tape fills it,
and what it earns. Times are aware UTC datetimes; prices are dollars; trades per ticker are sorted by time."""
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from itertools import product

import numpy as np

from citycast.metrics import cluster_bootstrap

DEV_START, DEV_END = "2025-12-13", "2026-07-01"      # event_date windows, [start, end)
HOLD_START, HOLD_END = "2026-07-01", "2026-10-01"
BAND_LO = 0.60
MIN_SPREAD = 0.02
STALE_GUARD = timedelta(minutes=60)
MAKER_FEE = 0.01          # round-up(0.0175 * p * (1 - p)) is 1 cent for every 0 < p < 1
POLICY_PER_DAY = 3
EPS = 1e-9
CANCEL_AFTER = {"6h": timedelta(hours=6), "12h": timedelta(hours=12), "close": None}


@dataclass(frozen=True)
class Variant:
    price: str      # "bid+1" | "mid-1"
    cancel: str     # "6h" | "12h" | "close"
    band_hi: float  # 0.85 | 0.95; the band is [BAND_LO, band_hi)

    @property
    def key(self) -> str:
        return f"{self.price}|{self.cancel}|{self.band_hi:.2f}"


GRID = tuple(Variant(p, c, b)
             for p, c, b in product(("bid+1", "mid-1"), ("6h", "12h", "close"), (0.85, 0.95)))


@dataclass(frozen=True)
class Trade:
    created: datetime
    yes_price: float
    contracts: float
    taker_side: str | None      # "yes": the taker bought YES; "no": the taker sold YES into the bids


@dataclass(frozen=True)
class Posting:
    ticker: str
    cluster: str                # station|metric|event_date
    posted_at: datetime
    cancel_at: datetime
    price: float
    mid: float
    spread: float
    won: int
    pre_day: bool


@dataclass(frozen=True)
class Result:
    posting: Posting
    filled_at: datetime | None
    profit: float


def utc(iso: str) -> datetime:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(timezone.utc)


def post_price(bid: float, ask: float, mid: float, price: str) -> float | None:
    """The resting price, or None when it would not sit strictly inside the spread."""
    if price == "bid+1":
        p = round(bid + 0.01, 2)
    elif price == "mid-1":
        p = math.floor(round((mid - 0.01) * 100, 6)) / 100
    else:
        raise ValueError(price)
    return p if bid + EPS < p < ask - EPS else None


def cancel_time(posted_at: datetime, close: datetime, cancel: str) -> datetime:
    after = CANCEL_AFTER[cancel]
    return close if after is None else min(posted_at + after, close)


def event_day_start(event_date: str, std_utc_offset: int) -> datetime:
    """Local-standard-time midnight opening the NWS climate day, in UTC (no DST, by design)."""
    d = date.fromisoformat(event_date)
    local = datetime(d.year, d.month, d.day, tzinfo=timezone(timedelta(hours=std_utc_offset)))
    return local.astimezone(timezone.utc)


def stale_quote(trades, posted_at: datetime, p: float) -> bool:
    """A buyer paid <= p in the hour before posting: the candle's ask was stale and p could have crossed."""
    lo = posted_at - STALE_GUARD
    return any(t.taker_side == "yes" and t.yes_price <= p + EPS and lo <= t.created <= posted_at
               for t in trades)


def postings(rows: list[dict], trades_by_ticker: dict, v: Variant) -> list[Posting]:
    """At most one posting per ticker: its first as-of meeting spec §4."""
    by_ticker = defaultdict(list)
    for r in rows:
        by_ticker[r["ticker"]].append(r)
    out = []
    for ticker in sorted(by_ticker):
        trades = trades_by_ticker.get(ticker, ())
        for r in sorted(by_ticker[ticker], key=lambda r: utc(r["asof_utc"])):
            bid, ask, mid = r["bid"], r["ask"], r["mid"]
            if bid is None or ask is None or mid is None:
                continue
            if not (BAND_LO - EPS <= mid < v.band_hi - EPS) or ask - bid < MIN_SPREAD - EPS:
                continue
            p = post_price(bid, ask, mid, v.price)
            if p is None:
                continue
            t0 = utc(r["asof_utc"])
            if stale_quote(trades, t0, p):
                continue
            out.append(Posting(
                ticker=ticker, cluster=f'{r["station"]}|{r["metric"]}|{r["event_date"]}', posted_at=t0,
                cancel_at=cancel_time(t0, utc(r["close_time"]), v.cancel), price=p, mid=mid,
                spread=round(ask - bid, 4), won=int(r["won"]),
                pre_day=t0 < event_day_start(r["event_date"], r["std_utc_offset"])))
            break
    return out


def fill(posting: Posting, trades) -> datetime | None:
    """When seller-taker trades at or below our price, after posting and up to cancel, reach 1 contract."""
    total = 0.0
    for t in trades:
        if t.created <= posting.posted_at:
            continue
        if t.created > posting.cancel_at:
            break
        if t.taker_side == "no" and t.yes_price <= posting.price + EPS:
            total += t.contracts
            if total >= 1.0 - EPS:
                return t.created
    return None


def settle(posting: Posting, filled_at: datetime | None) -> float:
    return round(posting.won - posting.price - MAKER_FEE, 6) if filled_at is not None else 0.0


def simulate(rows: list[dict], trades_by_ticker: dict, v: Variant) -> list[Result]:
    out = []
    for ps in postings(rows, trades_by_ticker, v):
        f = fill(ps, trades_by_ticker.get(ps.ticker, ()))
        out.append(Result(ps, f, settle(ps, f)))
    return out
