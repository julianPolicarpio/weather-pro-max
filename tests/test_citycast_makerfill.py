from datetime import timedelta

import pytest

from citycast import makerfill as mf

T0 = "2026-04-15T13:00:00+00:00"
CLOSE = "2026-04-16T04:59:00+00:00"
V = mf.Variant("bid+1", "close", 0.85)


def row(**kw):
    base = {"ticker": "T1", "asof_utc": T0, "station": "KATL", "metric": "high", "event_date": "2026-04-15",
            "bid": 0.70, "ask": 0.74, "mid": 0.72, "won": 1, "close_time": CLOSE, "std_utc_offset": -5}
    base.update(kw)
    return base


def tr(minutes, price, side="no", n=1.0):
    return mf.Trade(mf.utc(T0) + timedelta(minutes=minutes), price, n, side)


def posting(cancel="close"):
    return mf.postings([row()], {}, mf.Variant("bid+1", cancel, 0.85))[0]


def test_grid_has_12_variants_in_spec_order():
    assert len(mf.GRID) == 12
    assert mf.GRID[0] == mf.Variant("bid+1", "6h", 0.85)
    assert mf.GRID[1] == mf.Variant("bid+1", "6h", 0.95)
    assert mf.GRID[-1] == mf.Variant("mid-1", "close", 0.95)
    assert mf.GRID[0].key == "bid+1|6h|0.85"


@pytest.mark.parametrize("bid,ask,mid,price,want", [
    (0.70, 0.74, 0.72, "bid+1", 0.71),
    (0.70, 0.72, 0.71, "bid+1", 0.71),
    (0.70, 0.71, 0.705, "bid+1", None),     # 1c spread: would cross the ask
    (0.70, 0.74, 0.72, "mid-1", 0.71),
    (0.70, 0.73, 0.715, "mid-1", None),     # floor(70.5c) = bid: would join the queue, not improve it
    (0.60, 0.70, 0.65, "mid-1", 0.64),
])
def test_post_price_strictly_inside_spread(bid, ask, mid, price, want):
    assert mf.post_price(bid, ask, mid, price) == want


def test_fill_at_exact_price():
    assert mf.fill(posting(), [tr(30, 0.71)]) == mf.utc(T0) + timedelta(minutes=30)


def test_no_fill_one_cent_above():
    assert mf.fill(posting(), [tr(30, 0.72)]) is None


def test_buyer_taker_does_not_fill():
    assert mf.fill(posting(), [tr(30, 0.70, side="yes")]) is None


def test_trades_at_or_before_posting_ignored():
    assert mf.fill(posting(), [tr(-5, 0.70), tr(0, 0.70)]) is None


def test_cancel_boundary_inclusive():
    p = posting(cancel="6h")
    assert mf.fill(p, [tr(6 * 60 + 1, 0.70)]) is None
    assert mf.fill(p, [tr(6 * 60, 0.70)]) == mf.utc(T0) + timedelta(hours=6)


def test_fractional_contracts_accumulate_to_one():
    assert mf.fill(posting(), [tr(10, 0.71, n=0.4), tr(20, 0.70, n=0.4)]) is None
    trades = [tr(10, 0.71, n=0.4), tr(20, 0.70, n=0.4), tr(25, 0.71, n=0.2)]
    assert mf.fill(posting(), trades) == mf.utc(T0) + timedelta(minutes=25)


def test_spread_under_two_cents_skipped():
    assert mf.postings([row(bid=0.71, ask=0.72, mid=0.715)], {}, V) == []


def test_band_edges():
    assert mf.postings([row(bid=0.83, ask=0.87, mid=0.85)], {}, V) == []
    assert len(mf.postings([row(bid=0.83, ask=0.87, mid=0.85)], {}, mf.Variant("bid+1", "close", 0.95))) == 1
    assert len(mf.postings([row(bid=0.58, ask=0.62, mid=0.60)], {}, V)) == 1
    assert mf.postings([row(bid=0.57, ask=0.61, mid=0.59)], {}, V) == []


def test_first_eligible_asof_only():
    rows = [row(asof_utc="2026-04-15T14:00:00+00:00"), row(),
            row(asof_utc="2026-04-15T12:00:00+00:00", bid=0.40, ask=0.44, mid=0.42)]
    got = mf.postings(rows, {}, V)
    assert len(got) == 1 and got[0].posted_at == mf.utc(T0)


def test_stale_quote_guard_moves_posting_to_next_eligible_asof():
    rows = [row(), row(asof_utc="2026-04-15T14:00:00+00:00")]
    trades = {"T1": [tr(-30, 0.71, side="yes")]}          # a buyer paid 0.71 at 12:30: the 13:00 ask was stale
    got = mf.postings(rows, trades, V)
    assert got[0].posted_at == mf.utc("2026-04-15T14:00:00+00:00")


def test_stale_quote_window_is_60_minutes_inclusive():
    assert mf.postings([row()], {"T1": [tr(-60, 0.71, side="yes")]}, V) == []
    assert len(mf.postings([row()], {"T1": [tr(-61, 0.71, side="yes")]}, V)) == 1
    assert len(mf.postings([row()], {"T1": [tr(-30, 0.72, side="yes")]}, V)) == 1   # above p: not stale


def test_cancel_capped_at_close():
    p = mf.postings([row(asof_utc="2026-04-16T00:00:00+00:00")], {}, mf.Variant("bid+1", "6h", 0.85))[0]
    assert p.cancel_at == mf.utc(CLOSE)


def test_pre_day_uses_local_standard_time_across_dst_change():
    # 2026-03-08 is the US daylight-saving start; the NWS climate day still opens at 00:00 EST = 05:00 UTC.
    assert mf.event_day_start("2026-03-08", -5) == mf.utc("2026-03-08T05:00:00+00:00")
    rows = [row(ticker="A", event_date="2026-03-08", asof_utc="2026-03-08T04:59:00+00:00",
                close_time="2026-03-09T04:59:00+00:00"),
            row(ticker="B", event_date="2026-03-08", asof_utc="2026-03-08T05:00:00+00:00",
                close_time="2026-03-09T04:59:00+00:00")]
    got = {p.ticker: p.pre_day for p in mf.postings(rows, {}, V)}
    assert got == {"A": True, "B": False}


def test_settle_and_simulate():
    p = posting()
    assert mf.settle(p, None) == 0.0
    assert mf.settle(p, mf.utc(T0)) == pytest.approx(1 - 0.71 - 0.01)
    lost = mf.postings([row(won=0)], {}, V)[0]
    assert mf.settle(lost, mf.utc(T0)) == pytest.approx(-0.72)
    res = mf.simulate([row()], {"T1": [tr(30, 0.71)]}, V)
    assert len(res) == 1 and res[0].profit == pytest.approx(0.28)
    assert res[0].posting.cluster == "KATL|high|2026-04-15"
