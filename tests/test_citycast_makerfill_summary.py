from datetime import timedelta

import pytest

from citycast import makerfill as mf
from citycast.makerfill_report import render_dev, render_holdout

BASE = mf.utc("2026-04-15T13:00:00+00:00")


def res(ticker, minutes=0, won=1, filled=True, spread=0.04, mid=0.72, pre_day=False, cluster=None, price=0.71):
    t = BASE + timedelta(minutes=minutes)
    p = mf.Posting(ticker=ticker, cluster=cluster or f"KATL|high|{ticker}", posted_at=t,
                   cancel_at=t + timedelta(hours=6), price=price, mid=mid, spread=spread, won=won,
                   pre_day=pre_day)
    f = t + timedelta(minutes=5) if filled else None
    return mf.Result(p, f, mf.settle(p, f))


def test_policy_first_three_per_utc_day_by_time_then_widest_spread():
    rs = [res("D", 30), res("A", 0, spread=0.03), res("B", 0, spread=0.05), res("C", 10),
          res("E", 24 * 60)]                                     # next UTC day
    picks, shadows = mf.policy(rs)
    assert [r.posting.ticker for r in picks] == ["B", "A", "C", "E"]
    assert [r.posting.ticker for r in shadows] == ["B", "E"]


def test_choose_highest_mean_then_more_fills_then_grid_order():
    by = {v: [] for v in mf.GRID}
    by[mf.GRID[3]] = [res("a"), res("b", filled=False)]                   # mean 0.14, 1 fill
    by[mf.GRID[5]] = [res("c", price=0.85, won=1), res("d", price=0.85, won=1),
                      res("e", filled=False), res("f", filled=False)]      # mean 0.07
    assert mf.choose(by) == mf.GRID[3]
    by[mf.GRID[5]] = [res("c"), res("d"), res("e", filled=False), res("f", filled=False)]  # mean 0.14, 2 fills
    assert mf.choose(by) == mf.GRID[5]
    by[mf.GRID[5]] = [res("c"), res("d", filled=False)]                   # same mean and fills as GRID[3]
    assert mf.choose(by) == mf.GRID[3]


def test_summary_primary_ci_pass_and_empty():
    s = mf.summary([res(f"t{i}") for i in range(20)])
    assert s["primary"]["n"] == 20 and s["primary"]["mean"] == pytest.approx(0.28)
    assert s["fills"] == 20 and s["fill_rate"] == 1.0 and mf.passes(s)
    lose = mf.summary([res(f"t{i}", won=0) for i in range(20)])
    assert not mf.passes(lose)
    empty = mf.summary([])
    assert empty["primary"] == {"n": 0, "mean": None, "lo": None, "hi": None} and not mf.passes(empty)


def test_summary_splits():
    rs = [res("a", pre_day=True), res("b", mid=0.90, price=0.89), res("c", filled=False)]
    s = mf.summary(rs)
    assert s["pre_day"]["n"] == 1 and s["same_day"]["n"] == 2
    assert s["band_60_85"]["n"] == 2 and s["band_85_95"]["n"] == 1


def test_adverse_selection_negative_when_fills_lose():
    rs = [res(f"w{i}", won=1, filled=False) for i in range(10)] + [res(f"l{i}", won=0) for i in range(10)]
    a = mf.adverse_selection(rs)
    assert a["hit_all"] == pytest.approx(0.5) and a["hit_filled"] == 0.0 and a["diff"] == pytest.approx(-0.5)
    assert a["hi"] < 0
    assert mf.adverse_selection([res("x", filled=False)])["diff"] is None


def test_bootstrap_is_deterministic():
    rs = [res(f"t{i}", won=i % 2) for i in range(30)]
    assert mf.summary(rs) == mf.summary(rs)


def test_fingerprint_changes_with_inputs():
    rows = [{"ticker": "T", "asof_utc": "x", "bid": 0.7, "ask": 0.74, "won": 1}]
    a = mf.fingerprint(rows, {"T": [1, 2]})
    assert a == mf.fingerprint(rows, {"T": [1, 2]})
    assert a != mf.fingerprint(rows, {"T": [1]})
    assert a != mf.fingerprint([{**rows[0], "won": 0}], {"T": [1, 2]})


def test_reports_render():
    s = mf.summary([res("a"), res("b", won=0)])
    dev = render_dev({v: s for v in mf.GRID}, mf.GRID[2], "abc", 3, 100, "2026-10-15T00:00:00+00:00")
    assert "`bid+1|12h|0.85` **(chosen)**" in dev and dev.count("**(chosen)**") == 1 and "excluded" in dev
    hold = render_holdout(s, mf.GRID[2], "abc", 0, 50, "2026-10-15T00:00:00+00:00")
    assert "**Result: FAIL**" in hold and "adverse selection" in hold and "not a real-money unlock" in hold
