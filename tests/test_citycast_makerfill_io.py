# tests/test_citycast_makerfill_io.py
import json
from contextlib import closing

import pytest

from citycast import cli, db
from citycast import makerfill as mf
from citycast import makerfill_io as io
from citycast.stations import load_stations

STATIONS = load_stations()


def seed_market(c, ticker, event_date, close, asof, bid, ask, won, trades=(), fetched=True):
    db.upsert(c, "kalshi_markets", [{"ticker": ticker, "series": "KXHIGHTATL", "event_ticker": "E" + ticker,
                                     "station": "KATL", "metric": "high", "event_date": event_date,
                                     "lo": 70, "hi": 71, "open_time": None, "close_time": close, "result": None,
                                     "expiration_value": None, "raw": "{}"}])
    db.upsert(c, "decision_rows", [{"ticker": ticker, "asof_utc": asof, "event_ticker": "E" + ticker,
                                    "station": "KATL", "metric": "high", "event_date": event_date,
                                    "bid": bid, "ask": ask, "mid": round((bid + ask) / 2, 4),
                                    "spread": round(ask - bid, 4), "won": won, "profit_if_bet": 0.0}])
    db.upsert(c, "kalshi_trades", [{"trade_id": f"{ticker}-{i}", "ticker": ticker, "created_utc": t,
                                    "yes_price": p, "contracts": 1.0, "taker_side": s}
                                   for i, (t, p, s) in enumerate(trades)])
    if fetched:
        c.execute("INSERT INTO backfill_log VALUES (?,?,?,?)", ("kalshi_trades", ticker, "x", 1))
    c.commit()


def seed_dev_and_holdout(c):
    seed_market(c, "DEV1", "2026-04-15", "2026-04-16T04:59:00+00:00", "2026-04-15T13:00:00+00:00",
                0.70, 0.74, 1, trades=[("2026-04-15T14:00:00+00:00", 0.71, "no")])
    seed_market(c, "HOLD1", "2026-07-15", "2026-07-16T04:59:00+00:00", "2026-07-15T13:00:00+00:00",
                0.70, 0.74, 0, trades=[("2026-07-15T14:00:00+00:00", 0.71, "no")])


def test_candidate_tickers_filter_band_spread_and_window(tmp_path):
    with closing(db.connect(tmp_path / "h.db")) as c:
        seed_dev_and_holdout(c)
        seed_market(c, "TIGHT", "2026-04-15", "2026-04-16T04:59:00+00:00", "2026-04-15T13:00:00+00:00",
                    0.71, 0.72, 1)                                   # 1c spread
        seed_market(c, "CHEAP", "2026-04-15", "2026-04-16T04:59:00+00:00", "2026-04-15T13:00:00+00:00",
                    0.30, 0.34, 0)                                   # below the band
        seed_market(c, "TOP", "2026-04-15", "2026-04-16T04:59:00+00:00", "2026-04-15T13:00:00+00:00",
                    0.93, 0.97, 1)                                   # mid 0.95: above both bands
        assert io.candidate_tickers(c, mf.DEV_START, mf.DEV_END) == ["DEV1"]
        assert io.candidate_tickers(c, mf.DEV_START, mf.HOLD_END) == ["DEV1", "HOLD1"]


def test_dev_rows_never_include_holdout(tmp_path):
    with closing(db.connect(tmp_path / "h.db")) as c:
        seed_dev_and_holdout(c)
        rows = io.load_rows(c, STATIONS, mf.DEV_START, mf.DEV_END, ["DEV1", "HOLD1"])
        assert {r["ticker"] for r in rows} == {"DEV1"}
        assert rows[0]["std_utc_offset"] == -5 and rows[0]["close_time"] == "2026-04-16T04:59:00+00:00"


def test_fetched_and_trades_sorted(tmp_path):
    with closing(db.connect(tmp_path / "h.db")) as c:
        seed_market(c, "A", "2026-04-15", "2026-04-16T04:59:00+00:00", "2026-04-15T13:00:00+00:00", 0.7, 0.74, 1,
                    trades=[("2026-04-15T15:00:00+00:00", 0.70, "no"),
                            ("2026-04-15T14:00:00.5+00:00", 0.71, "no")])
        seed_market(c, "B", "2026-04-15", "2026-04-16T04:59:00+00:00", "2026-04-15T13:00:00+00:00", 0.7, 0.74, 1,
                    fetched=False)
        assert io.fetched(c, ["A", "B"]) == {"A"}
        tr = io.load_trades(c, ["A"])["A"]
        assert [t.yes_price for t in tr] == [0.71, 0.70]


def test_holdout_guard_and_choice_roundtrip(tmp_path):
    with closing(db.connect(tmp_path / "h.db")) as c:
        with pytest.raises(RuntimeError, match="run makerfill-dev first"):
            io.load_choice(c)
        io.store_choice(c, mf.GRID[4], "fp", lambda: "t")
        assert io.load_choice(c) == (mf.GRID[4], "fp")
        io.ensure_holdout_not_run(c)
        c.execute("INSERT INTO meta VALUES (?, 'x')", (io.HOLDOUT_KEY,))
        c.commit()
        with pytest.raises(RuntimeError, match="already run"):
            io.ensure_holdout_not_run(c)


def test_holdout_refuses_when_too_many_fetches_missing(tmp_path):
    with closing(db.connect(tmp_path / "h.db")) as c:
        seed_dev_and_holdout(c)
        seed_market(c, "HOLD2", "2026-07-15", "2026-07-16T04:59:00+00:00", "2026-07-15T13:00:00+00:00",
                    0.70, 0.74, 1, fetched=False)                   # 1 of 2 missing = 50 % > 2 %
        io.store_choice(c, mf.GRID[0], "fp", lambda: "t")
        with pytest.raises(RuntimeError, match="missing"):
            io.run_holdout(c, STATIONS, tmp_path / "r.md", lambda: "t")
        assert c.execute("SELECT 1 FROM meta WHERE key=?", (io.HOLDOUT_KEY,)).fetchone() is None


def test_cli_dev_then_holdout_once(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "REPORT_DIR", tmp_path)
    path = tmp_path / "h.db"
    with closing(db.connect(path)) as c:
        seed_dev_and_holdout(c)
    assert cli.main(["--db", str(path), "makerfill-dev"]) == 0
    dev = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert dev["choice"] == mf.GRID[0].key and dev["candidates"] == 1 and dev["excluded"] == 0
    assert "**(chosen)**" in (tmp_path / dev["report"].split("/")[-1]).read_text()
    assert cli.main(["--db", str(path), "makerfill-holdout"]) == 0
    hold = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert hold["pass"] is False and hold["mean"] == pytest.approx(-0.72)
    assert cli.main(["--db", str(path), "makerfill-holdout"]) == 2       # spent
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["status"] == "refused"


def test_cli_trades_backfill_uses_candidates(tmp_path, monkeypatch, capsys):
    seen = {}

    def fake_run(conn, chunks, **kw):
        seen["keys"] = [ch.key for ch in chunks]
        seen["workers"] = kw.get("workers")
        return {"done": len(chunks), "skipped": 0, "rows": 0, "errors": []}
    monkeypatch.setattr(cli, "run_chunks", fake_run)
    path = tmp_path / "h.db"
    with closing(db.connect(path)) as c:
        seed_dev_and_holdout(c)
    assert cli.main(["--db", str(path), "trades-backfill"]) == 0
    assert seen["keys"] == ["DEV1", "HOLD1"] and seen["workers"] == cli.CANDLE_WORKERS
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["tickers"] == 2


def test_holdout_refuses_with_zero_candidates_and_stays_unspent(tmp_path):
    with closing(db.connect(tmp_path / "h.db")) as c:
        seed_market(c, "DEV1", "2026-04-15", "2026-04-16T04:59:00+00:00", "2026-04-15T13:00:00+00:00",
                    0.70, 0.74, 1, trades=[("2026-04-15T14:00:00+00:00", 0.71, "no")])
        io.store_choice(c, mf.GRID[0], "fp", lambda: "t")
        report = tmp_path / "r.md"
        with pytest.raises(RuntimeError, match="no holdout candidate"):
            io.run_holdout(c, STATIONS, report, lambda: "t")
        assert c.execute("SELECT 1 FROM meta WHERE key=?", (io.HOLDOUT_KEY,)).fetchone() is None
        assert not report.exists()


def test_dev_refuses_after_holdout_and_keeps_choice(tmp_path):
    with closing(db.connect(tmp_path / "h.db")) as c:
        seed_dev_and_holdout(c)
        io.store_choice(c, mf.GRID[3], "fp0", lambda: "t0")
        before = c.execute("SELECT value FROM meta WHERE key=?", (io.CHOICE_KEY,)).fetchone()[0]
        c.execute("INSERT INTO meta VALUES (?, 'x')", (io.HOLDOUT_KEY,))
        c.commit()
        with pytest.raises(RuntimeError, match="already run"):
            io.run_dev(c, STATIONS, tmp_path / "r.md", lambda: "t1")
        assert c.execute("SELECT value FROM meta WHERE key=?", (io.CHOICE_KEY,)).fetchone()[0] == before


def test_dev_refuses_on_empty_db_and_stores_no_choice(tmp_path):
    with closing(db.connect(tmp_path / "h.db")) as c:
        report = tmp_path / "r.md"
        with pytest.raises(RuntimeError, match="no development rows"):
            io.run_dev(c, STATIONS, report, lambda: "t")
        assert c.execute("SELECT 1 FROM meta WHERE key=?", (io.CHOICE_KEY,)).fetchone() is None
        assert not report.exists()


def test_cli_dev_refuses_on_empty_db(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "REPORT_DIR", tmp_path)
    path = tmp_path / "h.db"
    with closing(db.connect(path)) as c:
        c.commit()
    assert cli.main(["--db", str(path), "makerfill-dev"]) == 2
    out = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert out["status"] == "refused" and "no development rows" in out["error"]


def test_holdout_refuses_when_no_rows_survive_and_stays_unspent(tmp_path):
    with closing(db.connect(tmp_path / "h.db")) as c:
        seed_dev_and_holdout(c)
        io.store_choice(c, mf.GRID[0], "fp", lambda: "t")
        with pytest.raises(RuntimeError, match="no holdout rows"):
            io.run_holdout(c, {}, tmp_path / "r.md", lambda: "t")      # no station config: every row dropped
        assert c.execute("SELECT 1 FROM meta WHERE key=?", (io.HOLDOUT_KEY,)).fetchone() is None
        assert not (tmp_path / "r.md").exists()
