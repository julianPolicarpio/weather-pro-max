from contextlib import closing

from citycast import db
from citycast.backfill import run_chunks
from citycast.http import HttpError
from citycast.sources.kalshi_trades import SOURCE, chunks, fetch_trades, trade_rows

T1 = {"trade_id": "a", "ticker": "T", "created_time": "2026-04-16T04:58:51.284885Z",
      "yes_price_dollars": "0.7100", "no_price_dollars": "0.2900", "count_fp": "187.00",
      "taker_outcome_side": "no", "taker_side": "no", "is_block_trade": False}
T2_LEGACY = {"trade_id": "b", "ticker": "T", "created_time": "2026-04-16T04:00:00Z",
             "yes_price": 70, "count": 3, "taker_side": "yes"}


def test_trade_rows_parse_dollars_fp_and_legacy_fields_sorted_by_time():
    rows = trade_rows("T", [T1, T2_LEGACY, T1])          # T1 twice: de-duplicated by trade_id
    assert [r["trade_id"] for r in rows] == ["b", "a"]
    assert rows[1] == {"trade_id": "a", "ticker": "T", "created_utc": "2026-04-16T04:58:51.284885+00:00",
                       "yes_price": 0.71, "contracts": 187.0, "taker_side": "no"}
    assert rows[0]["yes_price"] == 0.70 and rows[0]["contracts"] == 3.0 and rows[0]["taker_side"] == "yes"


def test_fetch_trades_paginates_both_endpoints_and_tolerates_404():
    calls = []

    class FakePaced:
        def get_json(self, url, params):
            path = url.split("/trade-api/v2")[1]
            calls.append((path, params.get("cursor")))
            if path == "/historical/trades":
                raise HttpError(404, url)
            if params.get("cursor") is None:
                return {"trades": [T1], "cursor": "c2"}
            return {"trades": [T2_LEGACY], "cursor": ""}
    got = fetch_trades(FakePaced(), "T")
    assert calls == [("/markets/trades", None), ("/markets/trades", "c2"), ("/historical/trades", None)]
    assert [t["trade_id"] for t in got] == ["a", "b"]


def test_chunk_logs_a_completed_fetch_even_with_zero_trades(tmp_path):
    class EmptyPaced:
        def get_json(self, url, params):
            return {"trades": [], "cursor": ""}
    with closing(db.connect(tmp_path / "h.db")) as c:
        s = run_chunks(c, chunks(EmptyPaced(), ["T"], lambda: "2026-10-15T00:00:00+00:00"),
                       now_iso=lambda: "2026-10-15T00:00:00+00:00", progress=lambda m: None)
        assert s["errors"] == []
        assert c.execute("SELECT key FROM backfill_log WHERE source=?", (SOURCE,)).fetchall()[0][0] == "T"
        assert c.execute("SELECT n FROM kalshi_trades_fetched WHERE ticker='T'").fetchone()[0] == 0
        assert c.execute("SELECT COUNT(*) FROM kalshi_trades").fetchone()[0] == 0


def test_chunk_stores_trades(tmp_path):
    class OnePaced:
        def get_json(self, url, params):
            return {"trades": [T1] if url.endswith("/markets/trades") else [], "cursor": ""}
    with closing(db.connect(tmp_path / "h.db")) as c:
        run_chunks(c, chunks(OnePaced(), ["T"], lambda: "x"), now_iso=lambda: "x", progress=lambda m: None)
        row = c.execute("SELECT ticker, yes_price, contracts, taker_side FROM kalshi_trades").fetchone()
        assert tuple(row) == ("T", 0.71, 187.0, "no")
