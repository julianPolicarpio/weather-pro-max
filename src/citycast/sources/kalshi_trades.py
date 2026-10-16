"""Kalshi trade tape -> kalshi_trades (maker favourites spec 2026-10-14 §3, §7).

Both endpoints are read and merged by trade_id: /markets/trades serves recent markets, /historical/trades
older ones. Each completed ticker also writes a kalshi_trades_fetched row, so a ticker with zero trades is
still logged as fetched (run_chunks logs a chunk only when it writes at least one row)."""
from datetime import datetime, timezone

from citycast.backfill import Chunk
from citycast.http import HttpError
from citycast.sources.kalshi_markets import KALSHI

SOURCE = "kalshi_trades"
PAGE = 1000
PATHS = ("/markets/trades", "/historical/trades")


def _price(t: dict) -> float:
    if t.get("yes_price_dollars") not in (None, ""):
        return float(t["yes_price_dollars"])
    return float(t["yes_price"]) / 100.0          # legacy integer cents


def _contracts(t: dict) -> float:
    return float(t["count_fp"]) if t.get("count_fp") not in (None, "") else float(t["count"])


def trade_rows(ticker: str, trades: list[dict]) -> list[dict]:
    rows: dict[str, dict] = {}
    for t in trades:
        created = datetime.fromisoformat(t["created_time"].replace("Z", "+00:00")).astimezone(timezone.utc)
        rows[t["trade_id"]] = {"trade_id": t["trade_id"], "ticker": ticker,
                               "created_utc": created.isoformat(), "yes_price": _price(t),
                               "contracts": _contracts(t),
                               "taker_side": t.get("taker_outcome_side") or t.get("taker_side")}
    return sorted(rows.values(), key=lambda r: (datetime.fromisoformat(r["created_utc"]), r["trade_id"]))


def fetch_trades(paced, ticker: str) -> list[dict]:
    out: list[dict] = []
    for path in PATHS:
        cursor = None
        while True:
            params = {"ticker": ticker, "limit": PAGE}
            if cursor:
                params["cursor"] = cursor
            try:
                j = paced.get_json(KALSHI + path, params)
            except HttpError as e:
                if e.status == 404:
                    break
                raise
            out.extend(j.get("trades") or [])
            cursor = j.get("cursor") or None
            if not cursor:
                break
    return out


def chunks(paced, tickers: list[str], now_iso) -> list[Chunk]:
    out = []
    for ticker in tickers:
        def run(ticker=ticker):
            rows = trade_rows(ticker, fetch_trades(paced, ticker))
            return [("kalshi_trades", rows),
                    ("kalshi_trades_fetched", [{"ticker": ticker, "n": len(rows), "fetched_at": now_iso()}])]
        out.append(Chunk(SOURCE, ticker, False, run))
    return out
