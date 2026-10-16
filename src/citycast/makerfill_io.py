# src/citycast/makerfill_io.py
"""Database side of the maker favourites study: inputs, fetch coverage, once-only holdout (spec §6–§8)."""
import json
from pathlib import Path

from citycast import makerfill as mf
from citycast.makerfill_report import render_dev, render_holdout
from citycast.sources.kalshi_trades import SOURCE

CHOICE_KEY = "makerfill_choice"
HOLDOUT_KEY = "makerfill_holdout_run_at"
MAX_MISSING = 0.02

_CANDIDATES = """SELECT DISTINCT ticker FROM decision_rows
  WHERE event_date >= ? AND event_date < ? AND bid IS NOT NULL AND ask IS NOT NULL AND mid IS NOT NULL
    AND mid >= ? AND mid < ? AND ask - bid >= ? ORDER BY ticker"""
_ROWS = """SELECT d.ticker, d.asof_utc, d.station, d.metric, d.event_date, d.bid, d.ask, d.mid, d.won,
  m.close_time FROM decision_rows d JOIN kalshi_markets m ON m.ticker = d.ticker
  WHERE d.event_date >= ? AND d.event_date < ? AND d.ticker = ? ORDER BY d.asof_utc"""


def candidate_tickers(conn, start: str, end: str) -> list[str]:
    """Tickers eligible under any grid variant, ignoring the stale-quote guard (it needs the trades)."""
    hi = max(v.band_hi for v in mf.GRID)
    args = (start, end, mf.BAND_LO - mf.EPS, hi - mf.EPS, mf.MIN_SPREAD - mf.EPS)
    return [r[0] for r in conn.execute(_CANDIDATES, args)]


def load_rows(conn, stations: dict, start: str, end: str, tickers) -> list[dict]:
    out = []
    for t in tickers:
        for r in conn.execute(_ROWS, (start, end, t)):
            if r["station"] in stations:
                out.append({**dict(r), "std_utc_offset": stations[r["station"]].std_utc_offset})
    if any(not (start <= r["event_date"] < end) for r in out):      # belt and braces for the holdout wall
        raise RuntimeError("row outside its window")
    return out


def fetched(conn, tickers) -> set[str]:
    done = {r[0] for r in conn.execute("SELECT key FROM backfill_log WHERE source=?", (SOURCE,))}
    return {t for t in tickers if t in done}


def load_trades(conn, tickers) -> dict[str, list[mf.Trade]]:
    out = {}
    for t in tickers:
        rows = conn.execute("SELECT created_utc, yes_price, contracts, taker_side FROM kalshi_trades "
                            "WHERE ticker=?", (t,)).fetchall()
        out[t] = sorted((mf.Trade(mf.utc(r[0]), r[1], r[2], r[3]) for r in rows), key=lambda x: x.created)
    return out


def ensure_holdout_not_run(conn) -> None:
    if conn.execute("SELECT 1 FROM meta WHERE key=?", (HOLDOUT_KEY,)).fetchone():
        raise RuntimeError("maker-favourites holdout already run; the holdout is spent")


def store_choice(conn, v: mf.Variant, fp: str, now_iso) -> None:
    value = json.dumps({"price": v.price, "cancel": v.cancel, "band_hi": v.band_hi, "fingerprint": fp,
                        "chosen_at": now_iso()})
    with conn:
        conn.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (CHOICE_KEY, value))


def load_choice(conn) -> tuple[mf.Variant, str]:
    row = conn.execute("SELECT value FROM meta WHERE key=?", (CHOICE_KEY,)).fetchone()
    if row is None:
        raise RuntimeError("no makerfill_choice stored; run makerfill-dev first")
    d = json.loads(row[0])
    return mf.Variant(d["price"], d["cancel"], d["band_hi"]), d["fingerprint"]


def _inputs(conn, stations, start, end):
    cand = candidate_tickers(conn, start, end)
    done = fetched(conn, cand)
    keep = [t for t in cand if t in done]
    return cand, len(cand) - len(keep), load_rows(conn, stations, start, end, keep), load_trades(conn, keep)


def run_dev(conn, stations: dict, report_path, now_iso) -> dict:
    ensure_holdout_not_run(conn)
    cand, excluded, rows, trades = _inputs(conn, stations, mf.DEV_START, mf.DEV_END)
    if not rows:
        raise RuntimeError("no development rows with a completed trade fetch; run trades-backfill first")
    by_variant = {v: mf.simulate(rows, trades, v) for v in mf.GRID}
    choice = mf.choose(by_variant)
    fp = mf.fingerprint(rows, trades)
    run_at = now_iso()
    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_dev({v: mf.summary(rs) for v, rs in by_variant.items()}, choice, fp, excluded,
                               len(cand), run_at))
    store_choice(conn, choice, fp, now_iso)
    return {"choice": choice.key, "fingerprint": fp, "candidates": len(cand), "excluded": excluded,
            "report": str(path)}


def run_holdout(conn, stations: dict, report_path, now_iso) -> dict:
    ensure_holdout_not_run(conn)
    choice, fp = load_choice(conn)
    cand, excluded, rows, trades = _inputs(conn, stations, mf.HOLD_START, mf.HOLD_END)
    if not cand:
        raise RuntimeError("no holdout candidate tickers; build decision_rows for the holdout window and "
                           "run trades-backfill first")
    if excluded / len(cand) > MAX_MISSING:
        raise RuntimeError(f"{excluded} of {len(cand)} holdout tickers missing a trade fetch "
                           f"(> {MAX_MISSING:.0%}); run trades-backfill again")
    if not rows:
        raise RuntimeError("no holdout rows survived the station filter; check config/citycast_stations.yaml")
    s = mf.summary(mf.simulate(rows, trades, choice))
    run_at = now_iso()
    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_holdout(s, choice, fp, excluded, len(cand), run_at))
    with conn:
        conn.execute("INSERT INTO meta VALUES (?, ?)", (HOLDOUT_KEY, run_at))
    p = s["primary"]
    return {"pass": mf.passes(s), "variant": choice.key, "mean": p["mean"], "lo": p["lo"], "hi": p["hi"],
            "n": p["n"], "fills": s["fills"], "report": str(path)}
