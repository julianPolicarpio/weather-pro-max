"""Markdown reports for the maker favourites study (spec §5, §6)."""
from citycast import makerfill as mf


def _c(d: dict) -> str:
    if d["mean"] is None:
        return f'— (n={d["n"]})'
    return f'{100 * d["mean"]:+.2f}¢ [{100 * d["lo"]:+.2f}, {100 * d["hi"]:+.2f}] (n={d["n"]})'


def _rate(s: dict) -> str:
    return "—" if s["fill_rate"] is None else f'{100 * s["fill_rate"]:.1f}%'


def render_dev(summaries: dict, choice, fp: str, excluded: int, candidates: int, run_at: str) -> str:
    lines = ["# Maker favourites — development run", "",
             f"Run at {run_at}. Event dates {mf.DEV_START} to {mf.DEV_END} (exclusive). "
             f"Inputs fingerprint `{fp}`.",
             f"Candidate tickers: {candidates}; excluded for a missing trade fetch: {excluded}.", "",
             "| variant | postings | fills | fill rate | profit per posting [95% CI] |",
             "|---|---|---|---|---|"]
    for v in mf.GRID:
        s = summaries[v]
        mark = " **(chosen)**" if v == choice else ""
        lines.append(f'| `{v.key}`{mark} | {s["primary"]["n"]} | {s["fills"]} | {_rate(s)} | {_c(s["primary"])} |')
    lines += ["", f"Chosen: `{choice.key}` (highest mean profit per posted order; ties: more fills, "
                  "then grid order). Profit is cents per posted order after a 1¢ maker fee.", ""]
    return "\n".join(lines)


def render_holdout(s: dict, choice, fp: str, excluded: int, candidates: int, run_at: str) -> str:
    a = s["adverse_selection"]
    adv = ("—" if a["diff"] is None else
           f'{100 * a["hit_filled"]:.1f}% filled vs {100 * a["hit_all"]:.1f}% all: '
           f'{100 * a["diff"]:+.1f} pts [{100 * a["lo"]:+.1f}, {100 * a["hi"]:+.1f}]')
    verdict = "PASS" if mf.passes(s) else "FAIL"
    lines = ["# Maker favourites — holdout (once only)", "",
             f"Run at {run_at}. Event dates {mf.HOLD_START} to {mf.HOLD_END} (exclusive). "
             f"Variant `{choice.key}`. Development fingerprint `{fp}`.",
             f"Candidate tickers: {candidates}; excluded for a missing trade fetch: {excluded}.", "",
             f"**Result: {verdict}**: profit per posted order {_c(s['primary'])}. "
             "Pass rule: the CI's lower end is above 0.", "",
             "| measure | value |", "|---|---|",
             f"| fill rate | {_rate(s)} ({s['fills']} fills) |",
             f"| adverse selection (win rate) | {adv} |",
             f"| pre-day postings | {_c(s['pre_day'])} |",
             f"| same-day postings | {_c(s['same_day'])} |",
             f"| mid 60–85¢ | {_c(s['band_60_85'])} |",
             f"| mid 85–95¢ | {_c(s['band_85_95'])} |",
             f"| policy (first 3 per UTC day) | {_c(s['policy'])} |",
             f"| shadow single pick per day | {_c(s['shadow'])} |", "",
             "A pass is evidence for building Phase 2, not a real-money unlock: the sandbox gates "
             "(at least 100 settled paper bets, profit CI above 0, Brier-vs-market CI below 0) still apply.", ""]
    return "\n".join(lines)
