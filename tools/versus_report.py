"""Sum up v2-vs-v3 self-play (POKEMON_VERSUS=v2,v3).

    python -m tools.versus_report                       # logs/versus/results.jsonl
    python -m tools.versus_report --since 2026-12-01T10:00   # local time
    python -m tools.versus_report --candidate v3        # whose win rate to report (default: the second name)
    python -m tools.versus_report --revision 3.1        # only games played by this build of the candidate
                                                       # (rows without a revision are the first build, 3.0)

Each seat of a self-play game appends one row (agent/pokemon/agent.py): the
version it played and its result. The two seats of a game play different
versions, so each finished game is one trial: did the candidate win? Which
seat plays which version comes from a hash of the session id, so seats and
draft order balance out across games; the report also splits by who drafted
first. Draws, games without a result and inconsistent rows are listed and
left out. Games are the unit: turns of one game are never counted as
separate trials.

Reported: the candidate's win rate with a Wilson 95% interval, an exact
two-sided binomial test against 50%, fallbacks per version, and turns. As a
guide (two-sided alpha 0.05, 80% power): about 200 games detect a true 60%
win rate, 85 detect 65%, 50 detect 70%. A pilot of 20-30 games only catches
a large effect or a clear regression.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from tools.ab_report import FLIP, binomial_p, load, since_filter, wilson

DEFAULT = Path(__file__).resolve().parent.parent / "logs" / "versus" / "results.jsonl"


def games(rows: list[dict], candidate: str) -> tuple[list[dict], list[str]]:
    """One entry per game, from the candidate's point of view."""
    by_session = defaultdict(list)
    for row in rows:
        by_session[row.get("session_id")].append(row)
    out, problems = [], []
    for session, seats in by_session.items():
        seats = list({r.get("seat"): r for r in seats}.values())  # one row per seat
        profiles = [r.get("profile") for r in seats]
        if len(seats) == 2 and profiles[0] == profiles[1]:
            problems.append(f"{session}: both seats played {profiles[0]}")
            continue
        mine = next((r for r in seats if r.get("profile") == candidate), None)
        other = next((r for r in seats if r.get("profile") != candidate), None)
        result = mine.get("result") if mine else FLIP.get(other.get("result")) if other else None
        if mine and other and FLIP.get(other.get("result")) != mine.get("result"):
            problems.append(f"{session}: seats disagree ({mine.get('result')} vs {other.get('result')})")
            continue
        if result not in ("win", "loss", "draw"):
            problems.append(f"{session}: no result ({result}, {(mine or other).get('termination')})")
            continue
        drafted_first = mine.get("drafted_first") if mine else (
            None if other.get("drafted_first") is None else not other.get("drafted_first"))
        out.append({"session_id": session, "result": result, "candidate_drafted_first": drafted_first,
                    "opponent": (other or {}).get("profile") or next(p for p in (mine.get("versus") or []) if p != candidate),
                    "fallbacks": {r.get("profile"): r.get("fallbacks") or 0 for r in seats},
                    "seats_reported": len(seats), "started_at": (mine or other).get("started_at")})
    return out, problems


def summary(label: str, candidate: str, entries: list[dict]) -> str:
    wins = sum(e["result"] == "win" for e in entries)
    losses = sum(e["result"] == "loss" for e in entries)
    draws = len(entries) - wins - losses
    n = wins + losses
    if n == 0:
        return f"{label}: no decided games"
    lo, hi = wilson(wins, n)
    return (f"{label}: {candidate} won {wins} of {n} ({wins / n:.0%}; 95% CI {lo:.0%}-{hi:.0%}; "
            f"p = {binomial_p(wins, n):.3f} vs 50%)" + (f", {draws} draws left out" if draws else ""))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("path", nargs="?", default=str(DEFAULT))
    parser.add_argument("--since", help="only games started at/after this time, e.g. 2026-12-01T10:00 (local)")
    parser.add_argument("--candidate", help="the version whose win rate is reported (default: the second in "
                                            "POKEMON_VERSUS, e.g. v3)")
    parser.add_argument("--revision", help="only games where the candidate played this revision (see profile.py)")
    args = parser.parse_args(argv)
    path = Path(args.path)
    if not path.exists():
        print(f"No versus results yet ({path}). Run the agent with POKEMON_VERSUS=v2,v3 and play self-play matches.")
        return 1
    rows = since_filter(load(path), args.since)
    candidate = args.candidate or next((r["versus"][1] for r in rows if r.get("versus")), "v3")
    revision_of = lambda r: r.get("revision") or ("3.0" if r.get("profile") == "v3" else "2")
    by_session: dict[str, set] = defaultdict(set)
    for r in rows:
        if r.get("profile") == candidate:
            by_session[r.get("session_id")].add(revision_of(r))
    revisions = sorted({rev for revs in by_session.values() for rev in revs})
    if args.revision:
        keep = {sid for sid, revs in by_session.items() if args.revision in revs}
        rows = [r for r in rows if r.get("session_id") in keep]
    elif len(revisions) > 1:
        print(f"NOTE: these results mix {candidate} revisions {revisions}; use --revision to report one build.")
    entries, problems = games(rows, candidate)
    print(f"{len(entries)} games with a result ({path})")
    print(summary("All games", candidate, entries))
    for first, label in ((True, f"{candidate} drafted first"), (False, f"{candidate} drafted second")):
        part = [e for e in entries if e["candidate_drafted_first"] is first]
        if part:
            print(summary(f"  {label}", candidate, part))
    totals: dict[str, int] = defaultdict(int)
    for e in entries:
        for profile, count in e["fallbacks"].items():
            totals[profile] += count
    print("Fallback decisions per version: " + (", ".join(f"{p} {c}" for p, c in sorted(totals.items())) or "none"))
    one_seat = sum(e["seats_reported"] == 1 for e in entries)
    if one_seat:
        print(f"Games where only one seat reported: {one_seat}")
    if problems:
        print(f"Left out ({len(problems)}):")
        for p in problems:
            print("  " + p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
