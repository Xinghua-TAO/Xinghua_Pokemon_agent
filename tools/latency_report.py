"""Decision time, fallbacks and v3 analysis cost, from the agent's traces.

    python -m tools.latency_report                      # logs/decisions/*.jsonl
    python -m tools.latency_report --since 2026-12-01T10:00 --dir logs/replay

Per agent version and phase (draft / team_preview / battle): number of
decisions, p50 / p95 / p99 of the whole decision time (state preparation,
analysis, model calls, retries, validation), internal fallbacks, decisions
that needed a second model attempt, and for v3 the scenario-analysis time
and how often the review call ran. Fallbacks here are the agent's own
(no valid answer in time); deadline misses confirmed by the server are not
in these traces. Percentiles are reported only when there are enough
decisions for them to mean something (p95 from 20, p99 from 100).
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[index]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dir", default=str(ROOT / "logs" / "decisions"))
    parser.add_argument("--since", help="only decisions at/after this time (local unless an offset is given)")
    args = parser.parse_args(argv)
    cutoff = None
    if args.since:
        cutoff = datetime.fromisoformat(args.since)
        if cutoff.tzinfo is None:
            cutoff = cutoff.astimezone()
    groups: dict[tuple[str, str], dict] = defaultdict(lambda: {"seconds": [], "fallbacks": 0, "retries": 0,
                                                               "analysis": [], "reviews": 0, "changed": 0})
    for path in sorted(glob.glob(str(Path(args.dir) / "*.jsonl"))):
        for line in open(path, encoding="utf-8"):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if cutoff is not None:
                try:
                    if datetime.fromisoformat(row.get("t", "")) < cutoff:
                        continue
                except ValueError:
                    continue
            phase = str(row.get("phase") or "")
            phase = "battle" if phase.startswith("turn") else phase
            group = groups[(row.get("profile") or "v2", phase)]
            group["seconds"].append(float(row.get("seconds") or 0))
            group["fallbacks"] += bool(row.get("fallback"))
            group["retries"] += len(row.get("attempts") or []) > 1
            scenarios = row.get("scenarios") or {}
            if scenarios.get("seconds") is not None:
                group["analysis"].append(float(scenarios["seconds"]))
            review = row.get("review") or {}
            if review.get("attempts"):
                group["reviews"] += 1
                group["changed"] += bool(review.get("changed"))
    if not groups:
        print(f"No traces in {args.dir}")
        return 1
    print(f"{'version':8s} {'phase':13s} {'n':>5s} {'p50':>6s} {'p95':>6s} {'p99':>6s} {'max':>6s} "
          f"{'fallback':>8s} {'2nd try':>7s} {'analysis p50/max':>17s} {'reviews (changed)':>18s}")
    for (profile, phase), g in sorted(groups.items()):
        values = g["seconds"]
        n = len(values)
        p95 = f"{percentile(values, 0.95):6.1f}" if n >= 20 else f"{'-':>6s}"
        p99 = f"{percentile(values, 0.99):6.1f}" if n >= 100 else f"{'-':>6s}"
        analysis = (f"{percentile(g['analysis'], 0.5):.2f}/{max(g['analysis']):.2f}s" if g["analysis"] else "-")
        reviews = f"{g['reviews']} ({g['changed']})" if g["reviews"] else "-"
        print(f"{profile:8s} {phase:13s} {n:5d} {percentile(values, 0.5):6.1f} {p95} {p99} {max(values):6.1f} "
              f"{g['fallbacks']:8d} {g['retries']:7d} {analysis:>17s} {reviews:>18s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
