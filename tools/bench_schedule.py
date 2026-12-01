"""plan / run / report for tools.agent_benchmark (see docs/v3_2.md, "Benchmark").

plan    writes a frozen schedule: 80 slots, 40 per primary matchup
        (A: V3_NEXT vs V3_BASELINE, B: V3_NEXT vs V2_BASELINE), each matchup
        stratified 20/20 by whether V3_NEXT drafts first, order shuffled with
        a saved seed, plus the analysis plan fixed before any outcome is seen.
run     checks the builds and the schedule, then starts the runtime with the
        wrapper agent (tools/bench_agent.py). The platform needs you to create
        the Testing matches (both seats "Mine (self-hosted)").
report  W-D-L, mean score and the prespecified decision per matchup, never
        pooled across opponents, with timeouts, fallbacks, bank, latency,
        model calls and tokens, data completeness and every exclusion.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench"

ANALYSIS_PLAN = {
    "primary_outcome": "V3_NEXT's official match score per game: win 1, draw 0.5, loss 0",
    "comparisons": {"A": "V3_NEXT vs V3_BASELINE", "B": "V3_NEXT vs V2_BASELINE"},
    "superiority_rule": "for each comparison, the one-sided 97.5% lower confidence bound of the mean score, from a "
                        "bootstrap stratified by draft order (10,000 resamples within strata), must exceed 0.5. "
                        "Superiority to both baselines requires both bounds above 0.5 (two one-sided 2.5% tests, "
                        "familywise error at most 5% by construction). Chosen before any outcome.",
    "sensitivity": ["exact two-sided binomial test on decisive games", "stratum-balanced mean (mean of the two "
                    "draft-order stratum means)", "all valid games including any outside the planned strata"],
    "valid_game": "an official result is known for the game (from either seat); a session whose two seats report "
                  "conflicting results or builds is a data problem: listed, not scored",
    "failures": "crashes, illegal actions, timeouts and bank exhaustion count by the official result",
    "unresolved": "games cancelled without an official result are unresolved (not draws); they count toward the "
                  "cap and are reported; no replacement slots",
    "cap": "80 attempted slots in total (40 per comparison); the run is not extended after seeing results",
    "not_a_claim": "failing the rule means improvement is not established; it does not show equality or "
                   "non-inferiority. A pilot that guides new code becomes development data.",
}


def schedule_hash(schedule: dict) -> str:
    body = {k: v for k, v in schedule.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def _latest_manifest(label: str) -> dict:
    found = sorted((BENCH / "manifests").glob(f"{label}-*.json"), key=lambda p: json.loads(p.read_text())["created_at"])
    if not found:
        raise SystemExit(f"no frozen build for {label}: run tools.agent_benchmark freeze")
    return json.loads(found[-1].read_text())


def plan(name: str, seed: int, slots_per_matchup: int = 40, matchups: tuple[str, ...] = ("A", "B")) -> Path:
    path = BENCH / "schedules" / f"{name}.json"
    if path.exists():
        raise SystemExit(f"{path} exists: a frozen schedule is never overwritten")
    builds = {}
    for label in ("V3_NEXT", "V3_BASELINE", "V2_BASELINE"):
        manifest = _latest_manifest(label)
        builds[label] = {"build_id": manifest["build_id"], "profile": manifest["profile"],
                         "revision": manifest.get("revision"), "source_sha256": manifest["source_sha256"]}
    rng = random.Random(seed)
    slots = []
    for matchup in matchups:
        for next_first in (True, False):
            for _ in range(slots_per_matchup // 2):
                slots.append({"matchup": matchup, "next_drafts_first": next_first,
                              "stratum": f"{matchup}-{'NEXT first' if next_first else 'NEXT second'}"})
    rng.shuffle(slots)
    for index, slot in enumerate(slots, start=1):
        slot["slot"] = index
    schedule = {
        "name": name, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": seed,
        "design": "stratified randomization: the platform draws each game's card pool and cannot replay pools or "
                  "seeds, so this is not a mirrored experiment. Each slot fixes the matchup and whether V3_NEXT "
                  "drafts first; the wrapper assigns builds to seats from the actual first drafter.",
        "builds": builds,
        "matchups": {"A": {"candidate": "V3_NEXT", "baseline": "V3_BASELINE"},
                     "B": {"candidate": "V3_NEXT", "baseline": "V2_BASELINE"}},
        "resources": "same model and per-phase settings for every build (.env, recorded in each manifest), the "
                     "platform's deadlines and bank, the runtime's own concurrency; extra model calls by a build "
                     "are allowed within those limits and are measured, not equalised",
        "memory_policy": "empty cross-game memory for every game (self-play sends no opponent names; each game gets a "
                         "fresh directory); within-game history and plans as each build does them",
        "slots": slots,
        "analysis_plan": {**ANALYSIS_PLAN, "comparisons": {m: ANALYSIS_PLAN["comparisons"][m] for m in matchups},
                          "cap": f"{len(slots)} attempted slots in total ({slots_per_matchup} per comparison); the run is "
                                 "not extended after seeing results"},
    }
    schedule["hash"] = schedule_hash(schedule)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(schedule, indent=1) + "\n")
    path.chmod(0o444)
    print(f"froze {path} ({len(slots)} slots; hash {schedule['hash'][:12]})")
    return path


def run(schedule_path: Path) -> int:
    from tools.agent_benchmark import validate
    from tools.bench_agent import load_schedule
    schedule = load_schedule(schedule_path)
    ok = all(validate(BENCH / "manifests" / f"{b['build_id']}.json") for b in schedule["builds"].values())
    if not ok:
        print("a build failed validation: not starting")
        return 1
    print(f"schedule {schedule['name']} verified (hash {schedule['hash'][:12]}). Starting the runtime; create the "
          "Testing matches on the platform (both seats 'Mine (self-hosted)'). Ctrl+C stops it.")
    env = {**__import__("os").environ, "BENCH_SCHEDULE": str(schedule_path)}
    # The platform's assignment listing took 23 s under load on 2026-11-30 (the SDK default wait is 10 s).
    env.setdefault("ALTRUAGENT_TIMEOUT_SECONDS", "60")
    # The platform's agent login sometimes times out at startup; the runtime then exits at once. Retry a
    # startup failure (an exit within 90 s) up to 20 times, 30 s apart; a runtime that ran longer is not restarted.
    import time
    for attempt in range(1, 21):
        started = time.monotonic()
        code = subprocess.call([sys.executable, "-u", "-m", "agent", "--match", "--agent", "tools.bench_agent"],
                               cwd=ROOT, env=env)
        if code == 0 or time.monotonic() - started > 90:
            return code
        print(f"runtime exited at startup (code {code}, attempt {attempt}/20); retrying in 30 s", flush=True)
        time.sleep(30)
    return code


# ------------------------------------------------------------------ report

def _bootstrap_lower(by_stratum: dict[str, list[float]], reps: int = 10000, seed: int = 20261130) -> tuple:
    rng = random.Random(seed)
    means = []
    strata = [v for v in by_stratum.values() if v]
    n = sum(len(v) for v in strata)
    for _ in range(reps):
        total = 0.0
        for values in strata:
            total += sum(rng.choice(values) for _ in values)
        means.append(total / n)
    means.sort()
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def _binomial_two_sided(wins: int, n: int) -> float:
    if n == 0:
        return 1.0
    probs = [math.comb(n, k) / 2 ** n for k in range(n + 1)]
    return min(1.0, sum(q for q in probs if q <= probs[wins] * (1 + 1e-9)))


def _pct(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, max(0, round(q * (len(values) - 1))))] if values else float("nan")


def required_games(p: float, joint_power: float = 0.8, alpha_one_sided: float = 0.025) -> int:
    """Games per comparison so that BOTH one-sided bounds exceed 0.5 with the joint power, assuming
    independent comparisons, no draws and a true win rate p (normal approximation)."""
    per = math.sqrt(joint_power)
    z_a = statistics.NormalDist().inv_cdf(1 - alpha_one_sided)
    z_b = statistics.NormalDist().inv_cdf(per)
    return math.ceil(((z_a * 0.5 + z_b * math.sqrt(p * (1 - p))) / (p - 0.5)) ** 2)


def report(schedule_path: Path) -> int:
    from tools.bench_agent import load_schedule, run_dir
    schedule = load_schedule(schedule_path)
    directory = run_dir(schedule)
    rows = [json.loads(line) for line in open(directory / "results.jsonl", encoding="utf-8")] \
        if (directory / "results.jsonl").exists() else []
    claims = json.loads((directory / "claims.json").read_text())["claims"] if (directory / "claims.json").exists() else {}
    attempted = {sid: c for sid, c in claims.items() if c.get("slot")}
    unscheduled = [sid for sid, c in claims.items() if not c.get("slot")]
    by_session: dict[str, dict[int, dict]] = defaultdict(dict)
    duplicates = 0
    for row in rows:
        if row["seat"] in by_session[row["session_id"]]:
            duplicates += 1
            continue
        by_session[row["session_id"]][row["seat"]] = row
    games, problems = [], []
    for sid, claim in attempted.items():
        seats = by_session.get(sid, {})
        nxt = next((r for r in seats.values() if r["label"] == "V3_NEXT"), None)
        base = next((r for r in seats.values() if r["label"] != "V3_NEXT"), None)
        if not seats:
            problems.append(f"slot {claim['slot']} ({sid[:8]}): no result recorded (unresolved)")
            continue
        labels = sorted(r["label"] for r in seats.values())
        if len(seats) == 2 and labels.count("V3_NEXT") != 1:
            problems.append(f"slot {claim['slot']} ({sid[:8]}): conflicting builds {labels}")
            continue
        score = nxt["score"] if nxt and nxt["score"] is not None else (
            1 - base["score"] if base and base["score"] is not None else None)
        if nxt and base and nxt["score"] is not None and base["score"] is not None and nxt["score"] + base["score"] != 1:
            problems.append(f"slot {claim['slot']} ({sid[:8]}): seats disagree on the result")
            continue
        if score is None:
            problems.append(f"slot {claim['slot']} ({sid[:8]}): no official result (unresolved)")
            continue
        games.append({"slot": claim["slot"], "matchup": claim["matchup"], "stratum": claim["stratum"],
                      "score": score, "next": nxt, "base": base, "session": sid,
                      "next_drafted_first": (nxt or {}).get("drafted_first")})
    print(f"schedule {schedule['name']}: {len(attempted)} of {len(schedule['slots'])} slots attempted, "
          f"{len(games)} valid games, {len(problems)} not scored, {len(unscheduled)} unscheduled games past the cap, "
          f"{duplicates} duplicate result rows ignored")
    status = ("PILOT COMPLETED" if len(attempted) >= len(schedule["slots"]) else
              "PILOT PARTIALLY COMPLETED" if attempted else "PILOT READY (no games yet)")
    print(status)
    print(f"\n{'comparison':28s} {'W-D-L':9s} {'score':6s} {'valid':6s} {'95% CI':13s} {'97.5% LB':9s} "
          f"{'superior?':9s} {'timeouts':8s} {'p95 turn s':10s} {'tokens/game':12s}")
    out = {}
    for matchup in schedule["analysis_plan"]["comparisons"]:
        part = [g for g in games if g["matchup"] == matchup]
        title = schedule["analysis_plan"]["comparisons"][matchup]
        if not part:
            print(f"{title:28s} no valid games yet")
            continue
        w = sum(g["score"] == 1 for g in part)
        d = sum(g["score"] == 0.5 for g in part)
        l_ = sum(g["score"] == 0 for g in part)
        mean = sum(g["score"] for g in part) / len(part)
        strata = defaultdict(list)
        for g in part:
            strata[g["stratum"]].append(g["score"])
        lo, hi = _bootstrap_lower(strata)
        timeouts = sum(1 for g in part for r in (g["next"], g["base"]) if r and r.get("termination")
                       and r["termination"] not in ("completed",))
        turns = [s for g in part if g["next"] for s in g["next"]["seconds_by_phase"].get("battle", [])]
        tokens = [g["next"]["input_tokens"] + g["next"]["output_tokens"] for g in part if g["next"]]
        verdict = "YES" if lo > 0.5 else "no"
        print(f"{title:28s} {w}-{d}-{l_:<5d} {mean:.3f}  {len(part):<6d} {lo:.2f}-{hi:.2f}    {lo:.3f}     "
              f"{verdict:9s} {timeouts:<8d} {_pct(turns, .95):<10.1f} {statistics.mean(tokens) if tokens else 0:<12.0f}")
        decisive = w + l_
        stratum_means = [sum(v) / len(v) for v in strata.values() if v]
        out[matchup] = {"W": w, "D": d, "L": l_, "mean": mean, "n": len(part), "ci95": [lo, hi], "lb975": lo,
                        "superior": lo > 0.5, "binomial_p_decisive": _binomial_two_sided(w, decisive),
                        "stratum_balanced_mean": sum(stratum_means) / len(stratum_means),
                        "strata": {k: len(v) for k, v in strata.items()}}
    planned = list(schedule["analysis_plan"]["comparisons"])
    both = all(out.get(m, {}).get("superior") for m in planned)
    print(f"\nSuperior to {'BOTH baselines' if len(planned) > 1 else 'the baseline'} (prespecified rule): "
          f"{'YES' if both else 'not established'}")
    for matchup, res in out.items():
        print(f"  {matchup}: sensitivity: exact binomial p (decisive games) {res['binomial_p_decisive']:.3f}; "
              f"stratum-balanced mean {res['stratum_balanced_mean']:.3f}; strata {res['strata']}")
    # secondary diagnostics, per build, never pooled across opponents
    print("\nPer build (all valid games):")
    per_build = defaultdict(lambda: {"fallbacks": 0, "games": 0, "bank": [], "calls": 0, "in": 0, "out": 0,
                                     "phase": defaultdict(list), "incomplete": 0, "terminations": Counter()})
    for g in games:
        for r in (g["next"], g["base"]):
            if not r:
                continue
            b = per_build[r["label"]]
            b["games"] += 1
            b["fallbacks"] += r.get("fallbacks") or 0
            if r.get("bank_seconds_left") is not None:
                b["bank"].append(r["bank_seconds_left"])
            b["calls"] += r.get("calls") or 0
            b["in"] += r.get("input_tokens") or 0
            b["out"] += r.get("output_tokens") or 0
            for phase, values in (r.get("seconds_by_phase") or {}).items():
                b["phase"][phase] += values
            b["incomplete"] += not all((r.get("complete") or {}).values())
            b["terminations"][r.get("termination")] += 1
    for label, b in per_build.items():
        phases = "; ".join(f"{p} median {statistics.median(v):.1f}/p95 {_pct(v, .95):.1f}/max {max(v):.1f}s"
                           for p, v in sorted(b["phase"].items()) if v)
        print(f"  {label}: {b['games']} seat-games; fallbacks {b['fallbacks']}; lowest bank left "
              f"{min(b['bank']) if b['bank'] else 'n/a'}; calls/game {b['calls'] / max(1, b['games']):.1f}; tokens/game "
              f"in {b['in'] / max(1, b['games']):.0f} out {b['out'] / max(1, b['games']):.0f}; terminations "
              f"{dict(b['terminations'])}; incomplete terminal data {b['incomplete']}\n      {phases}")
    first = Counter((g["matchup"], g["stratum"], g["next_drafted_first"]) for g in games)
    print("\nDraft-order assignment check (stratum, V3_NEXT actually drafted first):",
          dict(sorted((f"{k[1]}: {k[2]}", v) for k, v in first.items())))
    if problems:
        print("\nNot scored:")
        for p in problems:
            print("  " + p)
    print("\nConfirmation sizing (games per comparison for 80% joint power, both one-sided 97.5% bounds > 0.5, no "
          "draws, normal approximation): " + ", ".join(f"true score {p}: {required_games(p)}" for p in (0.55, 0.6, 0.65,
                                                                                                         0.7)))
    report_path = BENCH / "reports" / f"{schedule['name']}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({"status": status, "comparisons": out, "problems": problems,
                                       "attempted": len(attempted), "valid": len(games)}, indent=1) + "\n")
    return 0


# ------------------------------------------------------------------ CLI wiring (tools.agent_benchmark)

def add_commands(sub) -> None:
    p = sub.add_parser("plan")
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=20261130)
    p.add_argument("--slots-per-matchup", type=int, default=40)
    p.add_argument("--matchups", default="A,B", help="A = V3_NEXT vs V3_BASELINE, B = V3_NEXT vs V2_BASELINE")
    p = sub.add_parser("run")
    p.add_argument("--schedule", type=Path, required=True)
    p = sub.add_parser("report")
    p.add_argument("--schedule", type=Path, required=True)


def dispatch(args) -> int:
    if args.command == "plan":
        plan(args.name, args.seed, args.slots_per_matchup, tuple(m.strip() for m in args.matchups.split(",")))
        return 0
    if args.command == "run":
        return run(args.schedule)
    if args.command == "report":
        return report(args.schedule)
    raise SystemExit(f"unknown command {args.command}")
