"""How often the opponent's real action pair was among v3's opponent plans.

    python -m tools.scenario_coverage               # 4, 6 and 8 plans, all recorded v2-vs-v3 games
    python -m tools.scenario_coverage --plans 6 --misses

Rebuilds every v3 turn of the self-play games in logs/versus/results.jsonl
from the recorded observation (logs/raw), runs scenario.opponent_scenarios,
and checks whether the v2 seat's submitted pair (moves and targets; a switch
counts as "switch") is one of the plans. Games are split in two halves by a
hash of the session id, so a change tuned on one half can be checked on the
other. This measures anticipation of THIS opponent (v2); tournament
opponents may behave differently.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
from collections import Counter
from pathlib import Path

from agent.pokemon import dex, scenario as sc
from agent.pokemon.analysis import battle_facts, fresh_from_log
from agent.pokemon.cards import CardBook, species_key
from agent.pokemon.views import my_side_id
from tools.validate_turns import _decisions

ROOT = Path(__file__).resolve().parent.parent


def cases():
    rows = [json.loads(line) for line in open(ROOT / "logs/versus/results.jsonl", encoding="utf-8") if line.strip()]
    seats: dict[str, dict[int, str]] = {}
    for row in rows:
        seats.setdefault(row["session_id"], {})[row["seat"]] = row["profile"]
    book = CardBook()
    for session, profiles in seats.items():
        if sorted(profiles.values()) != ["v2", "v3"]:
            continue
        mine = next(s for s, p in profiles.items() if p == "v3")
        try:
            ours = _decisions(Path(glob.glob(str(ROOT / f"logs/raw/*{session}*_seat{mine}.jsonl"))[0]))
            theirs = _decisions(Path(glob.glob(str(ROOT / f"logs/raw/*{session}*_seat{1 - mine}.jsonl"))[0]))
        except IndexError:
            continue
        for turn, decision in ours.items():
            if turn not in theirs:
                continue
            obs = decision["raw"]["observation"]
            facts = battle_facts(obs, book, my_side_id(obs))
            fresh = [f if f is not None else False for f in fresh_from_log(facts)]
            state = sc.build_state(facts, obs, book, my_fresh=fresh)
            actual = []
            for n in (0, 1):
                payload = theirs[turn]["action"].get(f"slot_{n}") or {}
                if payload.get("type") == "move":
                    t = payload.get("target") or 0
                    where = (sc.ME, t - 1) if t > 0 else ((sc.OPP, -t - 1) if t < 0 else None)
                    actual.append(("move", species_key(payload["move_id"]), where))
                elif payload.get("type") == "switch":
                    actual.append(("switch_unknown", "", None))
                else:
                    actual.append(("pass", "", None))
            yield session, state, actual


def covered(plans, actual) -> bool:
    live = [i for i, a in enumerate(actual) if a[0] != "pass"]
    return any(all((p.actions[i].kind, p.actions[i].move_id, p.actions[i].target) == actual[i] for i in live)
               for p in plans)


def miss_kind(state, actual, plans) -> list[str]:
    out = []
    for i, a in enumerate(actual):
        if a[0] == "pass" or any((p.actions[i].kind, p.actions[i].move_id, p.actions[i].target) == a for p in plans):
            continue
        if a[0] == "switch_unknown":
            out.append("switch")
        elif a[1] in ("protect", "detect", "fakeout"):
            out.append(a[1])
        elif (dex.move(a[1]) or {}).get("cat") == "Status":
            out.append("status: " + a[1])
        else:
            out.append("another attack or target")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--plans", type=int, nargs="*", default=[4, 6, 8])
    parser.add_argument("--misses", action="store_true", help="what the uncovered opponent actions were")
    args = parser.parse_args(argv)
    data = list(cases())
    if not data:
        print("No paired v2-vs-v3 games found (logs/versus/results.jsonl + logs/raw).")
        return 1
    half = lambda s: int(hashlib.sha256(s.encode()).hexdigest(), 16) % 2
    for limit in args.plans:
        hits = Counter()
        misses = Counter()
        for session, state, actual in data:
            plans = sc.opponent_scenarios(state, limit)
            ok = covered(plans, actual)
            hits[("all", True)] += ok
            hits[("all", False)] += 1
            hits[(half(session), True)] += ok
            hits[(half(session), False)] += 1
            if not ok:
                misses.update(miss_kind(state, actual, plans))
        pct = lambda k: f"{hits[(k, True)]}/{hits[(k, False)]} = {hits[(k, True)] / max(1, hits[(k, False)]):.0%}"
        print(f"{limit} plans: covered {pct('all')} (half A {pct(0)}, half B {pct(1)})")
        if args.misses:
            print("   uncovered opponent actions:", dict(misses.most_common(8)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
