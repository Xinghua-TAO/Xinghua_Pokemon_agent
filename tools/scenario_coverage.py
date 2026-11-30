"""How often the opponent's real action pair was among v3's opponent plans.

    python -m tools.scenario_coverage --freeze-dataset coverage-dev-2026-11-30
    python -m tools.scenario_coverage --benchmark bench/datasets/coverage-dev-2026-11-30.json \\
        --compare-generators --plans 4 6 8
    python -m tools.scenario_coverage --plans 6 --misses          # quick look, current code, all paired games

Frozen dataset: a fixed list of two-seat self-play games (session ids, the
sha256 of each recorded log, the card catalog hash) and a game-level A/B split
(sha256 of the session id). It does not grow when new games arrive.

--compare-generators runs, on every v3-seat turn of the dataset, the OLD
generator (loaded from the frozen V3_BASELINE build, revision 3.1) and the NEW
one (this working tree) at the same number of plans K, each on the state its
own code builds. Measures, per turn of the v2 seat's real submitted pair:

  concrete       moves, targets and switch-in identity match a plan (a switch
                 never matches concretely: plans do not name the replacement)
  switch-intent  as concrete, but a switch counts if the plan switches that slot
  simulatable    concrete, and the matched outcome is fully modelled
  critical       when one of ours fainted that turn, some plan already showed
                 that member fainting against the v3 seat's actual pair

plus gained / lost turns new vs old, a game-cluster bootstrap 95% interval for
the difference, construction omissions (the real action was not among the
generator's candidates at all) vs truncation (it was, ranked below K),
analysis time, rollouts, and the plan text size (tokens estimated as
characters / 4). This measures anticipation of THIS opponent (v2); it is not
a win-rate claim.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "bench" / "datasets"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def half_of(session: str) -> str:
    return "A" if int(hashlib.sha256(session.encode()).hexdigest(), 16) % 2 == 0 else "B"


# ------------------------------------------------------------------ dataset

def paired_games(results: Path) -> list[dict]:
    rows = [json.loads(line) for line in open(results, encoding="utf-8") if line.strip()]
    seats: dict[str, dict[int, dict]] = defaultdict(dict)
    for row in rows:
        seats[row["session_id"]][row["seat"]] = row
    games = []
    for session, by_seat in sorted(seats.items()):
        profiles = {s: r["profile"] for s, r in by_seat.items()}
        if sorted(profiles.values()) != ["v2", "v3"]:
            continue
        files = {s: glob.glob(str(ROOT / f"logs/raw/*{session}*_seat{s}.jsonl")) for s in (0, 1)}
        if not all(files.values()):
            continue
        games.append({"session_id": session, "v3_seat": next(s for s, p in profiles.items() if p == "v3"),
                      "v3_revision": by_seat[next(s for s, p in profiles.items() if p == "v3")].get("revision", "3.0"),
                      "files": {str(s): Path(f[0]).relative_to(ROOT).as_posix() for s, f in files.items()},
                      "sha256": {str(s): _sha(Path(f[0])) for s, f in files.items()},
                      "half": half_of(session)})
    return games


def freeze_dataset(name: str) -> Path:
    DATASETS.mkdir(parents=True, exist_ok=True)
    games = paired_games(ROOT / "logs/versus/results.jsonl")
    path = DATASETS / f"{name}.json"
    data = {"name": name, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "card_catalog_sha256": _sha(ROOT / "agent/pokemon/data/card_catalog.json"),
            "split": "game-level: half A if sha256(session id) is even, else B",
            "use": "DEVELOPMENT/VALIDATION. These 30 games (v3 revision 3.0 vs v2) were used to set the 3.1 plan "
                   "weights (half A), to check them (half B) and to choose K=6 (both halves), and they guided the "
                   "3.2 fixes. They are not a fresh test set: fresh games are needed for that.",
            "games": games}
    if path.exists():
        raise SystemExit(f"{path} exists: a frozen dataset is never overwritten")
    path.write_text(json.dumps(data, indent=1) + "\n")
    print(f"froze {len(games)} games into {path}")
    return path


def load_dataset(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    for game in data["games"]:
        for seat, rel in game["files"].items():
            if _sha(ROOT / rel) != game["sha256"][seat]:
                raise SystemExit(f"{rel} changed since the dataset was frozen")
    return data["games"]


# ------------------------------------------------------------------ one generator

class Generator:
    """The scenario code of one build: its own facts, state builder and plan generator."""

    def __init__(self, label: str, package: str) -> None:
        import importlib
        self.label = label
        self.scenario = importlib.import_module(f"{package}.scenario")
        self.analysis = importlib.import_module(f"{package}.analysis")
        self.cards = importlib.import_module(f"{package}.cards")
        self.options = importlib.import_module(f"{package}.options")
        self.views = importlib.import_module(f"{package}.views")
        self.annotate = importlib.import_module(f"{package}.annotate")
        self.book = self.cards.CardBook()

    def state(self, obs: dict):
        facts = self.analysis.battle_facts(obs, self.book, self.views.my_side_id(obs))
        fresh = [f if f is not None else False for f in self.analysis.fresh_from_log(facts)]
        return facts, fresh, self.scenario.build_state(facts, obs, self.book, my_fresh=fresh)

    def actual(self, action: dict, side_me: bool) -> list[tuple]:
        """The other seat's submitted pair, as this generator's Action tuples (kind, move, target)."""
        sc = self.scenario
        out = []
        for n in (0, 1):
            payload = action.get(f"slot_{n}") or {}
            if payload.get("type") == "move":
                t = payload.get("target") or 0
                out.append(("move", self.cards.species_key(payload["move_id"]),
                            (sc.ME, t - 1) if t > 0 else ((sc.OPP, -t - 1) if t < 0 else None)))
            elif payload.get("type") == "switch":
                out.append(("switch", self.cards.species_key(payload.get("species")), None))
            else:
                out.append(("pass", "", None))
        return out


def _matches(plan_action, actual: tuple, *, intent: bool) -> bool:
    kind, move, target = actual
    if kind == "switch":
        return intent and plan_action.kind == "switch_unknown"
    return (plan_action.kind, plan_action.move_id, plan_action.target) == (kind, move, target)


def covered(plans, actual: list[tuple], *, intent: bool = False) -> bool:
    live = [i for i, a in enumerate(actual) if a[0] != "pass"]
    return any(all(_matches(p.actions[i], actual[i], intent=intent) for i in live) for p in plans)


# ------------------------------------------------------------------ the comparison

def decisions(path: Path) -> dict[int, dict]:
    from tools.validate_turns import _decisions
    return _decisions(path)


def fainted_ours(log: list[str], turn: int, my_side: str) -> set[str]:
    try:
        start = log.index(f"|turn|{turn}")
    except ValueError:
        return set()
    end = next((i for i in range(start + 1, len(log)) if log[i].startswith("|turn|")), None)
    if end is None:
        return set()  # the game's last turn is not in the recorded log
    names = set()
    for line in log[start:end]:
        if line.startswith("|faint|") and line.split("|")[2].startswith(my_side):
            names.add(line.split("|")[2].split(": ", 1)[-1])
    return names


def compare(dataset: Path, plans: list[int], samples: int = 16) -> dict:
    from altruagent import GameState
    from tools.bench_loader import load_build
    sys.dont_write_bytecode = True
    baseline = next(p for p in sorted((ROOT / "bench/manifests").glob("V3_BASELINE-*.json")))
    old_id = json.loads(baseline.read_text())["build_id"]
    load_build(old_id)
    old = Generator(f"old ({old_id}, rev 3.1)", f"bench_{old_id.replace('-', '_')}.pokemon")
    new = Generator("new (working tree, rev 3.2)", "agent.pokemon")
    games = load_dataset(dataset)
    rows = []
    for game in games:
        v3 = game["v3_seat"]
        ours = decisions(ROOT / game["files"][str(v3)])
        theirs = decisions(ROOT / game["files"][str(1 - v3)])
        full_log = max((d["raw"]["observation"].get("protocol_log") or [] for d in ours.values()), key=len)
        for turn, decision in sorted(ours.items()):
            if turn not in theirs:
                continue
            obs = decision["raw"]["observation"]
            row = {"session": game["session_id"], "half": game["half"], "turn": turn}
            my_side = obs and next((k.split(":")[0] for k in (obs.get("team") or {}) if ":" in k), "p1")
            lost = fainted_ours(full_log, turn, my_side)
            row["lost"] = sorted(lost)
            for gen, tag in ((old, "old"), (new, "new")):
                facts, fresh, state = gen.state(obs)
                actual = gen.actual(theirs[turn]["action"], False)
                our_action = gen.actual(decision["action"], True)
                started = time.monotonic()
                ranked = gen.scenario.opponent_scenarios(state, 40)
                row[f"{tag}_ms"] = round(1000 * (time.monotonic() - started), 1)
                live = [i for i, a in enumerate(actual) if a[0] != "pass"]
                in_full = covered(ranked, actual)
                for k in plans:
                    top = ranked[:k]
                    row[f"{tag}_concrete_{k}"] = covered(top, actual)
                    row[f"{tag}_intent_{k}"] = covered(top, actual, intent=True)
                    row[f"{tag}_truncated_{k}"] = in_full and not row[f"{tag}_concrete_{k}"]
                    row[f"{tag}_text_{k}"] = sum(len(f"{s.sid} {s.label}: " + gen.scenario._with_label(state, s.actions))
                                                 for s in top)
                row[f"{tag}_omitted"] = not covered(ranked, actual, intent=True)
                row[f"{tag}_switch"] = any(a[0] == "switch" for a in actual)
                # simulatable: a concrete match whose outcome is fully modelled
                support = getattr(gen.scenario, "turn_partials", None)
                if support is None:
                    try:
                        from importlib import import_module
                        support = import_module(gen.scenario.__name__.rsplit(".", 1)[0] + ".support").turn_partials
                    except ImportError:
                        support = None
                ours_actions = []
                for n, (kind, move, target) in enumerate(our_action):
                    if kind == "move":
                        ours_actions.append(gen.scenario.Action(gen.scenario.ME, n, "move", move,
                                                                (gen.scenario.OPP, target[1]) if target and target[0] == gen.scenario.ME
                                                                else ((gen.scenario.ME, target[1]) if target else None)))
                    elif kind == "switch":
                        ours_actions.append(gen.scenario.Action(gen.scenario.ME, n, "switch", species=move))
                    else:
                        ours_actions.append(gen.scenario.Action(gen.scenario.ME, n, "pass"))
                for k in plans:
                    match = next((p for p in ranked[:k] if all(_matches(p.actions[i], actual[i], intent=False)
                                                               for i in live)), None)
                    if support is None:  # this build has no support classification: not measurable
                        row[f"{tag}_simulatable_{k}"] = None
                        continue
                    partial = bool(support(state, (*ours_actions, *match.actions))) if match else True
                    row[f"{tag}_simulatable_{k}"] = bool(match) and not partial
                # critical: a member of ours that fainted was shown fainting in some plan (actual pair of ours)
                if lost:
                    for k in plans:
                        shown = set()
                        for plan in ranked[:k]:
                            cell = gen.scenario.run_cell(state, tuple(ours_actions), plan, samples, 7, "X")
                            ko = cell.ko if isinstance(getattr(cell, "ko", None), dict) else {}
                            for key, rate in ko.items():
                                if rate > 0:
                                    shown.add(key.replace("your ", "").split(":")[-1])
                        names = {n_.lower().replace(" ", "").replace("-", "") for n_ in shown}
                        row[f"{tag}_critical_{k}"] = all(
                            any(l.lower().replace(" ", "").replace("-", "") in n or n in l.lower().replace(" ", "").replace("-", "")
                                for n in names) for l in lost)
            rows.append(row)
    return {"old": old.label, "new": new.label, "rows": rows, "plans": plans}


def _bootstrap_diff(rows: list[dict], key_old: str, key_new: str, reps: int = 2000, seed: int = 1) -> tuple:
    by_game = defaultdict(list)
    for row in rows:
        by_game[row["session"]].append(row)
    games = list(by_game)
    rng = random.Random(seed)
    diffs = []
    for _ in range(reps):
        pick = [rng.choice(games) for _ in games]
        sel = [r for g in pick for r in by_game[g]]
        diffs.append(sum(r[key_new] for r in sel) / len(sel) - sum(r[key_old] for r in sel) / len(sel))
    diffs.sort()
    return diffs[int(0.025 * reps)], diffs[int(0.975 * reps) - 1]


def report(result: dict) -> None:
    rows = result["rows"]
    n = len(rows)
    print(f"turns: {n} from {len({r['session'] for r in rows})} games; old = {result['old']}; new = {result['new']}")
    for k in result["plans"]:
        print(f"\nK = {k} plans")
        for metric in ("concrete", "intent", "simulatable"):
            if any(r[f"old_{metric}_{k}"] is None for r in rows) or any(r[f"new_{metric}_{k}"] is None for r in rows):
                nw = sum(bool(r[f"new_{metric}_{k}"]) for r in rows)
                print(f"  {metric:12s} old: not measured (no support classification in that build)   "
                      f"new {nw}/{n} = {nw / n:.0%}")
                continue
            o = sum(r[f"old_{metric}_{k}"] for r in rows)
            nw = sum(r[f"new_{metric}_{k}"] for r in rows)
            lo, hi = _bootstrap_diff(rows, f"old_{metric}_{k}", f"new_{metric}_{k}")
            gained = sum(r[f"new_{metric}_{k}"] and not r[f"old_{metric}_{k}"] for r in rows)
            lost = sum(r[f"old_{metric}_{k}"] and not r[f"new_{metric}_{k}"] for r in rows)
            print(f"  {metric:12s} old {o}/{n} = {o / n:.0%}   new {nw}/{n} = {nw / n:.0%}   "
                  f"diff {100 * (nw - o) / n:+.1f} pts (game-cluster 95% CI {100 * lo:+.1f} to {100 * hi:+.1f}); "
                  f"gained {gained}, lost {lost}")
        crit = [r for r in rows if r["lost"]]
        if crit:
            o = sum(r.get(f"old_critical_{k}", False) for r in crit)
            nw = sum(r.get(f"new_critical_{k}", False) for r in crit)
            print(f"  critical     turns where one of ours fainted: {len(crit)}; loss shown in a plan: old {o}, new {nw}")
        for tag in ("old", "new"):
            trunc = sum(r[f"{tag}_truncated_{k}"] for r in rows)
            omitted = sum(r[f"{tag}_omitted"] for r in rows)
            text = statistics.mean(r[f"{tag}_text_{k}"] for r in rows)
            print(f"  {tag}: not in its candidate list at all (construction omission) {omitted}; ranked below K "
                  f"(truncation) {trunc}; plan list ~{text / 4:.0f} tokens (chars/4, estimate)")
    for tag in ("old", "new"):
        ms = [r[f"{tag}_ms"] for r in rows]
        print(f"{tag} generator time per turn: median {statistics.median(ms):.1f} ms, max {max(ms):.1f} ms")
    for half in ("A", "B"):
        part = [r for r in rows if r["half"] == half]
        if part:
            k = result["plans"][-1] if 6 not in result["plans"] else 6
            print(f"half {half} ({len(part)} turns), K={k} concrete: old "
                  f"{sum(r[f'old_concrete_{k}'] for r in part) / len(part):.0%}, new "
                  f"{sum(r[f'new_concrete_{k}'] for r in part) / len(part):.0%}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--freeze-dataset", metavar="NAME")
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--compare-generators", action="store_true")
    parser.add_argument("--plans", type=int, nargs="*", default=[4, 6, 8])
    parser.add_argument("--save", type=Path, help="write the per-turn comparison rows as JSON")
    parser.add_argument("--misses", action="store_true", help="(quick mode) what the uncovered actions were")
    args = parser.parse_args(argv)
    if args.freeze_dataset:
        freeze_dataset(args.freeze_dataset)
        return 0
    if args.compare_generators:
        if not args.benchmark:
            raise SystemExit("--compare-generators needs --benchmark <frozen dataset>")
        result = compare(args.benchmark, args.plans)
        report(result)
        if args.save:
            args.save.write_text(json.dumps(result, indent=1, default=str) + "\n")
        return 0
    return quick(args.plans, args.misses)


def quick(plans: list[int], misses: bool) -> int:
    """Current code only, all paired games in logs/ (not frozen)."""
    gen = Generator("current", "agent.pokemon")
    games = paired_games(ROOT / "logs/versus/results.jsonl")
    for k in plans:
        hits = total = 0
        kinds = Counter()
        for game in games:
            v3 = game["v3_seat"]
            ours, theirs = decisions(ROOT / game["files"][str(v3)]), decisions(ROOT / game["files"][str(1 - v3)])
            for turn, decision in ours.items():
                if turn not in theirs:
                    continue
                _f, _fr, state = gen.state(decision["raw"]["observation"])
                actual = gen.actual(theirs[turn]["action"], False)
                ok = covered(gen.scenario.opponent_scenarios(state, k), actual, intent=True)
                hits += ok
                total += 1
                if not ok and misses:
                    kinds.update(a[1] or a[0] for a in actual if a[0] != "pass")
        print(f"{k} plans: switch-intent coverage {hits}/{total} = {hits / max(1, total):.0%}")
        if misses:
            print("   most common uncovered actions:", dict(kinds.most_common(8)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
