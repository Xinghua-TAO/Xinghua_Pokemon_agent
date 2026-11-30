"""Check the v3 one-turn simulator (agent/pokemon/scenario.py) against real turns.

tools/validate_calc.py checks single hits. This checks whole turns: in a
recorded self-play game both seats are ours, so for every turn we know BOTH
sides' intended actions (each seat's submitted action, with its intended
target) and, from Showdown's battle log, what really happened. Each turn is
played through the simulator from the recorded observation, with a replay
oracle that takes the random parts (damage rolls, accuracy, Protect odds,
speed ties, flinches) from the log. Then it compares:

  order    the sequence of Pokémon that executed a move
  targets  who each attack actually hit (redirection, retargeting)
  blocked  Protect, immunities, priority blocks and failures
  skipped  Pokémon that did not act (fainted first, flinched, paralysis)
  faints   who fainted during the turn
  damage   each hit inside the range the calculator gives for the state at
           that moment (same-turn screens, Helping Hand, Intimidate, drops)

Turns with effects the simulator does not model (a switch in the middle of
the turn from U-turn / Parting Shot, critical hits for the damage check,
Encore, ...) are counted as skipped with the reason, never as passes.

    python -m tools.validate_turns                  # all paired games in logs/raw
    python -m tools.validate_turns -v               # print every turn
    python -m tools.validate_turns --session 008ad4ea
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from agent.pokemon.analysis import battle_facts, fresh_from_log
from agent.pokemon.cards import CardBook, species_key
from agent.pokemon.scenario import ME, OPP, Action, Oracle, build_state, simulate
from agent.pokemon.views import my_side_id

ROOT = Path(__file__).resolve().parent.parent
_IDENT = re.compile(r"(p\d)([ab]): (.+)")
_HP = re.compile(r"(\d+)/(\d+)")
MID_TURN_SWITCH = {"uturn", "partingshot", "voltswitch", "flipturn", "teleport", "batonpass", "shedtail"}


def _ident(token: str) -> tuple[str, str, str] | None:
    m = _IDENT.match(token or "")
    return (m.group(1), m.group(2), m.group(3)) if m else None


class TurnLog:
    """The battle log of one turn, split into per-Pokémon action blocks."""

    def __init__(self, lines: list[str]) -> None:
        self.lines = lines
        self.blocks: dict[tuple[str, str], dict] = {}  # (side, name) -> {"move", "target", "lines"}
        self.cant: dict[tuple[str, str], str] = {}
        self.order: list[tuple[str, str]] = []  # executed moves, in order
        self.faints: list[tuple[str, str]] = []
        self.mid_turn_switch = False
        current = None
        for line in lines:
            parts = line.split("|")
            tag = parts[1] if len(parts) > 1 else ""
            if tag == "move" and "[from]" not in line and len(parts) > 3:
                who = _ident(parts[2])
                if who is None:
                    continue
                key = (who[0], who[2])
                current = {"move": species_key(parts[3]), "target": _ident(parts[4]) if len(parts) > 4 else None,
                           "lines": [line]}
                self.blocks[key] = current
                self.order.append(key)
                if current["move"] in MID_TURN_SWITCH:
                    self.mid_turn_switch = True
            elif tag == "cant" and len(parts) > 3:
                who = _ident(parts[2])
                if who:
                    self.cant[(who[0], who[2])] = parts[3]
                current = None
            elif tag == "faint" and len(parts) > 2:
                who = _ident(parts[2])
                if who:
                    self.faints.append((who[0], who[2]))
            elif tag in ("upkeep",):
                current = None
            elif current is not None:
                current["lines"].append(line)

    def block(self, side: str, name: str) -> dict | None:
        return self.blocks.get((side, name))


class ReplayOracle(Oracle):
    """Random outcomes taken from the log; damage checked against the range."""

    def __init__(self, log: TurnLog, side_of: dict[str, str], hp_pct: dict[tuple[str, str], float]) -> None:
        self.log = log
        self.side_of = side_of  # ME / OPP -> p1 / p2
        self.hp_pct = hp_pct  # (pX, name) -> % before this turn (for opponents' % HP)
        self.checks: list[tuple[bool, str]] = []
        self.skipped: Counter = Counter()

    def _key(self, unit) -> tuple[str, str]:
        return self.side_of[unit.side], unit.name

    def _block(self, unit) -> dict | None:
        return self.log.block(*self._key(unit))

    def tie(self, tied):
        order = self.log.order
        def position(action):
            key = (self.side_of[action.side], self._name_by_action.get((action.side, action.slot), ""))
            return order.index(key) if key in order else 99
        return min(tied, key=position)

    _name_by_action: dict = {}

    def start_hp(self, unit):
        lo, hi = unit.hp_range
        return (lo + hi) // 2

    def roll_hit(self, result, attacker, defender, move_id, index):
        """Hit ``index`` of a multi-hit move: its own damage line, checked against one hit's range."""
        block = self._block(attacker)
        side, name = self._key(defender)
        lines = [line for line in (block or {}).get("lines", []) if line.startswith(f"|-damage|{side}")
                 and line.split("|")[2].endswith(f": {name}") and "[from]" not in line]
        if index >= len(lines):
            self.skipped["hit without a damage line"] += 1
            return 0
        m = _HP.match(lines[index].split("|")[3])
        after, total = (int(m.group(1)), int(m.group(2))) if m else (0, 100)
        before = defender.mon.hp
        if total == 100 and defender.side == OPP:
            amount = max(0, round((100 * before / defender.mon.max_hp - after) / 100 * defender.mon.max_hp))
            dealt, tolerance = 100 * before / defender.mon.max_hp - after, 1.5
        else:
            amount = before - after
            dealt, tolerance = 100 * amount / defender.mon.max_hp, 0.5
        lo, hi = 100 * result.lo / result.defender_max, 100 * result.hi / result.defender_max
        crit = any(line.startswith(f"|-crit|{side}") for line in block["lines"])
        if crit:
            self.skipped["critical hit"] += 1
        elif after == 0:
            self.skipped["KO (damage capped by HP)"] += 1
        else:
            ok = lo - tolerance <= dealt <= hi + tolerance
            self.checks.append((ok, f"{attacker.name} {move_id} hit {index + 1} -> {defender.name}: real "
                                    f"{dealt:.1f}%, predicted {lo:.1f}-{hi:.1f}%"))
        return max(0, min(amount, before))

    def hits(self, move_id, attacker, defender, default):
        block = self._block(attacker)
        side, name = self._key(defender)
        if block is None:
            return default
        count = sum(1 for line in block["lines"] if line.startswith(f"|-damage|{side}")
                    and line.split("|")[2].endswith(f": {name}") and "[from]" not in line)
        return count or default

    def chance(self, p, what, unit=None, target=None):
        block = self._block(unit) if unit is not None else None
        text = "\n".join(block["lines"]) if block else ""
        if what == "accuracy":
            if target is not None and target.mon is not None:  # a spread move can miss one target only
                side, name = self._key(target)
                return not any(line.startswith("|-miss|") and line.split("|")[-1].startswith(side)
                               and line.split("|")[-1].endswith(f": {name}") for line in block["lines"]) if block else True
            return "[miss]" not in text and "|-miss|" not in text
        if what == "protect":
            return "|-singleturn|" in text or ("|-fail|" not in text and "[still]" not in text)
        if what == "flinch":  # ``unit`` is the Pokémon that may flinch
            return self.log.cant.get(self._key(unit)) == "flinch"
        if what == "wake":
            side, name = self._key(unit)
            return any(line.startswith(f"|-curestatus|{side}") and f": {name}|slp" in line for line in self.log.lines)
        if what == "secondary status":  # did this hit leave the target with a status?
            if target is None or block is None:
                return False
            side, name = self._key(target)
            return any(line.startswith(f"|-status|{side}") and line.split("|")[2].endswith(f": {name}")
                       for line in block["lines"])
        if what == "thaw":
            side, name = self._key(unit)
            return any(line.startswith(f"|-curestatus|{side}") and f": {name}|frz" in line for line in self.log.lines)
        if what == "full paralysis":
            return self.log.cant.get(self._key(unit)) == "par"
        if what == "secondary":
            return "|-unboost|" in text or "|-boost|" in text
        return p >= 0.5

    def roll(self, result, attacker, defender, move_id):
        block = self._block(attacker)
        side, name = self._key(defender)
        if block is None:
            self.skipped["no log block"] += 1
            return result.rolls[len(result.rolls) // 2]
        crit = any(line.startswith(f"|-crit|{side}") and f": {name}" in line for line in block["lines"])
        damage_lines = [line for line in block["lines"] if line.startswith(f"|-damage|{side}")
                        and line.split("|")[2].endswith(f": {name}") and "[from]" not in line]
        if not damage_lines:
            self.skipped["hit without a damage line"] += 1
            return result.rolls[len(result.rolls) // 2]
        token = damage_lines[-1].split("|")[3]  # after the last hit (multi-hit moves log one line per hit)
        m = _HP.match(token)
        after, total = (int(m.group(1)), int(m.group(2))) if m else (0, 100)
        before_hp = defender.mon.hp
        if total == 100 and defender.side == OPP:  # opponent HP is a percentage in our log
            before_pct = 100 * before_hp / defender.mon.max_hp
            dealt_pct = before_pct - after
            lo, hi = 100 * result.lo / result.defender_max, 100 * result.hi / result.defender_max
            amount = max(0, round(dealt_pct / 100 * defender.mon.max_hp))
            tolerance = 1.5
        else:
            amount = before_hp - (after if m else 0)
            dealt_pct = 100 * amount / defender.mon.max_hp
            lo, hi = 100 * result.lo / result.defender_max, 100 * result.hi / result.defender_max
            tolerance = 0.5
        if crit:
            self.skipped["critical hit"] += 1
        elif after == 0 and (m is None or after == 0):
            self.skipped["KO (damage capped by HP)"] += 1
        else:
            ok = lo - tolerance <= dealt_pct <= hi + tolerance
            self.checks.append((ok, f"{attacker.name} {move_id} -> {defender.name}: real {dealt_pct:.1f}%, "
                                    f"predicted {lo:.1f}-{hi:.1f}%"))
        return max(0, min(amount, before_hp))


def _preview(path: Path) -> list[dict]:
    """The opponent's six from this seat's Team Preview state."""
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        raw = row.get("raw_state") or {}
        if row.get("kind") == "decision" and raw.get("phase") == "team_preview":
            return (raw.get("observation") or {}).get("opponent_roster") or []
    return []


def _decisions(path: Path) -> dict[int, dict]:
    """turn -> {"raw": raw_state, "action": submitted action} for battle decisions."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("kind") != "decision":
            continue
        raw = row.get("raw_state") or {}
        if raw.get("phase") != "moving":
            continue
        obs = raw.get("observation") or {}
        action = row.get("action") or {}
        action = action.get("action", action) if isinstance(action, dict) else {}
        if isinstance(action, dict) and "input" in action:
            action = (action.get("input") or {}).get("action") or {}
        # the first decision of a turn is the turn's move; later ones are faint replacements
        out.setdefault(obs.get("turn"), {"raw": raw, "action": action})
    return out


def _actions(action: dict, side: str) -> tuple[Action, Action]:
    out = []
    for slot in (0, 1):
        payload = action.get(f"slot_{slot}") or {"type": "pass"}
        kind = payload.get("type")
        if kind == "move":
            target = payload.get("target") or 0
            other = OPP if side == ME else ME
            where = (other, target - 1) if target > 0 else ((side, -target - 1) if target < 0 else None)
            out.append(Action(side, slot, "move", species_key(payload.get("move_id")), where))
        elif kind == "switch":
            out.append(Action(side, slot, "switch", species=species_key(payload.get("species"))))
        else:
            out.append(Action(side, slot, "pass"))
    return out[0], out[1]


def _turn_lines(log: list[str], turn: int) -> list[str]:
    try:
        start = log.index(f"|turn|{turn}")
    except ValueError:
        return []
    end = next((i for i in range(start + 1, len(log)) if log[i].startswith("|upkeep")), len(log))
    return log[start + 1:end]


def validate_session(paths: list[Path], book: CardBook, verbose: bool, stats: Counter, failures: list[str]) -> None:
    seats = {int(re.search(r"_seat(\d+)\.jsonl$", p.name).group(1)): _decisions(p) for p in paths}
    previews = {int(re.search(r"_seat(\d+)\.jsonl$", p.name).group(1)): _preview(p) for p in paths}
    if len(seats) != 2:
        stats["skipped: only one seat recorded"] += 1
        return
    for seat, decisions in seats.items():
        other = seats[1 - seat]
        # this seat's own log (its side's HP exact, the opponent's in %), from its last decision
        final_log = max((d["raw"]["observation"].get("protocol_log") or [] for d in decisions.values()), key=len)
        for turn, decision in sorted(decisions.items()):
            if turn not in other:
                continue
            obs = decision["raw"]["observation"]
            lines = _turn_lines(final_log, turn)
            if not lines:
                continue
            log = TurnLog(lines)
            if log.mid_turn_switch:
                stats["turns skipped: mid-turn switch (U-turn, Parting Shot)"] += 1
                continue
            me = my_side_id(obs)
            them = {"p1": "p2", "p2": "p1"}[me]
            facts = battle_facts(obs, book, me)
            fresh = [f if f is not None else False for f in fresh_from_log(facts)]
            state = build_state(facts, obs, book, my_fresh=fresh, opponent_preview=previews.get(seat))
            ours = _actions(decision["action"], ME)
            theirs = _actions(other[turn]["action"], OPP)
            oracle = ReplayOracle(log, {ME: me, OPP: them}, {})
            oracle._name_by_action = {(u.side, u.slot): u.name for u in state.units.values() if u.mon}
            trace = simulate(state, ours, theirs, oracle)
            stats["turns"] += 1
            problems = []
            side_of = {ME: me, OPP: them}
            sim_order = [(side_of[e.side], e.actor) for e in trace.events if e.kind == "act" and e.move_id]
            if sim_order != log.order:
                problems.append(f"order: sim {[n for _s, n in sim_order]} vs log {[n for _s, n in log.order]}")
            stats["order checked"] += 1
            for event in trace.events:
                if event.kind != "hit":
                    continue
                attacker_block = next((b for (s, n), b in log.blocks.items() if n == event.actor), None)
                if attacker_block is None:
                    continue
                hit_names = {line.split("|")[2].split(": ", 1)[-1] for line in attacker_block["lines"]
                             if line.startswith("|-damage|") and "[from]" not in line}
                stats["targets checked"] += 1
                same = lambda a, b: species_key(a).startswith(species_key(b)) or species_key(b).startswith(species_key(a))
                if hit_names and not any(same(event.target, n) for n in hit_names):
                    problems.append(f"target: sim {event.actor} hit {event.target}, log hit {sorted(hit_names)}")
            base = lambda name: species_key(name.split("-")[0])  # "Landorus-Therian" is "Landorus" in the log
            sim_faints = sorted((side_of[e.side], base(e.actor)) for e in trace.events if e.kind == "faint")
            if sim_faints != sorted((side, base(name)) for side, name in log.faints):
                problems.append(f"faints: sim {sim_faints} vs log {sorted(log.faints)}")
            stats["faints checked"] += 1
            sim_blocked = {e.actor for e in trace.events if e.kind in ("blocked", "fail", "immune")
                           and "Protect fails" not in e.text}
            log_blocked = {n for (s, n), b in log.blocks.items()
                           if any(l.startswith(("|-activate|", "|-fail|", "|-immune|")) and
                                  ("Protect" in l or "|-fail|" in l or "|-immune|" in l or "Terrain" in l)
                                  for l in b["lines"][1:]) and b["move"] not in ("protect", "detect")}
            stats["blocks checked"] += 1
            if sim_blocked != log_blocked:
                problems.append(f"blocked/failed: sim {sorted(sim_blocked)} vs log {sorted(log_blocked)}")
            for ok, text in oracle.checks:
                stats["damage checked"] += 1
                if not ok:
                    problems.append("damage: " + text)
            for reason, n in oracle.skipped.items():
                stats[f"damage skipped: {reason}"] += n
            if problems:
                stats["turns with a mismatch"] += 1
                failures.append(f"{paths[0].name[:60]} seat{seat} turn {turn}:\n    " + "\n    ".join(problems))
            elif verbose:
                print(f"  OK {paths[0].name[:50]} seat{seat} turn {turn}: {' > '.join(n for _s, n in log.order)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("files", nargs="*")
    parser.add_argument("--session", default="")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    paths = [Path(p) for p in (args.files or sorted(glob.glob(str(ROOT / "logs" / "raw" / "*.jsonl"))))]
    by_session: dict[str, list[Path]] = defaultdict(list)
    for path in paths:
        m = re.search(r"_([0-9a-f-]{36})_seat\d+\.jsonl$", path.name)
        if m and args.session in m.group(1):
            by_session[m.group(1)].append(path)
    book = CardBook()
    stats: Counter = Counter()
    failures: list[str] = []
    for session, files in sorted(by_session.items()):
        try:
            validate_session(sorted(files), book, args.verbose, stats, failures)
        except Exception as exc:  # noqa: BLE001 - report, keep going
            stats["sessions with an error"] += 1
            failures.append(f"{session}: {type(exc).__name__}: {exc}")
    for text in failures:
        print("MISMATCH " + text)
    print()
    for key in sorted(stats):
        print(f"{key}: {stats[key]}")
    turns = stats["turns"]
    if turns:
        print(f"\n{turns - stats['turns with a mismatch']} of {turns} turns match the log on every check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
