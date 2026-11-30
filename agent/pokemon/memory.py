"""Memory of opponents across games (e.g. a best-of-3 bracket series).

Facts are computed by code from what the server shows us: the opponent's
draft picks in order, which 4 they brought and which 2 led, every move they
used per turn, how often they Protect, switch, or double-target. After a game
the LLM may add a few short notes; those are kept apart and labelled as
unverified, because a model's own reflection can be confidently wrong.

One JSON file per opponent display name under memory/opponents/ (git-ignored:
it is tournament intel). Writes are atomic because games run in parallel.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import tempfile
from contextlib import contextmanager
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from . import dex
from .calc import PROTECT_MOVES
from .cards import species_key

MEMORY_DIR = Path(__file__).resolve().parents[2] / "memory" / "opponents"
MAX_GAMES = 30

_SWITCH = re.compile(r"^\|(?:switch|drag)\|(p\d)([ab]): ([^|]+)\|([^|,]+)")
_MOVE = re.compile(r"^\|move\|(p\d)([ab]): ([^|]+)\|([^|]+)\|?([^|]*)")
_TURN = re.compile(r"^\|turn\|(\d+)")


def file_key(name: str) -> str:
    key = re.sub(r"[^a-z0-9_-]+", "-", (name or "").lower()).strip("-")
    return key[:80] or "unknown"


def parse_battle(protocol_log: list[str], my_side: str | None) -> dict:
    """What the opponent did, from the Showdown log (their side = not ours)."""
    their = {"p1": "p2", "p2": "p1"}.get(my_side or "")
    turn = 0
    leads: list[str] = []
    seen: list[str] = []
    our_seen: list[str] = []
    moves_by_turn: dict[str, list[list[str]]] = {}
    switches = protects = actions = double_targets = 0
    for line in protocol_log or []:
        if not isinstance(line, str):
            continue
        if m := _TURN.match(line):
            turn = int(m.group(1))
            continue
        if m := _SWITCH.match(line):
            side, species = m.group(1), m.group(4).strip()
            if side == their:
                if species not in seen:
                    seen.append(species)
                if turn == 0 and len(leads) < 2:
                    leads.append(species)
                elif turn > 0:
                    switches += 1
            elif side == my_side and species not in our_seen:
                our_seen.append(species)
            continue
        if (m := _MOVE.match(line)) and m.group(1) == their:
            move, target = m.group(4), m.group(5)
            moves_by_turn.setdefault(str(turn), []).append([m.group(3), move, target])
            actions += 1
            if species_key(move) in PROTECT_MOVES:
                protects += 1
    for turn_moves in moves_by_turn.values():
        targets = [t for _, move, t in turn_moves if t and t.startswith(my_side or "?") and species_key(move) not in PROTECT_MOVES]
        if len(targets) >= 2 and len(set(targets)) == 1:
            double_targets += 1
    return {
        "leads": leads, "brought": seen, "our_seen": our_seen, "moves_by_turn": moves_by_turn,
        "turns": turn, "switches": switches, "protects": protects, "actions": actions,
        "double_target_turns": double_targets,
    }


class OpponentMemory:
    def __init__(self, name: str, directory: Path | None = None) -> None:
        self.name = name
        self.path = (directory or MEMORY_DIR) / f"{file_key(name)}.json"

    def load(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("games"), list):
                return data
        except (OSError, ValueError):
            pass
        return {"name": self.name, "games": []}

    @contextmanager
    def _locked(self):
        """An exclusive lock around read-modify-write: two games against the
        same opponent (both seats, or parallel series) must not drop each
        other's records. The rename alone makes writes atomic, not merges."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path.with_suffix(".lock"), "a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def save_game(self, record: dict) -> None:
        """Insert or update this game's record (by session id; saving the same
        game again replaces it). Never raises."""
        try:
            with self._locked():
                profile = self.load()
                games = [g for g in profile["games"] if g.get("session_id") != record.get("session_id")]
                games.append(record)
                profile["games"] = games[-MAX_GAMES:]
                profile["name"] = self.name
                fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".mem-", suffix=".json")
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(profile, f, indent=1, ensure_ascii=False)
                os.replace(tmp, self.path)
        except Exception:  # noqa: BLE001 - memory must never cost a move
            pass

    def past_games(self, exclude_session: str | None = None) -> list[dict]:
        return [g for g in self.load()["games"] if g.get("session_id") != exclude_session]


def history_lines(name: str, games: list[dict], *, brief: bool = False) -> list[str]:
    """A compact summary of past games against this opponent for the LLM."""
    if not games:
        return [f"OPPONENT HISTORY vs {name}: no previous games."]
    results = Counter(g.get("result") or "unfinished" for g in games)
    record = ", ".join(f"{n} {r}" for r, n in results.items())
    lines = [f"OPPONENT HISTORY vs {name} ({len(games)} previous game(s): {record}; facts computed from game logs):"]

    first_picks = Counter(g["their_picks"][0] for g in games if g.get("their_picks"))
    picked = Counter(p for g in games for p in g.get("their_picks") or [])
    leads = Counter(" + ".join(sorted(g["battle"]["leads"])) for g in games if (g.get("battle") or {}).get("leads"))
    turn1 = Counter()
    for g in games:
        for _, move, _ in ((g.get("battle") or {}).get("moves_by_turn") or {}).get("1", []):
            turn1[move] += 1
    actions = sum((g.get("battle") or {}).get("actions", 0) for g in games)
    protects = sum((g.get("battle") or {}).get("protects", 0) for g in games)
    switches = sum((g.get("battle") or {}).get("switches", 0) for g in games)
    doubles = sum((g.get("battle") or {}).get("double_target_turns", 0) for g in games)
    turns = sum((g.get("battle") or {}).get("turns", 0) for g in games)

    if not brief and picked:
        lines.append(f"  - Draft: first picks {dict(first_picks.most_common(3))}; most picked {dict(picked.most_common(6))}")
    if leads:
        lines.append(f"  - Leads: {dict(leads.most_common(3))}")
    if turn1:
        lines.append(f"  - Turn-1 moves: {dict(turn1.most_common(5))}")
    if actions:
        lines.append(f"  - Protect on {round(100 * protects / actions)}% of their moves; {switches} switches and "
                     f"{doubles} double-target turns over {turns} turns")
    if not brief:
        for g in games[-3:]:
            team = ", ".join((g.get("battle") or {}).get("brought") or g.get("their_picks") or [])
            lines.append(f"  - Game {g.get('started_at', '')[:16]} ({g.get('result') or 'unfinished'}): they used {team}")
    notes = [n for g in games[-3:] for n in g.get("notes") or []]
    if notes:
        lines.append("  - Notes written after past games (LLM, unverified):")
        lines += [f"      * {n}" for n in notes[-(3 if brief else 6):]]
    return lines


def this_game_lines(battle: dict) -> list[str]:
    """What the opponent has done so far in the current battle."""
    if not battle or not battle.get("actions"):
        return []
    recent = []
    for turn in sorted(battle["moves_by_turn"], key=int)[-2:]:
        moves = ", ".join(f"{mon} {move}" for mon, move, _ in battle["moves_by_turn"][turn])
        recent.append(f"turn {turn}: {moves}")
    return [f"OPPONENT THIS GAME: brought so far {', '.join(battle['brought'])}; {battle['protects']} Protects, "
            f"{battle['switches']} switches, {battle['double_target_turns']} double-target turns. Recent: "
            + "; ".join(recent)]


# ------------------------------------------------------------------ v3: evidence with denominators
# Each behaviour is counted as (times it happened, times it was possible and
# observable). A Pokémon that could not act (flinch, sleep, fainted first)
# gives no opportunity: we never saw its choice. Rates are shrunk toward a
# general baseline (BASELINE, hand-set, not fitted) with PRIOR_WEIGHT
# pseudo-observations, so two games do not turn into a confident habit.

BASELINE = {"protect": 0.25, "fakeout_turn1": 0.6, "redirection": 0.5, "switch": 0.08, "double_target": 0.3}
PRIOR_WEIGHT = 4
_BEHAVIOUR_TEXT = {
    "protect": "used Protect when it had Protect and acted",
    "fakeout_turn1": "used Fake Out on turn 1 when a lead had it",
    "redirection": "used Follow Me / Rage Powder when it had it and acted",
    "switch": "switched out voluntarily per chance to act",
    "double_target": "both attacked the same one of ours (turns both used single-target attacks)",
}
_CANT = re.compile(r"^\|cant\|(p\d)([ab]): ([^|]+)\|")


def behaviour_counts(protocol_log: list[str], my_side: str | None, their_moves: dict[str, set[str]]) -> dict:
    """{behaviour: [count, opportunities]} for the opponent in one battle.
    ``their_moves`` maps their species id -> move ids from the draft cards."""
    their = {"p1": "p2", "p2": "p1"}.get(my_side or "")
    counts = {key: [0, 0] for key in BASELINE}
    species_at: dict[str, str] = {}  # position (a/b) -> species id
    turn, in_upkeep, acted_turn = 0, False, {}
    turn_attacks: list[tuple[str, str]] = []

    def close_turn() -> None:
        single = [t for move, t in turn_attacks if t]
        if len(turn_attacks) >= 2 and len(single) >= 2:
            counts["double_target"][1] += 1
            if len(set(single)) == 1:
                counts["double_target"][0] += 1

    for line in protocol_log or []:
        if not isinstance(line, str):
            continue
        if m := _TURN.match(line):
            close_turn()
            turn, in_upkeep, turn_attacks = int(m.group(1)), False, []
            continue
        if line.startswith("|upkeep"):
            in_upkeep = True
            continue
        if m := _SWITCH.match(line):
            if m.group(1) != their:
                continue
            position, species = m.group(2), species_key(m.group(4))
            if turn >= 1 and not in_upkeep and position in species_at and acted_turn.get(position) != turn:
                counts["switch"][0] += 1  # a voluntary switch is its action this turn
                counts["switch"][1] += 1
                acted_turn[position] = turn
            species_at[position] = species
            continue
        if (m := _CANT.match(line)) and m.group(1) == their:
            acted_turn[m.group(2)] = turn  # could not act: its choice is unknown, no opportunity counted
            continue
        if (m := _MOVE.match(line)) and m.group(1) == their and "[from]" not in line:
            position, move = m.group(2), species_key(m.group(4))
            if acted_turn.get(position) == turn:
                continue  # a second move line in one turn (e.g. a called move)
            acted_turn[position] = turn
            moves = their_moves.get(species_at.get(position, ""), set())
            counts["switch"][1] += 1
            if moves & set(PROTECT_MOVES):
                counts["protect"][1] += 1
                counts["protect"][0] += move in PROTECT_MOVES
            if moves & {"followme", "ragepowder"}:
                counts["redirection"][1] += 1
                counts["redirection"][0] += move in ("followme", "ragepowder")
            if turn == 1 and "fakeout" in moves:
                counts["fakeout_turn1"][1] += 1
                counts["fakeout_turn1"][0] += move == "fakeout"
            target = m.group(5) or ""
            data_target = target if target.startswith(my_side or "?") else ""
            if (dex.move(move) or {}).get("cat") in ("Physical", "Special"):
                turn_attacks.append((move, data_target))
    close_turn()
    return counts


def shrunk(count: int, chances: int, baseline: float) -> float:
    return (count + PRIOR_WEIGHT * baseline) / (chances + PRIOR_WEIGHT)


def evidence_lines(name: str, games: list[dict], *, brief: bool = False) -> list[str]:
    """v3 history: results, leads and behaviour rates with their denominators,
    plus labelled notes (observed vs hypothesis) from earlier games."""
    if not games:
        return [f"OPPONENT HISTORY vs {name}: no previous games (use the general baseline)."]
    results = Counter(g.get("result") or "unfinished" for g in games)
    lines = [f"OPPONENT HISTORY vs {name} ({len(games)} earlier game(s): "
             + ", ".join(f"{n} {r}" for r, n in results.items()) + "; counted from game logs):"]
    leads = Counter(" + ".join(sorted(g["battle"]["leads"])) for g in games if (g.get("battle") or {}).get("leads"))
    if leads:
        lines.append(f"  - Leads: {dict(leads.most_common(3))} (n={sum(leads.values())})")
    if not brief:
        picked = Counter(p for g in games for p in g.get("their_picks") or [])
        if picked:
            lines.append(f"  - Most drafted: {dict(picked.most_common(6))}")
    totals = {key: [0, 0] for key in BASELINE}
    for g in games:
        for key, (k, n) in (g.get("evidence") or {}).items():
            if key in totals:
                totals[key][0] += k
                totals[key][1] += n
    for key, (k, n) in totals.items():
        if n:
            estimate = shrunk(k, n, BASELINE[key])
            lines.append(f"  - {_BEHAVIOUR_TEXT[key]}: {k} of {n} chances; estimate {round(100 * estimate)}% "
                         f"(shrunk toward a general {round(100 * BASELINE[key])}%)")
    notes = [n for g in games[-3:] for n in g.get("notes") or []]
    if notes:
        lines.append("  - Notes from earlier games (written by the model after each game):")
        for note in notes[-(2 if brief else 5):]:
            if isinstance(note, dict):
                kind = "observed" if note.get("kind") == "observed" else "hypothesis"
                lines.append(f"      * [{kind}] {note.get('claim')} (evidence: {note.get('evidence')})")
            else:
                lines.append(f"      * [unverified] {note}")
    return lines


def earlier_games(games: list[dict], current: dict) -> list[dict]:
    """Only games that started before this one: a replay or a re-run must not
    read evidence from its own future."""
    started = current.get("started_at") or ""
    return [g for g in games if g.get("session_id") != current.get("session_id")
            and (g.get("started_at") or "") < started]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
