"""One-turn scenario analysis of whole action pairs (v3).

v2 judged each option alone, against the field as it is before the turn: a
Moonblast showed "guaranteed KO" on Great Tusk although Indeedee could Follow
Me, and Grimmsnarl looked slower than Great Tusk although its Prankster
Reflect goes first and halves the hit. Here code plays the turn instead:

  our action pair  x  a few plausible opponent action pairs (scenarios)

through the same rules the simulator uses (mechanics.py, calc.py): order by
priority then Speed (re-sorted after every action, as in gen 8+), Protect and
its repeat odds, Follow Me / Rage Powder, Fake Out and flinches, Helping Hand,
screens set earlier in the turn, priority blocks, status immunities, spread
damage, Focus Sash, recoil and end-of-turn effects. Random parts (damage
rolls, accuracy, Protect odds, speed ties, flinch chances, the opponent's
exact HP inside its displayed percentage) are sampled; each sample is one
consistent turn, so outcomes are never combined into an impossible state.

The result is evidence for the model, not a decision: scenarios are not
weighted (we do not know the opponent's choice), critical hits are left out,
and anything outside the supported rules is listed as unresolved.
"""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, field, replace

from . import dex
from .analysis import BattleFacts, assume_booster
from .calc import RUIN, SPREAD_TARGETS, Damage, Field, Mon, Side, build_mon, damage, priority, speed
from .cards import CardBook, species_key
from .mechanics import (
    DRAIN, FLINCH, SECONDARY_STATUS, secondary_status_immune, HEALING, INTIMIDATE_IMMUNE, PROTECTING, RECOIL, REDIRECTION, SCREENS, SELF_BOOSTS,
    STAT_DROP_IMMUNE, STAT_MOVES, STATUS_MOVES, TARGET_DROPS, UNMODELED, block_reason, flinch_blocked,
    redirect_ignored, secondary_blocked,
)
from .options import Option, combo_error
from .support import turn_partials

ME, OPP = "me", "opp"
_WEATHER_MOVES = {"sunnyday": "sun", "raindance": "rain", "sandstorm": "sand", "snowscape": "snow"}
_TERRAIN_MOVES = {"grassyterrain": "grassy", "electricterrain": "electric", "psychicterrain": "psychic",
                  "mistyterrain": "misty"}
_SWITCH_IN_WEATHER = {"drizzle": "rain", "drought": "sun", "sandstream": "sand", "snowwarning": "snow"}
_SWITCH_IN_TERRAIN = {"grassysurge": "grassy", "psychicsurge": "psychic", "electricsurge": "electric",
                      "mistysurge": "misty"}


def hp_interval(fraction: float, max_hp: int) -> tuple[int, int]:
    """Possible exact HP for an opponent shown as a percentage. Showdown shows
    ceil(100 * hp / max) (99 when not full), so 34% means 33% < hp <= 34%."""
    if fraction >= 1:
        return max_hp, max_hp
    if fraction <= 0:
        return 0, 0
    pct = round(fraction * 100)
    lo = (pct - 1) * max_hp // 100 + 1
    hi = max(lo, pct * max_hp // 100)
    return max(1, lo), min(max_hp, hi)


# ------------------------------------------------------------------ state

def member_id(side: str, mon: Mon | None) -> str:
    """Stable identity of a team member: its side and species. A slot is only a
    position on the field; whoever stands there changes when Pokémon switch."""
    return f"{side}:{species_key(mon.species)}" if mon is not None else f"{side}:unknown"


@dataclass
class Unit:
    side: str
    slot: int
    mon: Mon | None  # None: an unknown Pokémon (the opponent switched in one we cannot name)
    hp_range: tuple[int, int] = (0, 0)  # possible current HP at the start of the turn
    fresh: bool = False  # first turn on the field: Fake Out works
    protect_streak: int = 0
    known_set: bool = True
    choice_lock: str | None = None
    unknown: bool = False  # the opponent switched in a Pokémon we cannot name
    sleep_turns: int = 0  # turns it already failed to move while asleep (see _wake_chance)
    last_move: str | None = None  # its last move since it came in (what Encore locks it into)
    encore: str | None = None  # locked into this move by Encore
    encore_since: int | None = None  # turn the Encore started (gen 9 Encore lasts 3 turns)
    # per-turn flags
    acted: bool = False
    protected: bool = False
    flinched: bool = False
    helped: float = 1.0
    taunted: bool = False
    redirect: str | None = None

    @property
    def name(self) -> str:
        return self.mon.name if self.mon else "an unknown Pokémon"

    @property
    def member(self) -> str:
        return member_id(self.side, self.mon)

    @property
    def alive(self) -> bool:
        return self.mon is not None and self.mon.hp > 0

    @property
    def present(self) -> bool:  # on the field, known or not
        return self.unknown or (self.mon is not None and self.mon.hp > 0)


@dataclass
class TurnState:
    units: dict[tuple[str, int], Unit]
    field: Field
    sides: dict[str, Side]
    bench: dict[str, Mon]  # our switch-ins by species id
    fallen: dict[str, int]  # fainted Pokémon per side (Supreme Overlord)
    wide_guard: dict[str, bool] = field(default_factory=lambda: {ME: False, OPP: False})
    unresolved: list[str] = field(default_factory=list)  # set-level unknowns, once per turn
    opp_bench: dict[str, Mon] = field(default_factory=dict)  # their possible switch-ins (sets from the draft)
    left_field: dict[str, Mon] = field(default_factory=dict)  # member -> its state when it switched out this turn
    entered: list[str] = field(default_factory=list)  # members that switched in this turn
    turn: int = 0

    def clone(self) -> "TurnState":
        units = {}
        for key, unit in self.units.items():
            mon = None
            if unit.mon is not None:
                mon = replace(unit.mon, boosts=dict(unit.mon.boosts), stats=dict(unit.mon.stats),
                              moves=list(unit.mon.moves))
            units[key] = replace(unit, mon=mon)
        return TurnState(units, copy.deepcopy(self.field), {k: copy.copy(v) for k, v in self.sides.items()},
                         self.bench, dict(self.fallen), dict(self.wide_guard), list(self.unresolved), self.opp_bench,
                         {}, [], self.turn)

    def unit(self, side: str, slot: int) -> Unit:
        return self.units[(side, slot)]

    def partner(self, unit: Unit) -> Unit:
        return self.units[(unit.side, 1 - unit.slot)]

    def foes(self, unit: Unit) -> list[Unit]:
        other = OPP if unit.side == ME else ME
        return [self.units[(other, s)] for s in (0, 1)]

    def refresh_ruin(self) -> None:
        self.field.ruin = {u.mon.ability for u in self.units.values() if u.alive and u.mon.ability in RUIN}


def _fresh_flags(facts: BattleFacts) -> tuple[list[bool], list[bool]]:
    mine = [moved is False for moved in facts.my_moved]
    theirs = [moved is False for moved in facts.their_moved]
    return mine, theirs


def _wake_chance(turns_asleep: int) -> float:
    """Showdown gen 9: sleep lasts 1-3 turns, equally likely (a counter of 2-4
    that each move attempt lowers). Having already slept k turns, the chance
    to wake at the next attempt is 0, 1/3, 1/2, then 1."""
    return {0: 0.0, 1: 1 / 3, 2: 0.5}.get(turns_asleep, 1.0)


@dataclass
class LogMember:
    """What the battle log says about one team member (keyed by side id + species)."""
    last_move: str | None = None
    sleep_turns: int = 0
    encore: str | None = None
    encore_since: int | None = None


def log_members(protocol_log: list[str]) -> dict[tuple[str, str], LogMember]:
    """(side id, species id) -> log facts. Log lines name a Pokémon by its
    nickname ("p1a: Landorus"); each switch line maps that nickname to its
    species ("Landorus-Therian, L50"), and that mapping, not the slot or the
    nickname, is the identity used here."""
    species_of: dict[tuple[str, str], str] = {}
    out: dict[tuple[str, str], LogMember] = {}
    turn = 0

    def who(token: str) -> tuple[str, str] | None:
        side, _, nick = token.partition(": ")
        key = (side[:2], nick)
        return (side[:2], species_of[key]) if key in species_of else None

    for line in protocol_log or []:
        parts = line.split("|") if isinstance(line, str) else []
        if len(parts) < 3:
            continue
        tag = parts[1]
        if tag == "turn":
            turn = int(parts[2]) if parts[2].isdigit() else turn
            continue
        if tag in ("switch", "drag") and len(parts) > 3:
            side, _, nick = parts[2].partition(": ")
            species = species_key(parts[3].split(",")[0])
            species_of[(side[:2], nick)] = species
            previous = out.get((side[:2], species))  # switching resets last move and Encore, not sleep (gen 9)
            out[(side[:2], species)] = LogMember(sleep_turns=previous.sleep_turns if previous else 0)
            continue
        member = who(parts[2])
        if member is None:
            continue
        facts = out.setdefault(member, LogMember())
        if tag == "move" and len(parts) > 3 and "[from]" not in line:
            facts.last_move = species_key(parts[3])
        elif tag == "-status" and len(parts) > 3 and parts[3].startswith("slp"):
            facts.sleep_turns = 0
        elif tag == "cant" and len(parts) > 3 and parts[3] == "slp":
            facts.sleep_turns += 1
        elif tag == "-start" and len(parts) > 3 and "Encore" in parts[3]:
            facts.encore, facts.encore_since = facts.last_move, turn
        elif tag == "-end" and len(parts) > 3 and "Encore" in parts[3]:
            facts.encore, facts.encore_since = None, None
    return out


def _sleep_turns(protocol_log: list[str]) -> dict[tuple[str, str], int]:
    """(side id, species id) -> failed move attempts since it last fell asleep."""
    return {key: facts.sleep_turns for key, facts in log_members(protocol_log).items()}


def build_state(facts: BattleFacts, obs: dict, book: CardBook, *, my_fresh: list[bool] | None = None,
                opponent_preview: list[dict] | None = None) -> TurnState:
    """The turn's starting state from the facts the agent already computed."""
    units: dict[tuple[str, int], Unit] = {}
    log_fresh_mine, log_fresh_theirs = _fresh_flags(facts)
    unresolved: list[str] = []
    for slot in (0, 1):
        mon = facts.mine[slot] if slot < len(facts.mine) else None
        fresh = (my_fresh[slot] if my_fresh else log_fresh_mine[slot])
        units[(ME, slot)] = Unit(ME, slot, mon, (mon.hp, mon.hp) if mon else (0, 0), fresh,
                                 facts.my_protect_streak[slot] if slot < len(facts.my_protect_streak) else 0)
        opp = facts.theirs[slot] if slot < len(facts.theirs) else None
        entries = obs.get("opponent_active_pokemon") or []
        entry = entries[slot] if slot < len(entries) else None
        hp_range = (0, 0)
        if opp is not None:
            frac = (entry or {}).get("current_hp_fraction")
            hp_range = hp_interval(frac, opp.max_hp) if isinstance(frac, (int, float)) else (opp.hp, opp.hp)
            if not opp.known_set:
                unresolved.append(f"{opp.name}'s set is assumed (no draft card)")
        units[(OPP, slot)] = Unit(OPP, slot, opp, hp_range, log_fresh_theirs[slot],
                                  facts.their_protect_streak[slot] if slot < len(facts.their_protect_streak) else 0,
                                  known_set=bool(opp and opp.known_set))
    _choice_locks(units, obs)
    bench: dict[str, Mon] = {}
    active = {species_key(u.mon.species) for u in units.values() if u.side == ME and u.mon}
    for entry in (obs.get("team") or {}).values():
        if not isinstance(entry, dict) or entry.get("fainted") or species_key(entry.get("species")) in active:
            continue
        mon = build_mon(entry, book.by_species(entry.get("species")), exact_hp=True)
        if mon and mon.hp > 0:
            if mon.item == "boosterenergy":
                assume_booster(mon)
            bench[species_key(entry.get("species"))] = mon
    fallen = {ME: sum(1 for e in (obs.get("team") or {}).values() if isinstance(e, dict) and e.get("fainted")),
              OPP: sum(1 for e in (obs.get("opponent_team") or {}).values()
                       if isinstance(e, dict) and (e.get("fainted") or e.get("status") == "FNT"))}
    for unit in units.values():
        if unit.mon is not None:
            unit.mon.fallen = fallen[unit.side]
    opp_bench: dict[str, Mon] = {}
    on_field = {species_key(u.mon.species) for u in units.values() if u.side == OPP and u.mon}
    for entry in (obs.get("opponent_team") or {}).values():
        if not isinstance(entry, dict) or entry.get("fainted") or entry.get("status") == "FNT" or \
                species_key(entry.get("species")) in on_field:
            continue
        mon = build_mon(entry, book.by_species(entry.get("species")), exact_hp=False)
        if mon and mon.hp > 0:
            opp_bench[species_key(entry.get("species"))] = mon
    for entry in opponent_preview or []:  # brought or not, not seen yet: full HP if it comes in
        key = species_key((entry or {}).get("species"))
        if key and key not in opp_bench and key not in on_field and \
                not any(species_key(e.get("species")) == key for e in (obs.get("opponent_team") or {}).values()
                        if isinstance(e, dict)):
            mon = build_mon({"species": entry.get("species")}, book.by_species(entry.get("species")), exact_hp=False)
            if mon:
                mon.hp = mon.max_hp
                opp_bench[key] = mon
    state = TurnState(units, copy.deepcopy(facts.field), {ME: copy.copy(facts.my_side), OPP: copy.copy(facts.their_side)},
                      bench, fallen, unresolved=unresolved, opp_bench=opp_bench,
                      turn=obs.get("turn") if isinstance(obs.get("turn"), int) else 0)
    return state


def _choice_locks(units: dict, obs: dict) -> None:
    """Per active member, from the log: its last move since it came in (Encore
    locks it into that move), an Encore already running, its sleep counter,
    and the Choice lock of a Choice item holder that already attacked."""
    members = log_members(obs.get("protocol_log") or [])
    my_side = next((k.split(":")[0] for k in (obs.get("team") or {}) if ":" in k), None)
    for unit in units.values():
        if unit.mon is None:
            continue
        side_id = my_side if unit.side == ME else {"p1": "p2", "p2": "p1"}.get(my_side or "")
        facts = members.get((side_id, species_key(unit.mon.species)), LogMember())
        unit.last_move = facts.last_move
        unit.sleep_turns = facts.sleep_turns
        unit.encore, unit.encore_since = facts.encore, facts.encore_since
        if facts.last_move and unit.mon.item.startswith("choice"):
            unit.choice_lock = facts.last_move


# ------------------------------------------------------------------ actions

@dataclass(frozen=True)
class Action:
    side: str
    slot: int
    kind: str  # move | switch | switch_unknown | pass
    move_id: str = ""
    target: tuple[str, int] | None = None  # intended target (side, slot) for single-target moves
    species: str = ""
    label: str = ""


def action_from_option(option: Option, slot: int) -> Action:
    payload = option.payload
    if option.kind == "switch":
        return Action(ME, slot, "switch", species=species_key(payload.get("species")),
                      label=f"switch to {payload.get('species')}")
    if option.kind != "move":
        return Action(ME, slot, "pass", label="pass")
    target = payload.get("target") or 0
    where = (OPP, target - 1) if target > 0 else ((ME, -target - 1) if target < 0 else None)
    return Action(ME, slot, "move", species_key(payload.get("move_id")), where)


def _move_name(move_id: str) -> str:
    return (dex.move(move_id) or {}).get("name", move_id)


def describe(action: Action, state: TurnState) -> str:
    unit = state.unit(action.side, action.slot)
    if action.kind == "pass":
        return f"{unit.name} -"
    if action.kind == "switch":
        mon = state.bench.get(action.species)
        return f"{unit.name} switches to {mon.name if mon else action.species}"
    if action.kind == "switch_unknown":
        return f"{unit.name} switches out"
    text = f"{unit.name} {_move_name(action.move_id)}"
    if action.target is not None:
        target = state.unit(*action.target)
        mine = "your " if action.target[0] == ME and action.side == OPP else ""
        text += f" -> {mine}{target.name}" if target.mon or action.target[0] == OPP else ""
    return text


# ------------------------------------------------------------------ randomness

class Oracle:
    """Source of every random outcome, so the same engine can sample
    (RandomOracle) or replay a recorded turn (tools/validate_turns.py)."""

    def roll(self, result: Damage, attacker: Unit, defender: Unit, move_id: str) -> int:
        raise NotImplementedError

    def chance(self, p: float, what: str, unit: Unit | None = None, target: Unit | None = None) -> bool:
        """``unit`` acts (or, for "flinch", may flinch); ``target`` is the Pokémon it aims at, when relevant."""
        raise NotImplementedError

    def tie(self, tied: list) -> object:
        raise NotImplementedError

    def start_hp(self, unit: Unit) -> int:
        raise NotImplementedError

    def hits(self, move_id: str, attacker: Unit, defender: Unit, default: int) -> int:
        return default

    def roll_hit(self, result: Damage, attacker: Unit, defender: Unit, move_id: str, index: int) -> int:
        """Damage of hit number ``index`` of a multi-hit move (``result`` holds one hit's rolls)."""
        return self.roll(result, attacker, defender, move_id)


def hit_distribution(move_id: str, attacker: Mon) -> list[tuple[int, float]] | None:
    """Hit counts of a 2-5 hit move (gen 5+): 2/3 hits 35% each, 4/5 hits 15%
    each; Loaded Dice: 4 or 5; Skill Link: always 5. None for other moves."""
    multihit = (dex.move(move_id) or {}).get("multihit")
    if not (isinstance(multihit, list) and multihit == [2, 5]):
        return None
    if attacker.ability == "skilllink":
        return [(5, 1.0)]
    if attacker.item == "loadeddice":
        return [(4, 0.5), (5, 0.5)]
    return [(2, 0.35), (3, 0.35), (4, 0.15), (5, 0.15)]


class RandomOracle(Oracle):
    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def roll(self, result, attacker, defender, move_id):
        return self.rng.choice(result.rolls)  # the 16 rolls are equally likely

    def chance(self, p, what, unit=None, target=None):
        return p >= 1 or (p > 0 and self.rng.random() < p)

    def tie(self, tied):
        return self.rng.choice(tied)

    def start_hp(self, unit):
        lo, hi = unit.hp_range
        return self.rng.randint(lo, hi) if hi > lo else hi

    def hits(self, move_id, attacker, defender, default):
        dist = hit_distribution(move_id, attacker.mon)
        if not dist:
            return default
        pick, total = self.rng.random(), 0.0
        for count, p in dist:
            total += p
            if pick < total:
                return count
        return dist[-1][0]


# ------------------------------------------------------------------ the engine

@dataclass
class Event:
    kind: str  # act | skip | protect | redirect | blocked | fail | miss | hit | immune | faint | effect | unknown
    actor: str
    text: str
    target: str = ""
    side: str = ""
    slot: int = -1
    amount: int = 0
    lo: int = 0
    hi: int = 0
    move_id: str = ""


@dataclass
class Trace:
    events: list[Event]
    state: TurnState
    order: list[str]  # executed actions, in order
    unresolved: list[str]


def _accuracy(move_id: str, user: Mon, state: TurnState) -> float:
    acc = (dex.move(move_id) or {}).get("acc", 1.0)
    if not isinstance(acc, (int, float)) or isinstance(acc, bool) or acc >= 1:
        return 1.0
    if move_id in ("hurricane", "thunder") and state.field.weather == "rain":
        return 1.0
    if move_id == "blizzard" and state.field.weather == "snow":
        return 1.0
    return float(acc)


def _order_key(state: TurnState, action: Action) -> tuple[int, int]:
    unit = state.unit(action.side, action.slot)
    mon = unit.mon
    if mon is None:
        return 0, 0
    pri = priority(mon, action.move_id, state.field) if action.kind == "move" else 7
    spe = speed(mon, state.sides[unit.side], state.field)
    if state.field.trick_room and action.kind == "move":
        spe = -spe
    return pri, spe


def _next_action(state: TurnState, pending: list[Action], oracle: Oracle) -> tuple[Action, bool]:
    keys = {a: _order_key(state, a) for a in pending}
    best = max(keys.values())
    tied = [a for a in pending if keys[a] == best]
    if len(tied) == 1:
        return tied[0], False
    return oracle.tie(tied), True


def _apply_boosts(state: TurnState, unit: Unit, boosts: dict[str, int], events: list[Event], *,
                  by_foe: bool, source: str) -> None:
    mon = unit.mon
    if mon is None or not unit.alive:
        return
    if by_foe and mon.ability in STAT_DROP_IMMUNE and any(v < 0 for v in boosts.values()):
        events.append(Event("effect", unit.name, f"{mon.name}'s {mon.ability} blocks the stat drop"))
        return
    lowered = False
    for stat, change in boosts.items():
        before = mon.boosts.get(stat, 0)
        mon.boosts[stat] = max(-6, min(6, before + change))
        lowered = lowered or (change < 0 and mon.boosts[stat] < before)
    if by_foe and lowered and mon.ability in ("defiant", "competitive"):
        stat = "atk" if mon.ability == "defiant" else "spa"
        mon.boosts[stat] = min(6, mon.boosts.get(stat, 0) + 2)
        events.append(Event("effect", unit.name, f"{mon.name}'s {mon.ability.title()} raises its {stat} by 2"))
    changes = ", ".join(f"{s} {v:+d}" for s, v in boosts.items())
    events.append(Event("effect", unit.name, f"{mon.name} {changes} ({source})"))


def _heal(unit: Unit, amount: int) -> None:
    if unit.alive and amount > 0:
        unit.mon.hp = min(unit.mon.max_hp, unit.mon.hp + amount)


def _check_berry(unit: Unit, events: list[Event]) -> None:
    mon = unit.mon
    if not unit.alive:
        return
    if mon.item == "sitrusberry" and mon.hp * 2 <= mon.max_hp:
        _heal(unit, mon.max_hp // 4)
        mon.item = ""
        events.append(Event("effect", unit.name, f"{mon.name} eats its Sitrus Berry"))
    elif mon.item in ("aguavberry", "wikiberry", "figyberry", "iapapaberry", "magoberry") and mon.hp * 4 <= mon.max_hp:
        _heal(unit, mon.max_hp // 3)
        mon.item = ""
        events.append(Event("effect", unit.name, f"{mon.name} eats its berry"))


def _faint(state: TurnState, unit: Unit, events: list[Event]) -> None:
    unit.mon.hp = 0
    events.append(Event("faint", unit.name, f"{unit.name} faints", side=unit.side, slot=unit.slot))
    state.fallen[unit.side] += 1
    for other in state.units.values():
        if other.side == unit.side and other.mon is not None:
            other.mon.fallen = state.fallen[unit.side]
    state.refresh_ruin()


def _switch_in(state: TurnState, action: Action, events: list[Event]) -> None:
    unit = state.unit(action.side, action.slot)
    if unit.mon is not None:  # the outgoing member keeps its own state on the bench
        state.left_field[unit.member] = unit.mon
    if action.kind == "switch_unknown":
        events.append(Event("act", unit.name, f"{unit.name} switches out (replacement unknown)", side=unit.side,
                            slot=unit.slot))
        state.units[(action.side, action.slot)] = Unit(action.side, action.slot, None, unknown=True)
        return
    incoming = (state.bench if action.side == ME else state.opp_bench).get(action.species)
    if incoming is None:
        if action.side == OPP:  # a Pokémon we have not seen: treat as unknown
            _switch_in(state, replace(action, kind="switch_unknown"), events)
        return
    mon = replace(incoming, boosts=dict(incoming.boosts), stats=dict(incoming.stats), moves=list(incoming.moves))
    mon.fallen = state.fallen[action.side]
    events.append(Event("act", unit.name, f"{unit.name} switches to {mon.name}", side=unit.side, slot=unit.slot))
    new = Unit(action.side, action.slot, mon, (mon.hp, mon.hp), fresh=True)
    new.acted = True  # a switch is its action this turn
    state.units[(action.side, action.slot)] = new
    state.entered.append(new.member)
    state.refresh_ruin()
    if mon.ability == "intimidate":
        for foe in state.foes(new):
            if not foe.alive:
                continue
            if foe.mon.ability in INTIMIDATE_IMMUNE:
                events.append(Event("effect", foe.name, f"{foe.name} ignores Intimidate ({foe.mon.ability})"))
                if foe.mon.ability == "guarddog":
                    foe.mon.boosts["atk"] = min(6, foe.mon.boosts.get("atk", 0) + 1)
                continue
            _apply_boosts(state, foe, {"atk": -1}, events, by_foe=True, source=f"{mon.name}'s Intimidate")
    if mon.ability in _SWITCH_IN_WEATHER:
        state.field.weather = _SWITCH_IN_WEATHER[mon.ability]
    if mon.ability in _SWITCH_IN_TERRAIN:
        state.field.terrain = _SWITCH_IN_TERRAIN[mon.ability]


def _resolve_targets(state: TurnState, unit: Unit, action: Action, events: list[Event]) -> list[Unit]:
    data = dex.move(action.move_id) or {}
    kind = data.get("target", "normal")
    if kind in SPREAD_TARGETS:
        targets = [f for f in state.foes(unit) if f.present]
        if kind == "allAdjacent":
            ally = state.partner(unit)
            if ally.alive:
                targets.append(ally)
        return targets
    if kind == "randomNormal":
        return [f for f in state.foes(unit) if f.present][:1]
    if action.target is None:
        return []
    target = state.unit(*action.target)
    if action.target[0] != unit.side:
        redirector = next((u for u in state.foes(unit) if u.alive and u.redirect), None)
        if redirector is not None and redirector is not target and \
                not redirect_ignored(unit.mon, action.move_id, redirector.redirect):
            events.append(Event("redirect", unit.name, f"{_move_name(action.move_id)} is redirected to "
                                f"{redirector.name} ({_move_name(redirector.redirect)})", target=redirector.name,
                                move_id=action.move_id))
            target = redirector
        if not target.present:
            others = [f for f in state.foes(unit) if f.present and f is not target]
            if not others:
                return []
            events.append(Event("redirect", unit.name, f"{target.name} is gone: {_move_name(action.move_id)} goes "
                                f"to {others[0].name}", target=others[0].name, move_id=action.move_id))
            target = others[0]
    elif not target.alive:
        return []
    return [target]


def _run_status_move(state: TurnState, unit: Unit, action: Action, events: list[Event], oracle: Oracle,
                     pending: list[Action]) -> None:
    move_id, mon = action.move_id, unit.mon
    side = state.sides[unit.side]
    name = _move_name(move_id)
    if move_id in PROTECTING:
        if not pending:
            events.append(Event("fail", unit.name, f"{unit.name}'s {name} fails (it moved last)"))
            return
        odds = 1 / 3 ** unit.protect_streak
        if oracle.chance(odds, "protect", unit):
            unit.protected = True
            events.append(Event("protect", unit.name, f"{unit.name} protects itself", side=unit.side, slot=unit.slot))
        else:
            events.append(Event("fail", unit.name, f"{unit.name}'s {name} fails (repeat odds {round(odds * 100)}%)"))
        return
    if move_id in REDIRECTION:
        unit.redirect = move_id
        events.append(Event("effect", unit.name, f"{unit.name} draws attacks ({name})"))
        return
    if move_id == "helpinghand":
        ally = state.partner(unit)
        if ally.alive and ally.mon.ability == "goodasgold":
            events.append(Event("fail", unit.name, f"{ally.name}'s Good as Gold blocks Helping Hand"))
            return
        if ally.alive and not ally.acted:
            ally.helped = 1.5
            events.append(Event("effect", unit.name, f"{unit.name} helps {ally.name} (x1.5)"))
        else:
            events.append(Event("fail", unit.name, f"{unit.name}'s Helping Hand has no partner to help"))
        return
    if move_id in SCREENS:
        attr = SCREENS[move_id]
        if getattr(side, attr):
            events.append(Event("fail", unit.name, f"{name} fails (already up)"))
        elif move_id == "auroraveil" and state.field.weather != "snow":
            events.append(Event("fail", unit.name, "Aurora Veil fails (no snow)"))
        else:
            setattr(side, attr, True)
            events.append(Event("effect", unit.name, f"{unit.name} sets {name}"))
        return
    if move_id == "tailwind":
        if side.tailwind:
            events.append(Event("fail", unit.name, "Tailwind fails (already up)"))
        else:
            side.tailwind = True
            events.append(Event("effect", unit.name, f"{unit.name} sets Tailwind (Speed x2 from now)"))
        return
    if move_id == "trickroom":
        state.field.trick_room = not state.field.trick_room
        events.append(Event("effect", unit.name, f"{unit.name} {'sets' if state.field.trick_room else 'ends'} "
                                                  f"Trick Room"))
        return
    if move_id == "wideguard":
        state.wide_guard[unit.side] = True
        events.append(Event("effect", unit.name, f"{unit.name} sets Wide Guard"))
        return
    if move_id in _WEATHER_MOVES:
        state.field.weather = _WEATHER_MOVES[move_id]
        events.append(Event("effect", unit.name, f"{unit.name} sets {name}"))
        return
    if move_id in _TERRAIN_MOVES:
        state.field.terrain = _TERRAIN_MOVES[move_id]
        events.append(Event("effect", unit.name, f"{unit.name} sets {name}"))
        return
    if move_id in HEALING:
        _heal(unit, int(mon.max_hp * HEALING[move_id]))
        events.append(Event("effect", unit.name, f"{unit.name} heals ({name})"))
        return
    if move_id in STAT_MOVES and STAT_MOVES[move_id][0] == "self":
        _apply_boosts(state, unit, STAT_MOVES[move_id][1], events, by_foe=False, source=name)
        return
    targets = _resolve_targets(state, unit, action, events)
    if not targets:
        if move_id in UNMODELED:
            events.append(Event("unknown", unit.name, f"{unit.name} {name}: effect not modelled"))
        else:
            events.append(Event("fail", unit.name, f"{unit.name}'s {name} has no target"))
        return
    for target in targets:
        foe = target.side != unit.side
        if target.mon is None:
            events.append(Event("unknown", unit.name, f"{name} hits an unknown switch-in"))
            continue
        if foe and target.protected:
            events.append(Event("blocked", unit.name, f"{target.name} protects from {name}", target=target.name))
            continue
        reason = block_reason(mon, move_id, target.mon, state.partner(target).mon, state.field, target_is_foe=foe)
        if reason:
            events.append(Event("fail", unit.name, f"{unit.name}'s {name} fails: {reason}", target=target.name,
                                move_id=move_id))
            continue
        if not oracle.chance(_accuracy(move_id, mon, state), "accuracy", unit, target):
            events.append(Event("miss", unit.name, f"{unit.name}'s {name} misses {target.name}", target=target.name))
            continue
        if move_id in STATUS_MOVES:
            status = STATUS_MOVES[move_id]
            target.mon.status = status
            events.append(Event("effect", unit.name, f"{target.name} is {'asleep' if status == 'slp' else status}"))
            if target.mon.item == "lumberry" or (status == "slp" and target.mon.item == "chestoberry"):
                target.mon.status, target.mon.item = "", ""
                events.append(Event("effect", target.name, f"{target.name}'s berry cures it"))
        elif move_id == "encore":
            if not target.last_move or target.last_move in ("encore", "struggle", "transform", "mimic"):
                events.append(Event("fail", unit.name, f"{unit.name}'s Encore fails: {target.name} has no move to "
                                    "repeat", target=target.name, move_id=move_id))
            elif target.mon.item == "mentalherb":
                target.mon.item = ""
                events.append(Event("effect", target.name, f"{target.name}'s Mental Herb cures Encore"))
            else:
                target.encore = target.last_move
                events.append(Event("effect", unit.name, f"{target.name} is locked into {_move_name(target.last_move)} "
                                    f"by Encore" + ("" if target.acted else " (this turn too)")))
        elif move_id == "taunt":
            if target.mon.item == "mentalherb":
                target.mon.item = ""
                events.append(Event("effect", target.name, f"{target.name}'s Mental Herb cures Taunt"))
            else:
                target.taunted = True
                events.append(Event("effect", unit.name, f"{target.name} is taunted"))
        elif move_id in STAT_MOVES:
            _apply_boosts(state, target, STAT_MOVES[move_id][1], events, by_foe=foe, source=name)
            if move_id in UNMODELED:
                events.append(Event("unknown", unit.name, f"{UNMODELED[move_id]} not modelled"))
        elif move_id == "pollenpuff":
            _heal(target, target.mon.max_hp // 2)
        else:
            events.append(Event("unknown", unit.name, f"{unit.name} {name}: "
                                f"{UNMODELED.get(move_id, 'effect')} not modelled"))


def _run_attack(state: TurnState, unit: Unit, action: Action, events: list[Event], oracle: Oracle,
                planned: dict[tuple[str, int], Action]) -> None:
    move_id, mon = action.move_id, unit.mon
    data = dex.move(move_id) or {}
    name = _move_name(move_id)
    if move_id == "fakeout" and not unit.fresh:
        events.append(Event("fail", unit.name, f"{unit.name}'s Fake Out fails (not its first turn)"))
        return
    targets = _resolve_targets(state, unit, action, events)
    if not targets:
        events.append(Event("fail", unit.name, f"{unit.name}'s {name} has no target"))
        return
    spread = len(targets) > 1
    if spread and state.wide_guard[targets[0].side]:
        events.append(Event("blocked", unit.name, f"Wide Guard blocks {name}"))
        return
    dealt_total = 0
    contact = "contact" in (data.get("flags") or [])
    fainted: list[Unit] = []  # a spread move computes every target's damage before anyone faints
    for target in targets:
        foe = target.side != unit.side
        if target.mon is None:
            events.append(Event("unknown", unit.name, f"{name} hits an unknown switch-in: damage unknown",
                                target="?", move_id=move_id))
            state.unresolved.append("damage to an unknown switch-in")
            continue
        if target.protected and not (mon.ability == "unseenfist" and contact):
            events.append(Event("blocked", unit.name, f"{target.name} protects from {name}", target=target.name,
                                side=target.side, slot=target.slot, move_id=move_id))
            continue
        reason = block_reason(mon, move_id, target.mon, state.partner(target).mon, state.field, target_is_foe=foe)
        if reason:
            events.append(Event("fail", unit.name, f"{unit.name}'s {name} fails: {reason}", target=target.name,
                                move_id=move_id))
            continue
        if move_id == "suckerpunch":
            plan = planned.get((target.side, target.slot))
            attacking = plan is not None and plan.kind == "move" and (dex.move(plan.move_id) or {}).get("cat") in (
                "Physical", "Special")
            if target.acted or not attacking:
                events.append(Event("fail", unit.name, f"{unit.name}'s Sucker Punch fails ({target.name} "
                                    f"{'already moved' if target.acted else 'is not attacking'})", target=target.name))
                continue
        if not oracle.chance(_accuracy(move_id, mon, state), "accuracy", unit, target):
            events.append(Event("miss", unit.name, f"{unit.name}'s {name} misses {target.name}", target=target.name,
                                move_id=move_id))
            continue
        result = damage(mon, target.mon, move_id, state.field, state.sides[target.side], spread=spread,
                        bp_mult=unit.helped, ext=True)
        if result is None:
            continue
        if result.effectiveness == 0:
            events.append(Event("immune", unit.name, f"{target.name} is immune to {name}", target=target.name,
                                move_id=move_id))
            continue
        full = target.mon.hp >= target.mon.max_hp
        count = oracle.hits(move_id, unit, target, result.hits)
        per_hit_contact = False
        if result.hits > 1 or count > 1:
            amount, per_hit_contact = _multi_hit(state, unit, target, move_id, spread, count, contact, events, oracle)
        else:
            amount = min(target.mon.hp, oracle.roll(result, unit, target, move_id))
            target.mon.hp -= amount
        dealt_total += amount
        events.append(Event("hit", unit.name, f"{name} -> {target.name}", target=target.name, side=target.side,
                            slot=target.slot, amount=amount, lo=result.lo, hi=result.hi, move_id=move_id))
        if result.hits == 1 and count <= 1 and full and target.mon.hp == 1 and target.mon.item == "focussash":
            target.mon.item = ""
            events.append(Event("effect", target.name, f"{target.name} hangs on with Focus Sash"))
        if target.mon.item == "airballoon":
            target.mon.item = ""
        if move_id == "knockoff" and target.mon.item and target.mon.hp > 0:
            target.mon.item = ""
        if target.mon.hp <= 0:
            fainted.append(target)
        else:
            _after_hit(state, unit, target, move_id, contact, events, oracle, stamina=not (result.hits > 1 or count > 1))
        if not unit.alive:  # contact damage between hits knocked the attacker out
            for target_down in fainted:
                _faint(state, target_down, events)
            _faint(state, unit, events)
            return
        if contact and unit.alive and target.mon is not None and not per_hit_contact:
            recoil = 0
            if target.mon.item == "rockyhelmet":
                recoil += unit.mon.max_hp // 6
            if target.mon.ability in ("roughskin", "ironbarbs"):
                recoil += unit.mon.max_hp // 8
            if recoil:
                unit.mon.hp -= min(unit.mon.hp, recoil)
                events.append(Event("effect", unit.name, f"{unit.name} is hurt by contact ({recoil} HP)"))
                if unit.mon.hp <= 0:
                    for target_down in fainted:
                        _faint(state, target_down, events)
                    _faint(state, unit, events)
                    return
    for target_down in fainted:
        _faint(state, target_down, events)
    if dealt_total and unit.alive:
        if mon.item == "lifeorb" and mon.ability != "sheerforce":
            unit.mon.hp -= min(unit.mon.hp, mon.max_hp // 10)
        if move_id in RECOIL:
            unit.mon.hp -= min(unit.mon.hp, max(1, round(dealt_total * RECOIL[move_id])))
        if move_id in DRAIN:
            _heal(unit, max(1, round(dealt_total * DRAIN[move_id])))
        if unit.mon.hp <= 0:
            _faint(state, unit, events)
            return
        _check_berry(unit, events)
        if move_id in SELF_BOOSTS:
            _apply_boosts(state, unit, SELF_BOOSTS[move_id], events, by_foe=False, source=name)


def _multi_hit(state: TurnState, unit: Unit, target: Unit, move_id: str, spread: bool, count: int, contact: bool,
               events: list[Event], oracle: Oracle) -> tuple[int, bool]:
    """Resolve a multi-hit move one hit at a time, as the simulator does: each
    hit has its own damage roll and sees the state the previous hits left
    (Stamina's Defense boost, Multiscale only at full HP, Focus Sash/Sturdy only
    from full HP, Rocky Helmet / Rough Skin per contact hit, a Sitrus Berry
    eaten between hits, the target or the attacker fainting part-way).
    Returns (total damage, contact damage applied)."""
    total = 0
    for index in range(count):
        if target.mon.hp <= 0 or not unit.alive:
            break
        result = damage(unit.mon, target.mon, move_id, state.field, state.sides[target.side], spread=spread,
                        bp_mult=unit.helped, ext=True)
        if result is None or result.effectiveness == 0:
            break
        one = Damage([r // result.hits for r in result.rolls], result.defender_max, target.mon.hp,
                     result.effectiveness, 1)
        full = target.mon.hp >= target.mon.max_hp
        amount = oracle.roll_hit(one, unit, target, move_id, index)
        if full and amount >= target.mon.hp and (target.mon.item == "focussash" or target.mon.ability == "sturdy"):
            amount = target.mon.hp - 1
            if target.mon.item == "focussash":
                target.mon.item = ""
                events.append(Event("effect", target.name, f"{target.name} hangs on with Focus Sash"))
        amount = max(0, min(target.mon.hp, amount))
        target.mon.hp -= amount
        total += amount
        if target.mon.hp > 0 and target.mon.ability == "stamina":
            target.mon.boosts["def"] = min(6, target.mon.boosts.get("def", 0) + 1)
        if target.mon.hp > 0:  # a Sitrus Berry is eaten after the hit that crosses half HP, not after the move
            _check_berry(target, events)
        if contact and unit.alive:
            recoil = (unit.mon.max_hp // 6 if target.mon.item == "rockyhelmet" else 0) + \
                (unit.mon.max_hp // 8 if target.mon.ability in ("roughskin", "ironbarbs") else 0)
            if recoil:
                unit.mon.hp -= min(unit.mon.hp, recoil)
    if count > 1:
        events.append(Event("effect", unit.name, f"{_move_name(move_id)} hits {target.name} {index + 1} time(s)"))
    return total, contact


def _after_hit(state: TurnState, unit: Unit, target: Unit, move_id: str, contact: bool, events: list[Event],
               oracle: Oracle, stamina: bool = True) -> None:
    tmon = target.mon
    if move_id in FLINCH and not target.acted:
        blocked = flinch_blocked(tmon)
        if blocked:
            if move_id == "fakeout":
                events.append(Event("effect", target.name, f"{target.name} does not flinch ({blocked})"))
        elif oracle.chance(FLINCH[move_id] / 100, "flinch", target):
            target.flinched = True
    if move_id in TARGET_DROPS and not secondary_blocked(tmon):
        chance, boosts = TARGET_DROPS[move_id]
        if oracle.chance(chance / 100, "secondary", unit):
            _apply_boosts(state, target, boosts, events, by_foe=target.side != unit.side,
                          source=_move_name(move_id))
    if move_id in SECONDARY_STATUS and not secondary_blocked(tmon):
        chance, status = SECONDARY_STATUS[move_id]
        if oracle.chance(chance / 100, "secondary status", unit, target):
            pick = status if isinstance(status, str) else status[0]
            if not isinstance(status, str) and isinstance(oracle, RandomOracle):
                pick = oracle.rng.choice(status)
            if not secondary_status_immune(pick, tmon, state.field):
                tmon.status = pick
                events.append(Event("effect", target.name, f"{target.name} is {pick} ({_move_name(move_id)})"))
                if tmon.item == "lumberry":
                    tmon.status, tmon.item = "", ""
    if stamina and tmon.ability == "stamina":
        tmon.boosts["def"] = min(6, tmon.boosts.get("def", 0) + 1)
    _check_berry(target, events)


def _end_of_turn(state: TurnState, events: list[Event]) -> None:
    for unit in state.units.values():
        if not unit.alive:
            continue
        mon = unit.mon
        if state.field.weather == "sand" and not ({"ROCK", "GROUND", "STEEL"} & set(mon.types)) and \
                mon.ability not in ("sandveil", "sandrush", "sandforce", "overcoat") and mon.item != "safetygoggles":
            mon.hp -= min(mon.hp, max(1, mon.max_hp // 16))
        if state.field.terrain == "grassy" and mon.grounded:
            _heal(unit, max(1, mon.max_hp // 16))
        if mon.item == "leftovers" or (mon.item == "blacksludge" and "POISON" in mon.types):
            _heal(unit, max(1, mon.max_hp // 16))
        if mon.status == "brn":
            mon.hp -= min(mon.hp, max(1, mon.max_hp // 16))
        elif mon.status in ("psn", "tox"):
            mon.hp -= min(mon.hp, max(1, mon.max_hp // (8 if mon.status == "psn" else 16)))
        if mon.hp <= 0:
            _faint(state, unit, events)
            continue
        _check_berry(unit, events)
        if mon.item == "flameorb" and not mon.status and "FIRE" not in mon.types:
            mon.status = "brn"


def simulate(start: TurnState, ours: tuple[Action, Action], theirs: tuple[Action, Action], oracle: Oracle,
             *, sample_hp: bool = True) -> Trace:
    """Play one turn. ``start`` is not modified."""
    state = start.clone()
    if sample_hp:
        for unit in state.units.values():
            if unit.side == OPP and unit.mon is not None:
                unit.mon.hp = oracle.start_hp(unit)
    events: list[Event] = []
    order: list[str] = []
    actions = [a for a in (*ours, *theirs) if a.kind != "pass" and state.unit(a.side, a.slot).mon is not None]
    planned = {(a.side, a.slot): a for a in actions}
    switches = [a for a in actions if a.kind in ("switch", "switch_unknown")]
    while switches:
        nxt, _ = _next_action(state, switches, oracle)
        switches.remove(nxt)
        order.append(describe(nxt, state))
        _switch_in(state, nxt, events)
    pending = [a for a in actions if a.kind == "move"]
    while pending:
        action, tie = _next_action(state, pending, oracle)
        pending.remove(action)
        unit = state.unit(action.side, action.slot)
        label = describe(action, state) + (" (speed tie)" if tie else "")
        if not unit.alive:
            events.append(Event("skip", unit.name, f"{label}: not executed ({unit.name} fainted first)",
                                side=unit.side, slot=unit.slot))
            continue
        if unit.flinched:
            events.append(Event("skip", unit.name, f"{label}: not executed ({unit.name} flinched)", side=unit.side,
                                slot=unit.slot))
            unit.acted = True
            continue
        if unit.mon.status == "slp":
            if oracle.chance(_wake_chance(unit.sleep_turns), "wake", unit):
                unit.mon.status = ""
                events.append(Event("effect", unit.name, f"{unit.name} wakes up"))
            else:
                unit.sleep_turns += 1
                events.append(Event("skip", unit.name, f"{label}: not executed ({unit.name} is asleep)",
                                    side=unit.side, slot=unit.slot))
                unit.acted = True
                continue
        if unit.mon.status == "frz":
            if oracle.chance(0.2, "thaw", unit):
                unit.mon.status = ""
                events.append(Event("effect", unit.name, f"{unit.name} thaws out"))
            else:
                events.append(Event("skip", unit.name, f"{label}: not executed ({unit.name} is frozen)",
                                    side=unit.side, slot=unit.slot))
                unit.acted = True
                continue
        if unit.mon.status == "par" and oracle.chance(0.25, "full paralysis", unit):
            events.append(Event("skip", unit.name, f"{label}: not executed (fully paralyzed)", side=unit.side,
                                slot=unit.slot))
            unit.acted = True
            continue
        if unit.encore and action.kind == "move" and action.move_id != unit.encore:
            # Encore (gen 9) replaces the move it chose this turn; it keeps its place in the order
            forced = dex.move(unit.encore) or {}
            target = None
            if forced.get("target") in ("normal", "any", "adjacentFoe"):
                target = action.target if action.target and action.target[0] != unit.side else None
                if target is None:
                    foe = next((f for f in state.foes(unit) if f.present), None)
                    target = (foe.side, foe.slot) if foe else None
            events.append(Event("effect", unit.name, f"{unit.name} is forced into {_move_name(unit.encore)} by Encore"))
            action = replace(action, move_id=unit.encore, target=target)
            label = describe(action, state) + " (Encore)"
        data = dex.move(action.move_id) or {}
        if unit.taunted and data.get("cat") == "Status":
            events.append(Event("skip", unit.name, f"{label}: fails (taunted)", side=unit.side, slot=unit.slot))
            unit.acted = True
            continue
        order.append(label)
        events.append(Event("act", unit.name, label, side=unit.side, slot=unit.slot, move_id=action.move_id))
        unit.last_move = action.move_id
        if data.get("cat") == "Status":
            _run_status_move(state, unit, action, events, oracle, pending)
        else:
            _run_attack(state, unit, action, events, oracle, planned)
        unit.acted = True
    _end_of_turn(state, events)
    return Trace(events, state, order, state.unresolved)


# ------------------------------------------------------------------ opponent scenarios

@dataclass
class Scenario:
    sid: str
    label: str
    actions: tuple[Action, Action]
    assumptions: list[str] = field(default_factory=list)


def _attack_value(attacker: Mon, defender: Mon, move_id: str, state: TurnState, defender_side: str) -> float:
    data = dex.move(move_id) or {}
    result = damage(attacker, defender, move_id, state.field, state.sides[defender_side],
                    spread=data.get("target") in SPREAD_TARGETS, ext=True)
    if result is None or result.effectiveness == 0 or defender.hp <= 0:
        return 0.0
    return min(100.0, result.avg_pct * defender.max_hp / max(1, defender.hp)) + 60 * result.ko_chance


def _best_attacks(state: TurnState, unit: Unit) -> list[tuple[float, Action]]:
    """This unit's attacks scored against each target that is on the field."""
    out = []
    mon = unit.mon
    if mon is None:
        return out
    locked = unit.encore or unit.choice_lock
    moves = [locked] if locked else mon.moves
    for move_id in moves:
        data = dex.move(move_id) or {}
        if data.get("cat") not in ("Physical", "Special"):
            continue
        if move_id == "fakeout" and not unit.fresh:
            continue
        if data.get("target") in SPREAD_TARGETS:
            value = sum(_attack_value(mon, f.mon, move_id, state, f.side) for f in state.foes(unit) if f.alive)
            out.append((value, Action(unit.side, unit.slot, "move", move_id, None)))
            continue
        for foe in state.foes(unit):
            if foe.alive:
                value = _attack_value(mon, foe.mon, move_id, state, foe.side)
                out.append((value, Action(unit.side, unit.slot, "move", move_id, (foe.side, foe.slot))))
    out.sort(key=lambda pair: -pair[0])
    return out


def _joint_value(state: TurnState, actions: list[Action]) -> float:
    """Expected damage of several attacks on our side, without counting a KO
    twice: per target, avg damage summed and capped at its HP, plus a KO bonus."""
    dealt: dict[int, float] = {}
    for action in actions:
        unit = state.unit(action.side, action.slot)
        if unit.mon is None or action.kind != "move":
            continue
        data = dex.move(action.move_id) or {}
        if data.get("cat") not in ("Physical", "Special"):
            continue
        targets = [f for f in state.foes(unit) if f.alive] if action.target is None else \
            [state.unit(*action.target)]
        for target in targets:
            if not target.alive or target.side == unit.side:
                continue
            result = damage(unit.mon, target.mon, action.move_id, state.field, state.sides[target.side],
                            spread=data.get("target") in SPREAD_TARGETS and len(targets) > 1, ext=True)
            if result is not None and result.effectiveness:
                acc = _accuracy(action.move_id, unit.mon, state)
                dealt[target.slot] = dealt.get(target.slot, 0.0) + acc * sum(result.rolls) / len(result.rolls)
    value = 0.0
    for slot, amount in dealt.items():
        target = state.unit(ME, slot)
        value += 100 * min(amount, target.mon.hp) / target.mon.max_hp + (60 if amount >= target.mon.hp else 0)
    return value


def _joint_attack(state: TurnState, live: list[Unit], best: dict[int, list]) -> list[Action]:
    choices = [[a for v, a in best[u.slot][:4] if v > 0] or [None] for u in live]
    combos = [[a] for a in choices[0]] if len(choices) == 1 else [[a, b] for a in choices[0] for b in choices[1]]
    return max(combos, key=lambda combo: _joint_value(state, [a for a in combo if a]), default=[])


def _with_label(state: TurnState, actions: tuple[Action, Action]) -> str:
    return " + ".join(describe(a, state) for a in actions if a.kind != "pass")


# How plausible code considers each kind of opponent action, to choose WHICH
# pairs to play out. Hand-set from VGC practice, checked on the 30 recorded
# v2-vs-v3 games (2026-11-30): with 6 plans the opponent's real pair was
# among them on 59% of turns (60% on the half of the games not used to set
# these numbers), up from 51% with the earlier 4-plan rules. They only order
# the plans; they are not probabilities and the model never sees them.
PLAN_WEIGHTS = {
    "attack": (1.0, 0.6, 0.4, 0.25),  # best attack, 2nd, 3rd, 4th (each with its own target)
    "other_target": 0.5,  # best attack on our OTHER Pokémon when the top four all aim at one
    "protect_threatened": 0.6, "protect": 0.35,  # how likely they CHOOSE Protect (not whether it works)
    "repeat_protect": 0.5,  # x per Protect already in a row: players repeat it less (success odds shown apart)
    "fakeout_main": 1.5, "fakeout_other": 1.0,  # Fake Out on our biggest threat / the other one
    "redirect": 0.9, "helpinghand": 0.9, "speed_control": 0.6, "screen": 0.6, "status": 0.35, "switch": 0.3,
}
_STATUS_PLAYS = ("thunderwave", "spore", "willowisp", "taunt", "encore", "yawn", "partingshot", "leechseed")


def _move_actions(state: TurnState, unit: Unit, move_id: str) -> list[Action]:
    """Every way this unit can use the move: one action per possible target."""
    data = dex.move(move_id) or {}
    if data.get("target") in ("normal", "any", "adjacentFoe", "randomNormal"):
        return [Action(unit.side, unit.slot, "move", move_id, (foe.side, foe.slot))
                for foe in state.foes(unit) if foe.present] or [Action(unit.side, unit.slot, "move", move_id)]
    return [Action(unit.side, unit.slot, "move", move_id)]


def _plausible_actions(state: TurnState, unit: Unit) -> list[tuple[float, Action]]:
    """One opponent's plausible actions this turn, each with a weight for how
    likely code thinks it is to be CHOSEN (not whether it would work).
    Known restrictions come first: a Choice lock or an Encore allows only that
    move (any target) or a switch, whatever its value; an empty attack list
    never turns a living Pokémon into a pass."""
    if not unit.alive:
        return [(1.0, Action(unit.side, unit.slot, "pass"))]
    can_switch = _opponent_bench(state) > 0
    locked = unit.encore or unit.choice_lock
    if locked:
        out = [(1.0, a) for a in _move_actions(state, unit, locked)]
        if can_switch:
            out.append((PLAN_WEIGHTS["switch"], Action(unit.side, unit.slot, "switch_unknown")))
        return out
    best = [(v, a) for v, a in _best_attacks(state, unit) if v > 0 and a.move_id != "fakeout"]
    w = PLAN_WEIGHTS
    out = [(w["attack"][rank], a) for rank, (_v, a) in enumerate(best[:4])]
    for mine in (state.unit(ME, 0), state.unit(ME, 1)):  # pressure on either of ours
        target = (ME, mine.slot)
        if mine.alive and not any(a.target == target for _w, a in out):
            on_it = next((a for _v, a in best if a.target == target), None)
            if on_it is not None:
                out.append((w["other_target"], on_it))
    moves = set(unit.mon.moves)
    guards = sorted(moves & PROTECTING)
    if guards:
        base = w["protect_threatened"] if _most_threatened(state) is unit else w["protect"]
        out.append((base * w["repeat_protect"] ** unit.protect_streak, Action(unit.side, unit.slot, "move", guards[0])))
    big = _biggest_threat(state, unit)
    if "fakeout" in moves and unit.fresh:
        for mine in (state.unit(ME, 0), state.unit(ME, 1)):
            if mine.alive:
                weight = w["fakeout_main"] if (ME, mine.slot) == big else w["fakeout_other"]
                out.append((weight, Action(unit.side, unit.slot, "move", "fakeout", (ME, mine.slot))))
    for move in sorted(moves & REDIRECTION):
        out.append((w["redirect"], Action(unit.side, unit.slot, "move", move)))
    if "helpinghand" in moves and state.partner(unit).alive:
        out.append((w["helpinghand"], Action(unit.side, unit.slot, "move", "helpinghand")))
    for move in ("tailwind", "trickroom"):
        active = state.sides[OPP].tailwind if move == "tailwind" else state.field.trick_room
        if move in moves and not active:
            out.append((w["speed_control"], Action(unit.side, unit.slot, "move", move)))
    for move, attr in (("reflect", "reflect"), ("lightscreen", "light_screen"), ("auroraveil", "aurora_veil")):
        if move in moves and not getattr(state.sides[OPP], attr):
            out.append((w["screen"], Action(unit.side, unit.slot, "move", move)))
    for move in _STATUS_PLAYS:
        if move in moves and big is not None:
            out.append((w["status"], Action(unit.side, unit.slot, "move", move, big)))
    if can_switch:
        out.append((w["switch"], Action(unit.side, unit.slot, "switch_unknown")))
    if not out:  # no known damaging or support play: any known move, rather than an invented pass
        for move in unit.mon.moves:
            out += [(0.2, a) for a in _move_actions(state, unit, move)]
    return out


def _plan_label(state: TurnState, actions: tuple[Action, Action]) -> str:
    def kind(a: Action) -> str:
        if a.kind == "switch_unknown":
            return "switch"
        if a.move_id in PROTECTING:
            return f"Protect ({round(100 / 3 ** state.unit(a.side, a.slot).protect_streak)}% to work)"
        data = dex.move(a.move_id) or {}
        if a.move_id == "fakeout":
            return "Fake Out"
        return "attack" if data.get("cat") in ("Physical", "Special") else _move_name(a.move_id)
    live = [a for a in actions if a.kind != "pass"]
    kinds = [kind(a) for a in live]
    if len(live) == 2 and kinds == ["attack", "attack"]:
        if live[0].target and live[0].target == live[1].target:
            return "focus " + state.unit(*live[0].target).name
        return "both attack"
    return " + ".join(kinds)


def opponent_scenarios(state: TurnState, limit: int = 6) -> list[Scenario]:
    """Plausible, correlated action pairs for the opponent, from their known
    sets. S1 is their strongest joint attack (a KO is not counted twice); the
    rest are the highest-weighted pairs of each Pokémon's plausible actions
    (PLAN_WEIGHTS): other attacks and targets, Protect, Fake Out on either of
    ours, redirection, Helping Hand, speed control, screens, status, a switch."""
    opp = [state.unit(OPP, s) for s in (0, 1)]
    live = [u for u in opp if u.alive]
    if not live:
        return []
    best = {u.slot: _best_attacks(state, u) for u in live}
    idle = {u.slot: Action(OPP, u.slot, "pass") for u in opp}
    joint = {a.slot: a for a in _joint_attack(state, live, best) if a}
    per_unit = [_plausible_actions(state, u) for u in opp]
    # a living Pokémon without a damaging option in the joint attack takes its most likely action, never a pass
    top = {u.slot: max(per_unit[u.slot], key=lambda wa: wa[0])[1] for u in opp if u.alive and per_unit[u.slot]}
    first = (joint.get(0) or top.get(0) or idle[0], joint.get(1) or top.get(1) or idle[1])
    pairs = []
    for w0, a0 in per_unit[0]:
        for w1, a1 in per_unit[1]:
            if a0.kind == a1.kind == "switch_unknown":
                continue
            weight = w0 * w1
            for helper, partner in ((a0, a1), (a1, a0)):
                if helper.move_id == "helpinghand" and (partner.kind != "move" or partner.move_id == "helpinghand"
                                                        or (dex.move(partner.move_id) or {}).get("cat") == "Status"):
                    weight *= 0.1  # Helping Hand only makes sense with an attacking partner
            pairs.append((weight, (a0, a1)))
    pairs.sort(key=lambda p: -p[0])
    scenarios, seen = [], set()
    for actions in [first] + [acts for _w, acts in pairs]:
        key = tuple((a.kind, a.move_id, a.target) for a in actions)
        if key in seen or all(a.kind == "pass" for a in actions):
            continue
        seen.add(key)
        notes = ["replacement unknown: damage to it is not computed"] if any(
            a.kind == "switch_unknown" for a in actions) else []
        label = "strongest joint attack" if not scenarios else _plan_label(state, actions)
        scenarios.append(Scenario(f"S{len(scenarios) + 1}", label, actions, notes))
        if len(scenarios) >= limit:
            break
    return scenarios


def _place(unit: Unit, action: Action, partner_action: Action | None) -> tuple[Action | None, Action | None]:
    return (action, partner_action) if unit.slot == 0 else (partner_action, action)


def _biggest_threat(state: TurnState, unit: Unit) -> tuple[str, int] | None:
    """Our active Pokémon that threatens their side most (target for Fake Out, status)."""
    scored = []
    for mine in (state.unit(ME, 0), state.unit(ME, 1)):
        if not mine.alive:
            continue
        values = [v for v, _a in _best_attacks(state, mine)[:1]]
        scored.append((values[0] if values else 0.0, (ME, mine.slot)))
    return max(scored)[1] if scored else None


def _most_threatened(state: TurnState) -> Unit | None:
    worst, threat = None, 0.0
    for theirs in (state.unit(OPP, 0), state.unit(OPP, 1)):
        if not theirs.alive:
            continue
        for mine in (state.unit(ME, 0), state.unit(ME, 1)):
            if not mine.alive:
                continue
            for move_id in mine.mon.moves:
                value = _attack_value(mine.mon, theirs.mon, move_id, state, OPP)
                if value > threat:
                    worst, threat = theirs, value
    return worst


def _opponent_bench(state: TurnState) -> int:
    on_field = sum(1 for s in (0, 1) if state.unit(OPP, s).present)
    return max(0, 4 - on_field - state.fallen[OPP])


# ------------------------------------------------------------------ our candidate pairs

def _option_value(state: TurnState, option: Option, slot: int) -> float:
    if option.kind != "move" or not option.damaging:
        return 0.0
    action = action_from_option(option, slot)
    unit = state.unit(ME, slot)
    if unit.mon is None:
        return 0.0
    if action.target is None:
        return sum(_attack_value(unit.mon, f.mon, action.move_id, state, OPP) for f in state.foes(unit) if f.alive)
    target = state.unit(*action.target)
    if not target.alive or action.target[0] == ME:
        return 0.0
    return _attack_value(unit.mon, target.mon, action.move_id, state, OPP)


_SUPPORT_ORDER = ("fakeout", "followme", "ragepowder", "tailwind", "trickroom", "reflect", "lightscreen",
                  "auroraveil", "spore", "thunderwave", "willowisp", "icywind", "electroweb", "helpinghand", "taunt",
                  "snarl", "partingshot")


def _threat_to(state: TurnState, slot: int) -> float:
    """How hard the opponent can hit our Pokémon in this slot (best single attack)."""
    mine = state.unit(ME, slot)
    if not mine.alive:
        return 0.0
    values = [_attack_value(foe.mon, mine.mon, move_id, state, ME) for foe in state.foes(mine) if foe.alive
              for move_id in ([foe.choice_lock] if foe.choice_lock else foe.mon.moves)]
    return max(values, default=0.0)


def candidate_pairs(state: TurnState, options: dict[int, list[Option]], limit: int = 6) -> list[tuple[str, Option, Option]]:
    """Tactically different pairs to analyse in detail: most pressure, focus
    fire on their most dangerous Pokémon, protect or switch the endangered one,
    support / control, a spread move. Every other legal pair stays on the menu,
    and the model may pick any of them."""
    slots = tuple([o for o in options.get(slot, []) if not o.extra.get("ineffective")] or options.get(slot, [])
                  for slot in (0, 1))
    values = {(slot, o.id): _option_value(state, o, slot) for slot in (0, 1) for o in slots[slot]}

    def best(slot: int, *, target=None, exclude_target=None) -> Option | None:
        pool = [o for o in slots[slot] if o.kind == "move" and o.damaging]
        if target is not None:
            pool = [o for o in pool if o.payload.get("target") == target]
        if exclude_target is not None:
            pool = [o for o in pool if o.payload.get("target") != exclude_target] or pool
        return max(pool, key=lambda o: values[(slot, o.id)], default=None)

    def filler(slot: int) -> Option | None:
        return best(slot) or next((o for o in slots[slot] if o.kind == "move"), None) or \
            (slots[slot][0] if slots[slot] else None)

    def placed(slot: int, option: Option | None) -> tuple[Option | None, Option | None]:
        other = filler(1 - slot)
        return (option, other) if slot == 0 else (other, option)

    threat = {slot: _threat_to(state, slot) for slot in (0, 1)}
    endangered = max((0, 1), key=lambda s: threat[s])
    foes = [u for u in (state.unit(OPP, 0), state.unit(OPP, 1)) if u.alive]
    danger_foe = max(foes, key=lambda u: _best_attacks(state, u)[0][0] if _best_attacks(state, u) else 0.0,
                     default=None)

    found: list[tuple[str, Option | None, Option | None]] = []
    a0, a1 = best(0), best(1)
    if a0 and a1 and a0.payload.get("target") and a0.payload.get("target") == a1.payload.get("target"):
        # one hit already KOs: the weaker attack goes to the other target
        if values[(1, a1.id)] >= 150 and values[(1, a1.id)] >= values[(0, a0.id)]:
            a0 = best(0, exclude_target=a0.payload.get("target"))
        elif values[(0, a0.id)] >= 150:
            a1 = best(1, exclude_target=a1.payload.get("target"))
    found.append(("most damage", a0 or filler(0), a1 or filler(1)))
    if danger_foe is not None:
        target = danger_foe.slot + 1
        f0, f1 = best(0, target=target), best(1, target=target)
        if f0 and f1:
            found.append((f"focus {danger_foe.name}", f0, f1))
    protect = next((o for o in slots[endangered] if o.kind == "move" and o.payload.get("move_id") in PROTECTING), None)
    if protect is not None and threat[endangered] >= 60:
        found.append((f"protect {state.unit(ME, endangered).name}", *placed(endangered, protect)))
    supports = sorted(((slot, o) for slot in (0, 1) for o in slots[slot]
                       if o.kind == "move" and o.payload.get("move_id") in _SUPPORT_ORDER),
                      key=lambda so: _SUPPORT_ORDER.index(so[1].payload["move_id"]))
    if supports:
        slot, option = supports[0]
        found.append((f"support: {_move_name(option.payload['move_id'])}", *placed(slot, option)))
    switches = [o for o in slots[endangered] if o.kind == "switch"]
    if switches and threat[endangered] >= 60:
        found.append((f"switch {state.unit(ME, endangered).name}",
                      *placed(endangered, min(switches, key=lambda o: _switch_risk(state, o)))))
    for slot in (0, 1):
        spread = max((o for o in slots[slot] if o.damaging and o.spread), key=lambda o: values[(slot, o.id)], default=None)
        if spread is not None:
            found.append(("spread", *placed(slot, spread)))
    for slot, option in supports[1:3]:
        found.append((f"support: {_move_name(option.payload['move_id'])}", *placed(slot, option)))
    pairs, seen = [], set()
    for label, first, second in found:
        if first is None or second is None or combo_error(first, second):
            continue
        key = (first.id, second.id)
        if key in seen:
            continue
        seen.add(key)
        pairs.append((label, first, second))
    return pairs[:limit]


def _switch_risk(state: TurnState, option: Option) -> float:
    """Worst damage (avg % of max HP) the incoming Pokémon takes from one foe attack."""
    mon = state.bench.get(species_key(option.payload.get("species")))
    if mon is None:
        return 999.0
    worst = 0.0
    for foe in (state.unit(OPP, 0), state.unit(OPP, 1)):
        if not foe.alive:
            continue
        for move_id in foe.mon.moves:
            data = dex.move(move_id) or {}
            if data.get("cat") not in ("Physical", "Special"):
                continue
            result = damage(foe.mon, mon, move_id, state.field, state.sides[ME],
                            spread=data.get("target") in SPREAD_TARGETS, ext=True)
            if result is not None:
                worst = max(worst, result.avg_pct)
    return worst


# ------------------------------------------------------------------ analysis

@dataclass
class MemberOutcome:
    """One team member's fate in one cell, over the completed samples."""
    member: str  # stable identity, e.g. "me:amoonguss" (see member_id)
    name: str
    side: str
    role: str  # "on the field" | "came in" | "switched out"
    present: int = 0  # samples in which it took part
    fainted: int = 0  # samples in which it fainted this turn
    hp: list[int] = field(default_factory=list)  # % of max HP at the end, survivors only

    @property
    def label(self) -> str:
        return ("your " if self.side == ME else "") + self.name


@dataclass
class Cell:
    """One of our pairs against one opponent scenario. Counts are over the
    COMPLETED samples (the denominator); a cell with zero completed samples is
    unavailable, never "no risk"."""
    pair_id: str
    sid: str
    requested: int
    completed: int
    order: list[str]  # the most common sequence of executed actions
    members: dict[str, MemberOutcome]
    notes: dict[str, int]  # event text -> number of samples
    unresolved: list[str]
    partial: list[str] = field(default_factory=list)  # why the outcome is only partly modelled

    @property
    def samples(self) -> int:
        return self.completed

    @property
    def support(self) -> str:
        if self.completed == 0:
            return "unavailable"
        return "partial" if self.partial or self.completed < self.requested else "supported"

    def faint_rate(self, member: str) -> float | None:
        outcome = self.members.get(member)
        return None if outcome is None or not outcome.present else outcome.fainted / outcome.present

    @property
    def ko(self) -> dict[str, float]:
        """member id -> sampled faint frequency (members that took part)."""
        return {m: o.fainted / o.present for m, o in self.members.items() if o.present}


@dataclass
class Analysis:
    pairs: list[tuple[str, str, Option, Option]]  # (pair id, label, slot 0 option, slot 1 option)
    scenarios: list[Scenario]
    cells: dict[tuple[str, str], Cell]
    seconds: float
    complete: bool
    reason: str = ""
    unresolved: list[str] = field(default_factory=list)
    rollouts: int = 0

    def cell(self, pair_id: str, sid: str) -> Cell | None:
        return self.cells.get((pair_id, sid))


def _label(unit: Unit) -> str:
    return ("your " if unit.side == ME else "") + unit.name


def run_cell(state: TurnState, ours: tuple[Action, Action], scenario: Scenario, samples: int, seed: int,
             pair_id: str, deadline: float | None = None) -> Cell:
    oracle = RandomOracle(seed)
    members: dict[str, MemberOutcome] = {}
    notes: dict[str, int] = {}
    orders: dict[tuple[str, ...], int] = {}
    unresolved: set[str] = set(scenario.assumptions)
    partial: set[str] = set()
    starters = {u.member for u in state.units.values() if u.mon is not None}
    partial.update(turn_partials(state, (*ours, *scenario.actions)))
    completed = 0
    for _index in range(samples):
        if deadline is not None and time.monotonic() > deadline:
            break
        trace = simulate(state, ours, scenario.actions, oracle)
        completed += 1
        orders[tuple(trace.order)] = orders.get(tuple(trace.order), 0) + 1
        unresolved.update(trace.unresolved)
        for event in trace.events:
            if event.kind in ("redirect", "blocked", "fail", "miss", "immune", "skip", "unknown") or \
                    (event.kind == "effect" and ("Focus Sash" in event.text or "flinch" in event.text)):
                notes[event.text] = notes.get(event.text, 0) + 1
            if event.kind == "unknown":
                partial.add(event.text.split(": ", 1)[-1] if "not modelled" in event.text else event.text)
        # Every member that took part: whoever stands on the field at the end (including a switch-in that
        # fainted after entering) and whoever switched out (safe, with its own HP). An unidentified
        # opponent switch-in cannot be scored and makes the cell partial.
        seen = []
        for unit in trace.state.units.values():
            if unit.mon is None:
                if unit.unknown:
                    partial.add("an unidentified opponent switch-in")
                continue
            role = "on the field" if unit.member in starters else "came in"
            seen.append((unit.member, unit.mon, unit.side, role))
        for member, mon in trace.state.left_field.items():
            seen.append((member, mon, member.split(":", 1)[0], "switched out"))
        for member, mon, side, role in seen:
            outcome = members.setdefault(member, MemberOutcome(member, mon.name, side, role))
            outcome.present += 1
            if mon.hp <= 0:
                outcome.fainted += 1
            else:
                outcome.hp.append(round(100 * mon.hp / max(1, mon.max_hp)))
    for outcome in members.values():
        outcome.hp.sort()
    order = list(max(orders.items(), key=lambda kv: kv[1])[0]) if orders else []  # the most common sequence
    return Cell(pair_id, scenario.sid, samples, completed, order, members, notes, sorted(unresolved), sorted(partial))


def analyze(state: TurnState, options: dict[int, list[Option]], *, max_candidates: int = 6, max_scenarios: int = 6,
            samples: int = 32, budget: float = 2.5, seed: int = 7,
            extra_pairs: list[tuple[Option, Option]] | None = None) -> Analysis:
    started = time.monotonic()
    deadline = started + budget
    scenarios = opponent_scenarios(state, max_scenarios)
    chosen = candidate_pairs(state, options, max_candidates)
    for first, second in extra_pairs or []:
        if all((first.id, second.id) != (p[1].id, p[2].id) for p in chosen):
            chosen.append(("your pick", first, second))
    pairs = [(f"P{i + 1}", label, first, second) for i, (label, first, second) in enumerate(chosen)]
    cells: dict[tuple[str, str], Cell] = {}
    complete, reason = True, ""
    for pair_id, _label_text, first, second in pairs:
        ours = (action_from_option(first, 0), action_from_option(second, 1))
        for scenario in scenarios:
            if time.monotonic() > deadline:
                complete, reason = False, f"stopped at the {budget:.1f}s analysis budget"
                break
            cell = run_cell(state, ours, scenario, samples, seed, pair_id, deadline)
            cells[(pair_id, scenario.sid)] = cell
            if cell.completed < cell.requested:
                complete, reason = False, f"stopped at the {budget:.1f}s analysis budget"
                break
        if not complete:
            break
    return Analysis(pairs, scenarios, cells, round(time.monotonic() - started, 3), complete, reason,
                    list(state.unresolved), sum(c.completed for c in cells.values()))


# ------------------------------------------------------------------ text for the model

def _count(k: int, n: int) -> str:
    return f"{k}/{n}"


def cell_text(cell: Cell, state: TurnState) -> str:
    if cell.completed == 0:
        return "NOT ANALYSED (no completed samples)"
    n = cell.completed
    parts = [" > ".join(cell.order) or "no actions"]
    role = {"came in": " (came in)", "switched out": " (switched out)", "on the field": ""}
    they = [f"{o.name}{role[o.role]} {_count(o.fainted, o.present)}" for o in cell.members.values()
            if o.side == OPP and o.fainted]
    you = [f"{o.name}{role[o.role]} {_count(o.fainted, o.present)}" for o in cell.members.values()
           if o.side == ME and o.fainted]
    unseen = " seen" if cell.support == "partial" else ""
    parts.append("they faint: " + (", ".join(they) or f"none{unseen}"))
    parts.append("you faint: " + (", ".join(you) or f"none{unseen}"))
    start = {u.member: round(100 * u.mon.hp / u.mon.max_hp) for u in state.units.values() if u.mon is not None}
    start.update({member_id(ME, m): round(100 * m.hp / m.max_hp) for m in state.bench.values()})
    survivors = []
    for o in cell.members.values():
        if not o.hp or o.role == "switched out":
            continue
        lo, mid, hi = o.hp[len(o.hp) // 10], o.hp[len(o.hp) // 2], o.hp[(len(o.hp) * 9) // 10]
        if abs(mid - start.get(o.member, 100)) < 3 and hi - lo < 8:
            continue  # unchanged
        tail = f" ({lo}-{hi})" if hi - lo >= 8 else ""
        alive = f" in {len(o.hp)}/{o.present} alive" if len(o.hp) < o.present else ""
        survivors.append(f"{o.label}{role[o.role]} {mid}%{tail}{alive}")
    if survivors:
        parts.append("HP if alive (median): " + ", ".join(survivors))
    shown = [f"{text}{'' if count >= n else f' ({count}/{n})'}" for text, count in
             sorted(cell.notes.items(), key=lambda kv: -kv[1])
             if "speed tie" not in text and "fainted first" not in text and "not modelled" not in text][:3]
    if shown:
        parts.append("; ".join(shown))
    if cell.support == "partial":
        why = cell.partial[:2] + ([f"only {n} of {cell.requested} samples"] if n < cell.requested else [])
        parts.append("PARTIAL: " + "; ".join(why))
    return " | ".join(parts)


def evaluate_pair(state: TurnState, first: Option, second: Option, scenarios: list[Scenario], *, samples: int = 32,
                  seed: int = 7, pair_id: str = "YOURS", deadline: float | None = None) -> list[Cell]:
    """Analyse one more pair (e.g. the model's own pick) against the given scenarios."""
    ours = (action_from_option(first, 0), action_from_option(second, 1))
    return [run_cell(state, ours, scenario, samples, seed, pair_id, deadline) for scenario in scenarios]


def pair_lines(pair_id: str, label: str, first: Option, second: Option, cells: list[Cell], state: TurnState) -> list[str]:
    """One line per distinct rendered outcome: plans that READ the same share a line
    ("S1, S2, S5: ..."). The raw cells stay separate in the analysis and the trace."""
    lines = [f"  {pair_id} {first.id}+{second.id} ({label}): {_pair_text(first)}; {_pair_text(second)}"]
    grouped: dict[str, list[str]] = {}
    for cell in cells:
        grouped.setdefault(cell_text(cell, state), []).append(cell.sid)
    lines += [f"    {', '.join(sids)}: {text}" for text, sids in grouped.items()]
    return lines


def our_worst(cells: list[Cell]) -> tuple[float, str]:
    """Highest sampled faint frequency of one of our members across these cells, and the plan."""
    worst, where = 0.0, ""
    for cell in cells:
        for member, outcome in cell.members.items():
            if outcome.side == ME and outcome.present and outcome.fainted / outcome.present > worst:
                worst, where = outcome.fainted / outcome.present, cell.sid
    return worst, where


def robust_pair(analysis: Analysis) -> tuple[Option, Option] | None:
    """For the deterministic fallback only: among pairs analysed against EVERY
    plan with all samples completed (fully supported ones first), the pair whose
    worst plan is best (their faint frequency minus ours). Missing or partial
    cells never count as zero risk. Not shown to the model."""
    candidates = []
    for pair_id, _label, first, second in analysis.pairs:
        if first.extra.get("ineffective") or second.extra.get("ineffective"):
            continue
        cells = [analysis.cell(pair_id, sc.sid) for sc in analysis.scenarios]
        if not cells or any(c is None or c.completed < c.requested or c.completed == 0 for c in cells):
            continue
        scores = []
        for cell in cells:
            theirs = sum(o.fainted / o.present for o in cell.members.values() if o.side == OPP and o.present)
            ours = sum(o.fainted / o.present for o in cell.members.values() if o.side == ME and o.present)
            scores.append(theirs - ours)
        supported = all(c.support == "supported" for c in cells)
        candidates.append(((supported, min(scores), sum(scores) / len(scores)), (first, second)))
    if not candidates:
        return None
    return max(candidates, key=lambda c: c[0])[1]


def analysis_lines(analysis: Analysis, state: TurnState) -> list[str]:
    if not analysis.scenarios or not analysis.pairs:
        return []
    samples = max((c.requested for c in analysis.cells.values()), default=0)
    lines = [f"SCENARIO CHECK (code plays this one turn for {len(analysis.pairs)} of your pairs against "
             f"{len(analysis.scenarios)} opponent plans, {samples} samples each over damage rolls, accuracy, Protect "
             "odds, speed ties, flinches and hit counts; no critical hits; opponent sets from the draft. Counts like "
             "29/32 are how often it happened in the samples, not certainties: 0/32 is not impossible and 32/32 is "
             "not guaranteed. HP is the median for the samples in which that Pokémon is still alive. The plans are "
             "NOT weighted: the opponent's choice is unknown; PARTIAL marks outcomes with effects code does not "
             "model):"]
    lines.append("Opponent plans:")
    for scenario in analysis.scenarios:
        extra = f" [{'; '.join(scenario.assumptions)}]" if scenario.assumptions else ""
        lines.append(f"  {scenario.sid} {scenario.label}: {_with_label(state, scenario.actions)}{extra}")
    lines.append("Your pairs (order = the most common sequence of actions):")
    for pair_id, label, first, second in analysis.pairs:
        cells = [c for c in (analysis.cell(pair_id, s.sid) for s in analysis.scenarios) if c is not None]
        missing = [s.sid for s in analysis.scenarios if analysis.cell(pair_id, s.sid) is None]
        lines += pair_lines(pair_id, label, first, second, cells, state)
        if missing:
            lines.append(f"    {', '.join(missing)}: NOT ANALYSED (time budget)")
    unresolved = sorted({u for c in analysis.cells.values() for u in c.unresolved} | set(analysis.unresolved))
    if unresolved:
        lines.append("Not modelled / unknown: " + "; ".join(unresolved[:6]))
    if not analysis.complete:
        lines.append(f"(Partial analysis: {analysis.reason}.)")
    return lines


def _pair_text(option: Option) -> str:
    return option.text.split(" [", 1)[0].split(" => ", 1)[0]


def cell_record(cell: Cell) -> dict:
    return {"requested": cell.requested, "completed": cell.completed, "support": cell.support, "partial": cell.partial,
            "order": cell.order, "unresolved": cell.unresolved,
            "members": {m: {"name": o.name, "side": o.side, "role": o.role, "present": o.present,
                            "fainted": o.fainted, "hp_survivors": o.hp} for m, o in cell.members.items()},
            "notes": cell.notes}


def summary_for_log(analysis: Analysis) -> dict:
    return {
        "seconds": analysis.seconds, "complete": analysis.complete, "reason": analysis.reason,
        "rollouts": analysis.rollouts,
        "scenarios": [{"sid": s.sid, "label": s.label,
                       "actions": [(a.kind, a.move_id, a.target) for a in s.actions]} for s in analysis.scenarios],
        "pairs": [{"pair": p, "label": label, "slot_0": a.id, "slot_1": b.id} for p, label, a, b in analysis.pairs],
        "cells": {f"{k[0]}/{k[1]}": cell_record(c) for k, c in analysis.cells.items()},
    }
