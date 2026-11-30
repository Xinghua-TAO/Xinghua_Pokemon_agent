"""v3 per-option facts: typed annotations, conditional KOs, priority-aware order.

v2 marked options "WARNING" and told the model never to pick them, and wrote
"guaranteed KO" whenever the damage roll exceeded the target's HP. Both were
too strong: a 33% Protect can still be the best of bad choices, and a KO is
only guaranteed if the attack reaches its target (no Follow Me, no Protect,
no Focus Sash, the attacker survives to move). v3 labels each fact with what
it is:

  INEFFECTIVE     the move does nothing while the stated condition holds
  RISK            legal, but may fail or cost something (the odds are shown)
  STRATEGIC_COST  a trade-off (hits your partner, ends your Trick Room...)
  UNKNOWN         the outcome depends on something code cannot see
  CONDITIONAL     a KO that holds only if the listed conditions hold

Illegal choices never reach the menu (the server's legal actions), so there
is no ILLEGAL label. Removals from the menu are listed (menu_removals) so
every exclusion is auditable.
"""

from __future__ import annotations

from . import dex
from .analysis import BattleFacts, failing_reason
from .calc import PROTECT_MOVES, SPREAD_TARGETS, Mon, Side, best_attack, damage, priority, speed
from .mechanics import REDIRECTION, block_reason, flinch_blocked, prankster_boosted, redirect_ignored
from .options import FIRST_TURN_ONLY, Option
from .scenario import ME, OPP, TurnState


def _name(move_id: str) -> str:
    return (dex.move(move_id) or {}).get("name", move_id)


def ko_share(rolls: list[int], hp_lo: int, hp_hi: int) -> float:
    """Share of (roll, HP) combinations that KO, each roll equally likely and
    HP uniform over its possible range (the opponent's HP is only known as a %)."""
    if hp_hi <= 0:
        return 0.0
    hps = range(max(1, hp_lo), hp_hi + 1)
    total = len(rolls) * len(hps)
    return sum(1 for r in rolls for hp in hps if r >= hp) / total


def _redirector(state: TurnState, attacker: Mon, move_id: str, target_slot: int) -> str | None:
    """An opponent that can pull this single-target move away (Follow Me / Rage Powder)."""
    for unit in (state.unit(OPP, 0), state.unit(OPP, 1)):
        if not unit.alive or unit.slot == target_slot:
            continue
        moves = set(unit.mon.moves) & REDIRECTION
        if unit.choice_lock:
            moves &= {unit.choice_lock}
        for move in sorted(moves):
            if not redirect_ignored(attacker, move_id, move):
                return f"{unit.name} can redirect it ({_name(move)})"
    return None


def _faster_threats(state: TurnState, slot: int, move_id: str) -> list[str]:
    """Opponents that can KO our attacker before this move goes."""
    mine = state.unit(ME, slot)
    if not mine.alive:
        return []
    my_key = (priority(mine.mon, move_id, state.field), speed(mine.mon, state.sides[ME], state.field))
    out = []
    for foe in (state.unit(OPP, 0), state.unit(OPP, 1)):
        if not foe.alive:
            continue
        for their_move in ([foe.choice_lock] if foe.choice_lock else foe.mon.moves):
            data = dex.move(their_move) or {}
            if data.get("cat") not in ("Physical", "Special"):
                continue
            result = damage(foe.mon, mine.mon, their_move, state.field, state.sides[ME],
                            spread=data.get("target") in SPREAD_TARGETS, ext=True)
            if result is None or result.ko_chance < 0.5:
                continue
            their_key = (priority(foe.mon, their_move, state.field), speed(foe.mon, state.sides[OPP], state.field))
            faster = their_key[0] > my_key[0] or (their_key[0] == my_key[0] and (
                their_key[1] < my_key[1] if state.field.trick_room else their_key[1] > my_key[1]))
            if faster:
                out.append(f"{foe.name}'s {_name(their_move)} can KO {mine.name} first "
                           f"({round(result.ko_chance * 100)}% of rolls)")
                break
    return out


def _moves_before(state: TurnState, target, user, move_id: str) -> list[str]:
    """Target's moves that would execute before ``user``'s ``move_id`` this turn."""
    pri = priority(user, move_id, state.field)
    spe = speed(user, state.sides[ME], state.field)
    out = []
    for move in ([target.choice_lock] if target.choice_lock else target.mon.moves):
        their_pri = priority(target.mon, move, state.field)
        their_spe = speed(target.mon, state.sides[target.side], state.field)
        faster = (their_spe < spe) if state.field.trick_room else (their_spe > spe)
        if their_pri > pri or (their_pri == pri and (faster or their_spe == spe)):
            out.append(_name(move) + (" (speed tie)" if their_pri == pri and their_spe == spe else ""))
    return out


def order_text(state: TurnState, slot: int, move_id: str) -> str:
    """Where this move falls in the turn: its priority, who it beats at equal
    priority (Speed, Tailwind, Trick Room), and which opponent moves of higher
    priority would still go first."""
    mine = state.unit(ME, slot)
    if not mine.alive:
        return ""
    pri = priority(mine.mon, move_id, state.field)
    spe = speed(mine.mon, state.sides[ME], state.field)
    tag = f"priority {pri:+d}" + (" (Prankster)" if prankster_boosted(mine.mon, move_id) else "")
    before, after, earlier = [], [], []
    for foe in (state.unit(OPP, 0), state.unit(OPP, 1)):
        if not foe.alive:
            continue
        foe_spe = speed(foe.mon, state.sides[OPP], state.field)
        if foe_spe == spe:
            before.append(f"speed tie with {foe.name}")
        elif (foe_spe < spe) != state.field.trick_room:
            before.append(foe.name)
        else:
            after.append(foe.name)
        for their_move in ([foe.choice_lock] if foe.choice_lock else foe.mon.moves):
            their_pri = priority(foe.mon, their_move, state.field)
            relevant = their_move in REDIRECTION or (their_move == "fakeout" and foe.fresh) or \
                (dex.move(their_move) or {}).get("cat") in ("Physical", "Special") and their_move != "fakeout"
            if their_pri > pri and relevant:
                earlier.append(f"{foe.name}'s {_name(their_move)} ({their_pri:+d})")
    parts = [tag]
    if pri > 0:
        parts.append("goes before every normal-priority move")
    else:
        if before:
            parts.append("at equal priority before " + " and ".join(before))
        if after:
            parts.append("after " + " and ".join(after) + (" (Trick Room)" if state.field.trick_room else ""))
    if earlier:
        parts.append("still after " + ", ".join(earlier[:3]))
    return "; ".join(parts)


def annotate_v3(options: dict[int, list[Option]], facts: BattleFacts, state: TurnState) -> None:
    """Rewrite each option's text with typed, conditional facts; store the
    numbers in option.extra for the fallback and the scenario analysis."""
    for slot, slot_options in options.items():
        unit = state.unit(ME, slot)
        if not unit.alive:
            continue
        attacker = unit.mon
        partner = state.unit(ME, 1 - slot)
        for option in slot_options:
            notes: list[str] = []
            if option.kind == "switch":
                _switch_note(option, state)
                continue
            if option.kind != "move":
                continue
            move_id = option.payload["move_id"]
            data = dex.move(move_id) or {}
            target = option.payload.get("target") or 0
            target_unit = state.unit(OPP, target - 1) if target > 0 else (
                state.unit(ME, -target - 1) if target < 0 else None)
            score = 0.0
            reason = failing_reason(move_id, facts)
            if reason is None and target_unit is not None and target_unit.alive:
                reason = block_reason(attacker, move_id, target_unit.mon, state.partner(target_unit).mon,
                                      state.field, target_is_foe=target > 0)
            if reason:
                option.text += f" => INEFFECTIVE: {reason}"
                option.extra.update(score=-10.0, ineffective=reason)
                continue
            if move_id == "encore" and target_unit is not None and target_unit.alive:
                herb = " (its Mental Herb cures it)" if target_unit.mon.item == "mentalherb" else ""
                if target_unit.encore:
                    notes.append(f"STRATEGIC_COST: {target_unit.name} is already locked into "
                                 f"{_name(target_unit.encore)} by Encore")
                elif target_unit.last_move:
                    notes.append(f"locks {target_unit.name} into {_name(target_unit.last_move)}, this turn too if it "
                                 f"has not moved yet{herb}")
                else:
                    first = _moves_before(state, target_unit, attacker, move_id)
                    if not first:
                        option.text += (f" => INEFFECTIVE: {target_unit.name} has not used a move yet and none of its "
                                        f"moves can go before this Encore")
                        option.extra.update(score=-10.0, ineffective="no move to repeat")
                        continue
                    notes.append(f"RISK: {target_unit.name} has not used a move yet: Encore works only if it moves "
                                 f"first ({', '.join(first)}), then locks it into that move{herb}")
            if move_id == "trickroom" and state.field.trick_room:
                notes.append("STRATEGIC_COST: Trick Room is already up; this ENDS it")
            if move_id in PROTECT_MOVES and unit.protect_streak > 0:
                odds = round(100 / 3 ** unit.protect_streak)
                notes.append(f"RISK: Protect used successfully {unit.protect_streak} turn(s) in a row: works {odds}% "
                             f"now (fails {100 - odds}%)")
                score = -3.0
            accuracy = data.get("acc", 1.0)
            if isinstance(accuracy, (int, float)) and not isinstance(accuracy, bool) and accuracy < 1:
                notes.append(f"RISK: {round(accuracy * 100)}% accurate")
            if move_id == "suckerpunch":
                notes.append("RISK: fails if the target does not attack or moves first")
            if move_id == "fakeout" and target_unit is not None and target_unit.alive:
                blocked = flinch_blocked(target_unit.mon)
                if blocked:
                    notes.append(f"no flinch: {target_unit.name} has {blocked}")
            if target > 0 and target_unit is not None and target_unit.alive:
                redirect = _redirector(state, attacker, move_id, target_unit.slot)
                if redirect and data.get("target") not in SPREAD_TARGETS:
                    notes.append(f"RISK: {redirect}")
            if option.damaging:
                text, score = _damage_text(option, state, slot, move_id, target, target_unit, partner)
                if text:
                    option.text += " => " + text
                if option.extra.get("ineffective"):
                    option.extra["score"] = score
                    continue
                notes += _ko_conditions(option, state, slot, move_id, target_unit)
            order = order_text(state, slot, move_id)
            if order and (option.damaging or data.get("pri") or prankster_boosted(attacker, move_id)
                          or move_id in ("tailwind", "trickroom", "reflect", "lightscreen", "auroraveil")):
                notes.append("order: " + order)
            if target_unit is not None and target > 0 and target_unit.alive and not target_unit.known_set:
                notes.append(f"UNKNOWN: {target_unit.name}'s set is assumed")
            if notes:
                option.text += (" | " if " => " in option.text else " => ") + " | ".join(notes)
            option.extra["score"] = score


def _damage_text(option: Option, state: TurnState, slot: int, move_id: str, target: int, target_unit,
                 partner) -> tuple[str, float]:
    attacker = state.unit(ME, slot).mon
    data = dex.move(move_id) or {}
    if target > 0 and target_unit is not None and target_unit.alive:
        defender = target_unit.mon
        result = damage(attacker, defender, move_id, state.field, state.sides[OPP], ext=True)
        if result is None:
            return "", 0.0
        if result.effectiveness == 0:
            option.extra["ineffective"] = f"{defender.name} is immune"
            return f"INEFFECTIVE: {defender.name} is immune to {_name(move_id)}", -10.0
        lo_hp, hi_hp = target_unit.hp_range
        share = ko_share(result.rolls, lo_hp, hi_hp)
        option.extra["ko"] = {target: share}
        option.extra["dmg"] = {target: (result.lo, result.hi, defender.hp, defender.name)}
        amount = f"{result.pct(result.lo)}-{result.pct(result.hi)}% of max HP" if result.lo != result.hi \
            else f"{result.pct(result.lo)}% of max HP"
        if result.hits > 1:
            amount += f" over {result.hits} hits"
        hp_text = f"{round(100 * hi_hp / defender.max_hp)}% HP" if lo_hp == hi_hp else \
            f"{round(100 * lo_hp / defender.max_hp)}-{round(100 * hi_hp / defender.max_hp)}% HP"
        if share >= 0.999:
            ko = f"enough to KO {defender.name} ({hp_text}) on every roll IF it reaches it"
        elif share > 0:
            ko = f"KOs {defender.name} ({hp_text}) on {round(share * 100)}% of rolls IF it reaches it"
        else:
            ko = "no KO"
        note = f" ({result.note})" if result.note else ""
        score = min(result.avg_pct, 100 * defender.hp / defender.max_hp) + 60 * share
        return f"{amount}: {ko}{note}", score
    if target == 0 and data.get("target") in SPREAD_TARGETS:
        foes = [u for u in (state.unit(OPP, 0), state.unit(OPP, 1)) if u.alive]
        hits_partner = data.get("target") == "allAdjacent" and partner.alive
        n = len(foes) + (1 if hits_partner else 0)
        parts, score = [], 0.0
        for foe in foes:
            result = damage(attacker, foe.mon, move_id, state.field, state.sides[OPP], spread=n > 1, ext=True)
            if result is None:
                continue
            if result.effectiveness == 0:
                parts.append(f"{foe.name} immune")
                continue
            share = ko_share(result.rolls, *foe.hp_range)
            ko = "KO on every roll" if share >= 0.999 else (f"KO {round(share * 100)}%" if share > 0 else "no KO")
            parts.append(f"{foe.name} {result.pct(result.lo)}-{result.pct(result.hi)}% ({ko})")
            score += min(result.avg_pct, 100 * foe.mon.hp / foe.mon.max_hp) + 60 * share
            option.extra.setdefault("dmg", {})[foe.slot + 1] = (result.lo, result.hi, foe.mon.hp, foe.mon.name)
        if hits_partner:
            result = damage(attacker, partner.mon, move_id, state.field, state.sides[ME], spread=n > 1, ext=True)
            if result and result.effectiveness > 0:
                parts.append(f"STRATEGIC_COST: also hits YOUR {partner.name} {result.pct(result.lo)}-"
                             f"{result.pct(result.hi)}% ({round(result.ko_chance * 100)}% KO)")
                score -= result.avg_pct + 100 * result.ko_chance
        return "; ".join(parts), score
    return "", 0.0


def _ko_conditions(option: Option, state: TurnState, slot: int, move_id: str, target_unit) -> list[str]:
    """What must hold for a KO shown above to happen this turn."""
    share = max((option.extra.get("ko") or {}).values(), default=0.0)
    if share <= 0 or target_unit is None or not target_unit.alive:
        return []
    conditions = []
    attacker = state.unit(ME, slot).mon
    redirect = _redirector(state, attacker, move_id, target_unit.slot)
    if redirect:
        who, _, move = redirect.partition(" can redirect it (")
        conditions.append(f"{who} uses {move.rstrip(')')}")
    guards = sorted(set(target_unit.mon.moves) & PROTECT_MOVES)
    if guards:
        odds = round(100 / 3 ** target_unit.protect_streak)
        conditions.append(f"{target_unit.name} Protects ({odds}% to work now)")
    conditions += [t.replace(" can KO", " KOs") for t in _faster_threats(state, slot, move_id)]
    if target_unit.mon.item == "focussash" and target_unit.mon.hp >= target_unit.mon.max_hp:
        conditions.append(f"{target_unit.name}'s Focus Sash (already in the numbers)")
    if not conditions:
        return []
    return ["CONDITIONAL: no KO if " + "; or ".join(conditions)]


def _switch_note(option: Option, state: TurnState) -> None:
    from .cards import species_key
    mon = state.bench.get(species_key(option.payload.get("species")))
    if mon is None:
        return
    worst = []
    for foe in (state.unit(OPP, 0), state.unit(OPP, 1)):
        if not foe.alive:
            continue
        best = best_attack(foe.mon, mon, state.field, state.sides[ME])
        if best:
            move_id, result = best
            worst.append(f"{foe.name} {_name(move_id)} {result.pct(result.lo)}-{result.pct(result.hi)}%")
    if worst:
        option.text += " => switch-in takes: " + "; ".join(worst)


def menu_removals(slots: dict, fresh: list[bool]) -> list[str]:
    """Legal choices options.build_slot_options left off the menu, with why."""
    out = []
    for n, slot in slots.items():
        name = ((slot or {}).get("active") or {}).get("name") or f"slot {n}"
        moves = [o for o in (slot or {}).get("options") or [] if isinstance(o, dict) and o.get("type") == "move"]
        gone = sorted({o.get("move_id") for o in moves if o.get("move_id") in FIRST_TURN_ONLY and not fresh[n]})
        if gone and any(o.get("move_id") not in FIRST_TURN_ONLY for o in moves):
            out.append(f"{name}: {', '.join(_name(m) for m in gone)} (fails after the first turn on the field)")
        ally_attacks = sorted({o.get("move_id") for o in moves
                               if any(isinstance(t, int) and t < 0 for t in o.get("targets") or [])
                               and any(isinstance(t, int) and t > 0 for t in o.get("targets") or [])
                               and o.get("move_id") not in ("pollenpuff", "helpinghand")})
        if ally_attacks:
            out.append(f"{name}: aiming {', '.join(_name(m) for m in ally_attacks)} at your partner "
                       "(no card in this pool gains from it)")
    return out


def speed_lines(state: TurnState) -> list[str]:
    entries = []
    for unit in state.units.values():
        if unit.alive:
            entries.append((speed(unit.mon, state.sides[unit.side], state.field),
                            ("YOUR " if unit.side == ME else "OPP ") + unit.name))
    entries.sort(key=lambda e: e[0], reverse=not state.field.trick_room)
    room = " TRICK ROOM: slowest first." if state.field.trick_room else ""
    lines = ["SPEED (decides order only between moves of EQUAL priority):" + room + " "
             + " > ".join(f"{name} ({value})" for value, name in entries)]
    special = []
    for unit in state.units.values():
        if not unit.alive:
            continue
        who = ("YOUR " if unit.side == ME else "OPP ") + unit.name
        moves = [unit.choice_lock] if unit.choice_lock else unit.mon.moves
        if unit.side == ME:
            moves = unit.mon.moves
        pri = sorted({(priority(unit.mon, m, state.field), _name(m)) for m in moves
                      if priority(unit.mon, m, state.field) != 0}, reverse=True)
        if pri:
            special.append(f"{who}: " + ", ".join(f"{name} {p:+d}" for p, name in pri))
    if special:
        lines.append("PRIORITY MOVES (positive ones go before all normal moves whatever the Speed; negative ones "
                     "go last): " + "; ".join(special))
    return lines


def threat_lines_v3(state: TurnState) -> list[str]:
    """Each opponent's best attack on each of ours: damage now, when it lands
    relative to our Pokémon's own moves, and what a screen set first changes."""
    lines = []
    for foe in (state.unit(OPP, 0), state.unit(OPP, 1)):
        if not foe.alive:
            continue
        pieces = []
        for mine in (state.unit(ME, 0), state.unit(ME, 1)):
            if not mine.alive:
                continue
            best = best_attack(foe.mon, mine.mon, state.field, state.sides[ME],
                               move_ids=[foe.choice_lock] if foe.choice_lock else None)
            if not best:
                continue
            move_id, result = best
            name = _name(move_id)
            text = f"{name} -> YOUR {mine.name} {result.text().replace('guaranteed KO', 'KO on every roll')}"
            their_key = (priority(foe.mon, move_id, state.field), speed(foe.mon, state.sides[OPP], state.field))
            mine_spe = speed(mine.mon, state.sides[ME], state.field)
            if their_key[0] > 0:
                text += f"; priority {their_key[0]:+d}: before {mine.name}'s normal moves"
            elif their_key[1] == mine_spe:
                text += f"; speed tie with {mine.name}'s normal moves"
            else:
                first = (their_key[1] > mine_spe) != state.field.trick_room
                text += f"; {'before' if first else 'after'} {mine.name}'s normal-priority moves"
            quick = sorted({_name(m) for m in mine.mon.moves if priority(mine.mon, m, state.field) > their_key[0]})
            if quick:
                text += f" (first: its {', '.join(quick)})"
            screen = _screened(foe.mon, mine, move_id, state)
            if screen:
                text += f"; {screen}"
            if result.ko_chance >= 0.5 and their_key[0] >= 0:
                text = "DANGER: " + text
            pieces.append(text)
        extras = []
        if "fakeout" in foe.mon.moves and foe.fresh:
            extras.append("can still Fake Out")
        if foe.protect_streak:
            extras.append(f"Protected last turn: its next Protect works {round(100 / 3 ** foe.protect_streak)}%")
        if foe.choice_lock:
            extras.append(f"locked into {_name(foe.choice_lock)} (Choice item)")
        if foe.encore:
            ends = f", started turn {foe.encore_since}: lasts 3 turns" if foe.encore_since is not None else ""
            extras.append(f"locked into {_name(foe.encore)} by Encore{ends}")
        redirect = sorted(set(foe.mon.moves) & REDIRECTION)
        if redirect:
            extras.append(f"can redirect single-target moves ({', '.join(_name(m) for m in redirect)})")
        set_note = "" if foe.known_set else " (set assumed)"
        lines.append(f"  {foe.name}{set_note}: " + ("; ".join(pieces) or "no damaging moves")
                     + (f" [{'; '.join(extras)}]" if extras else ""))
    return lines


def _screened(attacker: Mon, mine, move_id: str, state: TurnState) -> str:
    """If our side can put up the matching screen before this hit lands, the damage then."""
    data = dex.move(move_id) or {}
    screen = "reflect" if data.get("cat") == "Physical" else "lightscreen"
    side = state.sides[ME]
    if getattr(side, "reflect" if screen == "reflect" else "light_screen") or side.aurora_veil:
        return ""
    their_key = (priority(attacker, move_id, state.field), speed(attacker, state.sides[OPP], state.field))
    for unit in (state.unit(ME, 0), state.unit(ME, 1)):
        if not unit.alive or screen not in unit.mon.moves:
            continue
        pri = priority(unit.mon, screen, state.field)
        spe = speed(unit.mon, state.sides[ME], state.field)
        if pri > their_key[0] or (pri == their_key[0] and (spe > their_key[1]) != state.field.trick_room):
            screened = Side(reflect=screen == "reflect", light_screen=screen == "lightscreen",
                            tailwind=side.tailwind)
            result = damage(attacker, mine.mon, move_id, state.field, screened,
                            spread=data.get("target") in SPREAD_TARGETS, ext=True)
            if result:
                return (f"if YOUR {unit.name} sets {_name(screen)} first: "
                        f"{result.text().replace('guaranteed KO', 'KO on every roll')}")
    return ""
