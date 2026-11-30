"""v3: a short game plan written by the model and carried across phases,
plus the extra draft and Team Preview context the plan is built from.

The plan is the model's own revisable intention, kept apart from observed
facts. The draft writes a provisional plan (a primary plan, an alternative
and the gaps still open). Team Preview turns it into a matchup plan: win
condition, key threats, which Pokémon to preserve and why, the opening,
what would change the plan, and a fallback. Each battle turn sees the plan
and may keep it or revise it; every version is kept in the trace with the
phase and turn that wrote it.
"""

from __future__ import annotations

from .analysis import SPEED_CONTROL, card_mon, card_roles
from .calc import Field, Side, speed
from .cards import species_key

_TEXT = {"type": "string"}

DRAFT_PLAN_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"primary_plan": _TEXT, "alternative_plan": _TEXT, "gaps": _TEXT},
    "required": ["primary_plan", "alternative_plan", "gaps"],
}
GAME_PLAN_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "primary_win_condition": _TEXT,
        "key_opponent_threats": _TEXT,
        "preserve": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "properties": {"pokemon": _TEXT, "reason": _TEXT}, "required": ["pokemon", "reason"]}},
        "opening_plan": _TEXT,
        "change_conditions": _TEXT,
        "fallback_plan": _TEXT,
    },
    "required": ["primary_win_condition", "key_opponent_threats", "preserve", "opening_plan", "change_conditions",
                 "fallback_plan"],
}
PLAN_UPDATE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"status": {"type": "string", "enum": ["keep", "revise"]}, "current_plan": _TEXT,
                   "reason": _TEXT},
    "required": ["status", "current_plan", "reason"],
}
DECISION_SUMMARY_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"main_benefit": _TEXT, "principal_risk": _TEXT, "assumptions": _TEXT},
    "required": ["main_benefit", "principal_risk", "assumptions"],
}


def draft_plan_lines(plan: dict | None) -> list[str]:
    if not plan:
        return []
    return ["YOUR DRAFT PLAN SO FAR (written by you at your last pick; revise it if the pool or their picks changed "
            "what is possible):",
            f"  primary: {plan.get('primary_plan', '')}",
            f"  alternative: {plan.get('alternative_plan', '')}",
            f"  gaps: {plan.get('gaps', '')}"]


def game_plan_lines(plan: dict | None, revisions: list[dict] | None = None) -> list[str]:
    if not plan:
        return []
    preserve = "; ".join(f"{p.get('pokemon')} ({p.get('reason')})" for p in plan.get("preserve") or []) or "none"
    lines = ["YOUR GAME PLAN (your own intention from Team Preview, not a fact; keep it or revise it when the "
             "evidence changes):",
             f"  win condition: {plan.get('primary_win_condition', '')}",
             f"  key threats: {plan.get('key_opponent_threats', '')}",
             f"  preserve: {preserve}",
             f"  plan: {plan.get('current_plan') or plan.get('opening_plan', '')}",
             f"  change it if: {plan.get('change_conditions', '')}",
             f"  fallback: {plan.get('fallback_plan', '')}"]
    if revisions:
        last = revisions[-1]
        lines.append(f"  (last revised on turn {last.get('turn')}: {last.get('reason', '')})")
    return lines


# ------------------------------------------------------------------ draft context

_ROLE_KEYS = (("Tailwind", {"tailwind"}), ("Trick Room", {"trickroom"}), ("Fake Out", {"fakeout"}),
              ("redirection", {"followme", "ragepowder"}), ("other speed control", SPEED_CONTROL - {"tailwind", "trickroom"}))


def _moves(card: dict) -> set[str]:
    return {species_key(m) for m in card.get("moves") or []}


def draft_context_lines(obs: dict, me: str, legal_ids: list[str], book, pick_order: list[str]) -> list[str]:
    """Pool role scarcity, item feasibility, picks left and Speed in context."""
    available = {c["card_id"]: c for c in obs.get("available_cards") or [] if isinstance(c, dict) and c.get("card_id")}
    rosters = obs.get("rosters") or {}

    def card_of(entry: dict) -> dict | None:
        return book.by_id(entry.get("card_id", "")) or book.by_species(entry.get("species"))

    mine = [c for c in (card_of(e) for e in rosters.get(me) or []) if c]
    theirs = [c for c in (card_of(e) for e in next((v for k, v in rosters.items() if k != me), [])) if c]
    my_letter = "A" if obs.get("first_drafter") == me else "B"
    pick_number = int(obs.get("pick_number") or (len(mine) + len(theirs) + 1))
    left = pick_order[pick_number - 1:]
    my_left = sum(1 for letter in left if letter == my_letter)
    their_left = len(left) - my_left
    lines = [f"PICKS LEFT (incl. this one): you {my_left}, opponent {their_left}."]

    role_counts = []
    for role, moves in _ROLE_KEYS:
        legal = [available[c]["species"] for c in legal_ids if c in available and _moves(available[c]) & moves]
        blocked = [c["species"] for cid, c in available.items() if cid not in legal_ids and _moves(c) & moves]
        have = [c["species"] for c in mine if _moves(c) & moves]
        role_counts.append(f"{role}: you have {', '.join(have) or 'none'}; pool {len(legal)} legal"
                           + (f" ({', '.join(legal)})" if legal else "") + (f", {len(blocked)} blocked" if blocked else ""))
    intimidate = [available[c]["species"] for c in legal_ids if c in available
                  and species_key(available[c].get("ability")) == "intimidate"]
    role_counts.append(f"Intimidate: pool {len(intimidate)} legal" + (f" ({', '.join(intimidate)})" if intimidate else ""))
    lines.append("ROLES STILL IN THE POOL (scarce roles are worth taking before the opponent does):")
    lines += [f"  {text}" for text in role_counts]

    my_items = {species_key(c.get("item")) for c in mine}
    need = 6 - len(mine) - 1
    risky = []
    for cid in legal_ids:
        card = available.get(cid)
        if not card:
            continue
        items = my_items | {species_key(card.get("item"))}
        usable = {species_key(c.get("item")) for other, c in available.items()
                  if other != cid and species_key(c.get("item")) not in items}
        if len(usable) < need:
            risky.append(f"{card['species']} (then only {len(usable)} distinct usable items for {need} slots)")
    if need > 0:
        lines.append("ITEM CLAUSE CHECK: " + ("every legal pick still leaves enough distinct items" if not risky
                                              else "RISK, may leave too few usable items: " + "; ".join(risky)))

    if theirs:
        lines.append("SPEED IN CONTEXT (each legal card vs the opponent's picks; neutral field, Choice Scarf and "
                     "Booster Energy included):")
        their_speed = [(c["species"], speed(m, Side(), Field())) for c, m in ((c, card_mon(c)) for c in theirs) if m]
        for cid in legal_ids:
            card = available.get(cid)
            mon = card_mon(card) if card else None
            if not mon:
                continue
            own = speed(mon, Side(), Field())
            slower = [f"{name} {value}" for name, value in their_speed if value > own]
            ties = [name for name, value in their_speed if value == own]
            text = f"  {card['species']} {own}: faster than {len(their_speed) - len(slower) - len(ties)}/{len(their_speed)}"
            if slower:
                text += f"; slower than {', '.join(slower)}"
            if ties:
                text += f"; ties {', '.join(ties)}"
            tail = []
            if slower and all(2 * own > value for _name, value in their_speed):
                tail.append("outspeeds all of them under your Tailwind")
            if slower and len(slower) == len(their_speed):
                tail.append("moves first under Trick Room against all of them")
            lines.append(text + (f" ({'; '.join(tail)})" if tail else ""))
    return lines


# ------------------------------------------------------------------ team preview context

def preview_context_lines(obs: dict, book) -> list[str]:
    def roles(entries) -> list[str]:
        out = []
        for entry in entries or []:
            card = book.by_species(entry.get("species"))
            if not card:
                continue
            found = card_roles(card)
            ability = species_key(card.get("ability"))
            extra = []
            if ability in ("drizzle", "drought", "sandstream", "snowwarning", "grassysurge", "psychicsurge",
                           "electricsurge", "mistysurge"):
                extra.append(f"sets {card.get('ability')} on entry")
            if ability == "prankster":
                extra.append("Prankster (+1 status moves; they fail on Dark types)")
            if ability == "armortail":
                extra.append("Armor Tail (blocks priority moves on its side)")
            text = ", ".join(found + extra)
            if text:
                out.append(f"    {card['species']}: {text}")
        return out

    lines = ["ROLES (from the exact sets):", "  yours:"] + (roles(obs.get("your_roster")) or ["    none"])
    lines += ["  theirs:"] + (roles(obs.get("opponent_roster")) or ["    none"])
    return lines
