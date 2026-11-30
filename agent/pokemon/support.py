"""What the one-turn simulator supports, for every move, item and ability in the card pool.

  supported  modelled for this turn (minor chance side effects such as a 10%
             burn may be ignored; they are listed in MINOR_IGNORED)
  partial    the main effect is modelled, but something that can change this
             turn's outcome is not (named in the note); scenario cells where it
             matters are marked PARTIAL
  none       no effect within one turn that matters here

tests/test_pokemon_v3.py checks that every card in data/card_catalog.json is
classified, so a new card in the pool cannot slip through unclassified.
"""

from __future__ import annotations

from .cards import species_key

MOVES_PARTIAL = {
    "uturn": "the user's switch-out after hitting", "partingshot": "the user's switch-out",
    "encore": "the lock on later turns (this turn is modelled)", "yawn": "sleep at the end of next turn",
    "wish": "the heal next turn", "leechseed": "the drain at the end of the turn", "spikes": "damage on later entries",
    "haze": "stat resets", "glaiverush": "double damage taken next turn", "toxic": "rising poison damage",
    "hurricane": "its 30% confusion",
}
MOVES_SUPPORTED_STATUS = {
    "protect", "followme", "ragepowder", "helpinghand", "tailwind", "trickroom", "reflect", "lightscreen",
    "auroraveil", "taunt", "spore", "thunderwave", "willowisp", "nastyplot", "calmmind", "recover",
}
# Chance side effects the simulator ignores (small, mostly matter after this turn). Status side
# effects (burn, paralysis, poison, freeze) ARE modelled (mechanics.SECONDARY_STATUS): a burn from
# Flare Blitz halved Dondozo's Wave Crash later in the same turn in game ac9817ea.
MINOR_IGNORED = {
    "psychic": "10% Sp. Def drop", "shadowball": "20% Sp. Def drop",
    "flashcannon": "10% Sp. Def drop", "liquidation": "20% Def drop", "waterfall": "20% flinch",
    "mysticalfire": "", "makeitrain": "", "earthquake": "", "highhorsepower": "", "darkpulse": "",
}
ITEMS_PARTIAL = {"electricseed": "its Defense boost in Electric Terrain"}
ITEMS_SUPPORTED = {
    "rockyhelmet", "safetygoggles", "leftovers", "lifeorb", "loadeddice", "choicespecs", "choicescarf",
    "focussash", "sitrusberry", "boosterenergy", "airballoon", "lightclay", "assaultvest", "blackglasses",
    "chestoberry", "eviolite", "mentalherb", "lumberry", "covertcloak", "aguavberry", "wikiberry", "sharpbeak",
    "charcoal", "blacksludge", "chopleberry", "flameorb", "mysticwater", "damprock",
}
ABILITIES_PARTIAL = {
    "magicbounce": "the reflected move's effect on its user", "unburden": "the Speed doubling after its item is used",
    "download": "its stat boost on entry", "thermalexchange": "its Attack boost when hit by Fire",
    "regenerator": "the heal on switch-out (after this turn)",
}
ABILITIES_SUPPORTED = {
    "intimidate", "stamina", "adaptability", "beadsofruin", "swordofruin", "tabletsofruin", "vesselofruin",
    "levitate", "unaware", "multiscale", "armortail", "protosynthesis", "quarkdrive", "roughskin", "goodasgold",
    "prankster", "psychicsurge", "grassysurge", "drizzle", "drought", "sandstream", "supremeoverlord",
    "innerfocus", "competitive", "defiant", "pixilate", "galewings", "guts", "unseenfist",
}


def classify_move(move_id: str, category: str) -> tuple[str, str]:
    move_id = species_key(move_id)
    if move_id in MOVES_PARTIAL:
        return "partial", MOVES_PARTIAL[move_id]
    if category in ("Physical", "Special"):
        return "supported", MINOR_IGNORED.get(move_id, "")
    if move_id in MOVES_SUPPORTED_STATUS:
        return "supported", ""
    return "unsupported", "no effect modelled"


def classify_item(item: str) -> tuple[str, str]:
    item = species_key(item)
    if item in ITEMS_PARTIAL:
        return "partial", ITEMS_PARTIAL[item]
    return ("supported", "") if item in ITEMS_SUPPORTED else ("unsupported", "not modelled")


def classify_ability(ability: str) -> tuple[str, str]:
    ability = species_key(ability)
    if ability in ABILITIES_PARTIAL:
        return "partial", ABILITIES_PARTIAL[ability]
    return ("supported", "") if ability in ABILITIES_SUPPORTED else ("unsupported", "not modelled")


def matrix(catalog: dict) -> list[dict]:
    """One row per card part: what it is, its support level and the note."""
    from . import dex
    rows = []
    for card in sorted(catalog.values(), key=lambda c: c.get("species", "")):
        for move in card.get("moves") or []:
            level, note = classify_move(move, (dex.move(species_key(move)) or {}).get("cat", ""))
            rows.append({"card": card["species"], "kind": "move", "name": move, "support": level, "note": note})
        level, note = classify_item(card.get("item", ""))
        rows.append({"card": card["species"], "kind": "item", "name": card.get("item"), "support": level, "note": note})
        level, note = classify_ability(card.get("ability", ""))
        rows.append({"card": card["species"], "kind": "ability", "name": card.get("ability"), "support": level,
                     "note": note})
    return rows


def turn_partials(state, actions) -> list[str]:
    """Unmodelled things that can change THIS turn's outcome for these actions and Pokémon."""
    out = []
    for action in actions:
        if action.kind == "move" and action.move_id in ("uturn", "partingshot"):
            unit = state.unit(action.side, action.slot)
            out.append(f"{unit.name}'s {MOVES_PARTIAL[action.move_id]}")
        if action.kind == "move" and action.move_id in ("thunderwave", "spore", "willowisp", "taunt", "encore",
                                                        "partingshot", "toxic", "yawn") and action.target:
            target = state.unit(*action.target)
            if target.mon is not None and target.mon.ability == "magicbounce":
                out.append(f"{target.name}'s {ABILITIES_PARTIAL['magicbounce']}")
    for unit in state.units.values():
        if unit.mon is None:
            continue
        if unit.mon.ability in ("unburden", "thermalexchange"):
            out.append(f"{unit.name}'s {ABILITIES_PARTIAL[unit.mon.ability]}")
    for action in actions:
        if action.kind == "switch":
            incoming = (state.bench if action.side == "me" else state.opp_bench).get(action.species)
            if incoming is not None and incoming.ability == "download":
                out.append(f"{incoming.name}'s {ABILITIES_PARTIAL['download']}")
    return sorted(set(out))
