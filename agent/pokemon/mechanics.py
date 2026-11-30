"""Battle rules beyond the damage formula, for the v3 analysis.

calc.py answers "how much damage does this hit do"; this module answers
"does the action do anything at all, to whom, and with which side effects".
Each rule follows Pokémon Showdown's data/moves.ts, abilities.ts, items.ts
and conditions.ts (gen 9), limited to what the cards in this format's pool
can do (agent/pokemon/data/card_catalog.json). What is not modelled is
listed in UNMODELED and reported as such, never silently assumed away.
"""

from __future__ import annotations

from . import dex
from .calc import Field, Mon, priority

# --- status moves: what they inflict, and who is immune -----------------------------
STATUS_MOVES = {"thunderwave": "par", "glare": "par", "stunspore": "par", "spore": "slp", "sleeppowder": "slp",
                "hypnosis": "slp", "willowisp": "brn", "toxic": "tox", "poisonpowder": "psn"}
POWDER = frozenset({"spore", "sleeppowder", "stunspore", "poisonpowder", "ragepowder", "powder"})
# Status moves Magic Bounce sends back (Showdown flag "reflectable"), within this pool.
REFLECTABLE = frozenset({"thunderwave", "spore", "willowisp", "toxic", "yawn", "taunt", "encore", "partingshot",
                         "leechseed", "spikes", "glare", "sleeppowder", "stunspore", "haze"}) - {"haze"}
REDIRECTION = frozenset({"followme", "ragepowder"})
PROTECTING = frozenset({"protect", "detect", "spikyshield", "kingsshield", "banefulbunker", "silktrap",
                        "burningbulwark", "obstruct"})
SCREENS = {"reflect": "reflect", "lightscreen": "light_screen", "auroraveil": "aurora_veil"}
PRIORITY_BLOCKERS = {"armortail": "Armor Tail", "queenlymajesty": "Queenly Majesty",
                     "dazzling": "Dazzling"}  # block priority moves aimed at their side

# --- guaranteed or chance side effects of damaging moves (gen 9) ---------------------
# target stat changes after a hit: (chance %, {stat: stages})
TARGET_DROPS = {
    "icywind": (100, {"spe": -1}), "electroweb": (100, {"spe": -1}), "bleakwindstorm": (30, {"spe": -1}),
    "snarl": (100, {"spa": -1}), "spiritbreak": (100, {"spa": -1}), "mysticalfire": (100, {"spa": -1}),
    "moonblast": (30, {"spa": -1}), "strugglebug": (100, {"spa": -1}), "breakingswipe": (100, {"atk": -1}),
    "lunge": (100, {"atk": -1}), "rocktomb": (100, {"spe": -1}), "bulldoze": (100, {"spe": -1}),
}
# user stat changes after it attacks
SELF_BOOSTS = {
    "closecombat": {"def": -1, "spd": -1}, "headlongrush": {"def": -1, "spd": -1},
    "dracometeor": {"spa": -2}, "overheat": {"spa": -2}, "makeitrain": {"spa": -1},
    "scaleshot": {"def": -1, "spe": 1}, "leafstorm": {"spa": -2}, "superpower": {"atk": -1, "def": -1},
}
# Chance to inflict a status after a hit: (chance %, status or a choice of statuses).
SECONDARY_STATUS = {
    "flareblitz": (10, "brn"), "heatwave": (10, "brn"), "scald": (30, "brn"), "sludgebomb": (30, "psn"),
    "poisonjab": (30, "psn"), "thunderbolt": (10, "par"), "icebeam": (10, "frz"), "freezedry": (10, "frz"),
    "direclaw": (50, ("psn", "par", "slp")), "triattack": (20, ("brn", "par", "frz")), "nuzzle": (100, "par"),
}
FLINCH = {"fakeout": 100, "rockslide": 30, "iciclecrash": 30, "ironhead": 30, "airslash": 30, "headbutt": 30,
          "darkpulse": 20, "zenheadbutt": 20, "upperhand": 100}
RECOIL = {"flareblitz": 0.33, "wavecrash": 0.33, "bravebird": 0.33, "woodhammer": 0.33, "doubleedge": 0.33,
          "wildcharge": 0.25, "headsmash": 0.5, "takedown": 0.25}
DRAIN = {"drainpunch": 0.5, "gigadrain": 0.5, "hornleech": 0.5, "leechlife": 0.5, "paraboliccharge": 0.5}
# Status moves that change stats: (target: "self" | "foe" | "foes", {stat: stages})
STAT_MOVES = {"nastyplot": ("self", {"spa": 2}), "calmmind": ("self", {"spa": 1, "spd": 1}),
              "swordsdance": ("self", {"atk": 2}), "dragondance": ("self", {"atk": 1, "spe": 1}),
              "bulkup": ("self", {"atk": 1, "def": 1}), "partingshot": ("foe", {"atk": -1, "spa": -1}),
              "scaryface": ("foe", {"spe": -2})}
HEALING = {"recover": 0.5, "roost": 0.5, "slackoff": 0.5, "softboiled": 0.5}

# Abilities that stop Intimidate (gen 8+) and abilities that answer stat drops.
INTIMIDATE_IMMUNE = frozenset({"innerfocus", "oblivious", "owntempo", "scrappy", "clearbody", "whitesmoke",
                               "fullmetalbody", "hypercutter", "mirrorarmor", "guarddog"})
STAT_DROP_IMMUNE = frozenset({"clearbody", "whitesmoke", "fullmetalbody"})

# Pool moves whose extra effects the one-turn analysis does not model.
UNMODELED = {
    "encore": "Encore's lock on later turns", "yawn": "Yawn's sleep next turn", "uturn": "U-turn's switch-out",
    "partingshot": "Parting Shot's switch-out", "spikes": "Spikes damage on later switch-ins",
    "leechseed": "Leech Seed drain", "wish": "Wish's heal next turn", "haze": "Haze",
    "glaiverush": "Glaive Rush's double damage taken next turn", "toxic": "Toxic damage",
}


def move_data(move_id: str) -> dict:
    return dex.move(move_id) or {}


def is_status(move_id: str) -> bool:
    return move_data(move_id).get("cat") == "Status"


def grounded(mon: Mon, fld: Field | None = None) -> bool:
    return mon.grounded


def prankster_boosted(user: Mon, move_id: str) -> bool:
    return user.ability == "prankster" and is_status(move_id)


def has_type(mon: Mon, type_name: str) -> bool:
    return type_name.upper() in mon.types


def powder_immune(mon: Mon) -> bool:
    return has_type(mon, "GRASS") or mon.ability == "overcoat" or mon.item == "safetygoggles"


def status_immunity(move_id: str, target: Mon, fld: Field, *, from_foe: bool = True) -> str | None:
    """Why a status-inflicting move (Thunder Wave, Spore, Will-O-Wisp...) does
    nothing to ``target`` right now, or None."""
    status = STATUS_MOVES.get(move_id)
    if not status:
        return None
    if target.status and target.status not in ("", "fnt"):
        return f"{target.name} already has a status ({target.status})"
    if move_id in POWDER and powder_immune(target):
        why = "Grass type" if has_type(target, "GRASS") else ("Safety Goggles" if target.item == "safetygoggles"
                                                              else "Overcoat")
        return f"{target.name} ignores powder moves ({why})"
    if move_id == "thunderwave" and (has_type(target, "GROUND") or (target.ability in ("voltabsorb", "lightningrod",
                                                                                         "motordrive"))):
        return f"{target.name} is immune to Thunder Wave (Ground type)" if has_type(target, "GROUND") else \
            f"{target.name} absorbs Electric moves"
    if status == "par" and (has_type(target, "ELECTRIC") or target.ability == "limber"):
        return f"{target.name} cannot be paralyzed"
    if status == "brn" and (has_type(target, "FIRE") or target.ability in ("waterveil", "waterbubble",
                                                                            "thermalexchange")):
        return f"{target.name} cannot be burned"
    if status in ("psn", "tox") and (has_type(target, "POISON") or has_type(target, "STEEL")
                                     or target.ability == "immunity"):
        return f"{target.name} cannot be poisoned"
    if status == "slp" and target.ability in ("insomnia", "vitalspirit", "sweetveil"):
        return f"{target.name} cannot fall asleep"
    if grounded(target) and fld.terrain == "misty":
        return f"Misty Terrain protects grounded {target.name} from status"
    if status == "slp" and grounded(target) and fld.terrain == "electric":
        return f"Electric Terrain keeps grounded {target.name} awake"
    return None


def block_reason(user: Mon, move_id: str, target: Mon, target_ally: Mon | None, fld: Field, *,
                 target_is_foe: bool = True) -> str | None:
    """Why a move aimed at ``target`` fails before it does anything (priority
    blocks, Prankster vs Dark, Good as Gold, immunities of status moves), or None.
    Damage immunities (type, Levitate...) are reported by calc.damage."""
    data = move_data(move_id)
    pri = priority(user, move_id, fld)
    if target_is_foe and pri > 0:
        if fld.terrain == "psychic" and grounded(target):
            return f"Psychic Terrain blocks priority moves (this one is {pri:+d}) against grounded {target.name}"
        for mon in (target, target_ally):
            if mon is not None and mon.hp > 0 and mon.ability in PRIORITY_BLOCKERS:
                return f"{mon.name}'s {PRIORITY_BLOCKERS[mon.ability]} blocks priority moves (this one is {pri:+d})"
    if data.get("cat") != "Status":
        return None
    if target_is_foe and prankster_boosted(user, move_id) and has_type(target, "DARK"):
        return f"Prankster status moves fail against Dark types ({target.name})"
    if target.ability == "goodasgold" and target is not user:  # from allies too (e.g. Helping Hand)
        return f"{target.name}'s Good as Gold blocks status moves"
    if target_is_foe and target.ability == "magicbounce" and move_id in REFLECTABLE:
        return f"{target.name}'s Magic Bounce reflects it back at you"
    if move_id == "leechseed" and has_type(target, "GRASS"):
        return f"{target.name} (Grass) cannot be seeded"
    if move_id in ("taunt", "encore") and target.ability == "aromaveil":
        return f"{target.name}'s Aroma Veil blocks {data.get('name', move_id)}"
    if move_id == "taunt" and target.ability == "oblivious":
        return f"{target.name}'s Oblivious blocks Taunt"
    return status_immunity(move_id, target, fld, from_foe=target_is_foe)


def secondary_status_immune(status: str, target: Mon, fld: Field) -> bool:
    """A status from a move's side effect does not stick (type, ability, terrain, existing status)."""
    if target.status and target.status not in ("", "fnt"):
        return True
    if status == "brn":
        return has_type(target, "FIRE") or target.ability in ("waterveil", "waterbubble", "thermalexchange")
    if status == "par":
        return has_type(target, "ELECTRIC") or target.ability == "limber"
    if status in ("psn", "tox"):
        return has_type(target, "POISON") or has_type(target, "STEEL") or target.ability == "immunity"
    if status == "frz":
        return has_type(target, "ICE") or fld.weather == "sun"
    if status == "slp" and target.ability in ("insomnia", "vitalspirit", "sweetveil"):
        return True
    return grounded(target) and fld.terrain == "misty"


def flinch_blocked(target: Mon) -> str | None:
    if target.ability == "innerfocus":
        return "Inner Focus"
    if target.ability == "shielddust" or target.item == "covertcloak":
        return "Covert Cloak" if target.item == "covertcloak" else "Shield Dust"
    return None


def secondary_blocked(target: Mon) -> bool:
    return target.ability == "shielddust" or target.item == "covertcloak"


def redirect_ignored(attacker: Mon, move_id: str, redirect_move: str) -> bool:
    """Does this attacker ignore Follow Me / Rage Powder?"""
    if attacker.ability in ("stalwart", "propellertail") or move_id == "snipeshot":
        return True
    return redirect_move == "ragepowder" and powder_immune(attacker)


def supported_note() -> str:
    return ("models: priority incl. Prankster/Gale Wings/Grassy Glide, Speed with Tailwind/Trick Room/paralysis and "
            "mid-turn Speed changes, Protect (with its repeat odds), Follow Me/Rage Powder, Fake Out and flinch, "
            "Helping Hand, screens set earlier in the turn, Psychic Terrain and Armor Tail priority blocks, Prankster "
            "vs Dark, status immunities, Sucker Punch, spread damage, Focus Sash/Sturdy, Intimidate on switch-in, "
            "recoil/Life Orb/Rocky Helmet/drain, berries, end-of-turn weather/terrain/Leftovers/status damage")
