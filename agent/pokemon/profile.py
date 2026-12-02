"""Agent versions ("profiles"): v2 is the frozen baseline, v3 the improved agent.

Both versions share the runtime, the legal menus, the damage calculator, the
traces and the deadline handling. A profile only switches what differs, so a
v2-vs-v3 match compares exactly these behaviours:

  v2  prompts/v2, the per-option facts of 2026-11-25 (tests pin its views);
      the default until 2026-12-02, now POKEMON_AGENT=v2.
  v3  prompts/v3 and docs/v3.md: typed annotations (INEFFECTIVE / RISK /
      STRATEGIC_COST / UNKNOWN) instead of blanket WARNING rules, conditional
      KO wording, priority-aware order, a one-turn scenario analysis of whole
      action pairs against a few opponent plans, a game plan carried from
      draft to Team Preview to battle, and evidence-based opponent memory.

Which profile plays:
  PokemonAgent(profile="v3")         explicit (tests, tools)
  POKEMON_VERSUS=v2,v3               self-play: the two seats get different
                                     versions (a hash of the session id
                                     decides which seat gets which, so it
                                     alternates across games); results go to
                                     logs/versus/results.jsonl. Ignored in
                                     tournament games and against named
                                     opponents (they get POKEMON_AGENT / v2).
  POKEMON_AGENT=v3                   every game of this process
  (nothing set)                      v3 (revision 3.2) since 2026-12-02; v2 before
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

AGENT_ENV = "POKEMON_AGENT"
VERSUS_ENV = "POKEMON_VERSUS"
SCENARIO_ENV = "POKEMON_SCENARIOS"  # v3 only: active (default) | shadow | off
DEFAULT_PROFILE = "v3"  # revision 3.2 since 2026-12-02 (beat v2 21-11 in the frozen benchmark); POKEMON_AGENT=v2 restores v2


@dataclass(frozen=True)
class Profile:
    name: str
    prompt_version: str
    revision: str = ""  # bump when behaviour changes, so results of different builds are never pooled
    typed_annotations: bool = False  # INEFFECTIVE / RISK / ... instead of WARNING
    scenarios: str = "off"  # off | shadow (computed + logged, not shown) | active (shown to the model)
    max_candidates: int = 6  # our action pairs analysed in detail
    max_scenarios: int = 6  # opponent action pairs per candidate (4 until 2026-11-30, see scenario.PLAN_WEIGHTS)
    rollouts: int = 32  # sampled outcomes per (candidate, scenario)
    analysis_seconds: float = 2.5  # hard cap on scenario analysis time
    review_unanalyzed: bool = False  # analyse a model-chosen pair that was not in the table, then confirm
    plan: bool = False  # draft -> preview -> battle game plan
    draft_context: bool = False  # pool roles, item feasibility, Speed in context
    preview_context: bool = False  # roles and Speed context at Team Preview
    memory_evidence: bool = False  # counts with opportunities + shrinkage; cited notes
    temporal_memory: bool = False  # only games that started before this one


# v3 revisions: 3.0 = first build (30 games vs v2 on 2026-11-30: 18-12);
# 3.1 = switch-ins reported in the scenario check, 6 opponent plans from PLAN_WEIGHTS;
# 3.2 = stable member identity, Choice-lock/Encore-respecting opponent plans,
#       per-hit multi-hit resolution, sample counts and PARTIAL flags, targeted
#       review triggers (docs/v3_2.md).
PROFILES = {
    "v2": Profile("v2", "v2", revision="2"),
    "v3": Profile("v3", "v3", revision="3.2", typed_annotations=True, scenarios="active", review_unanalyzed=True, plan=True,
                  draft_context=True, preview_context=True, memory_evidence=True, temporal_memory=True),
}
# Ablations of the current v3 (prepared, not run: each needs its own budget and fresh games).
# Same code; one switch each. prompts/v3b = v2's draft and Team Preview prompts + v3's battle prompts.
_V3 = PROFILES["v3"]
PROFILES.update({
    "v3-noscenarios": Profile(**{**_V3.__dict__, "name": "v3-noscenarios", "revision": "3.2-noscenarios",
                                 "scenarios": "off", "review_unanalyzed": False}),
    "v3-noreview": Profile(**{**_V3.__dict__, "name": "v3-noreview", "revision": "3.2-noreview",
                              "review_unanalyzed": False}),
    "v3-battleonly": Profile(**{**_V3.__dict__, "name": "v3-battleonly", "revision": "3.2-battleonly",
                                "prompt_version": "v3b", "plan": False, "draft_context": False,
                                "preview_context": False}),
})


def get_profile(name: str | None) -> Profile:
    key = (name or DEFAULT_PROFILE).strip().lower()
    if key not in PROFILES:
        raise ValueError(f"unknown agent version {name!r}; have {sorted(PROFILES)}")
    profile = PROFILES[key]
    mode = os.environ.get(SCENARIO_ENV, "").strip().lower()
    if profile.scenarios != "off" and mode in ("active", "shadow", "off"):
        profile = Profile(**{**profile.__dict__, "scenarios": mode})
    return profile


def versus_pair() -> tuple[str, str] | None:
    """("v2", "v3") from POKEMON_VERSUS=v2,v3, or None when versus mode is off."""
    raw = os.environ.get(VERSUS_ENV, "").strip()
    if not raw or raw == "0":
        return None
    names = [n.strip().lower() for n in raw.split(",") if n.strip()]
    if len(names) != 2 or any(n not in PROFILES for n in names):
        raise ValueError(f"{VERSUS_ENV} must name two versions, e.g. v2,v3 (got {raw!r})")
    return names[0], names[1]


def versus_profile(pair: tuple[str, str], session_id: str, seat_position: int | None, agent_id: str = "") -> str:
    """The version for this seat: the two seats of one game get different
    versions; which seat gets which changes from game to game (sha256 of the
    session id, identical in both seat processes, unlike Python's hash())."""
    digest = int(hashlib.sha256(session_id.encode()).hexdigest()[:8], 16)
    if not isinstance(seat_position, int):  # unknown seat: a coin flip per seat
        digest = int(hashlib.sha256(f"{session_id}:{agent_id}".encode()).hexdigest()[:8], 16)
        seat_position = 0
    return pair[(digest + seat_position) % 2]


def default_profile_name() -> str:
    return (os.environ.get(AGENT_ENV) or DEFAULT_PROFILE).strip().lower()
