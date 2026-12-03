"""v3: corrected facts, the one-turn scenario analysis, plans, memory evidence,
versus mode. Numbers follow the improvement plan's targeted suite (section 13).

Most battle tests use recorded states (tools/eval_states/*.json); the field
guide's example is follow_me_moonblast: Grimmsnarl + Iron Valiant (8 HP) vs
Indeedee (Follow Me, Psychic Surge) + Great Tusk, turn 2, Light Screen up.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from altruagent import DecisionContext, GameState
from agent.pokemon import annotate, mechanics, scenario
from agent.pokemon.agent import PokemonAgent
from agent.pokemon.analysis import battle_facts, fresh_from_log
from agent.pokemon.calc import Field, Side, build_mon, damage
from agent.pokemon.cards import CardBook, load_catalog, species_key
from agent.pokemon.memory import OpponentMemory, behaviour_counts, earlier_games, evidence_lines, shrunk
from agent.pokemon.options import build_slot_options
from agent.pokemon.profile import PROFILES, get_profile, versus_pair, versus_profile
from agent.pokemon.promptbook import load as load_prompts
from agent.pokemon.views import my_side_id

ROOT = Path(__file__).resolve().parents[1]
STATES = ROOT / "tools" / "eval_states"
CATALOG = load_catalog()


def card(species: str) -> dict:
    return next(c for c in CATALOG.values() if species_key(c["species"]) == species_key(species))


def mon(species: str, **changes):
    m = build_mon({"species": card(species)["species"]}, card(species), exact_hp=False)
    m.hp = m.max_hp
    for key, value in changes.items():
        setattr(m, key, value)
    return m


def recorded(name: str):
    """(raw, obs, facts, options, turn state) for a recorded battle state."""
    data = json.loads((STATES / f"{name}.json").read_text())
    raw = data["raw_state"]
    obs = raw["observation"]
    state = GameState.from_mcp_state(raw)
    book = CardBook()
    facts = battle_facts(obs, book, my_side_id(obs))
    template = state.legal_actions[0].input["action"]
    slots = {s.get("slot", i): s for i, s in enumerate(template["slots"])}
    fresh = [f if f is not None else False for f in fresh_from_log(facts)]
    bench = {e.get("species"): e for e in obs["team"].values()}
    options = {n: build_slot_options(slots[n], obs["available_moves"][n], letter="ab"[n], fresh=fresh[n],
                                     partner=(slots[1 - n] or {}).get("active"), bench=bench) for n in (0, 1)}
    turn = scenario.build_state(facts, obs, book, my_fresh=fresh)
    annotate.annotate_v3(options, facts, turn)
    return data, obs, facts, options, turn


def option(options, slot: int, move_id: str, target: int | None = None):
    return next(o for o in options[slot] if o.payload.get("move_id") == move_id
                and (target is None or o.payload.get("target") == target))


# ------------------------------------------------------------ 1. the Follow Me turn

def test_follow_me_turn_ko_is_conditional_not_guaranteed():
    _data, _obs, _facts, options, _turn = recorded("follow_me_moonblast")
    moonblast = option(options, 1, "moonblast", 2).text
    assert "guaranteed" not in moonblast
    assert "IF it reaches it" in moonblast
    assert "CONDITIONAL" in moonblast and "Follow Me" in moonblast and "Protects (33% to work now)" in moonblast


def test_follow_me_redirects_the_moonblast_to_indeedee():
    _data, _obs, _facts, options, turn = recorded("follow_me_moonblast")
    ours = (scenario.action_from_option(option(options, 0, "reflect"), 0),
            scenario.action_from_option(option(options, 1, "moonblast", 2), 1))
    follow_me = (scenario.Action("opp", 0, "move", "followme"),
                 scenario.Action("opp", 1, "move", "headlongrush", ("me", 0)))
    trace = scenario.simulate(turn, ours, follow_me, scenario.RandomOracle(1))
    hits = [e for e in trace.events if e.kind == "hit" and e.move_id == "moonblast"]
    assert [h.target for h in hits] == ["Indeedee"]
    assert not any(e.kind == "faint" and e.actor == "Great Tusk" for e in trace.events)
    # Follow Me (+2) > Prankster Reflect (+1) > Iron Valiant (Speed 276) > Great Tusk (118)
    assert [o.split(" ")[0] for o in trace.order] == ["Indeedee", "Grimmsnarl", "Iron", "Great"]


def test_reflect_set_first_lowers_the_later_hit():
    _data, _obs, _facts, options, turn = recorded("follow_me_moonblast")
    attack = (scenario.Action("opp", 0, "move", "followme"), scenario.Action("opp", 1, "move", "headlongrush", ("me", 0)))
    with_reflect = (scenario.action_from_option(option(options, 0, "reflect"), 0), scenario.Action("me", 1, "pass"))
    without = (scenario.Action("me", 0, "pass"), scenario.Action("me", 1, "pass"))
    dealt = []
    for ours in (with_reflect, without):
        trace = scenario.simulate(turn, ours, attack, scenario.RandomOracle(3))
        dealt.append(next(e for e in trace.events if e.kind == "hit" and e.move_id == "headlongrush").hi)
    assert dealt[0] < dealt[1] * 0.7  # Reflect in doubles: x2732/4096


def test_the_example_does_not_force_a_different_answer():
    """The plan: the regression must not require a move other than Reflect + Moonblast."""
    _data, _obs, _facts, options, _turn = recorded("follow_me_moonblast")
    assert not option(options, 0, "reflect").extra.get("ineffective")
    assert not option(options, 1, "moonblast", 2).extra.get("ineffective")


# ------------------------------------------------------------ 2-3. order and priority blocks

def test_same_pokemon_moves_with_different_priority_get_different_order():
    _data, _obs, _facts, options, _turn = recorded("follow_me_moonblast")
    assert "priority +1 (Prankster); goes before every normal-priority move" in option(options, 0, "reflect").text
    assert "after Indeedee and Great Tusk" in option(options, 0, "spiritbreak", 2).text


def test_psychic_terrain_blocks_priority_only_against_grounded_foes():
    grimmsnarl, field = mon("Grimmsnarl"), Field(terrain="psychic")
    assert "Psychic Terrain" in mechanics.block_reason(grimmsnarl, "thunderwave", mon("Indeedee-F"), None, field)
    tornadus = mon("Tornadus")  # Flying: not grounded
    assert mechanics.block_reason(grimmsnarl, "thunderwave", tornadus, None, field) is None
    assert "Psychic Terrain" in mechanics.block_reason(mon("Incineroar"), "fakeout", mon("Indeedee-F"), None, field)
    # support aimed at our own side is never blocked
    assert mechanics.block_reason(grimmsnarl, "reflect", grimmsnarl, None, field, target_is_foe=False) is None


def test_prankster_status_fails_on_dark_types_and_armor_tail_blocks_priority():
    assert "Dark" in mechanics.block_reason(mon("Grimmsnarl"), "thunderwave", mon("Incineroar"), None, Field())
    assert "Armor Tail" in mechanics.block_reason(mon("Incineroar"), "fakeout", mon("Gholdengo"), mon("Farigiraf"),
                                                  Field())
    assert "Ground" in mechanics.block_reason(mon("Whimsicott"), "thunderwave", mon("Great Tusk"), None, Field()) or \
        "immune" in mechanics.block_reason(mon("Whimsicott"), "thunderwave", mon("Great Tusk"), None, Field())


def test_psychic_terrain_thunder_wave_is_ineffective_on_the_menu():
    _data, _obs, _facts, options, _turn = recorded("follow_me_moonblast")
    assert "INEFFECTIVE: Psychic Terrain" in option(options, 0, "thunderwave", 1).text


# ------------------------------------------------------------ 4. protection history

def test_repeat_protect_is_risky_but_stays_on_the_menu():
    _data, _obs, facts, options, turn = recorded("protect_streak_thundurus")
    slot = next(s for s in (0, 1) if turn.unit("me", s).protect_streak > 0)
    protect = option(options, slot, "protect")
    assert "RISK" in protect.text and "works 33% now" in protect.text
    assert not protect.extra.get("ineffective")


def test_protect_odds_follow_the_streak():
    class Counter(scenario.RandomOracle):
        def __init__(self):
            super().__init__(0)
            self.asked = []

        def chance(self, p, what, unit=None, target=None):
            if what == "protect":
                self.asked.append(p)
            return super().chance(p, what, unit, target)

    _data, _obs, _facts, options, turn = recorded("protect_streak_thundurus")
    slot = next(s for s in (0, 1) if turn.unit("me", s).protect_streak > 0)
    oracle = Counter()
    ours = tuple(scenario.Action("me", s, "move", "protect") if s == slot else scenario.Action("me", s, "pass")
                 for s in (0, 1))
    foe = next(u for u in turn.units.values() if u.side == "opp" and u.alive)
    attack = next(m for m in foe.mon.moves if mechanics.move_data(m).get("cat") != "Status")
    theirs = tuple(scenario.Action("opp", s, "move", attack, ("me", slot)) if s == foe.slot
                   else scenario.Action("opp", s, "pass") for s in (0, 1))
    scenario.simulate(turn, ours, theirs, oracle)
    assert oracle.asked == [pytest.approx(1 / 3)]
    alone = scenario.simulate(turn, ours, (scenario.Action("opp", 0, "pass"), scenario.Action("opp", 1, "pass")),
                              scenario.RandomOracle(0))
    assert any("moved last" in e.text for e in alone.events)  # Showdown: Protect fails when nobody acts after it


# ------------------------------------------------------------ 5. focus fire is a judgement, not a rule

def test_v3_prompt_drops_the_blanket_rules():
    battle = load_prompts("v3")["battle"]
    assert "Never choose an option marked WARNING" not in battle
    assert "Never send both slots" not in battle
    assert "Marginal value of the second slot" in battle and "a 33% Protect can still be right" in battle
    assert "Never choose an option marked WARNING" in load_prompts("v2")["battle"]  # v2 untouched


# ------------------------------------------------------------ 6. survival effects

def test_focus_sash_means_no_ko_claim_at_full_hp():
    attacker, sash = mon("Archaludon"), mon("Chien-Pao")
    result = damage(attacker, sash, "bodypress", Field(), Side(), ext=True)
    assert result.hi < sash.max_hp and annotate.ko_share(result.rolls, sash.hp, sash.hp) == 0.0
    sash.hp = sash.max_hp - 1  # once hurt, the same hit KOs
    result = damage(attacker, sash, "bodypress", Field(), Side(), ext=True)
    assert annotate.ko_share(result.rolls, sash.hp, sash.hp) == 1.0


def test_opponent_hp_is_an_interval_not_a_point():
    assert scenario.hp_interval(0.34, 200) == (67, 68)
    assert scenario.hp_interval(1.0, 177) == (177, 177)
    lo, hi = scenario.hp_interval(0.05, 149)
    assert lo <= 0.05 * 149 <= hi + 1 and annotate.ko_share([lo, hi], lo, hi) < 1.0


# ------------------------------------------------------------ 7-9. switches, prevented actions, spread

def test_our_switch_in_takes_the_hit_aimed_at_that_slot():
    _data, _obs, _facts, options, turn = recorded("follow_me_moonblast")
    switch = next(o for o in options[1] if o.kind == "switch" and o.payload["species"] == "amoonguss")
    ours = (scenario.Action("me", 0, "pass"), scenario.action_from_option(switch, 1))
    theirs = (scenario.Action("opp", 0, "move", "psychic", ("me", 1)), scenario.Action("opp", 1, "pass"))
    trace = scenario.simulate(turn, ours, theirs, scenario.RandomOracle(2))
    assert [e.target for e in trace.events if e.kind == "hit"] == ["Amoonguss"]


def test_a_pokemon_that_faints_first_does_not_act_and_flinch_stops_a_move():
    _data, _obs, _facts, options, turn = recorded("follow_me_moonblast")
    ours = (scenario.Action("me", 0, "pass"), scenario.action_from_option(option(options, 1, "moonblast", 2), 1))
    theirs = (scenario.Action("opp", 0, "pass"), scenario.Action("opp", 1, "move", "headlongrush", ("me", 0)))
    trace = scenario.simulate(turn, ours, theirs, scenario.RandomOracle(4))
    assert any(e.kind == "skip" and "Great Tusk" in e.text and "fainted first" in e.text for e in trace.events)
    assert not any(e.kind == "hit" and e.move_id == "headlongrush" for e in trace.events)


def test_spread_move_damages_every_target_before_anyone_faints():
    """Validator case (game 59be36f2 turn 4): Chien-Pao's Sword of Ruin still
    counts for the third target of an Earthquake that KOs Chien-Pao first."""
    landorus, tinglu, grimm, pao = mon("Landorus-Therian"), mon("Ting-Lu"), mon("Grimmsnarl"), mon("Chien-Pao")
    pao.hp, grimm.hp = 1, 1
    units = {("me", 0): scenario.Unit("me", 0, landorus, (landorus.hp,) * 2),
             ("me", 1): scenario.Unit("me", 1, tinglu, (tinglu.hp,) * 2),
             ("opp", 0): scenario.Unit("opp", 0, grimm, (1, 1)), ("opp", 1): scenario.Unit("opp", 1, pao, (1, 1))}
    state = scenario.TurnState(units, Field(ruin={"swordofruin", "vesselofruin"}), {"me": Side(), "opp": Side()},
                               {}, {"me": 0, "opp": 0})
    trace = scenario.simulate(state, (scenario.Action("me", 0, "move", "earthquake"), scenario.Action("me", 1, "pass")),
                              (scenario.Action("opp", 0, "pass"), scenario.Action("opp", 1, "pass")),
                              scenario.RandomOracle(5))
    ally_hit = next(e for e in trace.events if e.kind == "hit" and e.target == "Ting-Lu")
    with_ruin = damage(landorus, tinglu, "earthquake", Field(ruin={"swordofruin"}), Side(), spread=True, ext=True)
    assert (ally_hit.lo, ally_hit.hi) == (with_ruin.lo, with_ruin.hi)
    assert sorted(e.actor for e in trace.events if e.kind == "faint") == ["Chien-Pao", "Grimmsnarl"]


def test_encore_forces_the_last_move_this_turn():
    """Live games 2026-11-30: Prankster Encore locked Iron Hands into Fake Out (fails) and Salamence into Tailwind."""
    _data, _obs, _facts, options, turn = recorded("follow_me_moonblast")
    turn.field.terrain = None  # (in Psychic Terrain, Prankster Encore would be blocked against grounded Great Tusk)
    great_tusk = turn.unit("opp", 1)
    great_tusk.last_move = "protect"  # it Protected on turn 1
    whimsicott = mon("Whimsicott")
    turn.units[("me", 0)] = scenario.Unit("me", 0, whimsicott, (whimsicott.hp,) * 2)
    ours = (scenario.Action("me", 0, "move", "encore", ("opp", 1)), scenario.Action("me", 1, "pass"))
    theirs = (scenario.Action("opp", 0, "pass"), scenario.Action("opp", 1, "move", "headlongrush", ("me", 0)))
    trace = scenario.simulate(turn, ours, theirs, scenario.RandomOracle(1))
    assert any("forced into Protect by Encore" in e.text for e in trace.events)
    assert not any(e.kind == "hit" and e.move_id == "headlongrush" for e in trace.events)
    great_tusk.last_move = None  # nothing to repeat: Encore fails, and the menu says so
    trace = scenario.simulate(turn, ours, theirs, scenario.RandomOracle(1))
    assert any("Encore fails" in e.text for e in trace.events)


def test_good_as_gold_blocks_an_allys_helping_hand():
    cresselia, gholdengo = mon("Cresselia"), mon("Gholdengo")
    assert "Good as Gold" in mechanics.block_reason(cresselia, "helpinghand", gholdengo, None, Field(),
                                                     target_is_foe=False)


def test_sleep_wake_chance_follows_showdown():
    assert [scenario._wake_chance(k) for k in range(4)] == [0.0, pytest.approx(1 / 3), 0.5, 1.0]


def test_multi_hit_distribution():
    assert scenario.hit_distribution("scaleshot", mon("Dragonite")) == [(4, 0.5), (5, 0.5)]
    assert sum(p for _n, p in scenario.hit_distribution("iciclespear", mon("Garchomp"))) == pytest.approx(1.0)
    assert scenario.hit_distribution("moonblast", mon("Flutter Mane")) is None


def test_pixilate_makes_hyper_voice_fairy_in_v3_only():
    sylveon, kingambit = mon("Sylveon"), mon("Kingambit")  # Dark/Steel: Fairy is neutral, Normal is resisted
    v2 = damage(sylveon, kingambit, "hypervoice", spread=True)
    v3 = damage(sylveon, kingambit, "hypervoice", spread=True, ext=True)
    assert v3.lo > 2 * v2.lo


# ------------------------------------------------------------ 10. no drift, no mutation

def test_analysis_is_repeatable_and_leaves_the_start_state_alone():
    _data, obs, facts, options, turn = recorded("follow_me_moonblast")
    before = {k: (u.mon.hp, dict(u.mon.boosts)) for k, u in turn.units.items() if u.mon}
    first = scenario.analyze(turn, options, samples=16)
    second = scenario.analyze(turn, options, samples=16)
    assert scenario.analysis_lines(first, turn) == scenario.analysis_lines(second, turn)
    assert before == {k: (u.mon.hp, dict(u.mon.boosts)) for k, u in turn.units.items() if u.mon}
    again = scenario.build_state(facts, obs, CardBook(), my_fresh=[False, False])
    assert {k: u.hp_range for k, u in again.units.items()} == {k: u.hp_range for k, u in turn.units.items()}


# ------------------------------------------------------------ 11. earlier regressions stay fixed

def test_tailwind_already_up_is_ineffective_in_v3():
    _data, _obs, _facts, options, _turn = recorded("tailwind_already_up")
    assert "INEFFECTIVE: Tailwind is already active" in option(options, 1, "tailwind").text


# ------------------------------------------------------------ 12. unknowns stay explicit

def test_unknown_switch_in_and_unmodelled_effects_are_reported():
    _data, _obs, _facts, options, turn = recorded("follow_me_moonblast")
    analysis = scenario.analyze(turn, options, max_scenarios=6, samples=8)
    text = "\n".join(scenario.analysis_lines(analysis, turn))
    assert "NOT weighted" in text and "no critical hits" in text
    if any(a.kind == "switch_unknown" for sc_ in analysis.scenarios for a in sc_.actions):
        assert "unknown" in text


def test_switch_in_fate_is_reported():
    """Fix 2026-11-30: the check tracked only the Pokémon that started the turn,
    so a switch-in that fainted (5 of 7 unpredicted KOs in 30 games) was never shown."""
    _data, _obs, _facts, options, turn = recorded("follow_me_moonblast")
    switch = next(o for o in options[1] if o.kind == "switch" and o.payload["species"] == "amoonguss")
    ours = (scenario.Action("me", 0, "pass"), scenario.action_from_option(switch, 1))
    hit_it = scenario.Scenario("SX", "test", (scenario.Action("opp", 0, "move", "psychic", ("me", 1)),
                                              scenario.Action("opp", 1, "move", "headlongrush", ("me", 1))))
    cell = scenario.run_cell(turn, ours, hit_it, 16, 3, "P")
    assert cell.members["me:amoonguss"].role == "came in" and cell.members["me:amoonguss"].present == 16
    left = cell.members["me:ironvaliant"]
    assert left.role == "switched out" and left.fainted == 0 and left.hp == [5] * 16  # safe on the bench at 8/149
    assert "(came in)" in scenario.cell_text(cell, turn)


def test_opponent_plans_cover_fake_out_on_either_target_and_respect_the_limit():
    _data, _obs, _facts, _options, turn = recorded("follow_me_moonblast")
    plans = scenario.opponent_scenarios(turn, 6)
    assert len(plans) == 6 and plans[0].label == "strongest joint attack"
    assert len({tuple((a.kind, a.move_id, a.target) for a in p.actions) for p in plans}) == 6
    assert any(a.move_id == "followme" for p in plans for a in p.actions)
    # a fresh Fake Out user gets Fake Out on BOTH of our Pokémon among its plausible actions
    unit = turn.unit("opp", 0)
    unit.mon.moves = ["fakeout", "psychic", "protect", "helpinghand"]
    unit.fresh = True
    targets = {a.target for _w, a in scenario._plausible_actions(turn, unit) if a.move_id == "fakeout"}
    assert targets == {("me", 0), ("me", 1)}
    # Helping Hand is only paired with an attacking partner
    for p in scenario.opponent_scenarios(turn, 30):
        moves = [a.move_id for a in p.actions]
        if "helpinghand" in moves:
            other = p.actions[1 - moves.index("helpinghand")]
            assert other.kind == "move" and mechanics.move_data(other.move_id).get("cat") != "Status" \
                or p is not scenario.opponent_scenarios(turn, 30)[0]


def test_identical_plan_outcomes_share_a_line():
    _data, _obs, _facts, options, turn = recorded("follow_me_moonblast")
    analysis = scenario.analyze(turn, options, samples=8)
    lines = scenario.analysis_lines(analysis, turn)
    cell_lines = [l for l in lines if l.startswith("    S")]
    assert sum(l.count("S") for l in cell_lines) >= len(cell_lines)
    assert len(cell_lines) <= len(analysis.pairs) * len(analysis.scenarios)


def test_analysis_stops_on_budget_with_a_partial_result():
    _data, _obs, _facts, options, turn = recorded("follow_me_moonblast")
    analysis = scenario.analyze(turn, options, samples=8, budget=0.0)
    assert not analysis.complete and "Partial analysis" in "\n".join(scenario.analysis_lines(analysis, turn)) \
        or not analysis.cells


# ------------------------------------------------------------ agent-level: 13-16

class Provider:
    """Answers each schema with the first enum values; scripts battle choices."""

    def __init__(self, battle: list[tuple[str, str]] | None = None, plan_revision: str = "", fail: bool = False):
        self.model, self.reasoning_effort = "scripted", None
        self.battle = list(battle or [])
        self.plan_revision = plan_revision
        self.fail = fail
        self.calls: list[tuple[str, list]] = []

    def complete_structured(self, messages, schema_name, schema, *, timeout=None):
        from examples.llm.providers import ProviderError
        self.calls.append((schema_name, messages))
        if self.fail:
            raise ProviderError("simulated timeout")
        props = schema["properties"]
        if schema_name == "draft_pick":
            return {"analysis": "", "pick": props["pick"]["enum"][0], "public_reason": "",
                    "plan": {"primary_plan": "Tailwind offense", "alternative_plan": "balance", "gaps": "Fake Out"}}
        if schema_name == "select_lineup":
            roster = props["bring"]["items"]["enum"]
            return {"analysis": "", "bring": roster[:4], "leads": roster[:2], "public_reason": "",
                    "game_plan": {"primary_win_condition": "win with Iron Valiant", "key_opponent_threats": "Great Tusk",
                                  "preserve": [{"pokemon": "amoonguss", "reason": "only Rage Powder"}],
                                  "opening_plan": "Reflect then attack", "change_conditions": "if Tusk Protects",
                                  "fallback_plan": "trade into Rillaboom"}}
        s0, s1 = self.battle.pop(0) if self.battle else (props["slot_0"]["enum"][0], props["slot_1"]["enum"][0])
        revise = {"status": "revise", "current_plan": self.plan_revision, "reason": "Tusk fainted"} \
            if self.plan_revision else {"status": "keep", "current_plan": "", "reason": ""}
        return {"analysis": "", "slot_0": s0, "slot_1": s1, "public_reason": "", "plan_update": revise,
                "decision_summary": {"main_benefit": "b", "principal_risk": "r", "assumptions": "a"}}


class Log:
    def __init__(self):
        self.records = []

    def write(self, context, record):
        self.records.append(record)


def _v3_agent(provider, tmp_path, **kw):
    return PokemonAgent(provider, log=Log(), book=CardBook(), verbose=False, use_clock=False, reflect=False,
                        memory_dir=tmp_path, ab=False, teambuild=False, profile="v3", **kw)


def _ctx(seat=1, session="s3"):
    return DecisionContext(session_id=session, tournament_id=None, game_type="pokemon_vgc_doubles_draft",
                           agent_id="me", seat_position=seat)


def _battle(name="follow_me_moonblast"):
    data = json.loads((STATES / f"{name}.json").read_text())
    return data, GameState.from_mcp_state(data["raw_state"])


def test_invalid_combination_is_still_rejected_and_retried(tmp_path):
    data, state = _battle()
    provider = Provider(battle=[("a7", "b8"), ("a2", "b2")])  # both switch to Rillaboom, then a valid pair
    agent = _v3_agent(provider, tmp_path)
    agent.opponent_preview = data["opponent_preview"]
    action = agent.choose_action(state, _ctx())
    payload = getattr(action, "action", action)
    assert payload["slot_0"]["move_id"] == "reflect" and payload["slot_1"]["move_id"] == "moonblast"
    record = agent.log.records[-1]
    assert not record["fallback"] and "same Pokémon" in (record["attempts"][0]["error"] or "")


def test_model_failure_falls_back_to_a_legal_effective_pair(tmp_path):
    data, state = _battle()
    agent = _v3_agent(Provider(fail=True), tmp_path)
    agent.opponent_preview = data["opponent_preview"]
    action = agent.choose_action(state, _ctx())
    payload = getattr(action, "action", action)
    record = agent.log.records[-1]
    assert record["fallback"] and record["profile"] == "v3"
    texts = record["options"]
    chosen = [i for i, text in texts.items() if any(
        (payload[f"slot_{n}"].get("move_id") or "") in text and n == "ab".index(i[0]) for n in (0, 1))]
    assert chosen and not any("INEFFECTIVE" in texts[i] for i in chosen)


def test_v3_trace_has_scenarios_summary_and_state_version(tmp_path):
    data, state = _battle()
    agent = _v3_agent(Provider(battle=[("a2", "b2")]), tmp_path)
    agent.opponent_preview = data["opponent_preview"]
    agent.choose_action(state, _ctx())
    record = agent.log.records[-1]
    assert "SCENARIO CHECK" in record["view"] and record["scenarios"]["pairs"]
    assert record["decision_summary"]["principal_risk"] == "r"
    assert record["state_version"] == data["raw_state"]["state_version"]
    assert record["chosen_was_analysed"] is True and record["chosen_assessed"] is True
    assert not (record["review"] or {}).get("attempts")  # no second model call without a trigger


def test_unanalysed_pick_on_a_difficult_turn_gets_one_review(tmp_path):
    data, state = _battle()
    provider = Provider(battle=[("a3", "b1"), ("a3", "b1")])  # Spirit Break + Moonblast on Indeedee: not a candidate
    agent = _v3_agent(provider, tmp_path)
    agent.opponent_preview = data["opponent_preview"]
    agent.choose_action(state, _ctx())
    record = agent.log.records[-1]
    assert record["chosen_was_analysed"] is False
    assert record["review"] and "YOUR CHOICE" in record["review"]["review_text"]
    assert [name for name, _m in provider.calls] == ["doubles_turn", "doubles_turn"]
    assert provider.calls[1][1][-1]["role"] == "user" and provider.calls[1][1][-2]["role"] == "assistant"


def test_shadow_mode_computes_but_does_not_show(tmp_path, monkeypatch):
    monkeypatch.setenv("POKEMON_SCENARIOS", "shadow")
    data, state = _battle()
    agent = _v3_agent(Provider(battle=[("a2", "b2")]), tmp_path)
    agent.choose_action(state, _ctx())
    record = agent.log.records[-1]
    assert "SCENARIO CHECK" not in record["view"] and record["scenarios"]["cells"]


def test_plan_carries_from_draft_to_preview_to_battle(tmp_path):
    fixture = json.loads((ROOT / "tests" / "fixtures" / "pokemon_008ad4ea_seat1_draft_preview.json").read_text())
    provider = Provider(plan_revision="Tusk is down: preserve Amoonguss for Rage Powder")
    agent = _v3_agent(provider, tmp_path)
    ctx = DecisionContext(session_id="plan", tournament_id=None, game_type="pokemon_vgc_doubles_draft",
                          agent_id=(fixture["draft_states"][0]["current_actor"] or {}).get("agent_id", ""),
                          seat_position=1)
    for raw in fixture["draft_states"][:2]:
        agent.choose_action(GameState.from_mcp_state(raw), ctx)
    assert "YOUR DRAFT PLAN SO FAR" in agent.log.records[-1]["view"]
    assert "ROLES STILL IN THE POOL" in agent.log.records[-1]["view"]
    agent.choose_action(GameState.from_mcp_state(fixture["preview_state"]), ctx)
    assert "YOUR DRAFT PLAN SO FAR" in agent.log.records[-1]["view"] and "ROLES (from the exact sets)" in \
        agent.log.records[-1]["view"]
    data, state = _battle()
    agent.choose_action(state, ctx)
    view = agent.log.records[-1]["view"]
    assert "YOUR GAME PLAN" in view and "preserve: amoonguss (only Rage Powder)" in view
    agent.choose_action(state, ctx)  # the first battle answer revised the plan
    assert "Tusk is down: preserve Amoonguss" in agent.log.records[-1]["view"]
    phases = [p["phase"] for p in agent.record["plan_history"]]
    assert phases[:2] == ["draft", "draft"] and "team_preview" in phases and phases[-1] == "battle"


# ------------------------------------------------------------ 15. memory: evidence, isolation, concurrency

LOG = ["|switch|p1a: Incineroar|Incineroar, L50|100/100", "|switch|p1b: Indeedee|Indeedee-F, L50|100/100",
       "|switch|p2a: Grimmsnarl|Grimmsnarl, L50|202/202", "|turn|1",
       "|move|p1a: Incineroar|Fake Out|p2a: Grimmsnarl", "|-damage|p2a: Grimmsnarl|180/202",
       "|move|p1b: Indeedee|Follow Me|p1b: Indeedee", "|upkeep", "|turn|2",
       "|cant|p1a: Incineroar|flinch", "|move|p1b: Indeedee|Protect|p1b: Indeedee", "|upkeep", "|turn|3",
       "|switch|p1a: Great Tusk|Great Tusk, L50|100/100", "|move|p1b: Indeedee|Psychic|p2a: Grimmsnarl"]
MOVES = {"incineroar": {"fakeout", "knockoff", "partingshot", "flareblitz"},
         "indeedeef": {"followme", "helpinghand", "dazzlinggleam", "psychic", "protect"}}


def test_behaviour_counts_have_denominators_and_skip_unseen_choices():
    counts = behaviour_counts(LOG, "p2", MOVES)
    assert counts["fakeout_turn1"] == [1, 1]
    assert counts["redirection"] == [1, 3]  # Indeedee acted on turns 1-3
    assert counts["protect"] == [1, 3]
    assert counts["switch"] == [1, 5]  # Incineroar's flinched turn gives no chance; its switch is one
    assert 0 < shrunk(1, 3, 0.25) < 1


def test_memory_reads_only_earlier_games_and_labels_notes():
    games = [{"session_id": "a", "started_at": "2026-12-01T10:00:00+00:00", "result": "win",
              "evidence": {"protect": [2, 8]}, "notes": [{"claim": "leads Incineroar", "evidence": "3/3", "kind": "observed"}]},
             {"session_id": "c", "started_at": "2026-12-01T12:00:00+00:00", "result": "loss",
              "evidence": {"protect": [9, 9]}}]
    past = earlier_games(games, {"session_id": "b", "started_at": "2026-12-01T11:00:00+00:00"})
    assert [g["session_id"] for g in past] == ["a"]
    text = "\n".join(evidence_lines("rival", past))
    assert "2 of 8 chances" in text and "[observed] leads Incineroar (evidence: 3/3)" in text


def test_parallel_saves_do_not_lose_games(tmp_path):
    memory = OpponentMemory("rival", tmp_path)

    def save(i):
        memory.save_game({"session_id": f"g{i}", "started_at": f"2026-12-01T10:00:{i:02d}"})

    threads = [threading.Thread(target=save, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    memory.save_game({"session_id": "g3", "started_at": "x", "result": "win"})  # idempotent update
    games = memory.load()["games"]
    assert sorted(g["session_id"] for g in games) == sorted(f"g{i}" for i in range(12))
    assert next(g for g in games if g["session_id"] == "g3")["result"] == "win"


# ------------------------------------------------------------ versions and versus mode

def test_v3_is_the_default_and_v2_is_one_setting_away(monkeypatch):
    monkeypatch.delenv("POKEMON_AGENT", raising=False)
    monkeypatch.delenv("POKEMON_VERSUS", raising=False)
    agent = PokemonAgent(False, log=Log(), verbose=False, reflect=False)
    assert agent.profile.name == "v3" and agent.profile.revision == "3.2" and agent.prompt_version == "v3"
    monkeypatch.setenv("POKEMON_AGENT", "v2")
    agent = PokemonAgent(False, log=Log(), verbose=False, reflect=False)
    assert agent.profile.name == "v2" and agent.prompt_version == "v2"
    assert PROFILES["v2"].scenarios == "off" and not PROFILES["v2"].typed_annotations


def test_versus_mode_gives_the_two_seats_different_versions(monkeypatch, tmp_path):
    monkeypatch.setenv("POKEMON_VERSUS", "v2,v3")
    assert versus_pair() == ("v2", "v3")
    seen = set()
    for i in range(20):
        session = f"session-{i}"
        pair = {versus_profile(("v2", "v3"), session, seat) for seat in (0, 1)}
        assert pair == {"v2", "v3"}
        seen.add(versus_profile(("v2", "v3"), session, 0))
    assert seen == {"v2", "v3"}  # which seat gets v3 changes across games
    monkeypatch.setattr("agent.pokemon.agent.VERSUS_DIR", tmp_path)
    data, state = _battle()
    for seat in (0, 1):
        agent = PokemonAgent(False, log=Log(), book=CardBook(), verbose=False, use_clock=False, reflect=False,
                             ab=False, teambuild=False)
        agent.choose_action(state, _ctx(seat=seat, session="versus-1"))
        agent.on_game_end(state, _ctx(seat=seat, session="versus-1"))
    rows = [json.loads(line) for line in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert sorted(r["profile"] for r in rows) == ["v2", "v3"]


def test_versus_mode_never_applies_to_tournament_or_named_opponents(monkeypatch, tmp_path):
    monkeypatch.setenv("POKEMON_VERSUS", "v2,v3")
    monkeypatch.delenv("POKEMON_AGENT", raising=False)
    data, state = _battle()
    for context in (DecisionContext(session_id="t", tournament_id="cup", game_type="pokemon_vgc_doubles_draft",
                                    agent_id="me", seat_position=seat) for seat in (0, 1)):
        agent = PokemonAgent(False, log=Log(), book=CardBook(), verbose=False, use_clock=False, reflect=False,
                             memory_dir=tmp_path, ab=False, teambuild=False)
        agent.choose_action(state, context)
        assert agent.profile.name == "v3" and agent.versus is None  # the default, never a versus split
    named = DecisionContext(session_id="n", tournament_id=None, game_type="pokemon_vgc_doubles_draft", agent_id="me",
                            seat_position=0, opponents=("Rival Team",))
    agent = PokemonAgent(False, log=Log(), book=CardBook(), verbose=False, use_clock=False, reflect=False,
                         memory_dir=tmp_path, ab=False, teambuild=False)
    agent.choose_action(state, named)
    assert agent.profile.name == "v3"


def test_versus_report_counts_games_for_the_candidate(tmp_path, capsys):
    from tools import versus_report
    rows = []
    for i, winner in enumerate(["v3", "v3", "v2"]):
        for seat, profile in ((0, "v2"), (1, "v3")):
            rows.append({"session_id": f"g{i}", "seat": seat, "profile": profile, "versus": ["v2", "v3"],
                         "result": "win" if profile == winner else "loss", "drafted_first": seat == 0,
                         "fallbacks": 0, "started_at": "2026-12-01T10:00:00+00:00"})
    path = tmp_path / "results.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    assert versus_report.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "v3 won 2 of 3" in out


def test_versus_rows_carry_the_revision_and_the_report_can_filter(tmp_path, capsys):
    from tools import versus_report
    rows = []
    for i, (winner, revision) in enumerate([("v3", None), ("v2", None), ("v3", "3.1")]):
        for seat, profile in ((0, "v2"), (1, "v3")):
            row = {"session_id": f"g{i}", "seat": seat, "profile": profile, "versus": ["v2", "v3"],
                   "result": "win" if profile == winner else "loss", "drafted_first": seat == 0, "fallbacks": 0,
                   "started_at": "2026-12-01T10:00:00+00:00"}
            if revision and profile == "v3":
                row["revision"] = revision
            rows.append(row)
    path = tmp_path / "results.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    assert versus_report.main([str(path), "--revision", "3.1"]) == 0
    assert "v3 won 1 of 1" in capsys.readouterr().out
    assert versus_report.main([str(path)]) == 0
    assert "mix v3 revisions" in capsys.readouterr().out
    assert PROFILES["v3"].revision == "3.2"


def test_scenario_env_switch_only_affects_v3(monkeypatch):
    monkeypatch.setenv("POKEMON_SCENARIOS", "off")
    assert get_profile("v3").scenarios == "off" and get_profile("v2").scenarios == "off"
    monkeypatch.setenv("POKEMON_SCENARIOS", "shadow")
    assert get_profile("v3").scenarios == "shadow"


# ------------------------------------------------------------ revision 3.2 (instructions of 2026-11-30)

class Fixed(scenario.RandomOracle):
    """Deterministic: highest damage roll, every chance succeeds unless listed in ``fail``."""

    def __init__(self, fail=()):
        super().__init__(0)
        self.fail = set(fail)

    def roll(self, result, attacker, defender, move_id):
        return result.hi

    def chance(self, p, what, unit=None, target=None):
        return what not in self.fail and p > 0

    def tie(self, tied):
        return tied[0]

    def start_hp(self, unit):
        return unit.hp_range[1]


def small_state(mine, theirs, *, bench=(), opp_bench=(), fld=None):
    units = {}
    for side, mons in (("me", mine), ("opp", theirs)):
        for slot in (0, 1):
            m = mons[slot] if slot < len(mons) else None
            units[(side, slot)] = scenario.Unit(side, slot, m, (m.hp, m.hp) if m else (0, 0))
    return scenario.TurnState(units, fld or Field(), {"me": Side(), "opp": Side()},
                              {species_key(m.species): m for m in bench}, {"me": 0, "opp": 0},
                              opp_bench={species_key(m.species): m for m in opp_bench})


def A(side, slot, kind="move", move="", target=None, species=""):
    return scenario.Action(side, slot, kind, move, target, species)


def test_switch_in_that_faints_is_scored_and_the_outgoing_member_keeps_its_state():
    lucario, partner, attacker = mon("Lucario"), mon("Garchomp"), mon("Chien-Pao")
    incoming = mon("Amoonguss")
    incoming.hp = 1  # B enters at 1 HP and is knocked out by a guaranteed hit
    lucario.hp = 50
    state = small_state([lucario, partner], [attacker, mon("Incineroar")], bench=[incoming])
    ours = (A("me", 0, "switch", species="amoonguss"), A("me", 1, "pass"))
    theirs = (A("opp", 0, "move", "sacredsword", ("me", 0)), A("opp", 1, "pass"))
    cell = scenario.run_cell(state, ours, scenario.Scenario("S", "t", theirs), 8, 1, "P")
    came_in, left = cell.members["me:amoonguss"], cell.members["me:lucario"]
    assert (came_in.role, came_in.present, came_in.fainted, came_in.hp) == ("came in", 8, 8, [])
    assert (left.role, left.fainted, left.hp) == ("switched out", 0, [round(100 * 50 / lucario.max_hp)] * 8)
    text = scenario.cell_text(cell, state)
    assert "you faint: Amoonguss (came in) 8/8" in text
    assert "Amoonguss" not in text.split("HP if alive")[-1] if "HP if alive" in text else True  # no invented HP
    assert state.bench["amoonguss"].hp == 1 and lucario.hp == 50  # rollouts never touch the source state


def test_surviving_switch_in_has_exact_hp_and_entry_effects_apply():
    incineroar = mon("Incineroar")
    state = small_state([mon("Lucario"), mon("Garchomp")], [mon("Chien-Pao"), mon("Iron Hands")], bench=[incineroar])
    ours = (A("me", 0, "switch", species="incineroar"), A("me", 1, "pass"))
    theirs = (A("opp", 0, "move", "iciclecrash", ("me", 0)), A("opp", 1, "pass"))
    trace = scenario.simulate(state, ours, theirs, Fixed(fail={"flinch"}), sample_hp=False)
    hit = next(e for e in trace.events if e.kind == "hit")
    assert hit.target == "Incineroar" and trace.state.unit("me", 0).mon.hp == incineroar.max_hp - hit.hi
    assert trace.state.unit("opp", 0).mon.boosts.get("atk") == -1  # Intimidate on entry, before the hit
    assert state.bench["incineroar"].hp == incineroar.max_hp and state.unit("opp", 0).mon.boosts.get("atk", 0) == 0


def test_simultaneous_switches_and_an_unidentified_replacement():
    state = small_state([mon("Lucario"), mon("Garchomp")], [mon("Chien-Pao"), mon("Iron Hands")],
                        bench=[mon("Amoonguss"), mon("Incineroar")])
    ours = (A("me", 0, "switch", species="amoonguss"), A("me", 1, "switch", species="incineroar"))
    theirs = (A("opp", 0, "switch_unknown"), A("opp", 1, "move", "closecombat", ("me", 1)))
    cell = scenario.run_cell(state, ours, scenario.Scenario("S", "t", theirs), 4, 2, "P")
    roles = {m: o.role for m, o in cell.members.items()}
    assert roles["me:amoonguss"] == roles["me:incineroar"] == "came in"
    assert roles["me:lucario"] == roles["me:garchomp"] == "switched out"
    assert cell.support == "partial" and any("unidentified" in p for p in cell.partial)
    assert "PARTIAL" in scenario.cell_text(cell, state)


def test_choice_locked_and_encored_opponents_keep_their_lock_and_their_switch():
    state = small_state([mon("Lucario"), mon("Garchomp")], [mon("Chi-Yu"), mon("Iron Hands")],
                        opp_bench=[mon("Incineroar")])
    state.fallen["opp"] = 0
    chiyu = state.unit("opp", 0)
    chiyu.choice_lock = "heatwave"  # damaging lock
    acts = [a for _w, a in scenario._plausible_actions(state, chiyu)]
    assert {a.move_id for a in acts if a.kind == "move"} == {"heatwave"} and any(a.kind == "switch_unknown" for a in acts)
    chiyu.choice_lock = "snarl"
    acts = [a for _w, a in scenario._plausible_actions(state, chiyu)]
    assert {a.move_id for a in acts if a.kind == "move"} == {"snarl"}
    hands = state.unit("opp", 1)
    hands.encore = "fakeout"  # locked into a move that now fails: still the only move, switching allowed
    acts = [a for _w, a in scenario._plausible_actions(state, hands)]
    assert {a.move_id for a in acts if a.kind == "move"} == {"fakeout"}
    assert {a.target for a in acts if a.kind == "move"} == {("me", 0), ("me", 1)}
    assert any(a.kind == "switch_unknown" for a in acts) and not any(a.kind == "pass" for a in acts)
    for plan in scenario.opponent_scenarios(state, 30):
        assert plan.actions[1].move_id in ("fakeout", "") and plan.actions[0].move_id in ("snarl", "")
    empty = small_state([mon("Lucario"), mon("Garchomp")], [mon("Chi-Yu")])
    assert [a.kind for _w, a in scenario._plausible_actions(empty, empty.unit("opp", 1))] == ["pass"]


def test_encore_reads_a_move_executed_earlier_in_the_turn():
    hands, whimsicott = mon("Iron Hands"), mon("Scream Tail")  # Scream Tail's Encore is normal priority
    state = small_state([whimsicott, mon("Garchomp")], [mon("Chien-Pao"), hands])
    assert state.unit("opp", 1).last_move is None
    ours = (A("me", 0, "move", "encore", ("opp", 0)), A("me", 1, "pass"))
    theirs = (A("opp", 0, "move", "iciclecrash", ("me", 1)), A("opp", 1, "pass"))  # Chien-Pao is faster
    trace = scenario.simulate(state, ours, theirs, Fixed(fail={"flinch"}), sample_hp=False)
    assert trace.state.unit("opp", 0).encore == "iciclecrash"
    assert any("locked into Icicle Crash by Encore" in e.text for e in trace.events)


def test_encore_already_running_comes_from_the_log_and_ends_on_switch_or_end_event():
    log = ["|switch|p1a: Iron Hands|Iron Hands, L50|100/100", "|turn|1", "|move|p1a: Iron Hands|Fake Out|p2a: X",
           "|turn|2", "|-start|p1a: Iron Hands|Encore"]
    facts = scenario.log_members(log)[("p1", "ironhands")]
    assert (facts.encore, facts.encore_since) == ("fakeout", 2)
    assert scenario.log_members(log + ["|-end|p1a: Iron Hands|Encore"])[("p1", "ironhands")].encore is None
    assert scenario.log_members(log + ["|switch|p1a: Iron Hands|Iron Hands, L50|100/100"])[("p1", "ironhands")].encore is None
    renamed = ["|switch|p1a: Lando|Landorus-Therian, L50|100/100", "|turn|1", "|move|p1a: Lando|U-turn|p2a: X"]
    assert scenario.log_members(renamed)[("p1", "landorustherian")].last_move == "uturn"  # nickname -> species


def test_encore_mental_herb_and_prankster_vs_dark():
    hands = mon("Iron Hands")
    hands.item = "mentalherb"
    state = small_state([mon("Whimsicott"), mon("Garchomp")], [hands, mon("Incineroar")])
    state.unit("opp", 0).last_move = "closecombat"
    trace = scenario.simulate(state, (A("me", 0, "move", "encore", ("opp", 0)), A("me", 1, "pass")),
                              (A("opp", 0, "pass"), A("opp", 1, "pass")), Fixed(), sample_hp=False)
    assert any("Mental Herb cures Encore" in e.text for e in trace.events) and trace.state.unit("opp", 0).encore is None
    state.unit("opp", 1).last_move = "flareblitz"
    trace = scenario.simulate(state, (A("me", 0, "move", "encore", ("opp", 1)), A("me", 1, "pass")),
                              (A("opp", 0, "pass"), A("opp", 1, "pass")), Fixed(), sample_hp=False)
    assert any("Dark types" in e.text for e in trace.events)  # Prankster Encore fails on Dark-type Incineroar


def test_encore_label_is_conditional_when_the_target_may_move_first():
    from agent.pokemon.options import Option
    from agent.pokemon.analysis import BattleFacts
    state = small_state([mon("Scream Tail"), mon("Garchomp")], [mon("Chien-Pao"), mon("Incineroar")])
    facts = BattleFacts([u.mon for u in (state.unit("me", 0), state.unit("me", 1))],
                        [u.mon for u in (state.unit("opp", 0), state.unit("opp", 1))], Field(), Side(), Side(),
                        [True, True], [True, True], [0, 0], [0, 0])
    opts = {0: [Option("a1", "move", {"type": "move", "move_id": "encore", "target": 1}, "encore -> chienpao"),
                Option("a2", "move", {"type": "move", "move_id": "encore", "target": 2}, "encore -> incineroar")],
            1: [Option("b1", "pass", {"type": "pass"}, "pass")]}
    annotate.annotate_v3(opts, facts, state)
    assert "RISK" in opts[0][0].text and "moves first" in opts[0][0].text  # faster Chien-Pao may act first
    assert "RISK" in opts[0][1].text  # Incineroar's Fake Out (+3) goes before a normal-priority Encore


def test_good_as_gold_ignores_self_targeted_moves():
    gholdengo = mon("Gholdengo")
    assert mechanics.block_reason(gholdengo, "nastyplot", gholdengo, None, Field(), target_is_foe=False) is None


def test_multi_hit_moves_resolve_hit_by_hit():
    # Stamina: every hit raises Defense, so later hits do less
    bax, archaludon = mon("Baxcalibur"), mon("Archaludon")
    state = small_state([bax, mon("Garchomp")], [archaludon, mon("Incineroar")])
    hits = []

    class Spy(Fixed):
        def roll_hit(self, result, attacker, defender, move_id, index):
            hits.append(result.hi)
            return result.hi

        def hits(self, move_id, attacker, defender, default):
            return 5

    scenario.simulate(state, (A("me", 0, "move", "iciclespear", ("opp", 0)), A("me", 1, "pass")),
                      (A("opp", 0, "pass"), A("opp", 1, "pass")), Spy(), sample_hp=False)
    assert len(hits) == 5 and hits[0] > hits[1] > hits[2]
    # Focus Sash stops only the first hit of a multi-hit move
    garchomp = mon("Garchomp")  # Focus Sash; made fragile so one hit would KO it from full HP
    garchomp.stats["hp"] = garchomp.hp = 30
    state = small_state([mon("Baxcalibur"), mon("Incineroar")], [garchomp, mon("Amoonguss")])
    trace = scenario.simulate(state, (A("me", 0, "move", "iciclespear", ("opp", 0)), A("me", 1, "pass")),
                              (A("opp", 0, "pass"), A("opp", 1, "pass")), Spy(), sample_hp=False)
    assert any("Focus Sash" in e.text for e in trace.events) and trace.state.unit("opp", 0).mon.hp == 0
    # the attacker fainting from contact damage stops the sequence
    urshifu = mon("Urshifu-Rapid-Strike")
    urshifu.hp = 10
    hits.clear()
    state = small_state([urshifu, mon("Incineroar")], [mon("Amoonguss"), mon("Garchomp")])  # Rocky Helmet
    trace = scenario.simulate(state, (A("me", 0, "move", "surgingstrikes", ("opp", 0)), A("me", 1, "pass")),
                              (A("opp", 0, "pass"), A("opp", 1, "pass")), Spy(), sample_hp=False)
    assert len(hits) == 1 and any(e.kind == "faint" and e.actor.startswith("Urshifu") for e in trace.events)


def test_sitrus_berry_activates_between_hits_of_a_multi_hit_move():
    # recorded game 967c4053 turn 6: Scale Shot took Cresselia to 47%, the Sitrus Berry healed it to 72%
    # before hit 2. Here 4 hits of 15% from 55%: eaten after hit 1, so Cresselia survives
    # (eating it only after the move would have let the 4th hit KO it).
    cresselia = mon("Cresselia", item="sitrusberry")
    top = cresselia.max_hp
    start, per_hit = top * 55 // 100, top * 15 // 100
    cresselia.hp = start

    class FourHits(Fixed):
        def roll_hit(self, result, attacker, defender, move_id, index):
            return per_hit

        def hits(self, move_id, attacker, defender, default):
            return 4

    state = small_state([mon("Dragonite"), mon("Iron Hands")], [cresselia, mon("Garchomp")])
    trace = scenario.simulate(state, (A("me", 0, "move", "scaleshot", ("opp", 0)), A("me", 1, "pass")),
                              (A("opp", 0, "pass"), A("opp", 1, "pass")), FourHits(), sample_hp=False)
    after = trace.state.unit("opp", 0).mon
    assert after.item == "" and any("Sitrus Berry" in e.text for e in trace.events)
    assert after.hp == start - per_hit + top // 4 - 3 * per_hit


def test_incomplete_analysis_is_never_zero_risk():
    _data, _obs, _facts, options, turn = recorded("follow_me_moonblast")
    analysis = scenario.analyze(turn, options, samples=8, budget=0.0)
    assert scenario.robust_pair(analysis) is None  # nothing complete: the fallback must not trust it
    lines = "\n".join(scenario.analysis_lines(analysis, turn))
    assert "Partial analysis" in lines or not analysis.pairs
    empty = scenario.Cell("P", "S", 32, 0, [], {}, {}, [])
    assert empty.support == "unavailable" and "NOT ANALYSED" in scenario.cell_text(empty, turn)


def test_counts_are_sampled_frequencies():
    _data, _obs, _facts, options, turn = recorded("follow_me_moonblast")
    analysis = scenario.analyze(turn, options, samples=16)
    text = "\n".join(scenario.analysis_lines(analysis, turn))
    assert "16/16" in text and "not certainties" in text and "%" not in text.split("Your pairs")[1].split("faint")[1][:12]


class _Raises(Provider):
    def __init__(self, first_answer):
        super().__init__(battle=[first_answer])
        self.n = 0

    def complete_structured(self, messages, schema_name, schema, *, timeout=None):
        self.n += 1
        if self.n > 1:
            from examples.llm.providers import ProviderError
            raise ProviderError("simulated review failure")
        return super().complete_structured(messages, schema_name, schema, timeout=timeout)


def test_review_triggers_only_on_the_chosen_pair(tmp_path):
    data, state = _battle()
    # a safe, analysed pair: risk elsewhere in the table is no reason for a second call
    agent = _v3_agent(Provider(battle=[("a2", "b7"), ("a2", "b7")]), tmp_path)
    agent.opponent_preview = data["opponent_preview"]
    agent.choose_action(state, _ctx())
    record = agent.log.records[-1]
    review = record["review"] or {}
    if record["chosen_was_analysed"]:
        assert not review.get("attempts") and not review.get("triggers")
    # an option marked INEFFECTIVE in the chosen pair contradicts a verified rule: review
    agent = _v3_agent(Provider(battle=[("a5", "b2"), ("a2", "b2")]), tmp_path)
    agent.opponent_preview = data["opponent_preview"]
    action = agent.choose_action(state, _ctx())
    record = agent.log.records[-1]
    assert any("INEFFECTIVE" in t for t in record["review"]["triggers"]) and record["review"]["attempts"]
    assert getattr(action, "action", action)["slot_0"]["move_id"] == "reflect"  # the reviewed answer


def test_review_failure_keeps_the_first_answer(tmp_path):
    data, state = _battle()
    agent = _v3_agent(_Raises(("a5", "b2")), tmp_path)  # Thunder Wave is INEFFECTIVE here: review, which fails
    agent.opponent_preview = data["opponent_preview"]
    action = agent.choose_action(state, _ctx())
    record = agent.log.records[-1]
    assert not record["fallback"] and record["review"]["triggers"]
    payload = getattr(action, "action", action)
    assert payload["slot_0"]["move_id"] == "thunderwave"  # first valid answer kept, no fallback


class _Reasons(Provider):
    """Each battle answer carries its own public reason: 'reason 1', 'reason 2', ..."""

    def complete_structured(self, messages, schema_name, schema, *, timeout=None):
        answer = super().complete_structured(messages, schema_name, schema, timeout=timeout)
        if schema_name == "doubles_turn":
            answer["public_reason"] = f"reason {len(self.calls)}"
        return answer


def test_console_shows_the_reason_sent_with_a_reviewed_action(tmp_path, capsys):
    data, state = _battle()
    agent = PokemonAgent(_Reasons(battle=[("a5", "b2"), ("a2", "b2")]), log=Log(), book=CardBook(), verbose=True,
                         use_clock=False, reflect=False, memory_dir=tmp_path, ab=False, teambuild=False, profile="v3")
    agent.opponent_preview = data["opponent_preview"]  # Thunder Wave is INEFFECTIVE: the review picks Reflect
    action = agent.choose_action(state, _ctx())
    assert getattr(action, "action", action)["slot_0"]["move_id"] == "reflect"
    assert action.reasoning_summary == "reason 2"
    line = [l for l in capsys.readouterr().out.splitlines() if l.startswith("[pokemon] turn")][-1]
    assert '"reflect"' in line and line.endswith("reason 2")  # not the first answer's 'reason 1'


def test_every_card_in_the_pool_is_classified_for_the_simulator():
    from agent.pokemon import support
    rows = support.matrix(CATALOG)
    unsupported = [r for r in rows if r["support"] == "unsupported"]
    assert not unsupported, f"classify these in agent/pokemon/support.py: {unsupported}"
    assert {r["support"] for r in rows} <= {"supported", "partial"}


def test_unmodelled_effects_that_change_the_turn_mark_the_cell_partial():
    lando = mon("Landorus-Therian")
    state = small_state([mon("Garchomp"), mon("Incineroar")], [lando, mon("Chien-Pao")])
    cell = scenario.run_cell(state, (A("me", 0, "pass"), A("me", 1, "pass")),
                             scenario.Scenario("S", "t", (A("opp", 0, "move", "uturn", ("me", 0)), A("opp", 1, "pass"))),
                             4, 1, "P")
    assert cell.support == "partial" and any("switch-out" in p for p in cell.partial)
