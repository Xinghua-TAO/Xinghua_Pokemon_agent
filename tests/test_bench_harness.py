"""The benchmark wrapper and schedule tools, offline (no model calls, no platform)."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from altruagent import DecisionContext, GameState
from tools import bench_agent, bench_schedule

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "pokemon_008ad4ea_seat1_draft_preview.json"
NAME = "pytest-harness"


def _builds() -> dict:
    manifests = {json.loads(p.read_text())["label"]: json.loads(p.read_text())
                 for p in sorted((ROOT / "bench" / "manifests").glob("*.json"))}
    if not {"V2_BASELINE", "V3_BASELINE"} <= set(manifests):
        pytest.skip("frozen baseline builds are not present (run tools.agent_benchmark freeze)")
    pick = lambda label: {"build_id": manifests[label]["build_id"], "profile": manifests[label]["profile"]}
    # the candidate is played by the frozen 3.1 build here: this tests the plumbing, not the agent
    return {"V3_NEXT": pick("V3_BASELINE"), "V3_BASELINE": pick("V3_BASELINE"), "V2_BASELINE": pick("V2_BASELINE")}


@pytest.fixture
def schedule(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)  # code fallback only: no model calls
    sched = {"name": NAME, "builds": _builds(),
             "matchups": {"A": {"candidate": "V3_NEXT", "baseline": "V3_BASELINE"},
                          "B": {"candidate": "V3_NEXT", "baseline": "V2_BASELINE"}},
             "slots": [{"slot": 1, "matchup": "B", "next_drafts_first": False, "stratum": "B-NEXT second"}],
             "analysis_plan": bench_schedule.ANALYSIS_PLAN}
    sched["hash"] = bench_schedule.schedule_hash(sched)
    path = tmp_path / "schedule.json"
    path.write_text(json.dumps(sched))
    monkeypatch.setenv("BENCH_SCHEDULE", str(path))
    run = ROOT / "bench" / "runs" / NAME
    shutil.rmtree(run, ignore_errors=True)
    yield path
    shutil.rmtree(run, ignore_errors=True)
    (ROOT / "bench" / "reports" / f"{NAME}.json").unlink(missing_ok=True)


def _ctx(agent_id: str, seat: int) -> DecisionContext:
    return DecisionContext(session_id="session-harness", tournament_id=None, game_type="pokemon_vgc_doubles_draft",
                           agent_id=agent_id, seat_position=seat)


def test_seats_share_a_slot_and_the_candidate_takes_the_scheduled_draft_side(schedule):
    fixture = json.loads(FIXTURE.read_text())
    raw = copy.deepcopy(fixture["draft_states"][0])
    first = raw["observation"]["first_drafter"]
    a, b = bench_agent.BenchRouter(), bench_agent.BenchRouter()
    a.choose_action(GameState.from_mcp_state(raw), _ctx(first, 0))  # this seat drafts first
    raw_b = copy.deepcopy(raw)
    a_id = "someone-else"
    b.choose_action(GameState.from_mcp_state(raw_b), _ctx(a_id, 1))
    assert a.slot["slot"] == b.slot["slot"] == 1
    # slot 1 wants V3_NEXT to draft SECOND: the first drafter plays the baseline (V2 in matchup B)
    assert (a.label, b.label) == ("V2_BASELINE", "V3_NEXT")
    lines = [json.loads(l) for l in a.raw_path.read_text().splitlines()]
    assert [l["kind"] for l in lines] == ["setup", "decision"] and lines[1]["seq"] == 1
    assert lines[0]["opponent_label"] == "V3_NEXT" and "removed_env" in lines[0]


def test_terminal_state_and_official_result_are_saved_once(schedule):
    fixture = json.loads(FIXTURE.read_text())
    raw = copy.deepcopy(fixture["draft_states"][0])
    first = raw["observation"]["first_drafter"]
    router = bench_agent.BenchRouter()
    context = _ctx(first, 0)
    router.choose_action(GameState.from_mcp_state(raw), context)
    final_obs = {"protocol_log": ["|turn|7", "|move|p1a: Iron Valiant|Moonblast|p2a: Great Tusk",
                                  "|-damage|p2a: Great Tusk|0 fnt", "|faint|p2a: Great Tusk", "|win|me"]}
    final_state = SimpleNamespace(final_result={"winner_agent_id": first, "returns": {first: 1.0},
                                                "termination_reason": "completed", "is_terminal": True},
                                  returns={first: 1.0}, termination_reason="completed",
                                  raw={"observation": final_obs})
    router.on_game_end(final_state, context)
    router.on_game_end(final_state, context)  # a duplicate completion callback
    rows = [json.loads(l) for l in (ROOT / "bench/runs" / NAME / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["outcome"] == "won" and rows[0]["score"] == 1.0
    assert rows[0]["complete"] == {"official_result": True, "final_observation": True, "final_turn_in_log": True}
    end = [json.loads(l) for l in router.raw_path.read_text().splitlines() if '"game_end"' in l]
    assert len(end) == 1 and "|faint|p2a: Great Tusk" in end[0]["final_raw_state"]["observation"]["protocol_log"]
    assert bench_schedule.report(schedule) == 0


def test_a_modified_schedule_is_refused(schedule):
    data = json.loads(schedule.read_text())
    data["slots"][0]["next_drafts_first"] = True  # edited after freezing
    schedule.write_text(json.dumps(data))
    with pytest.raises(RuntimeError):
        bench_agent.BenchRouter()


def test_confirmation_sizing_is_monotone():
    sizes = [bench_schedule.required_games(p) for p in (0.55, 0.6, 0.65, 0.7)]
    assert sizes == sorted(sizes, reverse=True) and 200 < sizes[1] < 400
