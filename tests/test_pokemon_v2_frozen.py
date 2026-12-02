"""v2 is the frozen baseline: v3 work must not change what v2 shows or plays.

tests/fixtures/v2_golden.json holds, for recorded states, the exact text v2
showed the model and the fallback action it played, captured before any v3
change (2026-11-30, commit dc9ff6b). Regenerate only for a deliberate v2
change:  UPDATE_GOLDEN=1 python -m pytest tests/test_pokemon_v2_frozen.py
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from altruagent import DecisionContext, GameState
from agent.pokemon.agent import PokemonAgent
from agent.pokemon.cards import CardBook

ROOT = Path(__file__).resolve().parents[1]
STATES = ROOT / "tools" / "eval_states"
FIXTURE = ROOT / "tests" / "fixtures" / "pokemon_008ad4ea_seat1_draft_preview.json"
GOLDEN = ROOT / "tests" / "fixtures" / "v2_golden.json"


class _Capture:
    def __init__(self) -> None:
        self.records: list[dict] = []

    def write(self, context, record) -> None:
        self.records.append(record)


def _context(raw: dict, seat: int) -> DecisionContext:
    return DecisionContext(session_id=raw.get("session_id", "golden"), tournament_id=None,
                           game_type=raw.get("game_type"),
                           agent_id=(raw.get("current_actor") or {}).get("agent_id", ""), seat_position=seat)


def _agent(capture: _Capture, tmp: Path, **kwargs) -> PokemonAgent:
    return PokemonAgent(provider=False, log=capture, book=CardBook(catalog_path=tmp / "catalog.json"),
                        verbose=False, use_clock=False, memory_dir=tmp, reflect=False, teambuild=False, ab=False,
                        **{"profile": "v2", **kwargs})


def snapshots(**kwargs) -> dict:
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # Seed the temp catalog with the real one so set lookups match the live agent.
        (tmp / "catalog.json").write_text((ROOT / "agent/pokemon/data/card_catalog.json").read_text())
        for path in sorted(STATES.glob("*.json")):
            data = json.loads(path.read_text())
            capture = _Capture()
            agent = _agent(capture, tmp, **kwargs)
            agent.opponent_preview = data.get("opponent_preview") or []
            agent.choose_action(GameState.from_mcp_state(data["raw_state"]), _context(data["raw_state"], data["seat"]))
            out[f"battle/{path.stem}"] = {"view": capture.records[-1]["view"], "action": capture.records[-1]["action"]}
        data = json.loads(FIXTURE.read_text())
        capture = _Capture()
        agent = _agent(capture, tmp, **kwargs)
        for raw in data["draft_states"] + [data["preview_state"]]:
            agent.choose_action(GameState.from_mcp_state(raw), _context(raw, data["seat"]))
        for index, record in enumerate(capture.records):
            out[f"{record['phase']}/{index}"] = {"view": record["view"], "action": record["action"]}
    return out


def test_v2_views_and_fallbacks_are_unchanged():
    current = snapshots()
    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN.write_text(json.dumps(current, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert sorted(current) == sorted(golden)
    for key in golden:
        assert current[key]["view"] == golden[key]["view"], f"v2 view changed: {key}"
        assert current[key]["action"] == golden[key]["action"], f"v2 action changed: {key}"
