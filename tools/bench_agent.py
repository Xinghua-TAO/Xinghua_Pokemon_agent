"""The benchmark wrapper agent: plays a frozen schedule of head-to-head games.

    BENCH_SCHEDULE=bench/schedules/<name>.json \\
        python -m agent --match --agent tools.bench_agent      # test matches only (no --tournament)

The runtime creates one wrapper per game seat (in its own process). On the
first decision the wrapper
  1. claims the game's schedule slot: the first of the two seats to arrive
     takes the next unclaimed slot (a locked claims file), the other seat reads
     the same slot. Every claimed slot counts toward the cap; past the cap a
     game is played by V2_BASELINE on both seats and marked unscheduled;
  2. reads who drafts first from the draft observation and gives V3_NEXT the
     seat the slot requires (the schedule balances who drafts first);
  3. loads that seat's frozen build (tools/bench_loader.py) and hands it every
     decision unchanged: same observation, same legal actions, its own prompts,
     its own traces and an empty memory directory for this game.
It records, outside the build: each decision (sequence number, phase, turn,
state version, submitted action, time, model calls and tokens), action
results, and at the end the official result plus the final observation, with
completeness flags. Token usage is read from each OpenAI response through an
httpx event hook on the build's provider; the build's code is not changed.
Information boundary: each build sees only its own seat's state; joined
two-seat data is for offline evaluation only.
"""

from __future__ import annotations

import fcntl
import json
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@contextmanager
def _locked(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def load_schedule(path: Path) -> dict:
    schedule = json.loads(path.read_text())
    from tools.bench_schedule import schedule_hash
    if schedule_hash(schedule) != schedule.get("hash"):
        raise RuntimeError(f"{path} was modified after it was frozen")
    return schedule


def run_dir(schedule: dict) -> Path:
    return ROOT / "bench" / "runs" / schedule["name"]


def claim_slot(schedule: dict, session_id: str) -> dict:
    """The slot of this game (both seats get the same one)."""
    claims_path = run_dir(schedule) / "claims.json"
    with _locked(claims_path):
        claims = json.loads(claims_path.read_text()) if claims_path.exists() else {"claims": {}}
        if session_id in claims["claims"]:
            return claims["claims"][session_id]
        used = {c["slot"] for c in claims["claims"].values() if c.get("slot")}
        free = [s for s in schedule["slots"] if s["slot"] not in used]
        entry = {"session_id": session_id, "claimed_at": _now()}
        if free:
            entry.update(free[0])
        else:
            entry.update(slot=None, matchup="UNSCHEDULED", next_drafts_first=None)
        claims["claims"][session_id] = entry
        tmp = claims_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(claims, indent=1))
        os.replace(tmp, claims_path)
        return entry


class UsageMeter:
    """Model calls and tokens, read from the OpenAI responses of a build's providers."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self._lock = threading.Lock()

    def attach(self, provider) -> None:
        client = getattr(provider, "_http", None)
        if client is None or getattr(client, "_bench_metered", False):
            return

        def hook(response) -> None:
            try:
                response.read()
                usage = (response.json() or {}).get("usage") or {}
            except Exception:  # noqa: BLE001 - metering must never affect the game
                usage = {}
            with self._lock:
                self.calls.append({"t": time.monotonic(), "status": response.status_code,
                                   "model": getattr(provider, "model", None),
                                   "input_tokens": usage.get("prompt_tokens"),
                                   "output_tokens": usage.get("completion_tokens"),
                                   "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get(
                                       "reasoning_tokens")})

        client.event_hooks.setdefault("response", []).append(hook)
        client._bench_metered = True

    def since(self, start: int) -> list[dict]:
        with self._lock:
            return self.calls[start:]


class BenchRouter:
    def __init__(self) -> None:
        self.schedule = load_schedule(Path(os.environ["BENCH_SCHEDULE"]))
        self.dir = run_dir(self.schedule)
        self.agent = None
        self.slot: dict | None = None
        self.label = ""
        self.build_id = ""
        self.opponent_label = ""
        self.seq = 0
        self.meter = UsageMeter()
        self.raw_path: Path | None = None
        self.started = None
        self.decisions: list[dict] = []
        self.last_clock: dict = {}
        self.ended = False

    # ---------------------------------------------------------------- setup

    def _setup(self, state, context) -> None:
        from tools.bench_loader import load_build, sanitize_env
        removed = sanitize_env()
        self.slot = claim_slot(self.schedule, context.session_id)
        obs = (state.raw or {}).get("observation") or {}
        first = obs.get("first_drafter")
        builds = self.schedule["builds"]
        if self.slot["matchup"] == "UNSCHEDULED":
            self.label, self.opponent_label, assignment = "V2_BASELINE", "V2_BASELINE", "unscheduled (past the cap)"
        else:
            baseline = self.schedule["matchups"][self.slot["matchup"]]["baseline"]
            if first:
                i_draft_first = first == context.agent_id
                is_next = i_draft_first == bool(self.slot["next_drafts_first"])
                assignment = "by actual first drafter"
            else:  # no draft observation (should not happen): fall back to the seat, and say so
                is_next = (context.seat_position or 0) == 0
                assignment = "by seat (first drafter unknown)"
            self.label, self.opponent_label = ("V3_NEXT", baseline) if is_next else (baseline, "V3_NEXT")
        self.build_id = builds[self.label]["build_id"]
        module = load_build(self.build_id)
        traces = self.dir / "traces" / self.build_id
        memory = self.dir / "memory" / self.build_id / context.session_id
        memory.mkdir(parents=True, exist_ok=True)
        self.agent = module.PokemonAgent(log=module.DecisionLog(traces), memory_dir=memory, reflect=False, ab=False,
                                         teambuild=False, profile=builds[self.label]["profile"])
        for provider in {id(p): p for p in (self.agent.provider, self.agent.draft_provider) if p}.values():
            self.meter.attach(provider)
        self.raw_path = self.dir / "raw" / f"{context.session_id}_seat{context.seat_position}.jsonl"
        self._write({"kind": "setup", "slot": self.slot, "label": self.label, "build_id": self.build_id,
                     "opponent_label": self.opponent_label,
                     "opponent_build_id": builds[self.opponent_label]["build_id"], "assignment": assignment,
                     "first_drafter": first, "agent_id": context.agent_id, "seat": context.seat_position,
                     "schedule": self.schedule["name"], "schedule_hash": self.schedule["hash"],
                     "removed_env": sorted(removed), "model_env": {k: os.environ.get(k) for k in (
                         "POKEMON_MODEL", "POKEMON_REASONING_EFFORT", "POKEMON_DRAFT_MODEL",
                         "POKEMON_DRAFT_REASONING_EFFORT")}})

    def _write(self, record: dict) -> None:
        try:
            self.raw_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.raw_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": _now(), **record}, ensure_ascii=False, default=str) + "\n")
        except Exception:  # noqa: BLE001 - recording must never cost a move
            pass

    # ---------------------------------------------------------------- runtime hooks

    def choose_action(self, state, context):
        if not (context.game_type or "").startswith("pokemon"):
            return state.legal_actions[0]  # the benchmark only covers Pokémon
        if self.agent is None:
            self._setup(state, context)
        self.seq += 1
        before = len(self.meter.calls)
        started = time.monotonic()
        error = None
        try:
            action = self.agent.choose_action(state, context)
        except Exception as exc:  # noqa: BLE001 - recorded, then re-raised: a crash counts against the build
            error = f"{type(exc).__name__}: {exc}"
            self._write({"kind": "crash", "seq": self.seq, "error": error})
            raise
        seconds = round(time.monotonic() - started, 3)
        calls = self.meter.since(before)
        obs = (state.raw or {}).get("observation") or {}
        self.last_clock = obs.get("clock") or self.last_clock
        submitted = getattr(action, "action", None) or getattr(action, "input", None) or action
        record = {"kind": "decision", "seq": self.seq, "phase": state.phase, "turn": obs.get("turn"),
                  "pick_number": obs.get("pick_number"), "state_version": (state.raw or {}).get("state_version"),
                  "seconds": seconds, "calls": len(calls),
                  "input_tokens": sum(c.get("input_tokens") or 0 for c in calls),
                  "output_tokens": sum(c.get("output_tokens") or 0 for c in calls),
                  "submitted": submitted, "clock": obs.get("clock"), "raw_state": state.raw}
        self.decisions.append({k: record[k] for k in ("phase", "seconds", "calls", "input_tokens", "output_tokens")})
        self._write(record)
        return action

    def choose_message(self, state, context):
        from altruagent import TERMINATE_MESSAGING
        return TERMINATE_MESSAGING

    def on_action_result(self, result, context) -> None:
        if self.raw_path is not None:
            self._write({"kind": "action_result", "seq": self.seq, "result": result})
        handler = getattr(self.agent, "on_action_result", None)
        if callable(handler):
            handler(result, context)

    def on_game_end(self, final_state, context) -> None:
        if self.agent is None or self.ended:
            return  # never played, or a duplicate completion callback
        self.ended = True
        from altruagent.worker import game_outcome
        outcome = game_outcome(final_state, context.agent_id)
        final_result = getattr(final_state, "final_result", None) or {}
        raw = getattr(final_state, "raw", None) or {}
        obs = raw.get("observation") or {}
        log = obs.get("protocol_log") or []
        complete = {"official_result": outcome in ("won", "lost", "drew"),
                    "final_observation": bool(obs),
                    "final_turn_in_log": any(line.startswith(("|win|", "|tie")) for line in log)}
        self._write({"kind": "game_end", "outcome": outcome, "final_result": final_result,
                     "termination": getattr(final_state, "termination_reason", None)
                     or final_result.get("termination_reason"), "final_raw_state": raw, "complete": complete})
        try:
            handler = getattr(self.agent, "on_game_end", None)
            if callable(handler):
                handler(final_state, context)
        finally:
            self._result_row(context, outcome, final_result, complete)

    def _result_row(self, context, outcome, final_result: dict, complete: dict) -> None:
        score = {"won": 1.0, "lost": 0.0, "drew": 0.5}.get(outcome)
        by_phase: dict[str, list[float]] = {}
        for d in self.decisions:
            phase = "battle" if d["phase"] == "moving" else d["phase"]
            by_phase.setdefault(phase, []).append(d["seconds"])
        fallbacks = (self.agent.record or {}).get("fallbacks", 0) if getattr(self.agent, "record", None) else None
        row = {"t": _now(), "schedule": self.schedule["name"], "slot": self.slot.get("slot"),
               "matchup": self.slot.get("matchup"), "stratum": self.slot.get("stratum"),
               "session_id": context.session_id, "seat": context.seat_position, "agent_id": context.agent_id,
               "label": self.label, "build_id": self.build_id, "opponent_label": self.opponent_label,
               "planned_next_drafts_first": self.slot.get("next_drafts_first"),
               "drafted_first": (self.agent.record or {}).get("drafted_first"),
               "outcome": outcome, "score": score,
               "termination": final_result.get("termination_reason"), "winner_agent_id": final_result.get(
                   "winner_agent_id"), "bank_seconds_left": (self.last_clock or {}).get("bank_seconds_left"),
               "fallbacks": fallbacks, "decisions": len(self.decisions), "seconds_by_phase": by_phase,
               "calls": sum(d["calls"] for d in self.decisions),
               "input_tokens": sum(d["input_tokens"] for d in self.decisions),
               "output_tokens": sum(d["output_tokens"] for d in self.decisions), "complete": complete}
        path = self.dir / "results.jsonl"
        with _locked(path):
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def create_agent():
    return BenchRouter()
