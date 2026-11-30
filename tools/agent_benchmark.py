"""Frozen agent builds and the head-to-head benchmark between them.

    python -m tools.agent_benchmark freeze --config bench/config.json [--only V3_NEXT]
    python -m tools.agent_benchmark validate --manifest bench/manifests/<BUILD_ID>.json
    python -m tools.agent_benchmark plan --name <schedule> [--seed N]
    python -m tools.agent_benchmark run --schedule bench/schedules/<schedule>.json
    python -m tools.agent_benchmark report --schedule bench/schedules/<schedule>.json

freeze: copies each configured build's `agent` package (from a git commit, or
from the working tree including uncommitted changes) to
bench/builds/<BUILD_ID>/src, makes it read-only, keeps the exact bytes in
source.tar.gz, and writes bench/manifests/<BUILD_ID>.json. BUILD_ID is the
label plus a hash of the source, so it changes whenever the code does.

validate: re-hashes a build, checks it is still read-only, and replays the
deterministic fixtures (recorded states, code fallback, no model) to check
the build still shows and plays exactly what it did when frozen. A v2 build
is also checked against tests/fixtures/v2_golden.json. Matching fixtures do
not mean a stochastic model will choose identically.

plan / run / report: see docs/benchmark.md.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import random
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench"
BUILDS = BENCH / "builds"
MANIFESTS = BENCH / "manifests"
SCHEDULES = BENCH / "schedules"
RUNS = BENCH / "runs"
STATES = ROOT / "tools" / "eval_states"
FIXTURE = ROOT / "tests" / "fixtures" / "pokemon_008ad4ea_seat1_draft_preview.json"
MODEL_ENV = ("POKEMON_MODEL", "POKEMON_REASONING_EFFORT", "POKEMON_DRAFT_MODEL", "POKEMON_DRAFT_REASONING_EFFORT",
             "POKEMON_REFLECT", "OPENAI_BASE_URL")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tree_hash(root: Path, exclude: tuple[str, ...] = ()) -> tuple[str, dict[str, str]]:
    """sha256 over (relative path, file sha256) of every file, sorted; plus the per-file hashes."""
    files = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        if "__pycache__" in rel or rel.endswith(".pyc") or any(rel.startswith(e) for e in exclude):
            continue
        files[rel] = _sha_bytes(path.read_bytes())
    digest = hashlib.sha256("\n".join(f"{k} {v}" for k, v in files.items()).encode()).hexdigest()
    return digest, files


def _copy_source(spec: dict, dest: Path) -> dict:
    """Put the build's `agent` package into dest/agent. Returns provenance info."""
    dest.mkdir(parents=True)
    if spec.get("worktree"):
        shutil.copytree(ROOT / "agent", dest / "agent", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        head = _git("rev-parse", "HEAD").strip()
        patch = _git("diff", "HEAD", "--", "agent").encode()
        untracked = [f for f in _git("ls-files", "--others", "--exclude-standard", "agent").splitlines() if f]
        return {"source": "working tree", "base_commit": head, "dirty_patch_sha256": _sha_bytes(patch) if patch else None,
                "dirty_patch": patch.decode() if patch else "", "untracked_files": untracked}
    commit = _git("rev-parse", spec["commit"]).strip()
    archive = subprocess.run(["git", "archive", commit, "agent"], cwd=ROOT, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(dest, filter="data")
    return {"source": "git commit", "commit": commit, "dirty_patch_sha256": None, "dirty_patch": "",
            "untracked_files": []}


def _make_read_only(root: Path) -> None:
    for pycache in [p for p in root.rglob("__pycache__") if p.is_dir()]:
        shutil.rmtree(pycache)
    for path in sorted([root, *root.rglob("*")], key=lambda p: len(p.parts), reverse=True):
        mode = path.stat().st_mode
        path.chmod(stat.S_IMODE(mode) & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def _runtime_identity() -> dict:
    shared = {}
    for rel in sorted([p.relative_to(ROOT).as_posix() for p in (ROOT / "altruagent").glob("*.py")]
                      + ["examples/llm/providers.py"]):
        shared[rel] = _sha_bytes((ROOT / rel).read_bytes())
    try:
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True,
                                timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        freeze = ""
    return {"python": platform.python_version(), "pip_freeze_sha256": _sha_bytes(freeze.encode()),
            "shared_runtime_sha256": hashlib.sha256(json.dumps(shared, sort_keys=True).encode()).hexdigest(),
            "shared_runtime_files": shared}


# ------------------------------------------------------------------ deterministic fixtures

class _Capture:
    def __init__(self) -> None:
        self.records: list[dict] = []

    def write(self, context, record) -> None:
        self.records.append(record)


def fixture_outputs(build_id: str, profile: str) -> dict:
    """What the build shows and plays (code fallback, no model) on the recorded fixtures."""
    from altruagent import DecisionContext, GameState
    from tools.bench_loader import load_build, sanitize_env

    sanitize_env()
    module = load_build(build_id)
    cards = sys.modules[module.__name__.rsplit(".", 1)[0] + ".cards"]
    out = {}

    def context(raw: dict, seat: int):
        return DecisionContext(session_id=raw.get("session_id", "fixture"), tournament_id=None,
                               game_type=raw.get("game_type"),
                               agent_id=(raw.get("current_actor") or {}).get("agent_id", ""), seat_position=seat)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        catalog = BUILDS / build_id / "src" / "agent" / "pokemon" / "data" / "card_catalog.json"
        (tmp / "catalog.json").write_bytes(catalog.read_bytes())

        def make(capture):
            return module.PokemonAgent(provider=False, log=capture, book=cards.CardBook(catalog_path=tmp / "catalog.json"),
                                       verbose=False, use_clock=False, memory_dir=tmp, reflect=False, ab=False,
                                       teambuild=False, profile=profile)

        for path in sorted(STATES.glob("*.json")):
            data = json.loads(path.read_text())
            capture = _Capture()
            agent = make(capture)
            agent.opponent_preview = data.get("opponent_preview") or []
            agent.choose_action(GameState.from_mcp_state(data["raw_state"]), context(data["raw_state"], data["seat"]))
            out[f"battle/{path.stem}"] = {"view": capture.records[-1]["view"], "action": capture.records[-1]["action"]}
        data = json.loads(FIXTURE.read_text())
        capture = _Capture()
        agent = make(capture)
        for raw in data["draft_states"] + [data["preview_state"]]:
            agent.choose_action(GameState.from_mcp_state(raw), context(raw, data["seat"]))
        for index, record in enumerate(capture.records):
            out[f"{record['phase']}/{index}"] = {"view": record["view"], "action": record["action"]}
    return out


# ------------------------------------------------------------------ freeze / validate

def freeze(config_path: Path, only: list[str] | None = None) -> list[str]:
    config = json.loads(config_path.read_text())
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    BUILDS.mkdir(parents=True, exist_ok=True)
    made = []
    for label, spec in config["builds"].items():
        if only and label not in only:
            continue
        tmp = BUILDS / f".tmp-{label}"
        if tmp.exists():
            shutil.rmtree(tmp)
        provenance = _copy_source(spec, tmp / "src")
        digest, files = tree_hash(tmp / "src" / "agent")
        build_id = f"{label}-{digest[:12]}"
        target = BUILDS / build_id
        if target.exists():  # identical source already frozen under this id
            shutil.rmtree(tmp)
            print(f"{build_id}: already frozen (same source hash)")
            made.append(build_id)
            continue
        tmp.rename(target)
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
            tar.add(target / "src" / "agent", arcname="agent",
                    filter=lambda info: None if "__pycache__" in info.name else info)
        (target / "source.tar.gz").write_bytes(buffer.getvalue())
        if provenance["dirty_patch"]:
            (target / "dirty.patch").write_text(provenance["dirty_patch"])
        for writable in ("logs", "memory"):
            (target / "src" / writable).mkdir(exist_ok=True)
        (target / "source.tar.gz").chmod(0o444)
        _make_read_only(target / "src" / "agent")
        golden = fixture_outputs(build_id, spec["profile"])
        _make_read_only(target / "src" / "agent")  # again, in case anything was written while loading
        golden_bytes = json.dumps(golden, ensure_ascii=False, sort_keys=True).encode()
        (target / "fixtures.json").write_bytes(golden_bytes)
        (target / "fixtures.json").chmod(0o444)
        module = sys.modules[f"bench_{build_id.replace('-', '_')}.pokemon.agent"]
        profiles = sys.modules[module.__name__.rsplit(".", 1)[0] + ".profile"]
        profile = profiles.PROFILES[spec["profile"]]
        manifest = {
            "build_id": build_id, "label": label, "created_at": _now(), "role": spec.get("role", ""),
            "note": spec.get("note", ""), "profile": spec["profile"],
            "profile_settings": dict(profile.__dict__), "revision": getattr(profile, "revision", ""),
            **{k: v for k, v in provenance.items() if k != "dirty_patch"},
            "source_sha256": digest, "source_archive_sha256": _sha_bytes((target / "source.tar.gz").read_bytes()),
            "files": files,
            "prompt_sha256": {k: v for k, v in files.items() if k.startswith("pokemon/prompts/")},
            "card_catalog_sha256": files.get("pokemon/data/card_catalog.json"),
            "fixtures_sha256": _sha_bytes(golden_bytes),
            "time_limits": {k: getattr(module, k) for k in ("DRAFT_BUDGET", "PREVIEW_BUDGET", "TURN_BUDGET",
                                                             "CLOCK_MARGIN", "FAST_RESERVE", "LOW_BANK")
                            if hasattr(module, k)},
            "model_environment": {k: os.environ.get(k) for k in MODEL_ENV},
            "sanitized_environment": list(__import__("tools.bench_loader", fromlist=["SANITIZED_ENV"]).SANITIZED_ENV),
            "memory_policy": "self-play sends no opponent names, so cross-game memory is off; each build has its "
                             "own empty memory directory (src/memory)",
            "rules": {"format": "gen9vgc2025regi (as reported by the platform)",
                      "simulator_revision": "unknown (platform-hosted Pokémon Showdown)"},
            "runtime": _runtime_identity(),
        }
        (MANIFESTS / f"{build_id}.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
        print(f"{build_id}: frozen ({provenance['source']}, {len(files)} files)")
        made.append(build_id)
    return made


def validate(manifest_path: Path) -> bool:
    manifest = json.loads(manifest_path.read_text())
    build_id = manifest["build_id"]
    root = BUILDS / build_id
    problems = []
    if not root.exists():
        print(f"{build_id}: NOT FROZEN HERE (run freeze; the manifest records commit and patch)")
        return False
    digest, files = tree_hash(root / "src" / "agent")
    if digest != manifest["source_sha256"]:
        changed = sorted(k for k in set(files) | set(manifest["files"]) if files.get(k) != manifest["files"].get(k))
        problems.append(f"source changed: {changed[:8]}")
    # Files must be read-only. (Directory permissions are not checked: this development environment resets
    # them between commands. The source hash above is the guarantee that nothing changed.)
    writable = [p for p in (root / "src" / "agent").rglob("*") if p.is_file() and p.stat().st_mode & stat.S_IWUSR]
    if writable:
        problems.append(f"{len(writable)} source files are writable")
    if _sha_bytes((root / "source.tar.gz").read_bytes()) != manifest["source_archive_sha256"]:
        problems.append("source archive changed")
    now = fixture_outputs(build_id, manifest["profile"])
    frozen = json.loads((root / "fixtures.json").read_text())
    diff = sorted(k for k in set(now) | set(frozen) if now.get(k) != frozen.get(k))
    if diff:
        problems.append(f"fixture outputs differ: {diff}")
    if manifest["profile"] == "v2":
        golden = json.loads((ROOT / "tests" / "fixtures" / "v2_golden.json").read_text())
        diff = sorted(k for k in golden if now.get(k) != golden[k])
        if diff:
            problems.append(f"differs from tests/fixtures/v2_golden.json: {diff}")
    print(f"{build_id}: " + ("PASS (source hash, read-only, archive, deterministic fixtures"
                             + (", v2 golden" if manifest["profile"] == "v2" else "") + ")" if not problems
                             else "FAIL\n  " + "\n  ".join(problems)))
    return not problems


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")  # the model settings every build runs with (recorded in each manifest)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--config", type=Path, default=BENCH / "config.json")
    p.add_argument("--only", nargs="*")
    p = sub.add_parser("validate")
    p.add_argument("--manifest", type=Path, nargs="+", required=True)
    from tools import bench_schedule
    bench_schedule.add_commands(sub)
    args = parser.parse_args(argv)
    if args.command == "freeze":
        freeze(args.config, args.only)
        return 0
    if args.command == "validate":
        return 0 if all([validate(m) for m in args.manifest]) else 1
    return bench_schedule.dispatch(args)


if __name__ == "__main__":
    raise SystemExit(main())
