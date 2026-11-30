"""Record what an evaluation ran with (no secrets): code, versions, prompts, models, data.

    python -m tools.manifest                # print it
    python -m tools.manifest --save         # also write logs/manifests/<UTC time>.json

Contents: git commit and uncommitted files, each agent version's settings
(agent/pokemon/profile.py) and the sha256 of every prompt file, the model
settings from the environment (names only, never keys), the battle format
seen in recorded games, the card catalog's hash and size, the eval states,
and how many opponent-memory files exist. Save one before a v2-vs-v3 batch
so its results can be tied to exactly this configuration.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
ENV_NAMES = ("POKEMON_MODEL", "POKEMON_REASONING_EFFORT", "POKEMON_DRAFT_MODEL", "POKEMON_DRAFT_REASONING_EFFORT",
             "POKEMON_PROMPT_VERSION", "POKEMON_AGENT", "POKEMON_VERSUS", "POKEMON_SCENARIOS", "POKEMON_TEAMBUILD",
             "POKEMON_AB_TEAMBUILD", "POKEMON_REFLECT")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.rstrip("\n")
    except (OSError, subprocess.SubprocessError):
        return ""


def build() -> dict:
    from agent.pokemon.profile import PROFILES

    load_dotenv(ROOT / ".env")
    prompts = {p.parent.name + "/" + p.name: _sha(p) for p in sorted((ROOT / "agent/pokemon/prompts").glob("*/*.md"))}
    formats = set()
    for path in sorted(glob.glob(str(ROOT / "logs/raw/*.jsonl")))[-5:]:
        for line in open(path, encoding="utf-8"):
            if '"format"' in line:
                obs = (json.loads(line).get("raw_state") or {}).get("observation") or {}
                if obs.get("format"):
                    formats.add(obs["format"])
                    break
    catalog = ROOT / "agent/pokemon/data/card_catalog.json"
    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD").strip(),
        "uncommitted": [line[3:] for line in _git("status", "--porcelain").splitlines()],
        "profiles": {name: asdict(profile) for name, profile in PROFILES.items()},
        "prompt_sha256": prompts,
        "environment": {name: os.environ.get(name) for name in ENV_NAMES},
        "openai_key_set": bool(os.environ.get("OPENAI_API_KEY")),
        "battle_formats_seen": sorted(formats),
        "card_catalog": {"sha256": _sha(catalog), "cards": len(json.loads(catalog.read_text()))},
        "eval_states": sorted(p.stem for p in (ROOT / "tools/eval_states").glob("*.json")),
        "memory_files": len(list((ROOT / "memory/opponents").glob("*.json"))),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args(argv)
    manifest = build()
    text = json.dumps(manifest, indent=1)
    print(text)
    if args.save:
        folder = ROOT / "logs" / "manifests"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{manifest['created_at'].replace(':', '').replace('+0000', 'Z')}.json"
        path.write_text(text + "\n", encoding="utf-8")
        print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
