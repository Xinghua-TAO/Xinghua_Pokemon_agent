"""Load a frozen agent build (bench/builds/<BUILD_ID>/src/agent) in isolation.

Each build is a byte-exact copy of the `agent` package at the time it was
frozen. It is imported under its own top-level name (bench_<build>), so
editing the development tree, or loading another build in the same process,
cannot change it. Its relative imports and file paths therefore resolve
inside the build: decision traces go to bench/builds/<ID>/src/logs/,
opponent memory to bench/builds/<ID>/src/memory/, and the card catalog is
the build's own read-only copy. Only the runtime SDK (`altruagent`) and the
starter's `examples.llm.providers` are shared; their hashes are in the
build manifest.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILDS = ROOT / "bench" / "builds"

# Settings that would silently change a frozen build's behaviour. The benchmark
# chooses every build's profile explicitly, so these are removed from the
# environment of a benchmark process (the manifest records that they are unset).
SANITIZED_ENV = ("POKEMON_AGENT", "POKEMON_VERSUS", "POKEMON_SCENARIOS", "POKEMON_PROMPT_VERSION",
                 "POKEMON_TEAMBUILD", "POKEMON_AB_TEAMBUILD")


def sanitize_env() -> dict[str, str]:
    removed = {k: os.environ.pop(k) for k in SANITIZED_ENV if k in os.environ}
    return removed


def module_name(build_id: str) -> str:
    return "bench_" + re.sub(r"[^A-Za-z0-9]", "_", build_id)


def load_build(build_id: str, builds_dir: Path = BUILDS):
    """The build's `agent.pokemon.agent` module (PokemonAgent, DecisionLog)."""
    sys.dont_write_bytecode = True  # never write __pycache__ into a frozen build
    name = module_name(build_id)
    if f"{name}.pokemon.agent" in sys.modules:
        return sys.modules[f"{name}.pokemon.agent"]
    package_dir = builds_dir / build_id / "src" / "agent"
    if not (package_dir / "__init__.py").exists():
        raise FileNotFoundError(f"build {build_id} is not frozen in {builds_dir} (run tools.agent_benchmark freeze)")
    spec = importlib.util.spec_from_file_location(name, package_dir / "__init__.py",
                                                  submodule_search_locations=[str(package_dir)])
    package = importlib.util.module_from_spec(spec)
    sys.modules[name] = package
    spec.loader.exec_module(package)
    return importlib.import_module(f"{name}.pokemon.agent")
