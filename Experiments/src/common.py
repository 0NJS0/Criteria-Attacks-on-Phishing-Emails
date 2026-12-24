"""Shared helpers: config, .env loading (never printed), paths, JSONL I/O."""
from __future__ import annotations

import json
import os
from pathlib import Path

import yaml

PILOT_DIR = Path(__file__).resolve().parent.parent


def load_config() -> dict:
    with open(PILOT_DIR / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_env(cfg: dict) -> None:
    """Load KEY=VALUE lines from the .env file into os.environ without printing them.
    Values already set in the environment win."""
    env_path = (PILOT_DIR / cfg["paths"]["env_file"]).resolve()
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if val and key not in os.environ:
            os.environ[key] = val


def path(cfg: dict, name: str) -> Path:
    p = PILOT_DIR / cfg["paths"][name]
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_jsonl(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def log_decision(text: str) -> None:
    """Append a one-line decision to DECISIONS.md (skips exact duplicates)."""
    p = PILOT_DIR / "DECISIONS.md"
    existing = p.read_text(encoding="utf-8") if p.exists() else "# Decisions\n\n"
    line = f"- {text}"
    if line not in existing:
        p.write_text(existing.rstrip("\n") + "\n" + line + "\n", encoding="utf-8")
