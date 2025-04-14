"""Loads match reports and player profiles from the data directory."""

import json
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def load_matches() -> list[dict[str, Any]]:
    matches_dir = DATA_DIR / "matches"
    matches = []
    for path in sorted(matches_dir.glob("*.json")):
        with open(path, encoding="utf-8") as f:
            matches.append(json.load(f))
    return matches


def load_player_profiles() -> list[dict[str, Any]]:
    path = DATA_DIR / "players" / "player_profiles.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)["players"]
