"""Compare only the published 37485 and 37178 aggregate readouts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

SYSTEM_POLICY = "dee0fa4d0497753febba4977177fad46e74d021b06cc0f2c07aee16ab0423ef9"
SYSTEM_SHA = "a735770f14e9cef327608cc9a678dc3a77e29fc15755be71862bbaa020d7d9ad"
RANK_SHA = "e424b96e29a7ffa49352c0405d33647933fd0058a87c1f888c4fa928c84fec5d"
SYSTEM = Path("data/tmp/discovery_system_grade_20261211") / f"grade_{SYSTEM_POLICY}.json"
RANK = Path("data/tmp/discovery_assembly_rank_20261211/grade.json")
MEMBERS = "v13_C1C2"
MASKED = "c3"
CONTRAST = "assembly - direct"


def _snapshot(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"changed aggregate {path.name}")
    return raw


def load() -> tuple[dict, dict]:
    """Return the authenticated historical and source-excluded JSON summaries, in that order."""
    system = _snapshot(SYSTEM, SYSTEM_SHA)
    rank = _snapshot(RANK, RANK_SHA)
    return json.loads(system), json.loads(rank)
