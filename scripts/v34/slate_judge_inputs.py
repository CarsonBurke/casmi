"""Read the preassigned fold selector without returning panel labels or metadata."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.screen import PINS
from casmi.eval.transfer import checked


def panel_folds(ids) -> np.ndarray:
    """Give the external Direct issuer only its ordered coefficient row indices."""
    ordered = list(ids)
    require(len(ordered) == 845 and ordered == sorted(set(ordered)), "invalid Direct owner order")
    path = Path("data/tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json")
    # Unrelated fields in this pinned archive contain NaN. Decode precisely
    # the one JSON object, without deserializing any other panel fields.
    meta = checked(path, PINS["panel_meta"]).read_text()
    (field,) = re.finditer(r'"uid_to_fold"\s*:\s*', meta)
    assignments, _ = json.JSONDecoder().raw_decode(meta, field.end())
    require(len(assignments) == 1012 and set(ordered) <= assignments.keys(), "unassigned Direct owner")
    values = np.asarray([assignments[uid] for uid in ordered])
    require(values.dtype == np.int64 and set(values) == set(range(5)), "invalid fold selectors")
    return values
