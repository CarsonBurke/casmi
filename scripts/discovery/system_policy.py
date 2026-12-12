"""Issue the registered Direct and open-support policies without the answer tape."""

from __future__ import annotations

import hashlib
import argparse
import io
import json
import math
from pathlib import Path
import re
import tempfile

import numpy as np


def align(uid, offered):
    """Return offsets into a possibly permuted, complete set of opaque owner IDs."""
    lookup = {token: i for i, token in enumerate(offered)}
    wanted = [hashlib.sha256(f"v33.raw.1/{u}".encode()).hexdigest()[:20] for u in uid]
    if not (len(lookup) == len(offered) == len(wanted) and lookup.keys() == set(wanted)):
        raise ValueError("Different owner axes or duplicate owner")
    return np.fromiter((lookup[token] for token in wanted), dtype=np.int64, count=len(wanted))


DEPTH = 25
RESERVE = .05
ORDER = "a3e26f59e7a3cf978eaf7d5e9309be54b4f668dc3b240e8fa14d3f60a30af051"
SLOTS = "1cf1dad892570a00198bd3e2438dae51bab089320c4846d6294d7433569f224c"
INCUMBENT = "6c7711bf34deef1c9b35de0ecdbcdb638370b3e79eb89549af399cf72969b79c"
QUERY = "527e90bf7f1462c9aab735eee377608f2a2b5bff9b8db4fa5d405f1666d14a8e"
DONORS = "63d2ead3ec12c34a8ccab1a0f992de1dfd257d17b689feb4d0439a460d1ffe77"
OUTPUT = Path("data/tmp/discovery_system_policy_20261211")
ASSEMBLY = Path("data/tmp/discovery_system_assembly_20261211")
KEY = re.compile("[A-Z]{14}")
ARMS = ("direct", "direct_library", "assembly", "mixture", "mixture_library",
        "confirm", "new_only", "tail", "interleave")


def validate_key(k):
    if not isinstance(k, str) or not KEY.fullmatch(k):
        raise ValueError("Invalid canonical metric key")


def logits(keys, scores):
    values = np.asarray(scores, dtype=np.float64)
    if values.shape != (len(keys),) or not np.isfinite(values).all():
        raise ValueError("Missing, invalid or non-finite logits")
    return dict(zip(keys, values.tolist(), strict=True))


def ordered(values):
    return sorted(values, key=lambda k: (-values[k], k))


def log_share(values, mass):
    """Keep the full support, including tails too small to exponentiate."""
    if not values:
        return {}
    peak = max(values.values())
    total = math.fsum(math.exp(value - peak) for value in values.values())
    offset = math.log(mass) - math.log(total)
    return {key: (value - peak) + offset for key, value in values.items()}


def merge(d, a, *, shared=True, novel=True):
    combined = d.copy()
    for key, value in a.items():
        if key in d:
            if shared:
                combined[key] = np.logaddexp(d[key], value)
        elif novel:
            combined[key] = value
    return ordered(combined)[:DEPTH]


def interleave(incumbent, novel):
    """Consume in blocks of four incumbent positions and one distinct offer."""
    result = []
    for i in range(max((len(incumbent)+3)//4, len(novel))):
        result.extend(incumbent[4*i:4*i+4])
        result.extend(novel[i:i+1])
        if len(result) >= DEPTH:
            break
    return result[:DEPTH]


def row(keys, direct, library, assembly_keys, joint):
    """Produce unique, unpadded system lists. Drawing aliases have already spent a source slot."""
    if len(keys) == 0 or len(set(keys)) != len(keys):
        raise ValueError("Empty or duplicated Direct support")
    if len(assembly_keys) != DEPTH or len(joint) != DEPTH:
        raise ValueError("Expected exactly 25 assembly positions")
    for key in keys:
        validate_key(key)
    d, lib = logits(keys, direct), logits(keys, library)
    first = {}
    for key, value in zip(assembly_keys, joint, strict=True):
        if key is not None and key != "":
            validate_key(key)
            first.setdefault(key, value)
    offered = logits(first, list(first.values()))
    base, control = ordered(d), ordered(lib)
    new = [key for key in offered if key not in d]
    left, right = log_share(d, 1-RESERVE), log_share(offered, RESERVE)
    alt = log_share(lib, 1-RESERVE)
    return dict(
        direct=base[:DEPTH], direct_library=control[:DEPTH], assembly=list(offered),
        mixture=merge(left,right) if offered else base[:DEPTH],
        mixture_library=merge(alt,right) if offered else control[:DEPTH],
        confirm=merge(left,right,novel=False) if d.keys() & offered.keys() else base[:DEPTH],
        new_only=merge(left,right,shared=False) if new else base[:DEPTH],
        tail=base[:DEPTH-1]+new[:1] if new else base[:DEPTH],
        interleave=interleave(base,new),
    )
