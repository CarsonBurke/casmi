"""Training and inference kernels for a source-separated generated competition."""

import numpy as np

from scripts.discovery.assembly_rank_evidence import N_FEATURES, features
from scripts.discovery.assembly_rank_reader import weighted

ROLES = ("parent", "mixed", "pure")
MODELS = ("measured", "generated", "expanded", "geometry")


def training_choices(target, truth_key, features, keys):
    """One target, one row per negative key, stable supplied order independent of probability.

    A None is reserved for a proven noncolliding structure from the grouped
    skeleton lookup. A bare missing canonical key must never enter as a rival.
    """
    target, features = np.asarray(target, float), np.asarray(features, float)
    if (
        target.ndim != 1
        or not len(target)
        or features.shape != (len(keys), len(target))
        or not np.isfinite(target).all()
        or not np.isfinite(features).all()
        or not isinstance(truth_key, str)
        or not truth_key.strip()
        or any(k is not None and (not isinstance(k, str) or not k.strip()) for k in keys)
    ):
        raise ValueError("unresolved or misaligned training competition")
    seen = {truth_key}
    selected = []
    for i, k in enumerate(keys):
        if k not in seen:
            selected.append(i)
            if k is not None:
                seen.add(k)
    return np.vstack([target, features[selected]])


def validate_graphs(graphs):
    """One certificate must give identical path words modulo traversal order."""
    known = {}
    for code, words in graphs.values():
        n = int.from_bytes(code[:4], "little")
        if not 0 < n <= 128 or len(code) % 4 or len(code) < 4 * (n + 1) or len(words) % 8:
            raise ValueError("invalid graph or cut packet")
        previous = known.setdefault(code, words)
        if previous != words and not np.array_equal(
            np.sort(np.frombuffer(previous, np.int64)), np.sort(np.frombuffer(words, np.int64))
        ):
            raise ValueError("identical graph with inconsistent paths")


def menu(rows, graphs):
    """One reciprocal ballot per search. Preserve null positions and repeated vote costs."""
    if len(rows) != len(ROLES) or any(len(row) != 25 for row in rows):
        raise ValueError("unpriced rank position")
    zero = {s: 0.0 for row in rows for s in row if s}
    _, (names, prior, _) = weighted(rows, (1,) * len(ROLES), graphs, zero)
    return names, prior


def design(names, graphs, observation):
    """Identical feature path for every measured and generated graph."""
    x = np.empty((len(names), N_FEATURES))
    for i, name in enumerate(names):
        x[i] = features(np.frombuffer(graphs[name][1], np.int64), observation)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite graph evidence")
    return x
