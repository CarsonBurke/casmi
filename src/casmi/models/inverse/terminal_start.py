"""Select attachment hypotheses to condition a graph completion.

An end is a canonical certificate with an open attachment. Equivalent cuts
of one drawing vote once per unique end. Scoring depends only on the drawing
energies and the incidence relation between drawings and ends.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

POLICIES = ("support", "coverage", "first")


def propose(drawings: Sequence[Sequence[bytes]], scores: np.ndarray) -> dict[str, tuple[bytes, ...]]:
    """Return three full permutations with deterministic canonical tie breaks.

    Support estimates the expected number of retained correct ends under a
    latent uniform choice of end per drawing. Coverage greedily maximizes
    the probability that at least one retained end belongs to the drawing.
    First orders ends by the first supporting drawing in descending score.
    """
    values = np.asarray(scores, dtype=np.float64)
    if values.shape != (len(drawings),) or not np.isfinite(values).all():
        raise ValueError("need one finite energy per drawing")
    if not drawings:
        return dict.fromkeys(POLICIES, ())
    if any(not row for row in drawings):
        raise ValueError("expected a balanced cut in each proposal")
    keys = sorted({key for ends in drawings for key in ends})
    index = {key: i for i, key in enumerate(keys)}
    incident = np.zeros((len(keys), len(drawings)), dtype=np.float64)
    for j, row in enumerate(drawings):
        for end in row:
            incident[index[end], j] = 1.0
    weight = np.exp(values - values.max())
    support = incident @ (weight / incident.sum(axis=0))
    ranked = np.argsort(-support, kind="stable")
    first = np.argsort(incident[:, np.argsort(-values, kind="stable")].argmax(axis=1), kind="stable")
    # Every positive gain removes at least one uncovered drawing.
    remaining = weight.copy()
    selected = np.zeros(len(keys), bool)
    cover = []
    while remaining.any():
        gain = incident @ remaining
        best = int(gain.argmax())
        cover.append(best)
        selected[best] = True
        remaining[incident[best] > 0] = 0
    cover.extend(ranked[~selected[ranked]])
    return {
        name: tuple(keys[i] for i in order)
        for name, order in zip(POLICIES, (ranked, cover, first), strict=True)
    }
