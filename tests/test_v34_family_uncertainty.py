"""Literal owner resampling oracles for the fixed-score development graders."""

from itertools import product

import numpy as np
import pytest

from scripts.v33 import response_transfer_auc
from scripts.v34 import slate_controls_auc, slate_judge


def test_joint_exact_intervals_replay_whole_families_across_libraries():
    # Each family spans both libraries and classes. Extra owners make the
    # class denominators vary differently in each draw.
    family = np.r_[np.arange(20), np.arange(20), 0, 0, 8]
    row = np.arange(len(family))
    member = (row < 20) | (row == 40)
    library = (row % 2 == 0) ^ (row < 20)
    cells = {"v13_C1C2": member, "c3": ~member, "library": library, "small": family < 19}
    base = (row % 4 == 0).astype(float)
    scores = {"a": (row % 3 == 0).astype(float), "b": 1 / (1 + row % 5), "base": base, "copy": base}
    pairs = [(arm, "base") for arm in ("a", "b", "copy")]
    draws = 256
    report = slate_judge.intervals(family, cells, scores, pairs, draws=draws)

    # Replay the locked random stream, expanding owners instead of aggregating blocks.
    counts = np.random.default_rng(20261211).multinomial(20, np.full(20, 0.05), size=draws)
    effects = np.column_stack([scores[a] - scores[b] for a, b in pairs])

    def literal(ids):
        def mean(mask):
            return effects[ids[mask[ids]]].mean(axis=0)

        return 0.85 * mean(member) + 0.15 * mean(~member), mean(library)

    center, _ = literal(row)
    exact, source = map(np.asarray, zip(*(literal(np.repeat(row, c[family])) for c in counts), strict=True))
    sd = exact.std(axis=0, ddof=1)
    # The identical arm must contribute no standardized error to the maximum.
    maxima = [max(abs(x - m) / s for x, m, s in zip(draw, center, sd, strict=True) if s) for draw in exact]
    critical = np.quantile(maxima, 0.95)
    assert report["critical"] == pytest.approx(critical)
    assert report["counts"]["small"]["families"] == 19
    for i, (a, b) in enumerate(pairs):
        result = report["contrasts"][f"{a} - {b}"]
        assert "small" not in result
        for name, values in (("exact", exact), ("library", source)):
            np.testing.assert_allclose(
                result[name]["ci95"], np.quantile(values[:, i], [0.025, 0.975]), atol=1e-14
            )
        expected = center[i] + np.array([-1, 1]) * critical * sd[i]
        np.testing.assert_allclose(result["exact"]["simultaneous95"], expected, atol=1e-14)


@pytest.mark.parametrize(("transfer", "expected_valid"), [(False, 239), (True, 210)])
def test_matched_auc_enumerates_draws_without_eligible_pairs(transfer, expected_valid):
    # Family 0 has both classes in one library. Only the transfer protocol
    # excludes same-family pairs. Family 1 spans both libraries.
    family = np.array([0, 0, 1, 1, 2, 3])
    library = np.array([0, 0, 0, 1, 1, 1])
    target = np.array([1, 0, 0, 1, 0, 1], bool)
    full = np.array([2, 1, 2, 0, 1, 2])
    forward = np.array([1, 1, 0, 2, 1, 0])
    draws = list(product(range(4), repeat=4))
    counts = np.array([np.bincount(draw, minlength=4) for draw in draws], float)
    deltas = []
    for draw in draws:
        ids = np.concatenate([np.flatnonzero(family == f) for f in draw])
        pairs = [
            (i, j)
            for i in ids[target[ids]]
            for j in ids[~target[ids]]
            if library[i] == library[j] and (not transfer or family[i] != family[j])
        ]
        if pairs:
            deltas.append(
                np.mean(
                    [0.5 * (np.sign(full[i] - full[j]) - np.sign(forward[i] - forward[j])) for i, j in pairs]
                )
            )

    if transfer:
        result = response_transfer_auc.compare(
            {"full": full, "forward": forward}, target, ~target, family, library, counts
        )
        valid = result["valid_draws"]
    else:
        weights = np.column_stack((np.ones(4), counts.T))[family]
        result = slate_controls_auc.compare(target, library, {"joint": full, "placebo": forward}, weights)[
            "joint_minus_placebo"
        ]
        valid = result["draws"]
    assert valid == len(deltas) == expected_valid
    np.testing.assert_allclose(result["ci95"], np.quantile(deltas, [0.025, 0.975]), atol=1e-14)
