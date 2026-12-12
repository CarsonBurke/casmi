import hashlib

import numpy as np
import polars as pl
import pytest
from scipy.special import expit

from scripts.discovery.decision_refit import FEATURES, K, build_heads, crossfit, fit, summarize


def key(i):
    return f"{i:014d}"


def item(i, member, *, qid=1, **kwargs):
    row = dict(
        qid=qid,
        ik14=key(i + 1000),
        mk=key(i),
        member=member,
        written=False,
        release=-float(i),
        f0=float(i),
        a=0.2,
        q=i + 0.2,
        prior=0.1 * i,
        s2=0.3,
    )
    row.update(kwargs)
    return row


def test_heads_resolve_canonical_aliases_without_labels_and_keep_all_questions():
    source = pl.DataFrame(
        [
            item(3, True, written=True, s2=None),
            item(4, False, mk=key(2)),
            item(2, True),
            item(5, True, mk=None),
            item(6, True, mk=""),
            item(1, False, qid=2),
        ]
    )
    heads, counts = build_heads(np.array([2, 1, 3]), source)
    top = heads.issue(np.zeros(3))
    assert counts["unkeyed"] == 2 and counts["cross_source_aliases"] == 1 and counts["duplicate"] == 1
    assert counts["empty"] == 1 and counts["two_sided"] == 1
    assert top[:, 0].tolist() == [key(1).encode(), key(2).encode(), b""]
    assert top[1, 1] == key(3).encode() and not top[:, 2:].any()
    y, eligible = heads.targets([key(1), key(2), key(1)])
    np.testing.assert_array_equal(y, [True, False, False])
    np.testing.assert_array_equal(eligible, [False, True, False])
    assert heads.targets([key(1), key(3), key(1)])[0][1]
    features = dict(zip(FEATURES, heads.design[1], strict=True))
    assert features["s2"] == features["s2_available"] == 0
    assert features["f0"] == features["f0_available"] == features["written"] == 1
    assert features["pmi"] == pytest.approx(0.9)
    assert heads.offset[1] == pytest.approx(-np.log(2))
    # The equal-mass tie is resolved by release, and one-sided offers are never changed.
    np.testing.assert_array_equal(heads.issue(-heads.offset), top)
    np.testing.assert_array_equal(heads.issue(np.ones(3) * 100)[[0, 2]], top[[0, 2]])
    perturbed, _ = build_heads(np.array([2, 1, 3]), source.reverse().with_columns(is_true=True, final=-42))
    np.testing.assert_array_equal(heads.keys, perturbed.keys)
    np.testing.assert_array_equal(heads.design, perturbed.design)


def test_trim_each_channel_preserving_global_rank_and_relative_order():
    source = pl.DataFrame([item(i, i <= 30) for i in range(1, 61)])
    heads, counts = build_heads(np.array([1]), source)
    assert counts["within_source_tail"] == 10
    assert heads.rank[0, K] == 31
    for correction, start in ((0, 1), (-100, 1), (100, 31)):
        assert heads.issue(np.array([correction])).tolist() == [
            [key(j).encode() for j in range(start, start + K)]
        ]
    assert not heads.targets([key(26)])[1][0]
    assert heads.targets([key(55)])[1][0]
    assert not heads.targets([key(56)])[1][0]


def test_bad_keys_cannot_truncate_or_shift_owner_ids():
    with pytest.raises(ValueError, match="foreign"):
        build_heads(np.array([2]), pl.DataFrame([item(2, True)]))
    with pytest.raises(ValueError, match="invalid canonical key"):
        build_heads(np.array([1]), pl.DataFrame([item(1, True, mk=key(1) + "Z")]))
    with pytest.raises(ValueError, match="invalid raw-window"):
        build_heads(np.array([1, 1]), pl.DataFrame([item(1, True)]))
    heads, _ = build_heads(np.array([1]), pl.DataFrame([item(1, False)]))
    with pytest.raises(ValueError, match="bad truth"):
        heads.targets([key(1) + "Z"])


def test_fit_calibrates_intercept_without_relearning_constant_features():
    x = np.ones((10, 2))
    base = np.full(10, 2.2)
    y = np.arange(10) < 3
    beta = fit(x, base, y)
    np.testing.assert_allclose(beta[1:], 0)
    assert expit(beta[0] + base[0]) == pytest.approx(0.3)
    with pytest.raises(ValueError, match="two sources"):
        fit(x, base, np.ones(10))


def test_crossfit_excludes_full_family_including_training_standardization():
    x = np.arange(30.0).reshape(10, 3)
    x[:2] += 20
    ids = np.arange(12, 22)
    families = np.repeat(["a", "b", "c", "d", "e"], 2)
    eligible = np.ones(len(ids), bool)
    y = np.array([True, True, False, False, True, True, True, False, False, True])
    offset = np.linspace(-0.6, 0.3, len(ids))
    shifts, log = crossfit(x, offset, y, eligible, families, ids)
    y[:2] = False
    eligible[0] = False
    other, altered = crossfit(x, offset, y, eligible, families, ids)
    assert log["a"] == altered["a"]
    assert log["a"]["training_qids_sha256"] == hashlib.sha256(ids[2:].astype("<i8").tobytes()).hexdigest()
    np.testing.assert_array_equal(shifts["held"][:2], other["held"][:2])
    assert not np.allclose(shifts["pooled"], other["pooled"])
    x[1] += 1e5
    _, extreme = crossfit(x, offset, y, eligible, families, ids)
    assert extreme["a"] == log["a"]


def test_bootstrap_uses_full_rr_denominator_only_conditional_nll_and_common_families():
    families = np.repeat(np.arange(8), 2)
    even = np.arange(16) % 2 == 0
    rr = np.zeros((len(families), 4))
    rr[even, 2] = 1
    rr[~even, 3] = 1
    eligible = families != 3
    report = summarize(families, {"members": even, "masked": ~even}, rr, 1 - rr, eligible, draws=128)
    cell = report["rr25"]["exact"]
    assert cell["owners"] == 16 and cell["families"] == 8
    assert report["nll"]["masked"]["owners"] == 7
    assert report["rr25"]["masked"]["owners"] == 8
    assert cell["contrasts"]["pooled-held"]["ci"] == pytest.approx([0.7, 0.7])
    rare = summarize(families, {"members": even, "masked": families == 4}, rr, 1 - rr, eligible, draws=128)
    assert rare["rr25"]["exact"]["empty_replicates"] > 0
    assert rare["rr25"]["exact"]["contrasts"]["pooled-held"]["ci"] is None
