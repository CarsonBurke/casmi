"""The yardstick's arithmetic (scripts/inverse2/yardstick/stats.py) against stage 0's own (genrank's score.py and
probe.py, data/tmp/gen_20261122/far/adraw/stage0/), restated densely here as the reference."""

import importlib.util
from pathlib import Path

import numpy as np
import polars as pl
import pytest

spec = importlib.util.spec_from_file_location(
    "yardstick_stats", Path(__file__).resolve().parents[1] / "scripts/inverse2/yardstick/stats.py")
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)

BITS = stats.BITS


def fixture_bits(rng, n, density=.03):
    c = (rng.random((n, BITS)) < density).astype(np.float32)
    p = c.copy()
    flip = rng.random((n, BITS)) < .004
    p[flip] = 1 - p[flip]
    return c, p


def test_edit_scores_equal_score_py_dense_formulas():
    rng = np.random.default_rng(1)
    n, nq = 700, 5
    c, p = fixture_bits(rng, n)
    c[3] = 0  # a structure the grammar refuses: no bits
    L = rng.normal(-3, 2, (nq, BITS)).astype(np.float32)
    f0 = np.clip(rng.random(BITS) * .2, 1e-4, 1 - 1e-4)
    L0 = np.log(f0 / (1 - f0)).astype(np.float32)
    qi = rng.integers(0, nq, n).astype(np.int32)
    got = stats.edit_scores(L, L0, qi, stats.csr_from_dense(c), stats.csr_from_dense(c - p, signed=True))
    Lr = L[qi]
    prob = 1 / (1 + np.exp(-Lr))
    inter = (c * prob).sum(1)
    want = {"b_edit": ((c - p) * Lr).sum(1), "b_edit_pmi": ((c - p) * (Lr - L0)).sum(1),
            "b_nb_pmi": (c * (Lr - L0)).sum(1), "b_edit_prior": (c - p) @ L0, "b_nb": (c * Lr).sum(1),
            "b_soft": inter / (c.sum(1) + prob.sum(1) - inter)}
    for k, w in want.items():
        np.testing.assert_allclose(got[k], w, rtol=1e-5, atol=1e-3, err_msg=k)


def test_csr_concat_and_chunked_sums_agree():
    rng = np.random.default_rng(2)
    c, p = fixture_bits(rng, 300)
    whole = stats.csr_from_dense(c - p, signed=True)
    parts = stats.concat([stats.csr_from_dense(c[a:a + 70] - p[a:a + 70], signed=True) for a in range(0, 300, 70)])
    for f in ("ptr", "idx", "sgn"):
        np.testing.assert_array_equal(getattr(whole, f), getattr(parts, f))
    L = rng.normal(size=(1, BITS))
    qi = np.zeros(300, np.int64)
    np.testing.assert_allclose(stats.segment_sum(whole, L, qi, chunk=37), stats.segment_sum(whole, L, qi), atol=1e-9)


def test_tanimoto_packed_equals_score_py_noisy_rung():
    rng = np.random.default_rng(3)
    c, _ = fixture_bits(rng, 50)
    c[0] = 0
    T = (rng.random(BITS) < .05).astype(np.float32)
    it = (c * T).sum(1)
    want = it / np.maximum(c.sum(1) + T.sum() - it, 1)
    got = stats.tanimoto_packed(np.packbits(c.astype(np.uint8), axis=1, bitorder="little"),
                                np.packbits(T.astype(np.uint8), bitorder="little")[None])
    np.testing.assert_array_equal(got, want.astype(np.float32))


def score_py_rounds(df, guides):
    """score.py's per-round loop, verbatim but for a fixed group order."""
    recs = []
    for (q, d), g in df.group_by(["qid", "depth"], maintain_order=True):
        path = g.filter(pl.col("kind") == "path")
        samp = g.filter(pl.col("kind") == "sample")
        n = int(path["n_round"][0])
        r = {"qid": q, "depth": d, "n": n, "final": int(path["final"][0])}
        for k in guides:
            v, s = path[k][0], samp[k].to_numpy().astype(float)
            s = s[np.isfinite(s)]
            if v is None or not np.isfinite(v) or len(s) == 0:
                r[k] = r[k + "_r1"] = r[k + "_r64"] = None
                continue
            above, tie = (s > v).mean(), (s == v).mean()
            r[k] = 1 - above - tie / 2
            r[k + "_r1"] = float(above + tie / 2 < .01)
            r[k + "_r64"] = float((above + tie / 2) * n < 64)
        recs.append(r)
    return pl.DataFrame(recs, infer_schema_length=None)


def fixture_rounds(rng, guides):
    rows = []
    for q in range(6):
        final = int(rng.integers(1, 5))
        for d in range(1, final + 1):
            n = int(rng.integers(50, 200_000))
            for kind in ["sample"] * 40 + ["path"] + ["sample"] * 30:
                rows.append({"qid": q, "depth": d, "kind": kind, "n_round": n, "final": final})
    df = pl.DataFrame(rows)
    vals = {}
    for k in guides:
        v = rng.integers(0, 12, df.height).astype(float)  # coarse values: ties
        v[rng.random(df.height) < .05] = np.nan
        vals[k] = v
    vals[guides[-1]][:] = np.nan  # a guide with no value anywhere
    return df.with_columns(**vals)


def test_round_table_and_aggregate_equal_score_py():
    guides = ("oracle", "b_edit", "inv_mean_own", "b_edit_pmi")
    rng = np.random.default_rng(4)
    df = fixture_rounds(rng, guides)
    shuffled = df.sample(fraction=1.0, shuffle=True, seed=5)  # within-round order must not matter
    got = stats.round_table(shuffled, guides)
    want = score_py_rounds(df.with_columns(pl.col(g).fill_nan(None) for g in guides), guides).sort("qid", "depth")
    assert got.columns == want.columns
    for col in got.columns:
        a, b = got[col].cast(pl.Float64).to_numpy(), want[col].cast(pl.Float64).to_numpy()
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b), err_msg=col)
        np.testing.assert_allclose(a[~np.isnan(a)], b[~np.isnan(b)], rtol=0, atol=1e-15, err_msg=col)
    # score.py's aggregation: one module rng (seed 0), intervals drawn in split-then-guide order
    rng0 = np.random.default_rng(0)
    out = {}
    for name in stats.SPLITS:
        sub = stats.split_of(want, name)
        row = {"rounds": sub.height}
        for k in guides:
            x = sub[k].drop_nulls().to_numpy()
            if len(x) == 0:
                continue
            m = x[rng0.integers(0, len(x), (2000, len(x)))].mean(1)
            row[k] = {"percentile": round(float(x.mean()), 3),
                      "ci": [round(float(np.quantile(m, .025)), 3), round(float(np.quantile(m, .975)), 3)],
                      "recall@1%": round(float(sub[k + "_r1"].drop_nulls().mean()), 3),
                      "recall@64_est": round(float(sub[k + "_r64"].drop_nulls().mean()), 3), "rounds": len(x)}
        out[name] = row
    assert stats.aggregate(got, guides) == out
    assert "b_edit_pmi" not in out["all"]


def test_auc_per_bit_rank_form():
    rng = np.random.default_rng(6)
    y = (rng.random((200, BITS)) < .1).astype(np.uint8)
    y[:, 0] = 0  # too few positives: unread
    s = rng.normal(size=(200, BITS)) + y
    a = stats.auc_per_bit(y, s)
    assert np.isnan(a[0])
    b = 7
    p, q = s[y[:, b] == 1, b], s[y[:, b] == 0, b]
    assert a[b] == pytest.approx(((p[:, None] > q[None]).sum() + .5 * (p[:, None] == q[None]).sum()) / (len(p) * len(q)))


def load_yardstick():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/inverse2/yardstick"))
    s = importlib.util.spec_from_file_location(
        "yardstick_cli", Path(__file__).resolve().parents[1] / "scripts/inverse2/yardstick/yardstick.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def test_known_keys_lists_dropped_and_defaulted_config_keys():
    from dataclasses import dataclass, field

    @dataclass
    class Model:
        d: int = 1
        condition: str = ""

    @dataclass
    class Cfg:
        splits: str = ""
        e180_share: float = 1.0
        model: Model = field(default_factory=Model)

    kept, dropped, missing = load_yardstick().known_keys(
        Cfg(), {"splits": "x", "staged_batches": "y", "model": {"d": 2, "shape": {}}})
    assert kept == {"splits": "x", "model": {"d": 2}}
    assert dropped == ["staged_batches", "model.shape"]
    assert missing == ["e180_share", "model.condition"]


def test_among_matches_by_mol_id_or_ik14():
    df = pl.DataFrame({"mol_id": [1, 2, 3, 4], "ik14": ["A", "B", "C", "D"]})
    got = load_yardstick().among(df, np.array([1]), {"C"})
    np.testing.assert_array_equal(got, [True, False, True, False])
