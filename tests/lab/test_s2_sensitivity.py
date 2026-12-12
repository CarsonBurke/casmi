"""Stage 2's sensitivity study (`casmi.studies.s2_sensitivity`) on a tiny synthetic pool: the re-scoring
deltas, the jitter each fit sees (and that a split bag sees the same), the headline and the bagged output.

Stage 2's fit (`casmi.rank.fit_oof`) is replaced by a recorder that scores each candidate by its (jittered)
`fwd_ll`, so what is tested is the study's own bookkeeping, not LightGBM."""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.eval.report import NON_NP_SHARE, truth_popularity
from casmi.rank import fold_table
from casmi.studies import s2_sensitivity
from casmi.studies.s2_sensitivity import JITTERED, headline, rescoring_deltas

N_Q, N_C, TOP = 12, 6, 4
POOLS = ("np", "pub", "e180")
CLASSES = ("C1", "C2", "C3")


def test_rescoring_deltas_are_b_minus_a_where_both_are_scored(tmp_path):
    a = pl.DataFrame({"qid": [0, 0, 1, 1, 2], "ik14": ["A", "B", "A", "B", "A"], "fwd_ll": [1.0, 2.0, None, 4.0, 5.0]})
    # b lacks (2, A), adds (3, A), holds a NaN, and its rows are in another order.
    b = pl.DataFrame({"qid": [1, 0, 1, 3, 0], "ik14": ["B", "A", "A", "A", "B"],
                      "fwd_ll": [4.5, 0.75, 3.0, 9.0, float("nan")], "other": 0})
    a.write_parquet(tmp_path / "a.parquet")
    b.write_parquet(tmp_path / "b.parquet")
    d = rescoring_deltas(tmp_path / "a.parquet", tmp_path / "b.parquet")
    assert isinstance(d, np.ndarray)
    assert sorted(d.tolist()) == [-0.25, 0.5]  # (0, A) and (1, B); a null, a NaN and unmatched keys drop
    assert sorted(rescoring_deltas(tmp_path / "b.parquet", tmp_path / "a.parquet").tolist()) == [-0.5, 0.25]


def test_jittered_columns_are_the_forward_scores():
    assert JITTERED == ("fwd_ll", "fwd_readout", "comb_readout")


def _tables(tmp_path, seed: int = 0) -> dict[str, str]:
    """Pool (sorted by qid, ik14), stage-1 ranked table, a forward score table, two re-scorings of it and the
    queries; every query's truth is among its candidates."""
    rng = np.random.default_rng(seed)
    n = N_Q * N_C
    qid = np.repeat(np.arange(N_Q, dtype=np.uint32), N_C)
    ik14 = [f"K{c:02d}" for c in np.tile(np.arange(N_C), N_Q)]
    is_true = np.zeros(n, bool)
    is_true[np.arange(N_Q) * N_C + rng.integers(N_C, size=N_Q)] = True
    keys = {"qid": qid, "ik14": ik14}
    pl.DataFrame({**keys, "is_true": is_true, "pc_literature": rng.poisson(3, n).astype(float),
                  "pc_patents": rng.poisson(1, n).astype(float), "pc_synonyms": rng.poisson(2, n),
                  "smiles": "C", "formula": "CH4", "mono": 16.0, "query_mass": 16.0,
                  "in_coconut": False, "in_lotus": False, "in_library": False}).write_parquet(tmp_path / "pool.parquet")
    s1 = rng.normal(size=n)
    pl.DataFrame({**keys, "rank_score": s1, "rank_score_non_np": s1 - rng.uniform(0, 1, n)}).write_parquet(
        tmp_path / "ranked.parquet")
    fwd = rng.normal(size=n)
    pl.DataFrame({**keys, "fwd_ll": fwd, "fwd_readout": rng.normal(size=n), "inv_mean": rng.normal(size=n)}).write_parquet(
        tmp_path / "scores.parquet")
    pl.DataFrame({**keys, "fwd_ll": fwd}).write_parquet(tmp_path / "jit_a.parquet")
    pl.DataFrame({**keys, "fwd_ll": fwd + np.round(rng.normal(0, 1e-3, n), 6)}).write_parquet(tmp_path / "jit_b.parquet")
    pl.DataFrame({"qid": np.arange(N_Q, dtype=np.uint32), "pool": [POOLS[q % 3] for q in range(N_Q)],
                  "cls": [CLASSES[q // 3 % 3] for q in range(N_Q)], "nn_lib": rng.uniform(0.3, 1.0, N_Q)}).write_parquet(
        tmp_path / "queries.parquet")
    return {k: str(tmp_path / f"{k}.parquet") for k in ("pool", "ranked", "scores", "jit_a", "jit_b", "queries")}


class _Recorder:
    """Stands in for `fit_oof`: keeps each call's candidates and options, and scores by `fwd_ll`."""

    def __init__(self):
        self.calls: list[tuple[pl.DataFrame, dict]] = []

    def __call__(self, cands, queries, **kw):
        self.calls.append((cands, kw))
        s = cands["fwd_ll"].to_numpy().astype(np.float64)
        artifact = kw.get("artifact")
        if artifact is not None:
            class RecordedBooster:
                def feature_name(self):
                    return artifact.features

                def save_model(self, path):
                    Path(path).write_text("synthetic study bookkeeping fixture")

            for fold in range(artifact.folds):
                artifact.save_fold(fold, RecordedBooster())
            artifact.complete()
        return s, s - cands["fwd_readout"].to_numpy(), []


def _run(monkeypatch, paths, *extra: str) -> _Recorder:
    rec = _Recorder()
    monkeypatch.setattr(s2_sensitivity, "fit_oof", rec)
    monkeypatch.setattr(sys, "argv", [
        "s2_sensitivity", "--pool", paths["pool"], "--rerank", paths["ranked"], "--top", str(TOP),
        "--scores", paths["scores"], "--queries", paths["queries"], "--jitter-from", paths["jit_a"], paths["jit_b"],
        *extra])
    s2_sensitivity.main()
    return rec


def test_each_fit_sees_its_own_jitter_drawn_from_the_rescoring_deltas(tmp_path, monkeypatch, capsys):
    paths = _tables(tmp_path)
    rec = _run(monkeypatch, paths, "--fits", "3", "--train-pools", "np=1", "pub=0.5", "--hard-neg", "7",
               "--hard-by", "inv_mean", "--non-np-share", "0.3", "--class-mix", "C1=0.2", "C2=0.4", "C3=0.4")
    assert len(rec.calls) == 3
    pool = pl.read_parquet(paths["pool"])
    short = pl.read_parquet(paths["ranked"]).select(
        pl.col("rank_score").rank("ordinal", descending=True).over("qid") <= TOP).to_series().to_numpy()
    scores = pl.read_parquet(paths["scores"]).filter(pl.Series(short))
    deltas = rescoring_deltas(paths["jit_a"], paths["jit_b"])

    as_is, kw = rec.calls[0]
    assert as_is.height == short.sum() == N_Q * TOP
    assert as_is.select("qid", "ik14").equals(scores.select("qid", "ik14"))
    for c in ("fwd_ll", "fwd_readout", "inv_mean"):
        assert as_is[c].equals(scores[c])
    # Options reach the fit as given; query weights read the full pool's truth popularity, not the shortlist's.
    assert kw["pools"] == {"np": 1.0, "pub": 0.5} and kw["hard_neg"] == 7 and kw["hard_by"] == "inv_mean"
    assert kw["non_np_share"] == 0.3 and kw["class_mix"] == {"C1": 0.2, "C2": 0.4, "C3": 0.4}
    assert kw["popularity"].sort("qid").equals(truth_popularity(pool).sort("qid"))

    jitters = []
    for fit, _ in rec.calls[1:]:
        assert fit["inv_mean"].equals(scores["inv_mean"])  # not a forward score: never jittered
        for c in ("fwd_ll", "fwd_readout"):
            j = (fit[c] - scores[c]).to_numpy()
            assert np.isclose(j[:, None], deltas[None]).any(1).all(), c  # every draw is an observed delta
            jitters.append(j)
    # Independent per column and per fit.
    for i in range(len(jitters)):
        for k in range(i):
            assert not np.allclose(jitters[i], jitters[k])
    out = capsys.readouterr().out
    assert "fit 0 (as is): headline" in out and "single fits: mean" in out
    assert "jitter on ['fwd_ll', 'fwd_readout']" in out


def test_a_split_bag_pairs_fit_by_fit_with_a_full_one(tmp_path, monkeypatch, capsys):
    paths = _tables(tmp_path)
    full = _run(monkeypatch, paths, "--fits", "3", "--fits-dir", str(tmp_path / "full"), "--out", str(tmp_path / "full.parquet"))
    assert {p.name for p in (tmp_path / "full").iterdir()} == {"fit0.npz", "fit1.npz", "fit2.npz", "receipt.json", "models"}

    # Fit 2 alone: the same jitter as the full bag's fit 2; no summary, no output yet.
    part = _run(monkeypatch, paths, "--fits", "3", "--only", "2", "--fits-dir", str(tmp_path / "split"),
                "--out", str(tmp_path / "split.parquet"))
    assert len(part.calls) == 1 and part.calls[0][0].equals(full.calls[2][0])
    assert "1 of 3 fits present; the summary waits for the rest" in capsys.readouterr().out
    assert not (tmp_path / "split.parquet").exists()

    # The rest: fits 0 and 1 are fitted, fit 2 is read back; the bag equals the full one.
    rest = _run(monkeypatch, paths, "--fits", "3", "--only", "0", "1", "--fits-dir", str(tmp_path / "split"),
                "--out", str(tmp_path / "split.parquet"))
    assert len(rest.calls) == 2
    assert rest.calls[0][0].equals(full.calls[0][0]) and rest.calls[1][0].equals(full.calls[1][0])
    for k in range(3):
        a, b = np.load(tmp_path / "full" / f"fit{k}.npz"), np.load(tmp_path / "split" / f"fit{k}.npz")
        assert np.array_equal(a["oof"], b["oof"]) and np.array_equal(a["oof_non_np"], b["oof_non_np"])
    assert pl.read_parquet(tmp_path / "split.parquet").equals(pl.read_parquet(tmp_path / "full.parquet"))

    # With every fit kept, a further call fits nothing.
    again = _run(monkeypatch, paths, "--fits", "3", "--fits-dir", str(tmp_path / "split"))
    assert again.calls == []
    # The receipt binds the inputs' content, not how their paths are spelled.
    respelled = {k: str(Path(v).parent / "." / Path(v).name) for k, v in paths.items()}
    assert _run(monkeypatch, respelled, "--fits", "3", "--fits-dir", str(tmp_path / "split")).calls == []
    # The output carries the split it was fitted on and its receipt, which binds the bag's size.
    out = pl.read_parquet(tmp_path / "full.parquet")
    folds = pl.read_parquet(paths["ranked"]).select("qid").unique().sort("qid")["qid"].to_numpy()
    assert out.select("qid", "fold").unique().sort("qid").equals(fold_table(folds, 5).cast({"qid": out["qid"].dtype}))
    made = json.loads((tmp_path / "full.receipt.json").read_text())
    assert made["config"]["fits"] == 3 and "fits" not in json.loads((tmp_path / "full" / "receipt.json").read_text())["config"]
    capsys.readouterr()

    # A changed input (same shape, new values) or setting is a different bag: its fits are not resumed.
    scores = pl.read_parquet(paths["scores"])
    scores.with_columns(pl.col("inv_mean") + 1).write_parquet(paths["scores"])
    with pytest.raises(ValueError, match=r"inputs\.scores"):
        _run(monkeypatch, paths, "--fits", "3", "--fits-dir", str(tmp_path / "split"))
    scores.write_parquet(paths["scores"])
    with pytest.raises(ValueError, match=r"config\.hard_neg"):
        _run(monkeypatch, paths, "--fits", "3", "--hard-neg", "7", "--fits-dir", str(tmp_path / "split"))
    # Fits from before receipts cannot be checked, so they are not resumed either.
    (tmp_path / "split" / "receipt.json").unlink()
    with pytest.raises(ValueError, match="without a receipt"):
        _run(monkeypatch, paths, "--fits", "3", "--fits-dir", str(tmp_path / "split"))


def test_bagged_output_is_the_fits_mean_above_stage1(tmp_path, monkeypatch, capsys):
    paths = _tables(tmp_path)
    rec = _run(monkeypatch, paths, "--fits", "2", "--out", str(tmp_path / "bag.parquet"))
    out = pl.read_parquet(tmp_path / "bag.parquet")
    pool = pl.read_parquet(paths["pool"])
    assert out.columns == ["qid", "ik14", "is_true", "rank_score", "rank_score_non_np", "fold"]
    assert out.select("qid", "ik14", "is_true").equals(pool.select("qid", "ik14", "is_true"))
    ranked = pl.read_parquet(paths["ranked"])
    short = ranked.select(pl.col("rank_score").rank("ordinal", descending=True).over("qid") <= TOP).to_series().to_numpy()
    mean = np.mean([c["fwd_ll"].to_numpy() for c, _ in rec.calls], 0)
    mean_non_np = np.mean([(c["fwd_ll"] - c["fwd_readout"]).to_numpy() for c, _ in rec.calls], 0)
    for col, bag in (("rank_score", mean), ("rank_score_non_np", mean_non_np)):
        s = out[col].to_numpy()
        # Within the shortlist, the bag's order; outside it, stage 1's; every shortlisted row above the rest.
        lift = s[short] - bag
        assert np.allclose(lift, lift[0])
        rest = s[~short] - ranked[col].to_numpy()[~short]
        assert np.allclose(rest, rest[0])
        q = out["qid"].to_numpy()
        for k in range(N_Q):
            assert s[short & (q == k)].min() > s[~short & (q == k)].max()
    capsys.readouterr()


def _headline_inputs(seed: int = 0):
    rng = np.random.default_rng(seed)
    qid = np.repeat(np.arange(N_Q, dtype=np.uint32), N_C)
    truth = np.zeros(N_Q * N_C, bool)
    truth[np.arange(N_Q) * N_C] = True
    s1 = np.where(truth, 10.0, rng.normal(size=len(qid)))  # every truth in the stage-1 shortlist
    full = pl.DataFrame({"qid": qid, "ik14": [f"K{c:02d}" for c in np.tile(np.arange(N_C), N_Q)], "is_true": truth,
                         "pc_literature": rng.poisson(3, len(qid)).astype(float), "pc_patents": 0.0, "pc_synonyms": 0,
                         "rank_score": s1, "rank_score_non_np": s1}).with_columns(mkey=pl.col("ik14"))
    short = full.select(pl.col("rank_score").rank("ordinal", descending=True).over("qid") <= TOP).to_series().to_numpy()
    queries = pl.DataFrame({"qid": np.arange(N_Q, dtype=np.uint32), "pool": [("np", "pub")[q % 2] for q in range(N_Q)],
                            "cls": [CLASSES[q // 2 % 3] for q in range(N_Q)], "nn_lib": rng.uniform(0.3, 1.0, N_Q)})
    return full, short, truth[short], queries


@pytest.mark.parametrize(("first", "first_non_np", "want"), [
    (True, True, 1.0),
    (False, False, 0.5),
    (True, False, (1 - NON_NP_SHARE) + NON_NP_SHARE * 0.5),
])
def test_headline_is_the_class_mix_weighted_mrr_of_stage2(first, first_non_np, want):
    """Every class present in the headline pools sums to its share, so a truth ranked first by stage 2 in
    every query scores 1, second 1/2; the cleared score enters at `NON_NP_SHARE`."""
    full, short, truth, queries = _headline_inputs()
    n = short.sum()
    rank_ix = np.tile(np.arange(TOP), N_Q)  # a stage-2 order within each query's shortlist

    def oof(truth_first: bool) -> np.ndarray:
        # Negatives score -1, -2, -3; the truth (shortlist row 0 of its query) 1, or -1.5 (second).
        return np.where(truth, 1.0 if truth_first else -1.5, -rank_ix.astype(np.float64))

    assert len(truth) == n
    assert headline(full, short, oof(first), oof(first_non_np), queries) == pytest.approx(want, abs=1e-12)


def test_each_stored_fit_retains_separately_bound_inference_artifacts(tmp_path, monkeypatch):
    paths = _tables(tmp_path)
    fits = tmp_path / "fits"
    rec = _run(monkeypatch, paths, "--fits", "2", "--fits-dir", str(fits))
    assert len(rec.calls) == 2
    for k, (_, options) in enumerate(rec.calls):
        artifact = options["artifact"]
        assert artifact.path == fits / "models" / f"fit{k}"
        contract = json.loads((artifact.path / "contract.json").read_text())
        assert contract["receipt"]["config"]["fit_index"] == k
        assert (contract["receipt"]["tables"]["jitter"] is None) == (k == 0)
        assert (artifact.path / "manifest.json").is_file()
        assert s2_sensitivity.load_fit(fits / f"fit{k}.npz", N_Q * TOP)[0].shape == (N_Q * TOP,)


def test_scores_only_cached_fit_reuses_without_fabricating_weights(tmp_path, monkeypatch, capsys):
    import shutil

    paths, fits = _tables(tmp_path), tmp_path / "fits"
    _run(monkeypatch, paths, "--fits", "2", "--fits-dir", str(fits))
    shutil.rmtree(fits / "models")  # represents a receipt-matching scores-only cache
    capsys.readouterr()
    again = _run(monkeypatch, paths, "--fits", "2", "--fits-dir", str(fits))
    assert again.calls == []
    assert not (fits / "models").exists()
    assert capsys.readouterr().out.count("inference weights unavailable (no refit)") == 2


@pytest.mark.parametrize("kind", ["missing", "shape", "nan", "inf", "object", "truncated", "partial_zip"])
def test_saved_fit_rejects_partial_or_invalid_scores(tmp_path, kind):
    path = tmp_path / "fit0.npz"
    x = np.arange(4, dtype=float)
    if kind == "truncated":
        path.write_bytes(b"not an npz")
    elif kind == "partial_zip":
        np.savez(path, oof=x, oof_non_np=x)
        path.write_bytes(path.read_bytes()[:40])
    elif kind == "missing":
        np.savez(path, oof=x)
    else:
        bad = {"shape": x[:, None], "nan": np.array([0., 1., 2., np.nan]),
               "inf": np.array([0., 1., 2., np.inf]), "object": np.array(["a"] * 4, dtype=object)}[kind]
        np.savez(path, oof=bad, oof_non_np=x)
    with pytest.raises(ValueError, match="invalid saved fit"):
        s2_sensitivity.load_fit(path, 4)


def test_failed_score_publication_keeps_previous_complete_pair(tmp_path, monkeypatch):
    path = tmp_path / "fit0.npz"
    original = np.arange(4, dtype=float)
    s2_sensitivity.save_fit(path, original, original + 1, 4)
    before = path.read_bytes()

    def fail(file, **kwargs):
        file.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(s2_sensitivity.np, "savez", fail)
    with pytest.raises(OSError, match="disk full"):
        s2_sensitivity.save_fit(path, original + 9, original + 10, 4)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob(".*.tmp"))


def test_partial_resume_rejects_changed_realized_jitter(tmp_path, monkeypatch):
    paths, fits = _tables(tmp_path), tmp_path / "fits"
    _run(monkeypatch, paths, "--fits", "2", "--fits-dir", str(fits))
    (fits / "fit1.npz").unlink()  # retry needs the retained per-fold inference artifact
    original = s2_sensitivity.rescoring_deltas
    monkeypatch.setattr(s2_sensitivity, "rescoring_deltas", lambda *args: original(*args)[::-1])
    with pytest.raises(ValueError, match=r"tables\.jitter"):
        _run(monkeypatch, paths, "--fits", "2", "--fits-dir", str(fits))
