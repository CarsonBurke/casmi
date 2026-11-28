"""The writer in a served ranking on small fixtures: the fusion, the queries' spectra and the stage around them (CPU)."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi.aligned import score, serve
from casmi.aligned.pack import PEAKS, Acquired
from casmi.aligned.writer import WriterConfig
from casmi.denovo.tokens import Vocab
from casmi.fusion import fused, reordered, z
from casmi.inverse.annotate import formula_counts
from casmi.spectra import AdductVocab


def ranking() -> pl.DataFrame:
    """Two queries. Query 0: formula A at places 1, 3, 4 and B at 2, 5; query 1: one group of two and a singleton."""
    return pl.DataFrame({"qid": pl.Series([0, 0, 0, 0, 0, 1, 1, 1], dtype=pl.UInt32),
                         "ik14": ["a1", "b1", "a2", "a3", "b2", "c1", "c2", "d1"],
                         "formula": ["A", "B", "A", "A", "B", "C", "C", "D"],
                         "score": [9.0, 8.0, 7.0, 6.0, 5.0, 3.0, 2.0, 1.0]})


def order(t: pl.DataFrame, q: int) -> list[str]:
    return t.filter(qid=q).sort("score", descending=True)["ik14"].to_list()


def test_z_is_within_the_group_and_a_missing_score_is_its_mean():
    t = pl.DataFrame({"qid": [0, 0, 0, 0, 1], "formula": ["A", "A", "A", "B", "A"], "x": [1.0, 3.0, None, 5.0, 7.0]})
    got = t.select(z("x"))["x"].to_list()
    assert got == pytest.approx([-1 / np.sqrt(2), 1 / np.sqrt(2), 0.0, 0.0, 0.0])  # singletons and the missing row: 0


def test_a_group_keeps_its_places_and_only_its_rows_change_places():
    t = ranking().with_columns(writer=pl.Series([0.0, 0.0, 5.0, 9.0, -1.0, None, None, 4.0]))
    out = fused(t, "writer", 100.0, ("score",))  # the writer decides every group it read
    assert order(out, 0) == ["a3", "b1", "a2", "a1", "b2"]  # A's rows at places 1, 3, 4 in the writer's order; B as it was
    assert sorted(out["score"].to_list()) == sorted(t["score"].to_list())
    assert order(out, 1) == ["c1", "c2", "d1"]  # a group the writer did not read, and a singleton


def test_weight_zero_is_the_ranking_and_the_weight_trades_the_two_orders():
    t = ranking().with_columns(writer=pl.Series([0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 0.0]))
    assert fused(t, "writer", 0.0, ("score",))["score"].to_list() == t["score"].to_list()
    # Query 1, group C: z(score) = +-.707, z(writer) = -+.707; the writer wins once its weight passes 1.
    assert order(fused(t, "writer", 0.9, ("score",)), 1)[:2] == ["c1", "c2"]
    assert order(fused(t, "writer", 1.1, ("score",)), 1)[:2] == ["c2", "c1"]


def test_an_unread_row_of_a_read_group_sits_at_the_groups_mean():
    t = pl.DataFrame({"qid": [0] * 3, "ik14": ["lo", "mid", "hi"], "formula": ["A"] * 3, "score": [3.0, 2.0, 1.0],
                      "writer": [-4.0, None, 4.0]})
    out = fused(t, "writer", 100.0, ("score",))
    assert order(out, 0) == ["hi", "mid", "lo"]


def test_fused_matches_a_direct_computation_and_reorders_each_rank_column_by_its_own_score():
    rng = np.random.default_rng(0)
    n = 400
    t = pl.DataFrame({"qid": rng.integers(0, 6, n), "formula": rng.choice(["A", "B", "C"], n), "a": rng.normal(size=n),
                      "b": rng.normal(size=n), "w": np.where(rng.random(n) < 0.2, np.nan, rng.normal(size=n))}).with_columns(
        pl.col("w").fill_nan(None))
    out = fused(t, "w", 1.5, ("a", "b"))
    for (q, f), rows in t.with_row_index("i").group_by("qid", "formula"):
        i = rows["i"].to_numpy()
        w = rows["w"].to_numpy()
        zw = np.zeros(len(i)) if np.isnan(w).all() else np.nan_to_num((w - np.nanmean(w)) / (np.nanstd(w, ddof=1) or 1.0))
        if (~np.isnan(w)).sum() < 2:
            zw = np.zeros(len(i))
        for c in ("a", "b"):
            v = rows[c].to_numpy()
            key = (v - v.mean()) / (v.std(ddof=1) if len(v) > 1 and v.std() > 0 else 1.0) + 1.5 * zw
            want = np.empty(len(i))
            want[np.argsort(-key, kind="stable")] = np.sort(v)[::-1]
            np.testing.assert_allclose(out[c].to_numpy()[i], want, err_msg=f"{q} {f} {c}")


def test_rows_tied_on_the_score_stay_tied():
    t = pl.DataFrame({"qid": [0] * 3, "formula": ["A"] * 3, "rank": [3.0, 2.0, 1.0], "s": [1.0, 1.0, 0.0]})
    assert reordered(t, ("rank",), ("s",))["rank"].to_list() == [2.5, 2.5, 1.0]


def spectrum_store(peaks: list[int], adducts: list[int]) -> SimpleNamespace:
    rng = np.random.default_rng(3)
    off = np.concatenate([[0], np.cumsum(peaks)])
    vocab = AdductVocab(["[M+H]+", "[M+Na]+"])
    return SimpleNamespace(mz=np.concatenate([np.sort(rng.uniform(50, 500, n)) for n in peaks]),
                           intensity=rng.uniform(1, 100, int(off[-1])).astype(np.float32), peak_off=off,
                           adduct_id=np.array(adducts, np.int16), ce=np.full((len(peaks), 6), np.nan, np.float32),
                           precursor_mz=np.linspace(200, 300, len(peaks)), adducts=vocab)


def test_acquired_spectra_are_the_packs_selection_of_a_stores_rows():
    store = spectrum_store([3, PEAKS + 20, 5], [0, 1, 0])
    got = Acquired.of(store, np.array([2, 1]), vocab=None)
    np.testing.assert_array_equal(got.peak_off, [0, 5, 5 + PEAKS])
    np.testing.assert_array_equal(got.s_adduct, [0, 1])
    np.testing.assert_array_equal(got.s_pmz, store.precursor_mz[[2, 1]])
    assert got.adduct_deltas.shape == (2, 2) and got.p_mz.dtype == np.float32
    a, b = store.peak_off[1], store.peak_off[2]
    keep = np.sort(np.argsort(-store.intensity[a:b], kind="mergesort")[:PEAKS])  # the heaviest, in m/z order
    np.testing.assert_array_equal(got.p_mz[5:], store.mz[a:b][keep].astype(np.float32))
    np.testing.assert_allclose(got.p_w[5:], np.sqrt(store.intensity[a:b][keep] / store.intensity[a:b].max()), rtol=1e-6)
    np.testing.assert_allclose(got.p_w[:5].max(), 1.0)
    with pytest.raises(AssertionError):
        Acquired.of(spectrum_store([3], [-1]), np.array([0]), vocab=None)


def test_a_query_is_read_through_its_spectra_of_a_known_adduct_in_its_order():
    store = spectrum_store([2, 2, 2, 2, 2], [0, -1, 1, 0, -1])
    queries = pl.DataFrame({"qid": pl.Series([7, 8, 9], dtype=pl.UInt32), "spectra": [[3, 1, 0], [4], [2]]})
    rows, own = serve.query_rows(queries, store)
    np.testing.assert_array_equal(rows, [3, 0, 2])
    assert {q: x.tolist() for q, x in own.items()} == {7: [0, 1], 8: [], 9: [2]}


def test_the_shortlist_is_each_querys_best_rows_and_contested_rows_have_a_rival_of_their_formula():
    t = ranking()
    short = t.filter(serve.shortlisted(t, 4))
    assert short["ik14"].to_list() == ["a1", "b1", "a2", "a3", "c1", "c2", "d1"]
    assert serve.contested(short)["ik14"].to_list() == ["a1", "a2", "a3", "c1", "c2"]  # b1's rival fell off the shortlist
    with pytest.raises(ValueError):
        serve.shortlisted(t.with_columns(score=pl.lit(float("nan"))), 4)


def test_the_stage_fuses_the_shortlist_alone_and_reports_what_moved(tmp_path, monkeypatch):
    t = ranking().with_columns(smiles=pl.lit("C"), extra=pl.int_range(pl.len()))
    seen = {}

    def scores(served, rows, work, workers, spelled=False):
        seen["rows"] = rows["ik14"].to_list()
        read = rows.select("qid", "ik14").with_columns(
            writer=pl.col("ik14").replace_strict({"a1": 0.0, "a2": 1.0, "a3": 9.0}, default=None, return_dtype=pl.Float64))
        return read, {"rows": read.height}

    monkeypatch.setattr(serve, "likelihoods", scores)
    monkeypatch.setattr(serve.Served, "load", classmethod(lambda cls, *a: SimpleNamespace(step=1)))
    out, report = serve.writer_fused(t, None, None, tmp_path, 100.0, 4, tmp_path / "work", 1)
    assert seen["rows"] == ["a1", "a2", "a3", "c1", "c2"]  # the contested rows of the shortlist
    assert out.columns == t.columns and out["ik14"].to_list() == t["ik14"].to_list() and out["extra"].to_list() == t["extra"].to_list()
    assert order(out, 0) == ["a3", "b1", "a2", "a1", "b2"] and order(out, 1) == ["c1", "c2", "d1"]
    assert out.filter(ik14="b2")["score"].item() == 5.0  # off the shortlist: untouched, and still below it
    assert report["rows"] == 7 and report["contested_rows"] == 5 and report["read_rows"] == 3
    assert report["read_queries"] == 1 and report["queries"] == 2 and report["top1_changed"] == 0.5
    assert report["read_share_of_contested_rows"] == pytest.approx(0.6)
    assert (tmp_path / "work/report.json").exists()
    with pytest.raises(ValueError):
        serve.writer_fused(pl.concat([t, t.head(1)]), None, None, tmp_path, 1.0, 4, tmp_path / "work", 1)


def test_a_candidate_store_holds_each_structure_once_with_its_canonical_spelling(tmp_path):
    from casmi.aligned.pack import vocab

    try:
        tokens = vocab().tokens
    except FileNotFoundError:
        pytest.skip("the de novo corpus's vocabulary is not on this machine")
    rows = pl.DataFrame({"ik14": ["A", "B", "A", "C"], "smiles": ["OCC", "c1ccccc1", "CCO", "not a structure"],
                         "formula": ["C2H6O", "C6H6", "C2H6O", "X"]})
    report = score.write_candidates(tmp_path / "cands", rows, tokens, 0, 2, formulas=True)
    store = score.Candidates(tmp_path / "cands")
    assert report["candidates"] == 3 and report["spelled"] == 2 and report["rows"] == 4
    assert store.ik14.to_list() == ["A", "B", "C"] and store.canonical.tolist() == [True, True, False]
    np.testing.assert_array_equal(store.sp, [0, 1, 2, 2])
    v = Vocab(tokens)
    np.testing.assert_array_equal(store.tok[store.off[0]:store.off[1]], v.encode("CCO"))
    np.testing.assert_array_equal(store.formula, formula_counts(["C2H6O", "C6H6", "X"]))
    np.testing.assert_array_equal(store.rows(pl.Series(["C", "A"])), [2, 0])


def test_a_plan_reads_acquired_spectra_as_it_reads_a_packs(tmp_path):
    from test_aligned_writer import VOCAB as vocab
    from test_aligned_writer import small_config, write_pack

    pack = write_pack(tmp_path / "wpack", small_config())
    c: WriterConfig = small_config()
    acquired = Acquired(np.asarray(pack.peak_off), np.asarray(pack.p_mz), np.asarray(pack.p_w), np.asarray(pack.s_adduct),
                        np.asarray(pack.s_ce), np.asarray(pack.s_pmz), np.asarray(pack.adduct_deltas), vocab)
    n = len(pack.sp_off) - 1
    store = SimpleNamespace(sp=np.arange(n + 1), canonical=np.ones(n, bool), tok=pack.sp_tok, off=np.asarray(pack.sp_off),
                            vocab=vocab.tokens)
    args = (c, store, np.array([0, 1, 2, 3]), np.array([0, 2, 4]), [np.array([0, 1]), np.array([4])],
            np.asarray(pack.m_formula)[[0, 1, 0, 0]], False)
    mine, theirs = list(score.plan(acquired, *args).batches), list(score.plan(pack, *args).batches)
    assert len(mine) == len(theirs) > 0
    for (b, buf, records), (b2, buf2, records2) in zip(mine, theirs, strict=True):
        assert b == b2 and records.tolist() == records2.tolist()
        np.testing.assert_array_equal(buf.numpy(), buf2.numpy())


def test_rows_without_a_formula_are_a_group_of_their_own_query():
    t = pl.DataFrame({"qid": [0, 0, 1, 1], "formula": [None] * 4, "score": [10.0, 9.0, 2.0, 1.0],
                      "writer": [0.0, 5.0, None, None]}, schema_overrides={"formula": pl.String})
    assert fused(t, "writer", 4.0, ("score",))["score"].to_list() == [9.0, 10.0, 2.0, 1.0]


def test_an_absent_or_empty_smiles_has_no_spelling(tmp_path):
    from test_aligned_writer import VOCAB

    rows = pl.DataFrame({"ik14": ["A", "B", "C"], "smiles": ["CCO", None, ""]})
    score.write_candidates(tmp_path, rows, VOCAB.tokens, 0, 1)
    assert score.Candidates(tmp_path).canonical.tolist() == [True, False, False]


def test_a_stopped_spelling_resumes_from_its_parts_and_writes_the_store_it_would_have(tmp_path, monkeypatch, capsys):
    from test_aligned_writer import VOCAB

    store = ("sp_tok.npy", "sp_off.npy", "c_sp.npy", "cands.parquet")
    rows = pl.DataFrame({"ik14": list("ABCDE"), "smiles": ["CCO", "OCC", None, "CCCO", "not a structure"]})
    score.write_candidates(tmp_path / "whole", rows, VOCAB.tokens, 0, 1)
    added = []

    def stop(self, reading):  # the parent's tally of a structure: stopped at part 1's first structure
        if len(added) == 2:
            raise KeyboardInterrupt
        added.append(reading)

    monkeypatch.setattr(score.usage.Workers, "add", stop)
    with pytest.raises(KeyboardInterrupt):
        score.write_candidates(tmp_path / "parts", rows, VOCAB.tokens, 0, 1, chunk=2)
    monkeypatch.undo()
    assert sorted(f.name for f in (tmp_path / "parts/parts").glob("?????.npz")) == ["00000.npz"]
    report = score.write_candidates(tmp_path / "parts", rows, VOCAB.tokens, 0, 1, chunk=2)
    assert (report["parts"], report["parts_resumed"]) == (3, 1) and "spelled part 3/3 (0 to go)" in capsys.readouterr().err
    assert not (tmp_path / "parts/parts").exists()
    for name in store:
        assert (tmp_path / "parts" / name).read_bytes() == (tmp_path / "whole" / name).read_bytes(), name
    # parts of other structures are not read
    (tmp_path / "parts/parts").mkdir()
    np.savez(tmp_path / "parts/parts/00000.npz", tok=np.zeros(0, np.uint8), length=np.zeros(0, np.int64),
             counts=np.zeros(2, np.int64), canonical=np.zeros(2, bool))
    (tmp_path / "parts/parts/inputs.json").write_text('{"digest": "another"}')
    report = score.write_candidates(tmp_path / "parts", rows, VOCAB.tokens, 0, 1, chunk=2)
    assert report["parts_resumed"] == 0 and score.Candidates(tmp_path / "parts").canonical.tolist() == [True, True, False, True, False]


def test_a_drawn_store_counts_its_rows_and_reads_its_drawings_from_the_shared_store(tmp_path):
    from test_aligned_writer import VOCAB

    from casmi.chem import CanonicalDrawings, drawing_smiles

    rows = pl.DataFrame({"ik14": ["A", "B", "A"], "smiles": ["Oc1ccccn1", "CCO", "Oc1ccccn1"]})
    report = score.write_candidates(tmp_path / "s", rows, VOCAB.tokens, 0, 1, drawing=True, max_tautomers=256)
    assert (report["rows"], report["candidates"]) == (3, 2)
    assert CanonicalDrawings(256).drawings(["n1c(O)cccc1"]) == [drawing_smiles("Oc1ccccn1", 256)]


def written_rows() -> pl.DataFrame:
    """Query 0 (written under A): a1, a shortlist row, then three structures and b2, a row beyond the shortlist;
    query 1: one structure."""
    return pl.DataFrame({"qid": [0, 0, 0, 0, 0, 1], "ik14": ["a1", "w1", "w2", "b2", "w3", "w4"], "smiles": ["A1", "W1", "W2", "B2", "W3", "W4"],
                         "sampled": [-1.0, -2.0, -3.0, -4.0, -20.0, -0.5], "place": [1, 2, 3, 5, 7, 1], "distinct": [9, 9, 9, 9, 9, 1],
                         "writer": [-5.0, -3.0, -1.0, -2.0, None, -5.0], "prior": [-9.0, -4.0, -7.0, -2.5, None, -6.0],
                         "row": [True, False, False, True, False, False], "listed": [True, False, False, False, False, False]},
                        schema_overrides={"qid": pl.UInt32, "place": pl.Int32, "distinct": pl.Int32})


def group_rows(b: list[float]) -> pl.DataFrame:
    """Query 0's formula A rows with a likelihood and the fused score `b`; query 1 has no group."""
    return pl.DataFrame({"qid": [0, 0, 0], "ik14": ["a1", "a2", "a3"], "writer": [-6.0, -4.0, None], "b": b}, schema_overrides={"qid": pl.UInt32})


def test_the_written_policy_answers_with_the_structures_the_ranking_lacks_by_likelihood():
    out = serve.POLICIES["written"](serve.Stage(ranking().with_columns(smiles=pl.lit("C")), written_rows()))
    assert order(out, 0) == ["w2", "w1"] and order(out, 1) == ["w4"]  # a1 and b2 are rows, w3 has no likelihood
    t = ranking().with_columns(smiles=pl.lit("C"))
    assert serve.POLICIES["fused"](serve.Stage(t))["ik14"].to_list() == t["ik14"].to_list()


def test_the_insert_rules_columns_are_the_writers_alone():
    t = serve.insert_columns(written_rows(), group_rows([2.0, 0.0, -2.0]))
    at = {k: i for i, k in enumerate(t["ik14"])}
    assert t["wc_gap"].to_list() == [-1.0, 1.0, 3.0, 2.0, -30.0, -30.0]  # less the group's best row, -4; none: -30
    assert t["pmi"].to_list() == [4.0, 1.0, 6.0, 0.5, 0.0, 1.0]
    assert t["wl"][at["w3"]] == -15.0 and t["wl"][at["w1"]] == -2.0
    assert t["ln_rank"][at["b2"]] == pytest.approx(np.log(5)) and t["ln_n"][at["w1"]] == pytest.approx(np.log(9))
    assert t["margin"].to_list() == [0.0, -1.0, -2.0, -3.0, -19.0, 0.0]
    assert t["top_row"].to_list() == [1.0] * 5 + [0.0]  # query 0's first structure is a shortlist row
    assert t["bmax"].to_list() == [2.0] * 5 + [0.0] and t["no_wc"].to_list() == [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def insert_scores(group: pl.DataFrame) -> dict[str, float]:
    t = serve.insert_columns(written_rows(), group)
    return dict(zip(t["ik14"], (t.select(list(serve.INSERT)).to_numpy() @ np.array(list(serve.INSERT.values())) + serve.INTERCEPT).tolist(), strict=True))


def test_a_written_structure_sits_below_the_group_rows_that_score_at_least_it():
    t = ranking().with_columns(smiles=pl.lit("C"))  # query 0: a1 b1 a2 a3 b2
    group = group_rows([2.0, 0.0, -2.0])
    s = insert_scores(group)
    assert s["w1"] > s["w2"] > s["b2"] > s["w3"] and s["w1"] - s["w2"] < 0.9 < s["w1"] - s["b2"] < 2.9
    stage = lambda bias, insert=50: serve.Stage(t, written_rows(), group, insert, bias)  # noqa: E731
    out = serve.POLICIES["interleave"](stage(2.5 - s["w3"]))  # each above every group row's score
    assert order(out, 0) == ["w1", "w2", "b2", "w3", "a1", "b1", "a2", "a3"]  # the row b2 left its place
    assert order(out, 1) == order(t, 1)  # nothing is placed in a query without a group
    assert out.columns == list(serve.ANSWERS) and out["smiles"].filter(out["ik14"] == "w2").item() == "W2"
    # w1 and w2 between a1 and a2: just above a2, so below the other formula's b1; b2 between a2 and a3; w3 below the group
    out = serve.POLICIES["interleave"](stage(0.9 - s["w1"]))
    assert order(out, 0) == ["a1", "b1", "w1", "w2", "a2", "b2", "a3", "w3"]
    assert order(serve.POLICIES["interleave"](stage(-2.5 - s["w1"])), 0) == ["a1", "b1", "a2", "a3", "w1", "w2", "b2", "w3"]
    # a score equal to a row's is below that row; the first structures by place are the candidates
    assert order(serve.POLICIES["interleave"](stage(2.0 - s["w1"], 2)), 0) == ["a1", "b1", "w1", "w2", "a2", "a3", "b2"]
    assert order(serve.POLICIES["interleave"](stage(9.0, 0)), 0) == order(t, 0)
    late = written_rows().with_columns(place=pl.col("place") + pl.when(pl.col("ik14").is_in(["w2", "w3"])).then(serve.WITHIN).otherwise(0))
    assert order(serve.POLICIES["interleave"](serve.Stage(t, late, group, 50, 9.0)), 0) == ["w1", "b2", "a1", "b1", "a2", "a3"]
    with pytest.raises(ValueError):
        serve.POLICIES["interleave"](serve.Stage(t, written_rows(), group_rows([2.0, float("nan"), -2.0]), 50, 0.0))


def test_a_written_structure_counts_the_rows_by_the_weight_one_score_whatever_order_is_served():
    t = ranking().with_columns(smiles=pl.lit("C"))  # served: a1 a2 a3; by b: a2 a1 a3
    group = group_rows([0.0, 2.0, -2.0])
    s = insert_scores(group)
    out = serve.POLICIES["interleave"](serve.Stage(t, written_rows(), group, 1, 1.0 - s["w1"]))  # one row scores at least 1
    assert order(out, 0) == ["a1", "b1", "w1", "a2", "a3", "b2"]


def test_the_tail_probe_answers_with_the_groups_rows_below_the_best_by_likelihood(monkeypatch):
    monkeypatch.setattr(serve, "MAX_RANK", 1)
    t = ranking().with_columns(smiles=pl.col("ik14").str.to_uppercase())
    group = pl.DataFrame({"qid": [0, 0, 0, 0], "ik14": ["a1", "a2", "a3", "a4"], "writer": [-1.0, -9.0, None, -3.0], "rank": [1, 3, 4, 6],
                          "answered": [False] * 4}, schema_overrides={"qid": pl.UInt32})
    out = serve.POLICIES["tail"](serve.Stage(t, group=group))
    assert order(out, 0) == ["a4", "a3", "a2"] and out["qid"].unique().to_list() == [0]  # a3, unread, at the median
    assert out.filter(ik14="a2")["smiles"].item() == "A2"
    answered = serve.POLICIES["tail"](serve.Stage(t, group=group.with_columns(answered=pl.col("ik14") == "a4")))
    assert order(answered, 0) == ["a2", "a3"]  # a3 at the median of a2 alone, below it by the ranking's order


def test_a_row_is_answered_when_it_carries_the_key_of_one_of_the_rankings_answers(monkeypatch):
    monkeypatch.setattr(serve, "MAX_RANK", 2)
    # 2-hydroxypyridine and 2-pyridone are one structure to the scorer: the best two distinct keys are a1's and a3's
    t = pl.DataFrame({"qid": pl.Series([0, 0, 0, 0, 1], dtype=pl.UInt32), "ik14": ["a1", "a2", "a3", "a4", "b1"],
                      "smiles": ["Oc1ccccn1", "O=c1cccc[nH]1", "CCO", "CCN", "Oc1ccccn1"], "score": [9.0, 8.0, 7.0, 6.0, 1.0]})
    out = serve.answered(t, t.filter(pl.col("ik14") != "a1"), 1)
    assert dict(zip(out["ik14"], out["answered"], strict=True)) == {"a2": True, "a3": True, "a4": False, "b1": True}


def test_written_structures_are_measured_against_every_row_of_their_group():
    t = ranking()
    short = t.filter(serve.shortlisted(t, 4))
    also = pl.DataFrame({"qid": [1, 0], "formula": ["D", "B"]}, schema_overrides={"qid": pl.UInt32})
    assert serve.contested(short, also)["ik14"].to_list() == ["a1", "b1", "a2", "a3", "c1", "c2", "d1"]


def test_a_querys_formula_to_write_under_is_its_best_rows():
    t = ranking()
    best = {q: t.filter(qid=q).sort("score", descending=True)["formula"][0] for q in (0, 1)}
    assert dict(serve.top_formulas(t).iter_rows()) == best


def test_a_structure_given_as_its_spelling_is_stored_without_rdkit(tmp_path):
    from test_aligned_writer import VOCAB

    rows = pl.DataFrame({"ik14": ["A", "B"], "smiles": ["OCC", "C[Zz]"]})
    score.write_candidates(tmp_path, rows, VOCAB.tokens, 0, 1, spelled=True)
    store = score.Candidates(tmp_path)
    assert store.canonical.tolist() == [True, False]
    assert store.tok[store.off[0]:store.off[1]].tolist() == VOCAB.encode("OCC").tolist()  # as given, not respelled


def test_slot_fill_refills_the_hypothesis_slots_of_the_interleave_by_the_independent_writer(tmp_path, monkeypatch):
    from casmi.absent.slotfill import Weights

    member = {"a1": True, "b1": True, "a2": True, "a3": False, "b2": True, "c1": False, "c2": True, "d1": True}
    # a3 is a2 drawn as its other tautomer (one metric key): the slot fill's lists hold a key once, at its first row.
    # w1 and w2 share a heavy-atom skeleton, so their metric keys are computed, and differ.
    smiles = {"a1": "CCO", "b1": "CCN", "a2": "Oc1ccccn1", "a3": "O=c1cccc[nH]1", "b2": "CCCCl", "c1": "c1ccccc1",
              "c2": "CC(=O)O", "d1": "CCCC", "w1": "C=CCO", "w2": "CCCO", "w3": "OCCO", "w4": "NCCN"}
    t = ranking().with_columns(smiles=pl.col("ik14").replace_strict(smiles), in_pubchem=pl.col("ik14").replace_strict(member),
                               in_coconut=pl.lit(None, pl.Boolean), in_lotus=pl.lit(False), generated=pl.col("ik14").is_in(["a3", "c1"]))
    q = {"a1": -5.0, "a2": -4.0, "a3": -6.0, "c1": -2.0, "c2": -3.0}
    a = {"a1": -1.0, "a2": -2.0, "a3": -3.0, "c1": -9.0, "c2": -1.0, "w1": -8.0, "w2": -4.0, "b2": -5.0, "w3": -0.5, "w4": -0.1}
    calls = []

    def likelihoods(served, rows, work, workers, spelled=False, prior=False):
        calls.append((served.run.name, rows["ik14"].to_list(), spelled, prior))
        table = a if served.run.name == "aprime" else q
        read = rows.select("qid", "ik14").with_columns(writer=pl.col("ik14").replace_strict(table, default=None, return_dtype=pl.Float64))
        if prior:
            read = read.with_columns(prior=pl.col("writer") - 1.0)
        return read, {"rows": read.height}

    made = written_rows().drop("row", "listed").with_columns(formula=pl.when(pl.col("qid") == 0).then(pl.lit("A")).otherwise(pl.lit("C")),
                                                              smiles=pl.col("ik14").replace_strict(smiles))
    monkeypatch.setattr(serve, "likelihoods", likelihoods)
    monkeypatch.setattr(serve, "written", lambda served, formulas, draws, work, workers: (made, {"decoded_queries": 2}))
    monkeypatch.setattr(serve.Served, "load", classmethod(lambda cls, run, *a: SimpleNamespace(step=1, run=run, device=None)))
    (tmp_path / "run").mkdir()
    Weights.of("t", ("a_gap",), np.array([1.0]), np.zeros(1), np.ones(1), 0.1, {}).save(tmp_path / "w.json")
    fill = serve.SlotFill(tmp_path / "aprime", tmp_path / "w.json")
    common = (t, None, None, tmp_path / "run", "slot_fill", 2.0, 4, 512, 50, 9.0)
    out, report = serve.served_answers(*common, tmp_path / "work", 1, fill=fill)
    before, _ = serve.served_answers(*common[:4], "interleave", *common[5:], tmp_path / "work0", 1)
    assert [c[0] for c in calls if c[3]] == ["run"]  # the writer's own prior, once: on the served formula's rows
    assert calls[0][1:] == ([], False, False) and calls[1][1:] == (["a1", "a2", "a3", "c1", "c2"], False, True)
    assert ("aprime", ["a1", "a2", "c1", "c2"], False, False) in calls  # A′: the served formula's distinct shortlist rows
    assert ("aprime", ["w1", "w2", "b2", "w3", "w4"], True, False) in calls  # and the inserted structures, as spelled
    assert report["slot_fill"]["distinct"] | {"seconds": 0} == {"rows": 12, "keyed_rows": 4, "keyed_structures": 4, "keyless": 0,
                                                               "twins": 1, "seconds": 0}
    assert "a3" in order(before, 0) and "a3" not in out["ik14"]  # the later twin leaves the answers
    hyp = {"c1", "w1", "w2", "b2", "w3", "w4"}
    for qid in (0, 1):
        was, now = [k for k in order(before, qid) if k != "a3"], order(out, qid)
        assert [k in hyp for k in was] == [k in hyp for k in now]  # each position keeps its kind
        assert [k for k in now if k not in hyp] == [k for k in was if k not in hyp]  # members keep their order
        assert [k for k in now if k in hyp] == sorted((k for k in was if k in hyp), key=lambda k: -a[k])
    assert report["slot_fill"]["hypotheses"] == 6 and report["slot_fill"]["coverage"]["a"] == 1.0
    raw = pl.read_parquet(tmp_path / "work/slot_fill.parquet")
    assert raw.filter(ik14="c1")["prior"].item() == -3.0 and raw.filter(ik14="w1")["prior"].item() == -4.0
    assert raw.filter(ik14="b1")["prior"].item() is None and raw.filter(ik14="w1")["s"].item() is None
    assert raw.filter(ik14="c1")["generated"].item() and not raw.filter(ik14="w1")["member"].item()
    assert "a3" not in raw["ik14"]
    with pytest.raises(ValueError, match="provenance"):
        serve.served_answers(t.drop("generated"), *common[1:], tmp_path / "work2", 1, fill=fill)
    with pytest.raises(ValueError, match="F0"):  # weights that read F0 need F0's
        Weights.of("t", ("f0_gap",), np.array([1.0]), np.zeros(1), np.ones(1), 0.1, {}).save(tmp_path / "wf.json")
        serve.served_answers(*common, tmp_path / "work3", 1, fill=serve.SlotFill(tmp_path / "aprime", tmp_path / "wf.json"))
    asked = []

    def f0_scores(rows, queries, spectra, model, device, work, workers):
        asked.append(sorted(rows["ik14"].to_list()))
        return rows.select("qid", "ik14").with_columns(f0=-pl.col("ik14").replace_strict(a, default=0.0)), {"rows_scored": rows.height}

    import casmi.one.fserve as fserve

    monkeypatch.setattr(fserve, "load", lambda path, device: (None, 4737))
    monkeypatch.setattr(fserve, "f0_scores", f0_scores)
    out, report = serve.served_answers(*common, tmp_path / "work4", 1,
                                       fill=serve.SlotFill(tmp_path / "aprime", tmp_path / "wf.json", tmp_path / "f0.pt"))
    assert asked == [sorted(["a1", "b1", "a2", "c1", "c2", "d1", "w1", "w2", "b2", "w3", "w4"])]  # every kept row
    assert report["slot_fill"]["f0"]["step"] == 4737 and report["slot_fill"]["coverage"]["f0"] == 1.0
    for qid in (0, 1):  # F0 here is -A′: the hypotheses now run the other way
        assert [k for k in order(out, qid) if k in hyp] == sorted((k for k in order(before, qid) if k in hyp), key=lambda k: a[k])


def test_slot_identity_cache_preserves_order_and_written_tautomer_dedup(monkeypatch):
    from casmi.chem import MetricKeys, metric_key

    raw = pl.DataFrame({
        "qid": [1, 1, 1, 1, 2],
        "ik14": ["old", "invalid", "new", "singleton", "other-query"],
        "smiles": ["O=c1cccc[nH]1", "C(=O)Cl(C)C", "Oc1ccccn1", "CCO", "Oc1ccccn1"],
        "release": [-2., -1., -1., -3., -1.],
    })
    assert metric_key(raw["smiles"][0]) == metric_key(raw["smiles"][2])
    cold, dropped, report = serve.distinct_rows(raw, workers=1)
    assert cold["ik14"].to_list() == ["new", "singleton", "other-query"]
    assert set(dropped["ik14"]) == {"old", "invalid"}
    assert (report["keyed_rows"], report["keyless"], report["twins"]) == (2, 1, 1)

    def unexpected_keying(smiles):
        pytest.fail(f"unexpected recomputation of cached keys: {smiles}")

    monkeypatch.setattr(MetricKeys, "column", staticmethod(unexpected_keying))
    warm, dropped_again, report_again = serve.distinct_rows(raw, workers=1)
    assert warm.equals(cold)
    assert dropped_again.sort("ik14").equals(dropped.sort("ik14"))
    assert report_again | {"seconds": 0} == report | {"seconds": 0}


def test_frozen_metric_key_adapter_delegates_only_metric_key(tmp_path, monkeypatch):
    import hashlib
    import sys
    from pathlib import Path

    from casmi.aligned import frozen_metric_keys
    from casmi.cache import CACHE
    from casmi.chem import MetricKeys, metric_key, scorer_key

    sentinel = object()

    def frozen_keyed(smiles, key, workers, chunk):
        assert key is scorer_key
        return sentinel

    released = SimpleNamespace(keyed=frozen_keyed)
    source = Path(frozen_metric_keys.__file__).parents[2]
    shadow = tmp_path / "casmi"
    shadow.mkdir()
    (shadow / "__init__.py").write_text("raise AssertionError('imported the frozen cwd')\n")
    monkeypatch.chdir(tmp_path)
    with frozen_metric_keys.use_shared_metric_keys(
        released, metric_key, python=Path(sys.executable), source=source, cache_root=CACHE.parent, scratch=tmp_path,
    ) as receipt:
        assert released.keyed(["CCO"], scorer_key, 1) is sentinel
        assert receipt["calls"] == 0
        raw = ["Oc1ccccn1", "O=c1cccc[nH]1", "Oc1ccccn1", "not a smiles"]
        keys = released.keyed(raw, metric_key, 1)
        want = sorted(set(raw))
        assert keys.rows() == [(smiles, metric_key(smiles)) for smiles in want]
        assert (receipt["calls"], receipt["hits"], receipt["misses"]) == (1, 0, 3)
        assert released.keyed(raw, metric_key, 1).equals(keys)
    assert released.keyed is frozen_keyed
    assert (receipt["calls"], receipt["hits"], receipt["misses"]) == (2, 3, 3)
    assert receipt["wall_s"] > 0
    assert receipt["store_generation"] == MetricKeys().generation()
    assert receipt["source_sha256"] == hashlib.sha256(Path(frozen_metric_keys.__file__).read_bytes()).hexdigest()


@pytest.mark.parametrize("a, b", [("Oc1ccccn1", "O=c1cccc[nH]1"),  # tautomers
                                  ("C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O"),  # stereoisomers
                                  ("[NH3+]CC(=O)[O-]", "NCC(=O)O"),  # a zwitterion: charges and hydrogens ignored
                                  ("CC(=O)O[Na]", "CC(=O)[O-].[Na+]"),  # a bond to a metal is cut, as InChI does
                                  ("[2H]C(=O)O", "C(=O)O")])  # a labelled hydrogen is a hydrogen
def test_drawings_of_one_metric_key_share_a_skeleton(a, b):
    from casmi.chem import metric_key

    assert metric_key(a) == metric_key(b)
    assert serve.skeleton_text(a) == serve.skeleton_text(b) is not None


def test_a_skeleton_keeps_elements_and_neighbours_but_not_bond_orders():
    from casmi.chem import metric_key

    t = serve.skeleton_text
    assert t("C=CCO") == t("CCCO") and metric_key("C=CCO") != metric_key("CCCO")
    assert t("CCOC") != t("CCCO") and t("CCN") != t("CCO")
    assert t("not a smiles") is None
    # parses unsanitised (a skeleton is drawable) but has no metric key: no skeleton, so distinct_rows drops it
    assert metric_key("CC(C)Cl=C") is None and t("CC(C)Cl=C") is None
