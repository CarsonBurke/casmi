import numpy as np
import polars as pl

from scripts.rerank.hierarchical import log_conditional, split_origins
from scripts.rerank.reader import Lists, held_out


def test_fixed_slots_keep_interleaved_ties_and_cutoff():
    rows = pl.DataFrame({
        "qid": [0, 0, 0, 0, 1, 1],
        "slot": [1, 3, 26, 2, 1, 2],
        "is_true": [False, True, False, False, True, False],
        "formula": ["A", "A", "A", "B", "A", "A"],
    })
    lists = Lists.from_rows(rows)
    scores = np.array([0, 0, 0, 100, np.nan, 1])
    np.testing.assert_allclose(lists.rr(scores, 3), [4 / 9, 0, 0])
    scores[1] = 1
    np.testing.assert_allclose(lists.rr(scores, 3), [1, 0, 0])


def test_source_holdout_purges_shared_formulas_from_other_sources():
    q = pl.DataFrame({"formula": ["A", "A", "B", "C"], "pool": ["np", "pub", "pub", "e180"]})
    folds, assignments = held_out(q)
    assert folds[0] == folds[1]
    np_fold = next(x for x in assignments["source_formula"] if x[0] == "np")
    np.testing.assert_array_equal(np_fold[1], [False, False, True, True])
    np.testing.assert_array_equal(np_fold[2], [True, False, False, False])


def test_origin_groups_split_only_inside_formulas():
    rows = pl.DataFrame({
        "qid": [0, 0, 0, 0, 1, 1],
        "slot": [1, 2, 4, 3, 1, 2],
        "is_true": [False, True, False, False, True, False],
        "formula": ["A", "A", "A", "B", "A", "A"],
        "origin": ["pubchem", "generated", "generated", "other", "pubchem", "pubchem"],
    })
    order, candidates, origins, _ = split_origins(rows, Lists.from_rows(rows))
    score = np.array([2., 1., 1., 3., 0., 2.])[order]
    normalized = log_conditional(score, candidates)
    np.testing.assert_allclose(np.add.reduceat(np.exp(normalized), candidates.start), 1)
    np.testing.assert_array_equal(origins.size, [2, 1, 1])
    np.testing.assert_array_equal(np.add.reduceat(origins.truth, origins.start), [1, 0, 1])


def test_source_bar_ties_share_rank_credit_between_singleton_origins():
    from scripts.rerank.hierarchical import groups
    from scripts.rerank.source_bar import simulate

    qids = np.array([0, 0, 1, 1])
    source_truth = np.array([True, False, False, True])
    candidate = groups(qids, source_truth, np.array([1, 2, 1, 2]), np.arange(4))
    origin = groups(qids, source_truth, np.array([0, 1, 0, 1]), np.array([0, 2]))
    draws, top, option_count = simulate(candidate, origin, np.zeros(4), 2, power=5)
    np.testing.assert_allclose(draws[:, 0, :].sum(axis=0), 1.5)
    np.testing.assert_allclose(top[:, 0], .5)
    np.testing.assert_array_equal(option_count, [2, 2])


def test_placebos_average_each_donor_once_and_keep_match_tiers():
    from scripts.rerank.placebo import paired_read

    edge = pl.DataFrame({"edge_id": [0], "qid": [0], "formula": ["A"], "pool": ["np"],
                         "cls": ["C3"], "band": ["<.5"], "tier": ["2–25"],
                         "judge_loss": [.1], "query_credit": [.2]})
    bags = pl.DataFrame({
        "edge_id": [0, 0, 0, 0], "slot": [0, 1, 2, 3], "tier": ["exact", "exact", "exact", "fallback"],
        "donor_mol_id": [0, 0, 1, 2], "changed_lib": [False] * 4, "changed_domain": [False] * 4,
        "changed_instrument": [False] * 4, "equal_annotated_ce": [True] * 4,
    })
    native = pl.DataFrame({"edge_id": [0], "native": [.1]})
    donor = pl.DataFrame({"edge_id": [0] * 4, "slot": [0, 1, 2, 3], "donor": [.2, .4, -.2, .2]})
    read = paired_read(edge, bags, native, donor, "f0")
    exact = read.filter(pl.col("assay") == "exact").row(0, named=True)
    assert exact["n_donors"] == 2 and exact["n_bags"] == 3
    np.testing.assert_allclose([exact["placebo"], exact["residual"]], [.05, .05])
    assert read.filter(pl.col("assay") == "eight_exact").is_empty()


def test_calibrated_provenance_logits_match_the_observation_density_ratio():
    from scipy.special import softmax
    from scipy.stats import gumbel_r

    from scripts.rerank.source_bar import posterior_logits

    x = np.array([-.8, .3, 2.1])
    shift = .7
    expected = gumbel_r.logpdf(x, loc=shift) - gumbel_r.logpdf(x)
    np.testing.assert_allclose(softmax(posterior_logits(x, shift)), softmax(expected))


def test_source_homolog_holdout_removes_only_one_ch2_step():
    from scripts.rerank.source_probe import homolog_holdouts

    q = pl.DataFrame({"pool": ["pub", "np", "np", "np", "np", "np"],
                      "formula": ["C7H12O2", "C6H10O2", "C8H14O2", "C9H16O2", "C8H14O3", "C7H12O2"]})
    _, train, test = next(row for row in homolog_holdouts(q) if row[0] == "pub")
    np.testing.assert_array_equal(train, [False, False, False, True, True, False])
    np.testing.assert_array_equal(test, [True, False, False, False, False, False])
