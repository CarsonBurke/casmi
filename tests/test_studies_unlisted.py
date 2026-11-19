import numpy as np
import polars as pl

from casmi.studies.unlisted import TOP, above_tied, chunk_fate, ordinal_rank, segment_starts


def brute(score, true, mask, qid):
    out = []
    for q in np.unique(qid):
        m = qid == q
        best = score[m & true].max() if (m & true).any() else -np.inf
        sel = m & ~true & (np.ones_like(true) if mask is None else mask)
        out.append(((score[sel] > best).sum(), (score[sel] == best).sum()))
    return np.array(out).T


def test_above_tied_matches_a_direct_count():
    rng = np.random.default_rng(0)
    qid = np.sort(rng.integers(0, 6, 200))
    score = rng.integers(0, 5, 200).astype(float)  # many ties
    true = rng.random(200) < 0.1
    mask = rng.random(200) < 0.5
    starts = segment_starts(qid)
    for m in (None, mask):
        np.testing.assert_array_equal(np.array(above_tied(score, true, m, starts)), brute(score, true, m, qid))


def test_ordinal_rank_breaks_ties_by_row_order_within_each_query():
    qid = np.array([0, 0, 0, 1, 1])
    score = np.array([1.0, 3.0, 1.0, -np.inf, 2.0])
    np.testing.assert_array_equal(ordinal_rank(score, segment_starts(qid)), [2, 1, 3, 2, 1])


def test_chunk_fate_counts_the_tail_and_the_shortlist():
    # One query: TOP + 3 rows; the truth (NP member) is last by stage 1, so past the cut, with one NP row
    # beside it in the tail scored above it by inverse evidence.
    n = TOP + 3
    s1 = np.arange(n, 0, -1).astype(float)
    true = np.zeros(n, bool)
    true[-1] = True
    npm = np.zeros(n, bool)
    npm[[0, n - 2, n - 1]] = True
    joint = np.zeros(n)
    joint[n - 2], joint[n - 1] = 2.0, 1.0
    d = pl.DataFrame({"qid": np.zeros(n, np.uint32), "is_true": true, "prior": np.zeros(n), "np": npm,
                      "in_pubchem": np.ones(n, bool), "generated": np.zeros(n, bool), "guided": np.zeros(n, bool),
                      "in_library": np.zeros(n, bool), "s1": s1, "s1c": s1, "fin": s1, "finc": s1, "joint": joint,
                      "xe": joint})
    truth, rows = chunk_fate(d)
    r = truth.row(0, named=True)
    assert r["s1_above"] == n - 1 and r["tail_np"] == 1 and r["tail_np_above"] == 1 and r["tail_other_above"] == 0
    assert r["t_np"] and r["n_np"] == 3
    assert rows["rows"].sum() == n - 1 and rows["in500"].sum() == TOP
