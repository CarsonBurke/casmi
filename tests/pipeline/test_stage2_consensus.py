import numpy as np
import pytest

from casmi.stage2_v5.consensus import centered_consensus, consensus_names, panel_consensus


def _csr(fps):
    indices = np.array([bit for fp in fps for bit in sorted(fp)], dtype=np.uint16)
    offsets = np.cumsum([0, *(len(fp) for fp in fps)], dtype=np.int64)
    return indices, offsets


def _reference(logits, fps, formulas=None):
    n, n_engines = logits.shape
    out = np.zeros((n, 2 * n_engines + 3))
    for i, fp in enumerate(fps):
        if not fp or (formulas is not None and formulas[i] < 0):
            continue
        deltas, concentration, top = {}, [], []
        for e in range(n_engines):
            js = [j for j in range(n) if j != i and fps[j] and np.isfinite(logits[j, e])
                  and (formulas is None or formulas[j] == formulas[i])]
            if not js:
                continue
            similarity = np.array([len(fp & fps[j]) / len(fp | fps[j]) for j in js])
            scores = logits[js, e]
            weights = np.exp(scores - scores.max())
            probs = weights / weights.sum()
            u = similarity.mean()
            deltas[e] = out[i, e] = probs @ similarity - u
            positive = probs[probs > 0]
            entropy = -(positive @ np.log(positive))
            concentration.append(1 - entropy / np.log(len(js)) if len(js) > 1 else 0.)
            cutoff = np.sort(scores)[-min(5, len(js))]
            top.append(similarity[scores >= cutoff].mean() - u)
        if deltas:
            for e in range(n_engines):
                others = [d for engine, d in deltas.items() if engine != e]
                if others:
                    out[i, n_engines + e] = np.mean(others)
            out[i, -3:] = (np.mean(list(deltas.values())), np.mean(concentration), np.mean(top))
    return out


@pytest.fixture
def query():
    fps = [{1, 80}, {1, 2, 80}, {1, 3, 80}, {4, 100}, {4, 5, 100}, {5, 7, 100}, {4, 8}, {9}, set()]
    logits = np.array([[0, 1, np.nan], [0, 2, np.nan], [2, 1, np.nan], [10_000, 8, np.nan],
                       [2, 9, np.nan], [2, 9, np.nan], [0, np.nan, np.nan], [0, 2, np.nan],
                       [100_000., 100_000., 100_000.]])
    return logits, fps


@pytest.mark.parametrize("same_formula", [False, True])
def test_centered_consensus_matches_reference_and_candidate_permutation(query, same_formula):
    logits, fps = query
    formulas = np.array([0, 0, 1, 1, 1, 1, 1, -1, 1]) if same_formula else None
    # Sidecar's atom-pair/torsion blocks must be ignored, even on a Morgan-missing row.
    sidecar_rows = [fp | {4200, 7000} for fp in fps]
    result = centered_consensus(logits, *_csr(sidecar_rows), formula_ids=formulas)
    assert result.shape[1] == len(consensus_names(("e2e", "fwd", "writer")))
    np.testing.assert_allclose(result, _reference(logits, fps, formulas), atol=1e-7)
    shuffled = np.array([7, 2, 4, 0, 8, 6, 5, 3, 1])
    got = centered_consensus(logits[shuffled], *_csr([sidecar_rows[i] for i in shuffled]),
                             formula_ids=formulas[shuffled] if same_formula else None)
    np.testing.assert_allclose(got, result[shuffled], atol=1e-7)


def test_uniform_centering_is_exact_even_with_missing_scores_and_fingerprints(query):
    logits, fps = query
    constant = np.where(np.isfinite(logits), 42., np.nan)
    for formulas in (None, np.array([0, 0, 1, 1, 1, 1, 1, -1, 1])):
        features = centered_consensus(constant, *_csr(fps), formula_ids=formulas)
        np.testing.assert_array_equal(features, 0.)


def test_panel_queries_are_independent_and_singletons_are_neutral(query):
    logits, fps = query
    out = panel_consensus(logits, *_csr(fps), np.array([0, 3, 3, 8, 9]))
    expected = np.concatenate([centered_consensus(logits[a:b], *_csr(fps[a:b]))
                               for a, b in [(0, 3), (3, 8), (8, 9)]])
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_array_equal(out[-1], 0.)


def test_bad_fingerprint_and_group_offsets_are_rejected(query):
    logits, fps = query
    idx, off = _csr(fps)
    with pytest.raises(ValueError, match="fingerprint CSR"):
        centered_consensus(logits, idx, off[:-1])
    with pytest.raises(ValueError, match="query offsets"):
        panel_consensus(logits, idx, off, [0, 6, 3, len(logits)])
