import numpy as np

from casmi.models.retrieval.reflib_v2 import COPY_SIM, FRAG_MARGIN, _match, _possible_copies, _prep


def test_entropy_prefilter_has_no_false_negatives_for_either_channel():
    rng = np.random.default_rng(975)
    query = np.array([108.2, 118.5, 199.3, 599.0, 1298.1, 1300.0])
    weights = np.array([0.8, 0.4, 0.2, 0.07, 0.05, 1.0])
    full = _prep(query, weights, np.inf)
    frag = _prep(query, weights, 1300.0 - FRAG_MARGIN)
    references = [
        query,
        query[:-1],
        query[:-2],
        query + 30.0,
        query + 0.0099,
        query + np.array([0.0, 0.0, 0.0, 0.0, 0.011, 0.011]),
        np.array([]),
    ]
    for _ in range(200):
        ref = query + rng.normal(0, rng.uniform(0, 0.02), len(query))
        references.append(np.sort(np.r_[ref[rng.random(len(ref)) > 0.1], ref[0] + 0.003]))
    off = np.cumsum([0] + [len(v) for v in references])
    raw = np.concatenate(references).astype(np.float32)
    eligible = _possible_copies(np.arange(len(references)), off, raw, *full, *frag, COPY_SIM)
    exact = []
    for a, b in zip(off[:-1], off[1:], strict=True):
        r = raw[a:b]
        y = np.array([weights[np.argmin(abs(query - v))] for v in r])
        both = _match(*full, *_prep(r, y, np.inf))[0]
        short = _match(*frag, *_prep(r, y, 1300.0 - FRAG_MARGIN))[0]
        exact.append(max(both, short) >= COPY_SIM)
    assert exact[0] and exact[1] and exact[5] and not eligible[3]
    assert np.all(eligible[exact]) and not eligible[6]
    assert eligible.sum() < len(exact) // 2


def test_exact_weight_at_cut_is_kept_and_repeated_peak_is_conservative():
    a = np.array([100.0, 100.008, 102.0])
    w = np.array([0.48, 0.50, 0.02])
    raw = np.array([100.004, 102.0, 100.0])
    incl = _possible_copies(np.array([0, 1]), np.array([0, 1, 3]), raw, a, w, a, w, COPY_SIM)
    assert incl.tolist() == [True, True]
