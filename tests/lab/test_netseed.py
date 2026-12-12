import numpy as np

from casmi.studies.netseed import FLOOR, Peaks, build_index, modified_cosine, pack, search, weights

TOL = 0.02


def _spectrum(mz, intensity):
    return np.asarray(mz, np.float32), weights(np.asarray(intensity, np.float32))


def _peaks(spectra, precursors, owners=None, positive=None):
    n = len(spectra)
    return pack([np.stack([np.asarray(mz, np.float32), np.asarray(i, np.float32)], 1) for mz, i in spectra],
                np.asarray(precursors, float), np.asarray(precursors, float) - 1.00728,
                np.ones(n, bool) if positive is None else positive, np.arange(n), np.arange(n) if owners is None else owners)


def _reference(mz_a, w_a, mz_b, w_b, shift, tol):
    """The definition, by brute force: every pair matching directly or shifted, taken greedily by product."""
    pairs = sorted(((float(w_a[i]) * float(w_b[j]), i, j) for i in range(len(mz_a)) for j in range(len(mz_b))
                    if abs(float(mz_a[i]) - float(mz_b[j])) <= tol or abs(float(mz_a[i]) - shift - float(mz_b[j])) <= tol),
                   key=lambda p: -p[0])
    used_a, used_b, score, n = set(), set(), 0.0, 0
    for p, i, j in pairs:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            score += p
            n += 1
    return score, n


def test_shifted_match_is_scored():
    # b is a with a CH2 (14.01565) on the part that the 150 and 200 fragments keep; 91 and 119 do not carry it.
    shift = 14.01565
    a = _spectrum([91.054, 119.049, 150.000, 200.000], [40.0, 60.0, 100.0, 80.0])
    b = _spectrum([91.054, 119.049, 150.000 - shift, 200.000 - shift], [40.0, 60.0, 100.0, 80.0])
    score, matched = modified_cosine(*a, *b, shift, TOL)
    assert matched == 4 and np.isclose(score, 1.0, atol=1e-6)
    # Without the shift only the two unmoved fragments match: the cosine.
    score, matched = modified_cosine(*a, *b, 0.0, TOL)
    assert matched == 2 and np.isclose(score, (40 + 60) / (40 + 60 + 100 + 80), atol=1e-6)
    # The shift has a sign: a is the heavier one.
    assert modified_cosine(*a, *b, -shift, TOL)[1] == 2


def test_each_peak_is_used_once_and_the_larger_product_wins():
    # a's 120 matches b's 120 directly and b's 100 shifted; b's 100 also matches a's 100 directly.
    a = _spectrum([100.0, 120.0], [1.0, 4.0])
    b = _spectrum([100.0, 120.0], [9.0, 1.0])
    score, matched = modified_cosine(*a, *b, 20.0, TOL)
    wa, wb = a[1], b[1]
    assert matched == 1 and np.isclose(score, wa[1] * wb[0])  # 120 -> 100 shifted takes both peaks' partners
    assert (score, matched) == _reference(*a, *b, 20.0, TOL)


def test_tolerance_edge():
    a = _spectrum([100.0], [1.0])
    assert modified_cosine(*a, *_spectrum([100.015], [1.0]), 0.0, TOL)[1] == 1
    assert modified_cosine(*a, *_spectrum([100.025], [1.0]), 0.0, TOL)[1] == 0


def test_matches_brute_force_on_random_spectra():
    rng = np.random.default_rng(0)
    grid = np.arange(50.0, 400.0, 0.05)
    for _ in range(200):
        shift = float(rng.choice([0.0, 2.01565, 14.01565, 15.99491, -18.01056]))
        mz_a = np.sort(rng.choice(grid, rng.integers(1, 40), replace=False))
        moved = rng.random(len(mz_a)) < 0.5
        mz_b = np.sort(np.unique(np.concatenate([mz_a[moved] - shift, mz_a[~moved][: rng.integers(0, 10)],
                                                 rng.choice(grid, rng.integers(1, 20), replace=False)])))
        a, b = _spectrum(mz_a, rng.random(len(mz_a)) + 0.01), _spectrum(mz_b, rng.random(len(mz_b)) + 0.01)
        score, matched = modified_cosine(*a, *b, shift, TOL)
        want, n = _reference(*a, *b, shift, TOL)
        assert matched == n and np.isclose(score, want, atol=1e-6)


def _random_library(rng, n):
    grid = np.arange(50.0, 300.0, 0.05)
    spectra, precursors = [], []
    base = np.sort(rng.choice(grid, 12, replace=False))
    for k in range(n):
        if k % 3 == 0:  # a family: the base spectrum with some peaks moved by this member's mass difference
            shift = float(rng.choice([0.0, 14.01565, 15.99491, 162.05282]))
            moved = rng.random(len(base)) < 0.5
            mz = np.sort(np.where(moved, base + shift, base))
            precursors.append(320.0 + shift)
        else:
            mz = np.sort(rng.choice(grid, rng.integers(3, 30), replace=False))
            precursors.append(float(rng.uniform(310.0, 500.0)))
        spectra.append((mz, rng.random(len(mz)) + 0.05))
    return _peaks(spectra, precursors)


def test_search_equals_scoring_every_pair():
    rng = np.random.default_rng(1)
    lib = _random_library(rng, 240)
    links, best = search(lib, lib, [np.array([o]) for o in lib.owner.tolist()], threads=2, min_matched=3)
    want = {}
    for q in range(len(lib)):
        a = lib.mz[lib.off[q]:lib.off[q + 1]], lib.w[lib.off[q]:lib.off[q + 1]]
        for s in range(len(lib)):
            if s != q:
                b = lib.mz[lib.off[s]:lib.off[s + 1]], lib.w[lib.off[s]:lib.off[s + 1]]
                want[q, s] = modified_cosine(*a, *b, lib.precursor[q] - lib.precursor[s], TOL)
    kept = {(q, s): (score, n) for (q, s), (score, n) in want.items() if score >= FLOOR and n >= 3}
    got = {(q, s): (score, n) for q, s, score, n in links.select("q", "l", "score", "matched").iter_rows()}
    assert len(kept) > 50 and got.keys() == kept.keys()
    assert all(np.isclose(got[k][0], kept[k][0], atol=1e-6) and got[k][1] == kept[k][1] for k in kept)
    for q, score, at, cut in best.select("q", "best", "best_l", "cut").iter_rows():
        top = max((v[0] for (a, _), v in want.items() if a == q and v[1] >= 3), default=0.0)
        assert not cut and np.isclose(score, top, atol=1e-6) and (at >= 0) == (top > 0)
    assert (best["best"] < FLOOR).any() and (best["best"] >= FLOOR).any()  # both paths of the search ran


def test_search_respects_polarity_and_exclusions():
    spec = ([91.054, 119.049, 150.0, 180.0, 200.0, 220.0, 250.0], [1.0] * 7)
    lib = _peaks([spec] * 4, [300.0] * 4, owners=np.array([0, 1, 2, 2]), positive=np.array([True, True, True, False]))
    links, best = search(lib.take(np.array([True, False, False, False])), lib, [np.array([0, 1])], threads=1)
    assert links.select("l", "matched").rows() == [(2, 7)]  # 0 and 1 excluded by owner, 3 is the other polarity
    assert best["best_l"].to_list() == [2] and np.isclose(best["best"][0], 1.0, atol=1e-6)


def test_take_and_index_keep_spectra_together():
    lib = _peaks([([100.0, 150.0], [1.0, 2.0]), ([120.0], [1.0]), ([90.0, 130.0, 170.0], [3.0, 1.0, 1.0])], [200.0, 210.0, 220.0])
    part = lib.take(np.array([True, False, True]))
    assert isinstance(part, Peaks) and part.off.tolist() == [0, 2, 5] and part.row.tolist() == [0, 2]
    assert part.mz.tolist() == [100.0, 150.0, 90.0, 130.0, 170.0]
    index = build_index(part)
    assert index.frag_mz.tolist() == sorted(part.mz.tolist()) and index.frag_spec.tolist() == [1, 0, 1, 0, 1]
    assert np.allclose(index.loss_mz, sorted([100.0, 50.0, 130.0, 90.0, 50.0]))
