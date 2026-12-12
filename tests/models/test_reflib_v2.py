import numpy as np
import pytest

from casmi.retrieval.reflib_v2 import (
    FRAG_MARGIN,
    MIRROR_SIM,
    Reflib,
    Scan,
    _match,
    _prep,
    build_inverted_index,
    calib_base,
    calib_design,
    write_reflib,
)
from casmi.spectral import entropy_similarity

rng = np.random.default_rng(0)
A, B, C, D = b"AAAAAAAAAAAAAA", b"BBBBBBBBBBBBBB", b"CCCCCCCCCCCCCC", b"DDDDDDDDDDDDDD"


def _spectrum(pmz, n=30, base=None):
    if base is not None:
        mz, y = base
        return mz.copy(), y * rng.uniform(0.7, 1.3, len(y))
    mz = np.sort(rng.uniform(50, pmz - 2, n))
    return mz, rng.exponential(1.0, n)


def _write_lib(path, specs, charges=(0, 0, 0, 0)):
    """specs: (mol, pmz, neg, mz, y, lib); mols 0/1 are isomers 1.7 ppm apart."""
    masses = np.array([300.0, 300.0005, 450.0, 520.0])
    mks = np.array([A, B, C, D], "S14")
    specs = sorted(specs, key=lambda s: (s[2], s[1]))
    off = np.concatenate(([0], np.cumsum([len(s[3]) for s in specs]))).astype(np.int64)
    mz = np.concatenate([s[3] for s in specs]).astype(np.float32)
    y = np.concatenate([s[4] / s[4].max() for s in specs]).astype(np.float32)
    pmz = np.array([s[1] for s in specs])
    neg = np.array([s[2] for s in specs])
    smiles = ["C", "CC", "CCC", "CCCC"]
    heap = np.frombuffer("".join(smiles).encode(), np.uint8)
    soff = np.concatenate(([0], np.cumsum([len(s) for s in smiles])))
    fb, fo, fs, fw = build_inverted_index(off, mz, y, pmz, 16, loss=False)
    lb, lo, ls, lw = build_inverted_index(off, mz, y, pmz, 16, loss=True)
    write_reflib(
        path, peak_off=off, peak_mz=mz, peak_in=y, precursor_mz=pmz, is_neg=neg,
        pos_end=np.int64(np.searchsorted(neg, True)), spec_mol=np.array([s[0] for s in specs], np.int32),
        spec_lib=np.array([s[5] for s in specs], np.int16), spec_adduct=np.zeros(len(specs), np.int16),
        spec_ce=np.zeros(len(specs), np.float32), spec_orig_row=np.arange(len(specs), dtype=np.int64) + 100,
        mol_smiles_off=soff, mol_smiles_heap=heap, mol_formula_off=soff, mol_formula_heap=heap,
        mol_ik14=mks, mol_metric_key=mks, mol_neutral_mass=masses, mol_charge=np.array(charges, np.int8),
        mol_fp_u8=np.zeros((4, 256), np.uint8), mol_fp_pop=np.zeros(4, np.int16),
        mol_h2_embargo=np.array([False, False, False, True]),
        frag_bins=fb, frag_off=fo, frag_spec=fs, frag_w=fw, loss_bins=lb, loss_off=lo, loss_spec=ls, loss_w=lw,
        lib_names=np.array(["lib0", "lib1", "lib2"]), adduct_names=np.array(["[M+H]+"]),
    )
    return specs


@pytest.mark.parametrize("seed", range(20))
def test_kernels_match_v13_entropy_similarity(seed):
    r = np.random.default_rng(seed)
    ma = np.sort(r.uniform(50, 420, 40))
    ia = r.exponential(1, 40)
    mb = np.sort(np.concatenate([ma[:20] + r.normal(0, 0.003, 20), r.uniform(50, 420, 15)]))
    ib = r.exponential(1, len(mb))
    assert _match(*_prep(ma, ia, np.inf), *_prep(mb, ib, np.inf))[0] == pytest.approx(
        entropy_similarity(ma, ia, mb, ib, 0.01, 10.0, 1e9), abs=1e-12)
    c = 400.0 - FRAG_MARGIN
    assert _match(*_prep(ma, ia, c), *_prep(mb, ib, c))[0] == pytest.approx(
        entropy_similarity(ma[ma < c], ia[ma < c], mb[mb < c], ib[mb < c], 0.01, 10.0, 1e9), abs=1e-12)


@pytest.fixture
def lib(tmp_path):
    base_a, other_a, base_c = _spectrum(301.0), _spectrum(301.0), _spectrum(451.0)
    specs = [
        (0, 301.0073, False, *base_a, 0),  # mirror of the query below
        (0, 301.0073, False, *other_a, 1),  # same structure, another measurement
        (1, 301.0078, False, *_spectrum(301.0), 1),  # isomer
        (2, 451.0073, False, *base_c, 1),
        (3, 521.0073, False, base_c[0].copy(), base_c[1].copy(), 1),  # analog of c (embargoed structure)
        (0, 299.0, True, *_spectrum(299.0), 2),
    ]
    _write_lib(tmp_path / "lib", specs)
    return Reflib(tmp_path / "lib"), base_a, other_a, base_c


def _q(base, pmz):
    return [Scan(*_spectrum(pmz, base=base), pmz, False)]


def test_features_and_mirror_exclusion(lib):
    L, base_a, _, _ = lib
    q = _q(base_a, 301.0073)
    f = L.features(q, [A, B, b"ZZZZZZZZZZZZZZ"])
    assert f["c1_sim_max"][0] > 0.9 and f["c1_lib_n"].tolist() == [2, 1, 0]
    assert f["c1_has_lib"].tolist() == [True, True, False]
    assert f["c1_isomer_density"][0] == 2
    assert np.isnan(f["c1_log_lr"][0])
    ex = L.eval_exclusions(q, A)
    assert len(ex) == 1 and L.spec_mk[ex[0]] == L.key_id(A)
    g = L.features(q, [A], exclude=ex)
    assert g["c1_lib_n"][0] == 1 and g["c1_sim_max"][0] < MIRROR_SIM
    own = L.eval_exclusions(q, b"ZZZZZZZZZZZZZZ", own_rows=[int(L.spec_orig_row[2])])
    assert 2 in own.tolist()


def test_copy_under_another_structure_is_excluded(lib):
    L, _, _, base_c = lib
    # a C measurement asked as if the answer were A: its copy under C (same precursor) goes; D holds the same peaks
    # 70 Da away, outside COPY_PREC, so it stays
    q = _q(base_c, 451.0073)
    ex = L.eval_exclusions(q, A)
    assert L.spec_mk[ex].tolist() == [L.key_id(C)]


def test_withheld_structure_is_not_injected_nor_counted(lib):
    L, base_a, _, _ = lib
    q = _q(base_a, 301.0073)
    rows = L.inject(q, [("H", 300.0002)], ppm=5)
    assert sorted(r["metric_key"] for r in rows) == ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"]
    ex = L.eval_exclusions(q, A, withhold_structure=True)
    rows = L.inject(q, [("H", 300.0002)], ppm=5, exclude=ex)
    assert [r["metric_key"] for r in rows] == ["BBBBBBBBBBBBBB"]
    assert rows[0]["c1_isomer_density"] == 1  # A is hidden, so not a visible isomer


def test_truth_libs_and_embargo(lib):
    L, base_a, _, _ = lib
    q = _q(base_a, 301.0073)
    ex = L.eval_exclusions(q, A, truth_libs=["lib1"])
    assert set(L.spec_lib[ex].tolist()) == {0, 1} and set(L.spec_mk[ex].tolist()) == {L.key_id(A)}
    emb = L.eval_exclusions(q, b"ZZZZZZZZZZZZZZ", embargo=True)
    assert set(L.spec_mk[emb].tolist()) >= {L.key_id(D)}


def test_nan_mass_falls_back_to_library_mass(lib):
    L, base_a, _, _ = lib
    q = _q(base_a, 301.0073)
    f = L.features(q, [A], cand_masses=np.array([np.nan]))
    g = L.features(q, [A])
    assert f["c1_isomer_density"][0] == g["c1_isomer_density"][0] == 2


def test_refs_routes_and_empty(lib):
    L, _, _, base_c = lib
    q = _q(base_c, 451.0073)
    refs = L.refs(q, R=4)
    by_route = {r["route"]: r for r in refs}
    assert L.spec_mol[by_route["c1"]["spec"]] == 2 and by_route["c1"]["neutral_mass"] == 450.0
    assert any(L.spec_mol[r["spec"]] == 3 and r["route"] == "analog" for r in refs)
    assert len({r["spec"] for r in refs}) == len(refs) <= 4
    assert L.refs([], R=4) == [] and L.inject([], [("H", 300.0)]) == []


def test_key_mass_prefers_neutral_structure(tmp_path):
    specs = [(0, 301.0073, False, *_spectrum(301.0), 0), (1, 301.0078, False, *_spectrum(301.0), 0)]
    _write_lib(tmp_path / "lib", specs, charges=(1, 0, 0, 0))
    L = Reflib(tmp_path / "lib")
    assert L.mk_mass[L.key_id(B)] == pytest.approx(300.0005)


def test_calibration_design_is_monotone_and_shares_base():
    s = np.linspace(0, 1, 11)
    X, sign = calib_design(s, s, s, np.full(11, 5), np.full(11, 3))
    w = np.where(sign > 0, 1.0, 0.0)
    assert np.all(np.diff(X @ w) >= 0)
    B = calib_base(np.array([1, 2, 3, 4, 8, 9, 50]))
    assert B.tolist() == [[0, 0, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]]
    assert np.array_equal(X[:, -3:], calib_base(np.full(11, 3)))


def test_fix5a_unified_copy_rule_and_adduct_shift_in_both_paths(tmp_path):
    """Fix 5a: unified is_query_copy_mask catches frag=1.0 3-peak copies & adduct-shifted copies while keeping 0.96 replicates."""
    from casmi.retrieval.reflib_v2 import (
        COPY_ADDUCT_DELTAS_NEG,
        COPY_ADDUCT_DELTAS_POS,
        is_query_copy_mask,
        prepare,
    )
    from casmi.v33.forward_scoring import retrieve_top_templates_pure_sim

    # Rule-9 check: canonical adduct shift deltas derived automatically cover both pos and neg modes!
    for expected_pos in (21.9819, 37.9559, 17.0265, 18.0106):
        assert np.min(np.abs(COPY_ADDUCT_DELTAS_POS - expected_pos)) < 0.002
    for expected_neg in (18.0106, 35.9767, 46.0055, 60.0211):
        assert np.min(np.abs(COPY_ADDUCT_DELTAS_NEG - expected_neg)) < 0.002

    # Build a synthetic reflib with:
    # - Query: 3 fragment peaks [100, 150, 200] + precursor peak at 301.10 ([M+H]+).
    # - Spec A (precursor-stripped copy): same 3 fragment peaks [100, 150, 200] at pmz=301.10 -> full ~= 0.75-0.85, frag = 1.00, nm = 3!
    # - Spec B (real cross-lab replicate): same 3 fragment peaks + precursor with slight intensity perturbation -> full ~= 0.96, frag ~= 0.96!
    # - Spec C (Na-H cross-adduct duplicate): pmz = 301.10 + 21.9819 = 323.0819 ([M+Na]+), same 3 fragment peaks -> frag = 1.00!
    # - Spec D (unrelated distant-pmz analog): pmz = 371.10 (+70 Da, NOT an adduct shift), same 3 fragment peaks -> KEPT!
    q_mz = np.array([100.05, 150.08, 200.10, 301.10], dtype=np.float64)
    q_in = np.array([0.50, 0.40, 0.30, 0.80], dtype=np.float64)
    q_scans = [Scan(q_mz, q_in, 301.10, False)]

    # Tune replicate B so both full and frag entropy similarity sit strictly in [0.95, 0.985] (kept under 0.99 copy rule!).
    rep_mz = np.array([100.05, 150.08, 200.10, 240.12, 301.10], dtype=np.float64)
    rep_in = np.array([0.50, 0.40, 0.30, 0.04, 0.80], dtype=np.float64)

    # Also test negative-mode formate adduct shift (+46.0055 Da) on a 1-peak scan!
    q_neg_mz = np.array([120.04, 299.08], dtype=np.float64)
    q_neg_in = np.array([0.60, 0.40], dtype=np.float64)
    q_neg_scans = [Scan(q_neg_mz, q_neg_in, 299.08, True)]

    specs = [
        (0, 301.10, False, q_mz[:3], q_in[:3], 0),                                   # 0: precursor-stripped copy (frag=1.0, full<0.9, nm=3)
        (0, 301.10, False, rep_mz, rep_in, 1),                                       # 1: real cross-lab replicate (full~0.96, frag~0.96 -> KEPT!)
        (1, 301.10 + 21.9819, False, q_mz[:3], q_in[:3], 1),                         # 2: Na-H cross-adduct duplicate (dpmz=21.9819, frag=1.0 -> CAUGHT!)
        (2, 371.10, False, q_mz[:3], q_in[:3], 1),                                   # 3: distant analog (+70 Da -> KEPT!)
        (0, 299.08 + 46.0055, True, np.array([120.04]), np.array([1.0]), 1),         # 4: neg-mode formate adduct-shifted 1-peak copy -> CAUGHT!
    ]
    _write_lib(tmp_path / "copy_lib", specs)
    L = Reflib(tmp_path / "copy_lib")

    # Identify sorted spec indices by (is_neg, precursor_mz, n_peaks)
    pos_specs = [i for i in range(L.n_spec) if not L.is_neg[i]]
    idx_stripped = [i for i in pos_specs if abs(L.precursor_mz[i] - 301.10) < 0.01 and (L.peak_off[i + 1] - L.peak_off[i]) == 3][0]
    idx_replicate = [i for i in pos_specs if abs(L.precursor_mz[i] - 301.10) < 0.01 and (L.peak_off[i + 1] - L.peak_off[i]) == 5][0]
    idx_na_copy = [i for i in pos_specs if abs(L.precursor_mz[i] - 323.0819) < 0.01][0]
    idx_analog = [i for i in pos_specs if abs(L.precursor_mz[i] - 371.10) < 0.01][0]
    idx_neg_copy = [i for i in range(L.n_spec) if L.is_neg[i]][0]

    # Verify replicate B actually has full & frag in [0.94, 0.985] and stripped copy has full < 0.95 & frag >= 0.99!
    qp = prepare(q_scans)
    full_c, frag_c, nm_c = L._sims(qp, np.array([0, 0, 0]), np.array([idx_stripped, idx_replicate, idx_na_copy]), frag=True)
    assert full_c[0] < 0.95 and frag_c[0] >= 0.99 and nm_c[0] == 3
    assert 0.92 <= full_c[1] < 0.99 and 0.92 <= frag_c[1] < 0.99
    assert frag_c[2] >= 0.99

    # 1. Direct is_query_copy_mask check
    mask_pos = is_query_copy_mask(L, qp, np.array([idx_stripped, idx_replicate, idx_na_copy, idx_analog]))
    assert mask_pos.tolist() == [True, False, True, False]

    # 2. eval_exclusions (C1 mode: withhold_structure=False) catches stripped + Na-H copies and KEEPS replicate & analog!
    ex = set(L.eval_exclusions(q_scans, A, withhold_structure=False).tolist())
    assert idx_stripped in ex
    assert idx_na_copy in ex
    assert idx_replicate not in ex
    assert idx_analog not in ex

    # 3. retrieve_top_templates_pure_sim(filter_query_copies=True) agrees 100% identically!
    hits = retrieve_top_templates_pure_sim(L, q_scans, max_templates=8, exclude=None, filter_query_copies=True)
    hit_specs = {h["spec"] for h in hits}
    assert idx_stripped not in hit_specs
    assert idx_na_copy not in hit_specs
    assert idx_replicate in hit_specs
    assert idx_analog in hit_specs

    # 4. Negative-mode 1-peak formate adduct-shifted copy caught by BOTH eval_exclusions and retrieve_top_templates_pure_sim!
    ex_neg = set(L.eval_exclusions(q_neg_scans, A, withhold_structure=False).tolist())
    assert idx_neg_copy in ex_neg
    hits_neg = retrieve_top_templates_pure_sim(L, q_neg_scans, max_templates=8, exclude=None, filter_query_copies=True)
    assert idx_neg_copy not in {h["spec"] for h in hits_neg}
