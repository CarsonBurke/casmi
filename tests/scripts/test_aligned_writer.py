"""The aligned writer on small fixtures: annotation, the held-out filter, batches and the model's contracts (CPU)."""

import itertools
import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from casmi.aligned.annotate import ALTS, ERR_UNIT, annotate_top
from casmi.aligned.pack import (
    ROLE_EVAL,
    ROLE_S1,
    ROLE_TRAIN,
    FormulaIndex,
    WriterPack,
    held_out_rows,
    key_ids,
    top_peaks,
    write_index,
)
from casmi.aligned.reads import reach_tables
from casmi.aligned.score import (
    SLOTS,
    ScoreBucket,
    Scorer,
    ScoreShape,
    TokenScorer,
    aggregate,
    fill_tokens,
    listed,
    play,
    pools_of,
)
from casmi.aligned.wdata import (
    Batches,
    Bucket,
    ListBucket,
    Lists,
    Shape,
    Templates,
    bucket_of,
    evidence_rows,
    hypothesis_rows,
    query_batches,
    synth_peaks,
    train_role_only,
)
from casmi.aligned.writer import (
    ABSENT,
    EVIDENCE,
    HEAVY_COLUMNS,
    N_ELEMENTS,
    Guess,
    Writer,
    WriterConfig,
    config_of,
    teacher_sums,
)
from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES, ELEMENTS
from casmi.denovo.fast_decode import DecodeWorkspace
from casmi.denovo.model import DecodeCache
from casmi.denovo.tokens import HEAVY, Vocab
from casmi.device import inference_autocast_dtype
from casmi.inverse.annotate import (
    A_MATCHED,
    M_H,
    N_ANN,
    RDBE_WEIGHT,
    TOL_ABS,
    TOL_PPM,
    formula_counts,
    ion_deltas,
)
from casmi.inverse.annotate import annotate as annotate_inverse

PROTON = ion_deltas(1, float("nan"))


def brute(formula: np.ndarray, mz: float, deltas: np.ndarray) -> list[tuple[float, tuple, int]]:
    """Every (|error|, counts, kind) subformula of `formula` within tolerance of `mz`, by enumeration."""
    out = []
    tol = max(TOL_PPM * 1e-6 * mz, TOL_ABS)
    for counts in itertools.product(*(range(int(n) + 1) for n in formula)):
        m = float(np.dot(counts, ELEMENT_MASSES))
        rdbe = 1.0 + sum(c * RDBE_WEIGHT[e] for e, c in enumerate(counts) if e != ELEMENT_INDEX["H"]) - 0.5 * counts[ELEMENT_INDEX["H"]]
        if rdbe < -1.0:
            continue
        for k, d in enumerate(deltas):
            if not np.isnan(d) and abs(mz - d - m) <= tol:
                out.append((abs(mz - d - m), counts, k))
    return sorted(out)


def annotate(formula: np.ndarray, mz: np.ndarray, deltas: np.ndarray):
    alt = np.zeros((len(mz), ALTS, N_ELEMENTS), np.uint8)
    err, kind = np.zeros((len(mz), ALTS), np.int16), np.zeros((len(mz), ALTS), np.uint8)
    n = np.zeros(len(mz), np.uint8)
    annotate_top(formula.astype(np.int64), mz, deltas, alt, err, kind, n)
    return alt, err, kind, n


def test_annotation_is_the_nearest_subformulas_in_order():
    formula = formula_counts(["C7H10N2O3S"])[0]
    rng = np.random.default_rng(0)
    true = np.array([rng.integers(0, f + 1) for f in formula])
    true[ELEMENT_INDEX["H"]] = min(true[ELEMENT_INDEX["H"]], 6)
    mz = np.array([float(np.dot(true, ELEMENT_MASSES)) + PROTON[0] + 3e-4, 58.0651, 20.0, 141.0328, 97.0284])
    alt, err, kind, n = annotate(formula, mz, PROTON)
    for q, m in enumerate(mz):
        want = brute(formula, m, PROTON)
        assert n[q] == len(want)
        for a, (e_abs, counts, k) in enumerate(want[:ALTS]):
            assert tuple(alt[q, a]) == counts and kind[q, a] == k
            assert abs(abs(err[q, a]) * ERR_UNIT * m - e_abs) < ERR_UNIT * m
        assert not alt[q, len(want):].any()
    assert n[2] == 0  # no ion of this formula weighs 20


def test_inverse_and_writer_share_the_formula_annotation_window():
    formula = formula_counts(["C10H22"])[0].astype(np.int64)
    low, high = formula_counts(["C3H6", "C10H20"]) @ ELEMENT_MASSES + PROTON[0]
    mz = np.array([low + 0.0015, low + 0.0025, high + 0.0025])
    # The low ion uses the 2 mDa floor. At the higher ion, 20 ppm exceeds 2.5 mDa.
    matched = [True, False, True]
    inverse = np.zeros((len(mz), N_ANN), np.int16)
    annotate_inverse(formula, mz, PROTON, inverse)
    _, _, _, n = annotate(formula, mz, PROTON)
    assert inverse[:, A_MATCHED].astype(bool).tolist() == matched
    assert (n > 0).tolist() == matched


def test_annotation_keeps_the_carrier_ion_apart():
    formula = formula_counts(["C6H12O6"])[0]
    sodium = ion_deltas(1, float(ELEMENT_MASSES[ELEMENT_INDEX["Na"]]))
    ion = formula_counts(["C3H6O3"])[0]
    mz = np.array([float(np.dot(ion, ELEMENT_MASSES)) + sodium[1], float(np.dot(ion, ELEMENT_MASSES)) + sodium[0]])
    alt, _, kind, n = annotate(formula, mz, sodium)
    assert n.min() >= 1 and (kind[0, 0], kind[1, 0]) == (1, 0)
    assert tuple(alt[0, 0]) == tuple(ion) and abs(M_H - 1.00783) < 1e-4


def test_top_peaks_keeps_the_heaviest_in_mass_order():
    mz = np.array([10.0, 20, 30, 40, 50, 60, 70])
    inten = np.array([1.0, 9, 4, 4, 16, 0, 2], np.float32)
    off = np.array([0, 5, 7])
    out_mz, out_w = np.zeros(5), np.zeros(5, np.float32)
    top_peaks(mz, inten, off, np.array([0, 1]), 3, out_mz, out_w, np.array([0, 3, 5]))
    assert out_mz.tolist() == [20, 30, 50, 60, 70]  # the tie at intensity 4 keeps the lower mass
    np.testing.assert_allclose(out_w, [0.75, 0.5, 1, 0, 1])


def test_held_out_rows_finds_tautomers_the_plain_key_misses():
    from casmi.chem import metric_key

    held = pl.DataFrame({"smiles": ["Oc1ccccn1"], "formula": ["C5H5NO"]})
    held = held.with_columns(key=pl.Series([metric_key("Oc1ccccn1")]))
    structures = pl.DataFrame({"smiles": ["O=c1cccc[nH]1", "Oc1cccnc1", "CCO", "Oc1ccccn1"],
                               "formula": ["C5H5NO", "C5H5NO", "C2H6O", "C5H5NO"]})
    assert held_out_rows(structures, held, 2).tolist() == [True, False, False, True]


# A pack on disk: 5 molecules (0-2 train, 3 an S1 query, 4 an evaluation query), spectra with 1-6 peaks.
VOCAB = Vocab.build({"C", "O", "N", "(", ")", "=", "c", "1"})
SMALL = (Bucket(8, 3, 4), Bucket(16, 2, 3))


def write_pack(path, config: WriterConfig, more_prior: tuple[tuple[str, str], ...] = ()) -> WriterPack:
    rng = np.random.default_rng(1)
    smiles = ["CCO", "CC(=O)N", "c1ccccc1CCCCO", "CCN", "OCCO"]
    formulas = ["C2H6O", "C2H5NO", "C10H14O", "C2H7N", "C2H6O2"]
    s_mol = np.array([0, 0, 0, 1, 2, 2, 3, 4, 4], np.int32)
    s_role = np.array([ROLE_TRAIN] * 6 + [ROLE_S1] + [ROLE_EVAL] * 2, np.uint8)
    n_peaks = np.array([1, 6, 3, 2, 5, 4, 3, 2, 6])
    off = np.concatenate([[0], np.cumsum(n_peaks)])
    P = int(off[-1])
    arrays = {"peak_off": off, "p_mz": np.sort(rng.uniform(30, 150, P)).astype(np.float32),
              "p_w": rng.uniform(0.05, 1, P).astype(np.float32), "p_n": rng.integers(0, 6, P).astype(np.uint8),
              "p_alt": rng.integers(0, 3, (P, ALTS, N_ELEMENTS)).astype(np.uint8),
              "p_err": rng.integers(-100, 100, (P, ALTS)).astype(np.int16), "p_kind": rng.integers(0, 2, (P, ALTS)).astype(np.uint8),
              "s_adduct": rng.integers(0, config.adducts, len(s_mol)).astype(np.int16), "s_domain": np.zeros(len(s_mol), np.int8),
              "s_charge": np.ones(len(s_mol), np.int8), "s_ce": np.full((len(s_mol), 6), np.nan, np.float32),
              "s_pmz": rng.uniform(100, 200, len(s_mol)), "s_mol": s_mol, "s_role": s_role,
              "adduct_deltas": np.stack([ion_deltas(1, float("nan"))] * config.adducts), "m_formula": formula_counts(formulas)}
    arrays["s_ce"][::2, 0] = 20.0
    spellings = [[VOCAB.encode(s).astype(np.uint8)] for s in smiles]
    spellings[1].append(VOCAB.encode("NC(C)=O").astype(np.uint8))
    flat = [x for xs in spellings for x in xs]
    arrays |= {"sp_tok": np.concatenate(flat), "sp_off": np.concatenate([[0], np.cumsum([len(x) for x in flat])]),
               "m_sp": np.concatenate([[0], np.cumsum([len(xs) for xs in spellings])])}
    prior = [VOCAB.encode(s).astype(np.uint8) for s in ("CO", "CCCO", "CC(C)O", "c1ccccc1O", "OCCCCCCCCO", *(s for s, _ in more_prior))]
    arrays |= {"prior_tok": np.concatenate(prior), "prior_off": np.concatenate([[0], np.cumsum([len(x) for x in prior])]),
               "prior_formula": formula_counts(["CH4O", "C3H8O", "C3H8O", "C6H6O", "C8H18O2", *(f for _, f in more_prior)]),
               "prior_np": np.zeros(len(prior), bool)}
    path.mkdir()
    for k, x in arrays.items():
        np.save(path / f"{k}.npy", x)
    pl.DataFrame({"mol_id": [10, 11, 12, 13, 14], "key": [c * 14 for c in "ABCDE"], "formula": formulas,
                  "train": [True, True, True, False, False], "spellings": [1, 2, 1, 1, 1],
                  "canonical": [True, True, False, True, True],
                  "e180": [True, False, False, True, False]}).write_parquet(path / "molecules.parquet")
    pl.DataFrame({"set": ["s1", "eval"], "qid": [0, 14], "mol_id": [13, 14], "pool": ["e180", "np"], "cls": ["", "C3"],
                  "spectra": [[6], [7, 8]], "mol": [3, 4]}).write_parquet(path / "queries.parquet")
    (path / "build.json").write_text(json.dumps({}))
    (path / "vocab.json").write_text(json.dumps({"tokens": VOCAB.tokens}))
    return WriterPack(path)


def small_config(**kw) -> WriterConfig:
    return WriterConfig(**({"vocab": len(VOCAB.tokens), "pad": VOCAB.pad, "adducts": 4, "d": 32, "heads": 4, "enc_layers": 2,
                            "dec_layers": 2, "max_len": 16, "spectra": 2, "peaks": 6, "d_alt": 8, "mass_bands": 4} | kw))


@pytest.fixture
def pack(tmp_path):
    return write_pack(tmp_path / "wpack", small_config())


def test_training_batches_hold_training_molecules_and_respect_quotas(pack):
    c = small_config()
    assert train_role_only(pack)
    mols, _ = pack.train_spectra()
    assert mols.tolist() == [0, 1, 2]
    train_tokens = {bytes(pack.sp_tok[pack.sp_off[s]:pack.sp_off[s + 1]]) for m in mols for s in range(pack.m_sp[m], pack.m_sp[m + 1])}
    stream = iter(Batches(pack.path, c, SMALL))
    seen = set()
    for _ in range(12):
        b, buf = next(stream)
        seen.add(b)
        bucket = SMALL[b]
        v = Shape(bucket, c).views(buf.numpy())
        for i in range(bucket.queries):
            tok = v["tokens"][i]
            n = int((tok != VOCAB.pad).sum())
            assert bytes(tok[:n]) in train_tokens and (tok[n:] == VOCAB.pad).all()
            assert bucket_of(np.array([n]), SMALL)[0] == b
            k = int((v["s_adduct"][i] >= 0).sum())
            slots = v["p_slot"][i]
            kept = slots[slots != ABSENT]
            assert 1 <= k <= c.spectra and (np.bincount(kept, minlength=k)[:k] <= c.peaks // k).all()
            assert (np.diff(kept) >= 0).all() and (v["p_w"][i][slots != ABSENT] > 0).all()
        for i in range(bucket.queries, bucket.queries + bucket.alone):
            n = int((v["tokens"][i] != VOCAB.pad).sum())
            assert bucket_of(np.array([n]), SMALL)[0] == b and v["formula"][i].any()
    assert seen == {0, 1}


def test_synthesised_peaks_take_the_templates_weights_errors_and_unannotated_peaks():
    ion_mz = np.array([100.0, 200.0, 300.0, 0.0], np.float32)
    ion_logp = np.log(np.array([0.7, 0.2, 0.1, 1.0], np.float32))
    t_mz = np.array([50.0, 60.0, 70.0, 400.0], np.float32)
    t_w, t_n = np.array([0.3, 1.0, 0.5, 0.2], np.float32), np.array([1, 2, 0, 0], np.uint8)
    t_err = np.array([100, -200, 7, 7], np.int16)
    mz, w = np.empty(8), np.empty(8, np.float32)
    n = synth_peaks(ion_mz, ion_logp, np.zeros(4), t_mz, t_w, t_n, t_err, 350.0, mz, w)
    # Two annotated template peaks: the two likeliest ions, the likelier with the heavier weight and its error; the
    # absent ion is never drawn; of the unannotated peaks the one below the precursor is kept.
    np.testing.assert_allclose(mz[:n], [100.0 * (1 - 200 * ERR_UNIT), 200.0 * (1 + 100 * ERR_UNIT), 70.0])
    t_far = np.array([100, -900, 7, 7], np.int16)  # a 90 ppm error is clipped to the 20 ppm tolerance
    assert synth_peaks(ion_mz, ion_logp, np.zeros(4), t_mz, t_w, t_n, t_far, 350.0, mz, w) == 3 and mz[0] == 100.0 * (1 - 200 * ERR_UNIT)
    np.testing.assert_array_equal(w[:n], np.array([1.0, 0.3, 0.5], np.float32))
    # The draw follows the Gumbel order, and stops at the ions there are.
    n = synth_peaks(ion_mz, ion_logp, np.array([0.0, 5.0, 0.0, 9.0]), t_mz, t_w, np.array([1, 1, 1, 1], np.uint8), t_err, 350.0, mz, w)
    np.testing.assert_allclose(mz[:n], [200.0 * (1 - 200 * ERR_UNIT), 100.0 * (1 + 7 * ERR_UNIT), 300.0 * (1 + 100 * ERR_UNIT)])


LINES = np.array([[PROTON[0], 1.0]] * 4)  # every adduct of the fixture: a protonated ion


def write_synth(path, pack: WriterPack, ions: int = 5) -> None:
    """Two simulated acquisitions per prior row: fragments of the row's own formula, protonated; row 1 has none and
    row 3 only the second."""
    rows = len(pack.prior_off) - 1
    ion_mz, ion_logp = np.zeros((rows, 2, ions), np.float32), np.full((rows, 2, ions), -np.inf, np.float16)
    for r in range(rows):
        f = np.asarray(pack.prior_formula[r], np.int64)
        for cond in range(2):
            for j in range(min(ions, int(f[ELEMENT_INDEX["C"]]))):
                sub_f = f.copy()
                sub_f[ELEMENT_INDEX["C"]] -= j
                ion_mz[r, cond, j] = float(np.dot(sub_f, ELEMENT_MASSES)) + PROTON[0]
                ion_logp[r, cond, j] = -float(j)
    ion_mz[3, 0] = 0
    ok = np.ones(rows, bool)
    ok[1] = False
    path.mkdir()
    for k, x in {"ion_mz": ion_mz, "ion_logp": ion_logp, "cond_adduct": np.full((rows, 2), 2, np.int16),
                 "cond_ce": np.full((rows, 2), 30.0, np.float32), "present": ok[:, None] & (ion_mz[:, :, 0] > 0),
                 "cond_pmz": np.asarray(pack.prior_formula, np.float64) @ np.asarray(ELEMENT_MASSES) + PROTON[0]}.items():
        np.save(path / f"{k}.npy", x[:, None].repeat(2, 1) if k == "cond_pmz" else x)
    np.save(path / "adduct_line.npy", LINES)
    from casmi.aligned.synth import compact

    compact(path, {"ion_mz": ion_mz, "ion_logp": ion_logp}, ok[:, None] & (ion_mz[:, :, 0] > 0))


def test_synthesised_rows_are_flagged_annotated_prior_structures(pack, tmp_path):
    c = small_config(sources=2)
    write_synth(tmp_path / "synth", pack)
    buckets = (Bucket(8, 3, 2, 3), Bucket(16, 2, 2, 2))
    templates = Templates(pack, LINES)
    assert sorted(templates.all[0].tolist()) == [0, 1, 2] and (np.diff(templates.all[1]) >= 0).all()
    exact = np.asarray(pack.m_formula, np.float64)[0] @ np.asarray(ELEMENT_MASSES) + PROTON[0]  # the templates' molecule
    np.testing.assert_allclose(templates.ppm[:3], (np.asarray(pack.s_pmz)[:3] / exact - 1) * 1e6)
    assert np.isnan(templates.ppm[3:]).all()
    assert {templates.draw(2, 30.0, m, np.random.default_rng(i)) for i in range(40) for m in (0.0, 1e4)} == {0, 1, 2}
    prior = {bytes(pack.prior_tok[pack.prior_off[r]:pack.prior_off[r + 1]]): r for r in range(len(pack.prior_off) - 1)}
    stream = iter(Batches(pack.path, c, buckets, synth=tmp_path / "synth"))
    drawn = set()
    for _ in range(12):
        b, buf = next(stream)
        bucket = buckets[b]
        v = Shape(bucket, c).views(buf.numpy())
        assert v["source"].tolist() == [0] * bucket.queries + [1] * bucket.synth
        for i in range(bucket.queries, bucket.evidence):
            tok = v["tokens"][i]
            r = prior[bytes(tok[:int((tok != VOCAB.pad).sum())])]
            drawn.add(r)
            np.testing.assert_array_equal(v["formula"][i], pack.prior_formula[r])
            k = int((v["s_adduct"][i] >= 0).sum())
            assert 1 <= k <= (1 if r == 3 else 2) and (v["s_adduct"][i, :k] == 2).all() and (v["s_ce"][i, :k] == 30).all()
            # A precursor is the structure's exact ion with one template's measured error, never exact.
            ion = float(np.asarray(pack.prior_formula[r], np.float64) @ np.asarray(ELEMENT_MASSES)) + PROTON[0]
            for pmz in v["s_pmz"][i, :k]:
                assert np.isclose((pmz / ion - 1) * 1e6, templates.ppm[:3], rtol=1e-6).any()
            slots = v["p_slot"][i]
            peak = slots != ABSENT
            assert (np.bincount(slots[peak], minlength=k)[:k] <= c.peaks // k).all() and (np.diff(slots[peak]) >= 0).all()
            for slot in range(k):  # a spectrum's peaks ascend in m/z and its heaviest weighs 1, as a measured one's
                mine = slots == slot
                assert (np.diff(v["p_mz"][i][mine]) >= 0).all() and v["p_w"][i][mine].max() == 1
            # A peak the simulator emitted is a fragment of the structure's formula, and is annotated as one.
            assert (v["p_n"][i][peak] > 0).any()
            fits = v["p_alt"][i][peak][v["p_n"][i][peak] > 0][:, 0]
            assert (fits <= pack.prior_formula[r]).all()
        for i in range(bucket.evidence, bucket.rows):
            assert v["formula"][i].any()
    assert drawn and 1 not in drawn
    with pytest.raises(ValueError):
        Batches(pack.path, c, buckets)


STEPPED = np.array([20.0, 40.0, 60.0, np.nan, np.nan, np.nan], np.float32)


def stepped_pack(pack: WriterPack) -> WriterPack:
    """The fixture with template spectrum 1 (training, Enveda-180) and S1 spectrum 6 stepped, templates 0-2 of
    adduct 2."""
    ce, adduct = np.array(pack.s_ce), np.array(pack.s_adduct)
    ce[1], ce[6] = STEPPED, np.r_[10.0, 20.0, 30.0, [np.nan] * 3]
    adduct[:3] = 2
    np.save(pack.path / "s_ce.npy", ce)
    np.save(pack.path / "s_adduct.npy", adduct)
    return WriterPack(pack.path)


def memory_of(model: Writer, rows: dict) -> torch.Tensor:
    with torch.no_grad():
        return model.encode(torch.as_tensor(np.asarray(model.config.adducts * [[2] + [0] * (N_ELEMENTS - 1)])[:len(rows["p_slot"])]),
                            **{k: torch.from_numpy(np.ascontiguousarray(x)) for k, x in rows.items()})[0]


def test_blind_formula_evidence_can_read_unannotated_acquisitions(pack):
    raw = SimpleNamespace(**{
        key: getattr(pack, key)
        for key in ("vocab", "peak_off", "p_mz", "p_w", "s_adduct", "s_ce", "s_pmz", "adduct_deltas")
    })
    config = small_config(lossless=True, energies=6)
    spectra = [np.array([1, 0])]
    blind = hypothesis_rows(raw, config, spectra, None)
    annotated = hypothesis_rows(raw, config, spectra, np.asarray(pack.m_formula)[:1])
    for name in ("s_adduct", "s_ce", "s_pmz", "p_slot", "p_mz", "p_w", "p_sw"):
        np.testing.assert_array_equal(blind[name], annotated[name])
    assert not blind["p_n"].any()


def test_every_energy_of_a_stepped_spectrum_reaches_the_encoder(pack):
    pack = stepped_pack(pack)
    first, every = small_config(), small_config(energies=6)
    # The control reads a spectrum's first energy alone; `energies` 6 reads all of them, in every evidence path.
    rows = evidence_rows(pack, first, [np.array([1, 0])])
    assert rows["s_ce"].shape == (1, 2, 1) and rows["s_ce"][0, :, 0].tolist() == [20.0, 20.0]
    rows = evidence_rows(pack, every, [np.array([1, 0])])
    np.testing.assert_array_equal(rows["s_ce"][0], np.stack([STEPPED, np.r_[20.0, [np.nan] * 5]]).astype(np.float32))
    (b, buf, _), = query_batches(pack, every, [np.array([6])], np.array([3]), SMALL)
    np.testing.assert_array_equal(Shape(SMALL[b], every).views(buf.numpy())["s_ce"][0, 0, :3], [10.0, 20.0, 30.0])
    hypothesis = hypothesis_rows(pack, every, [np.array([1, 0])], np.asarray(pack.m_formula)[:1])
    np.testing.assert_array_equal(hypothesis["s_ce"], rows["s_ce"])
    # The encoder sees each energy: the set, not its order or its first member, decides the spectrum's memory.
    torch.manual_seed(0)
    model = Writer(every, VOCAB).eval()
    base = memory_of(model, rows)
    for change, same in ((STEPPED[[2, 0, 1, 3, 4, 5]], True), (np.r_[20.0, 40.0, 80.0, [np.nan] * 3], False),
                         (np.r_[20.0, [np.nan] * 5], False), (np.r_[40.0, [np.nan] * 5], False)):
        other = {k: x.copy() for k, x in rows.items()}
        other["s_ce"][0, 0] = change
        assert torch.allclose(memory_of(model, other), base, atol=1e-5) == same, change
    # The control's features are the first energy's, as before the set was read: its log and whether it is known.
    control = Writer(first, VOCAB)
    feats = control._energies(torch.tensor([[[20.0], [np.nan]]]))
    np.testing.assert_allclose(feats[0].numpy(), [[np.log1p(20.0) / 5, 1.0], [0.0, 0.0]], rtol=1e-6)


def test_synthesised_rows_take_their_conditions_energies_and_templates_of_that_set(pack, tmp_path, monkeypatch):
    import casmi.aligned.wdata as wdata

    pack = stepped_pack(pack)
    write_synth(tmp_path / "synth", pack)
    rows = len(pack.prior_off) - 1
    energies = np.full((rows, 2, 6), np.nan, np.float32)
    energies[:, 0], energies[:, 1, 0] = STEPPED, 20.0
    np.save(tmp_path / "synth" / "cond_energies.npy", energies)
    np.save(tmp_path / "synth" / "cond_ce.npy", energies[..., 0])
    monkeypatch.setattr(wdata, "TEMPLATE_WINDOW", 1)
    # A template shares the acquisition's energies: all of them under `energies` 6, the first alone under 1.
    every, first = Templates(pack, LINES, 6), Templates(pack, LINES)
    assert {k: sorted(x[0].tolist()) for k, x in every.strata.items()} == {
        (2, 20.0, 40.0, 60.0, -1.0, -1.0, -1.0): [1], (2, 20.0, -1.0, -1.0, -1.0, -1.0, -1.0): [0, 2]}
    assert {k: sorted(x[0].tolist()) for k, x in first.strata.items()} == {(2, 20.0): [0, 1, 2]}
    rng = np.random.default_rng(0)
    assert {every.draw(2, STEPPED, m, rng) for m in (0.0, 1e4)} == {1}
    assert {every.draw(2, energies[0, 1], m, rng) for m in (0.0, 1e4)} == {0, 2}
    buckets = (Bucket(8, 3, 2, 3), Bucket(16, 2, 2, 2))
    for width in (1, 6):
        c = small_config(sources=2, energies=width)
        stream = iter(Batches(pack.path, c, buckets, synth=tmp_path / "synth"))
        seen = set()
        for _ in range(12):
            b, buf = next(stream)
            v = Shape(buckets[b], c).views(buf.numpy())
            for i in range(buckets[b].queries, buckets[b].evidence):
                for slot in np.flatnonzero(v["s_adduct"][i] >= 0):
                    got = v["s_ce"][i, slot]
                    assert any(np.array_equal(got, e[:width], equal_nan=True) for e in energies[0]), got
                    seen.add(tuple(np.nan_to_num(got).tolist()))
        assert len(seen) == (1 if width == 1 else 2)  # both conditions begin at 20 eV


def test_quota_keeps_a_spectrums_heaviest_peaks(pack):
    c = small_config(peaks=3)
    (b, buf, which), = query_batches(pack, c, [np.array([1])], np.array([3]), SMALL)
    v = Shape(SMALL[b], c).views(buf.numpy())
    a = int(pack.peak_off[1])
    heaviest = np.sort(np.argsort(-pack.p_w[a:a + 6], kind="stable")[:3]) + a
    np.testing.assert_array_equal(v["p_mz"][0, :3], pack.p_mz[heaviest])
    np.testing.assert_array_equal(v["p_alt"][0, :3], pack.p_alt[heaviest])
    assert which.tolist() == [0]
    rows = evidence_rows(pack, c, [np.array([1]), np.zeros(0, np.int64)])
    for k, x in rows.items():
        np.testing.assert_array_equal(x[0], v[k][0])
    assert (rows["p_slot"][1] == ABSENT).all() and (rows["s_adduct"][1] == -1).all()


def test_read_batches_pair_each_query_with_its_formula_only_row(pack):
    c = small_config()
    q = pack.queries
    batches = query_batches(pack, c, [np.asarray(x) for x in q["spectra"].to_list()] + [np.zeros(0, np.int64)],
                            np.array([3, 4, 0]), SMALL)
    covered = np.concatenate([w for _, _, w in batches])
    assert sorted(covered.tolist()) == [0, 1]  # the query without spectra is left out
    for b, buf, which in batches:
        v = Shape(SMALL[b], c).views(buf.numpy())
        n, queries = len(which), SMALL[b].queries
        np.testing.assert_array_equal(v["tokens"][:n], v["tokens"][queries:queries + n])
        np.testing.assert_array_equal(v["formula"][:n], v["formula"][queries:queries + n])
        assert (v["tokens"][n:queries] == VOCAB.pad).all()


def batch_tensors(pack, c):
    """The first batch whose queries' peaks differ (the fixture's three molecules repeat: a row's evidence moved to
    another row must change something) and that holds padding peak slots (which must carry nothing)."""
    for _, buf in Batches(pack.path, c, SMALL[1:]):
        v = Shape(SMALL[1], c).views(buf.clone())
        if (not (v["p_mz"][:SMALL[1].queries] == v["p_mz"][0]).all()) and (v["p_slot"] == ABSENT).any():
            return v, SMALL[1]


def randomised(model: Writer) -> Writer:
    """Residual branches start at zero; give them weight so a wrong path cannot hide behind the identity."""
    torch.manual_seed(0)
    for block in (*model.encoder, *model.decoder):
        for name in ("out", "cross_out"):
            if hasattr(block, name):
                torch.nn.init.normal_(getattr(block, name).weight, std=0.05)
        torch.nn.init.normal_(block.ffn[-1].weight, std=0.05)
    return model.eval()


def test_writer_is_causal_ignores_padding_and_steps_as_it_teaches(pack):
    c = small_config()
    model = randomised(Writer(c, VOCAB))
    v, bucket = batch_tensors(pack, c)
    evidence = {k: v[k] for k in EVIDENCE}
    tokens = v["tokens"][:, :-1]
    with torch.no_grad():
        logits = model(tokens, v["formula"], evidence)
        assert logits.shape == (bucket.queries + bucket.alone, bucket.length - 1, c.vocab)

        later = tokens.clone()
        later[:, 3:] = VOCAB.index["C"]
        torch.testing.assert_close(model(later, v["formula"], evidence)[:, :3], logits[:, :3])

        # Padding peaks and absent spectra carry no information.
        noisy = {k: x.clone() for k, x in evidence.items()}
        pad = noisy["p_slot"] == ABSENT
        assert pad.any()
        noisy["p_mz"][pad], noisy["p_alt"][pad], noisy["p_n"][pad] = 77.7, 2, 3
        noisy["s_pmz"][noisy["s_adduct"] < 0] = 500.0
        torch.testing.assert_close(model(tokens, v["formula"], noisy), logits, atol=1e-5, rtol=1e-4)

        # A formula-only row does not depend on its batch.
        alone = model(tokens[bucket.queries:], v["formula"][bucket.queries:], {k: x[:0] for k, x in evidence.items()})
        torch.testing.assert_close(alone, logits[bucket.queries:], atol=1e-5, rtol=1e-4)

        # The evidence matters to a query row.
        other = {k: x.roll(1, 0) for k, x in evidence.items()}
        assert not torch.allclose(model(tokens, v["formula"], other)[:bucket.queries], logits[:bucket.queries], atol=1e-4)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_cached_steps_reproduce_the_teacher_forced_paths(pack, device):
    c = small_config()
    model = randomised(Writer(c, VOCAB))
    v, bucket = batch_tensors(pack, c)
    evidence = {k: v[k] for k in EVIDENCE}
    tokens, formula = v["tokens"][:bucket.queries].long(), v["formula"][:bucket.queries]
    inputs, targets = tokens[:, :-1], tokens[:, 1:]
    active = targets != VOCAB.pad

    def read(model, inputs, targets, formula, evidence):
        device = inputs.device
        assert inference_autocast_dtype(device, fp32=True) is None
        logits = model(inputs, formula, evidence)
        memory, mask = model.encode(formula, **evidence)
        cross = [block.project_cached_memory(memory) for block in model.decoder]
        shape = (bucket.queries, c.heads, bucket.length, c.d // c.heads)
        cache = DecodeCache([memory.new_zeros(shape) for _ in cross], [memory.new_zeros(shape) for _ in cross], cross,
                            mask, torch.zeros((), dtype=torch.long, device=device))
        remaining = model.heavy(formula)
        world = SimpleNamespace(remaining=remaining, atoms=model.token_atoms, vocab=VOCAB,
                                done=torch.zeros(len(inputs), dtype=torch.bool, device=device),
                                score=torch.zeros(len(inputs), device=device), method="sample", temperature=1.0)
        step_scores, teacher_scores = [], []
        for t in range(inputs.shape[1]):
            token = inputs[:, t]
            remaining = remaining - model.token_atoms[token]
            world.remaining = remaining
            target = torch.where(world.done, VOCAB.eos, targets[:, t])
            step = model.step(token, remaining, cache)
            torch.testing.assert_close(step, logits[:, t], atol=1e-4, rtol=1e-3)
            for buffer, score in ((step_scores, step), (teacher_scores, logits[:, t])):
                logp, _ = DecodeWorkspace._probabilities(world, score)
                chosen = logp.gather(1, target[:, None]).squeeze(1)
                buffer.append(torch.where(world.done, 0., chosen))
            world.done |= target == VOCAB.eos
        return tuple(torch.stack(parts, 1).sum(1).cpu() for parts in (step_scores, teacher_scores))

    assert active.any()
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        with torch.inference_mode():
            with sdpa_kernel(SDPBackend.MATH):
                cpu = read(model, inputs, targets, formula, evidence)
            assert torch.isfinite(torch.stack(cpu)).all()
            torch.testing.assert_close(cpu[0], cpu[1], atol=.006, rtol=0)
            if device == "cuda":
                cuda = read(model.cuda(), inputs.cuda(), targets.cuda(), formula.cuda(),
                            {k: x.cuda() for k, x in evidence.items()})
                torch.testing.assert_close(cuda[0], cuda[1], atol=.006, rtol=0)
                torch.testing.assert_close(torch.stack(cpu), torch.stack(cuda), atol=.006, rtol=0)
    finally:
        torch.set_float32_matmul_precision(precision)


def test_heavy_columns_follow_the_decoding_order():
    assert [ELEMENTS[i] for i in HEAVY_COLUMNS] == list(HEAVY)


def test_teacher_sums_count_only_targets():
    logits = torch.zeros(2, 3, 5)
    targets = torch.tensor([[1, 2, 0], [0, 0, 0]])
    sums = teacher_sums(logits, targets, pad=0)
    torch.testing.assert_close(sums, torch.tensor([[2 * np.log(5.0), 2.0], [0.0, 0.0]], dtype=torch.float32))


def test_dev_record_weighs_the_two_populations_equally():
    from casmi.aligned.wtrain import dev_record

    nll = np.array([[10.0, 14, 5], [20, 22, 5], [40, 50, 9], [np.nan, np.nan, np.nan]])
    rec = dev_record(nll, np.array([True, True, False, False]))
    assert (rec["queries"], rec["left_out"]) == (3, 1)
    assert rec["nll"] == 0.5 * (15 + 40) and rec["evidence"] == 0.5 * (3 + 10)


def test_nearest_neighbour_scan_is_exact_despite_its_pruning():
    from casmi.aligned.novelty import nearest
    from casmi.chem import tanimoto

    rng = np.random.default_rng(3)
    rows = rng.integers(0, 1 << 63, (400, 4), dtype=np.uint64) & rng.integers(0, 1 << 63, (400, 4), dtype=np.uint64)
    rows[::7] |= rng.integers(0, 1 << 63, (len(rows[::7]), 4), dtype=np.uint64)  # a spread of bit counts
    queries = rows[:20] ^ (np.uint64(1) << rng.integers(0, 63, (20, 4)).astype(np.uint64))
    usable = rng.random(400) < 0.7
    want = (tanimoto(queries, rows) * usable).max(1)
    np.testing.assert_allclose(nearest(queries, rows, usable), want)


def test_scorer_reads_each_spelling_as_the_writer_teaches_it(pack):
    c = small_config()
    model = randomised(Writer(c, VOCAB))
    shape = ScoreShape(ScoreBucket(16, 5), c)
    buf, v = shape.empty(VOCAB.pad)
    rows = evidence_rows(pack, c, [np.array([0, 1]), np.array([4])])
    for k, x in rows.items():
        v[k][:2] = x
    v["formula"][:2] = pack.m_formula[[0, 2]]
    spellings = np.array([0, 3, 0, 3])  # CCO and c1ccccc1CCCCO, of queries 0, 1, 1, 0
    for i, slot in enumerate((0, 1, 1, 0)):
        fill_tokens(v["tokens"], v["owner"], i, slot, pack.sp_tok, np.asarray(pack.sp_off), spellings[i:i + 1])
    t = {k: torch.from_numpy(x) for k, x in v.items()}
    assert t["formula"].shape[0] == SLOTS
    with torch.no_grad():
        out = Scorer(model)(t["tokens"], t["owner"], t["formula"], {k: t[k] for k in EVIDENCE})
        owner = t["owner"][:4].long()
        tokens = torch.cat([t["tokens"][:4], t["tokens"][:4]]).long()
        logits = model(tokens[:, :-1], torch.cat([t["formula"][owner], t["formula"][owner]]),
                       {k: t[k][owner] for k in EVIDENCE})
        want = teacher_sums(logits, tokens[:, 1:], VOCAB.pad)
    torch.testing.assert_close(out[:4, 0], want[:4, 0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out[:4, 1], want[4:, 0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out[:4, 2], want[:4, 1])
    assert out[4].tolist() == [0, 0, 0]  # an empty row
    assert not torch.isclose(out[0, 0], out[2, 0], atol=1e-3)  # one spelling under two queries' memories
    assert not torch.isclose(out[0, 0], out[0, 1], atol=1e-3)  # and with against without its spectra


def test_token_scorer_splits_the_scorers_sums_over_the_targets(pack):
    c = small_config()
    model = randomised(Writer(c, VOCAB))
    shape = ScoreShape(ScoreBucket(16, 5), c)
    buf, v = shape.empty(VOCAB.pad)
    rows = evidence_rows(pack, c, [np.array([0, 1]), np.array([4])])
    for k, x in rows.items():
        v[k][:2] = x
    v["formula"][:2] = pack.m_formula[[0, 2]]
    spellings = np.array([0, 3, 0, 3])
    for i, slot in enumerate((0, 1, 1, 0)):
        fill_tokens(v["tokens"], v["owner"], i, slot, pack.sp_tok, np.asarray(pack.sp_off), spellings[i:i + 1])
    t = {k: torch.from_numpy(x) for k, x in v.items()}
    args = t["tokens"], t["owner"], t["formula"], {k: t[k] for k in EVIDENCE}
    with torch.no_grad():
        sums, per = Scorer(model)(*args), TokenScorer(model)(*args)
    assert per.shape == (shape.bucket.rows, 15, 2)
    torch.testing.assert_close(per.sum(1), sums[:, :2], rtol=1e-4, atol=1e-4)
    targets = t["tokens"][:, 1:]
    assert (per[targets == VOCAB.pad] == 0).all()  # padding carries nothing
    assert (per >= 0).all()


def test_aggregate_sums_spellings_and_keeps_the_canonical_apart():
    table_row = np.array([0, 0, 2, 2, 2, 3])
    first = np.array([True, False, True, False, False, False])
    nll = np.array([[1.0, 5.0], [2.0, 9.0], [3.0, 4.0], [3.0, 9.0], [3.0, 9.0], [0.5, 9.0]])
    out = aggregate(table_row, first, nll, 5)
    np.testing.assert_allclose(out["writer"], [np.logaddexp(-1, -2), np.nan, -3 + np.log(3), -0.5, np.nan])
    np.testing.assert_allclose(out["writer_canon"], [-1, np.nan, -3, np.nan, np.nan])
    np.testing.assert_allclose(out["writer_prior"], [-5, np.nan, -4, np.nan, np.nan])
    np.testing.assert_allclose(out["writer_pmi"], [4, np.nan, 1, np.nan, np.nan])


def test_reach_tables_read_cells_missing_pool_truths_and_novelty_bands():
    rows = pl.DataFrame({"mol_id": [1, 2, 3, 4], "pool": ["pub"] * 4, "cls": ["C3"] * 4, "rank": [1, 200, None, 5]},
                        schema_overrides={"rank": pl.Int64})
    w1 = pl.DataFrame({"mol_id": [1, 2, 3, 4], "truth_rank": [3, None, None, 9], "truth_made_rank": [2, None, None, 500]},
                      schema_overrides={"truth_rank": pl.UInt32, "truth_made_rank": pl.UInt32})
    novelty = pl.DataFrame({"set": ["eval"] * 4 + ["s1"], "mol_id": [1, 2, 3, 4, 1], "prior_nn": [0.9, 0.3, 0.65, 0.2, 0.0],
                            "train_nn": [0.1, 0.55, 0.2, 0.72, 0.0]})
    t = reach_tables(rows, w1, novelty)
    assert t["cells"].row(0, named=True) == {"pool": "pub", "cls": "C3", "n": 4, "reach@1": 0.25, "reach@10": 0.5,
                                             "reach@128": 0.5, "reach@1000": 0.75, "w1_made@1": 0.0, "w1_made@10": 0.25,
                                             "w1_made@128": 0.25, "w1_made@1000": 0.5}
    outside = t["outside_w1_pool"].row(0, named=True)
    assert (outside["n"], outside["reach@128"], outside["reach@1000"]) == (2, 0.0, 0.5)
    assert t["by_novelty"]["n"].to_list() == [1, 1, 1, 1] and t["by_novelty"]["reach@10"].to_list() == [0.0, 0.0, 1.0, 1.0]


def test_reach_board_names_cells_bands_and_the_w1_reference(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from casmi.aligned.reads import board

    cell = {"pool": ["pub"], "cls": ["C3"], "n": [4]}
    tables = {"cells": pl.DataFrame(cell | {"reach@128": [0.5], "w1_made@128": [0.25]}),
              "outside_w1_pool": pl.DataFrame(cell | {"reach@128": [0.0]}),
              "by_novelty": pl.DataFrame(cell | {"nn_band": ["[0.6, 0.7)"], "reach@128": [1.0], "w1_made@128": [0.0]})}
    board(tmp_path, tables, 7, formula_only=False)
    board(tmp_path, tables, 7, formula_only=True)
    events = EventAccumulator(str(tmp_path))
    events.Reload()
    assert set(events.Tags()["scalars"]) == {
        "reach/pub_C3_at_128", "reach/w1_made_pub_C3_at_128", "reach_outside_w1/pub_C3_at_128",
        "reach_novelty/pub_C3_nn_from_0.6_at_128", "reach_formula_only/pub_C3_at_128",
        "reach_formula_only_outside_w1/pub_C3_at_128", "reach_formula_only_novelty/pub_C3_nn_from_0.6_at_128"}
    assert events.Scalars("reach/w1_made_pub_C3_at_128")[0].value == 0.25


def test_the_mz_only_arm_reads_no_annotation(pack):
    c = small_config()
    rows = {k: torch.from_numpy(x) for k, x in evidence_rows(pack, c, [np.array([0, 1])]).items()}
    formula = torch.from_numpy(np.asarray(pack.m_formula[[0]]))
    other = dict(rows)
    for k in ("p_n", "p_alt", "p_err", "p_kind"):
        other[k] = torch.randint_like(rows[k], 0, 2)
    for annotated in (True, False):
        torch.manual_seed(0)
        model = Writer(small_config(annotated=annotated), VOCAB).eval()
        with torch.no_grad():
            same = torch.allclose(model.encode(formula, **rows)[0], model.encode(formula, **other)[0], atol=1e-6)
        assert same != annotated


def test_training_draws_the_canonical_spelling_about_half_the_time(pack):
    c = small_config()
    first = bytes(pack.sp_tok[pack.sp_off[1]:pack.sp_off[2]])  # molecule 1: canonical, then one other spelling
    second = bytes(pack.sp_tok[pack.sp_off[2]:pack.sp_off[3]])
    seen = {first: 0, second: 0}
    stream = iter(Batches(pack.path, c, SMALL))
    for _ in range(600):
        b, buf = next(stream)
        v = Shape(SMALL[b], c).views(buf.numpy())
        for tok in v["tokens"][: SMALL[b].queries]:
            key = bytes(tok[: int((tok != VOCAB.pad).sum())])
            if key in seen:
                seen[key] += 1
    share = seen[first] / (seen[first] + seen[second])  # canonical: half outright plus half of the uniform draws
    assert sum(seen.values()) > 300 and 0.65 < share < 0.85


def test_group_losses_split_rows_at_the_buckets_boundaries():
    from casmi.aligned.wtrain import group_losses

    sums = torch.arange(12.0).view(6, 2)
    assert group_losses(sums, Bucket(8, 2, 3, 1)).tolist() == [[2, 4], [4, 5], [24, 27]]
    assert group_losses(sums, Bucket(8, 2, 4)).tolist() == [[2, 4], [0, 0], [28, 32]]


def test_plan_packs_every_spelling_once_under_its_hypothesis_slot(pack):
    from types import SimpleNamespace

    from casmi.aligned import score

    c = small_config()
    n = len(pack.sp_off) - 1
    store = SimpleNamespace(sp=np.arange(n + 1), canonical=np.arange(n) % 2 == 0, tok=pack.sp_tok, off=np.asarray(pack.sp_off),
                            vocab=VOCAB.tokens)  # a candidate per spelling of the pack; the even ones canonical
    cand = np.array([0, 1, 2, 3, 0, 2, 1])
    bounds = np.array([0, 4, 6, 7])
    spectra = [np.array([0, 1]), np.array([4]), None]
    # Query 0's rows under two hypotheses, query 1's under one of them again (another slot: other spectra).
    formula = np.asarray(pack.m_formula)[[0, 1, 0, 1, 0, 0, 2]]
    deltas = np.asarray(pack.adduct_deltas)
    for random in (True, False):
        plan = score.plan(pack, c, store, cand, bounds, spectra, formula, random)
        keep = np.ones(len(cand), bool) if random else store.canonical[cand]
        np.testing.assert_array_equal(plan.table_row, np.flatnonzero(keep))
        np.testing.assert_array_equal(plan.first, store.canonical[cand][keep])
        seen = []
        for b, buf, records in plan.batches:
            v = score.ScoreShape(score.BUCKETS[b], c).views(buf.numpy())
            owners = {}
            for j, r in enumerate(records):
                row = plan.table_row[r]
                g = int(np.searchsorted(bounds, row, side="right") - 1)
                want = pack.sp_tok[pack.sp_off[cand[row]]:pack.sp_off[cand[row] + 1]]
                np.testing.assert_array_equal(v["tokens"][j, :len(want)], want)
                assert (v["tokens"][j, len(want):] == VOCAB.pad).all()
                slot = int(v["owner"][j])
                np.testing.assert_array_equal(v["formula"][slot], formula[row])
                assert owners.setdefault(slot, (g, formula[row].tobytes())) == (g, formula[row].tobytes())
                # The slot holds the query's spectra, annotated under the hypothesis.
                k = len(spectra[g])
                np.testing.assert_array_equal(v["s_adduct"][slot, :k], np.asarray(pack.s_adduct)[spectra[g]])
                for s in range(k):
                    mine = v["p_slot"][slot] == s
                    alt, err, kind, fits = annotate(formula[row].astype(np.int64), v["p_mz"][slot][mine].astype(np.float64),
                                                    deltas[v["s_adduct"][slot, s]])
                    np.testing.assert_array_equal(v["p_n"][slot][mine], fits)
                    np.testing.assert_array_equal(v["p_alt"][slot][mine], alt)
            assert len(set(owners.values())) == len(owners)  # a hypothesis has one slot a batch
            seen += records.tolist()
        assert sorted(seen) == np.flatnonzero(plan.table_row < 6).tolist()  # the query without spectra stays unscored


def test_slice_read_ranks_truths_among_their_rows_and_scores_missing_reads_zero():
    from casmi.aligned.score import slice_ranks, slice_read, split_ranks

    q = np.array([0, 0, 0, 1, 1, 2, 2])
    is_true = np.array([True, False, False, False, True, True, False])
    score = np.array([1.0, 2.0, np.nan, 0.0, 0.0, np.nan, 1.0])  # under a rival, level with an unscored one; tied; truth unscored
    e180 = np.array([True, False, False])
    out = slice_read(score, q, is_true, e180)
    per_query = slice_ranks(score, q, is_true, 3)  # what a paired comparison of two reads takes
    assert per_query["rr"].tolist() == pytest.approx([(1 / 2 + 1 / 3) / 2, 0.75, 0.0]) and split_ranks(per_query, e180) == out
    assert out["rr"]["e180"] == pytest.approx(5 / 12) and out["rr"]["other"] == 0.5 * (0.75 + 0.0)
    assert out["rr"]["sel"] == pytest.approx(0.5 * (5 / 12 + 0.375)) and out["top1"]["other"] == 0.25


def test_key_ids_are_the_keys_letters_in_base_26():
    ids = key_ids(pl.Series(["A" * 14, "A" * 13 + "B", "A" * 12 + "BA", "Z" * 14, "A" * 13 + "B"]))
    assert ids[:3].tolist() == [0, 1, 26] and ids[1] == ids[4] and len(set(ids.tolist())) == 4
    with pytest.raises(AssertionError):
        key_ids(pl.Series(["ABC"]))


LIST_PRIOR = (("COC", "C2H6O"), ("CCO", "C2H6O"), ("OCC", "C2H6O"), ("NCC=O", "C2H5NO"), ("CN", "CH5N"))


@pytest.fixture
def list_pack(tmp_path):
    """The pack with rivals for its two canonical training molecules (CCO, CC(=O)N): prior rows of their formulas,
    one spelled as the truth (CCO) and one under the truth's key (OCC)."""
    pack = write_pack(tmp_path / "wpack", small_config(), LIST_PRIOR)
    keys = [c * 14 for c in "FGHIJKL"] + ["A" * 14] + [c * 14 for c in "MN"]
    write_index(pack.path, pl.Series(keys))
    return pack


def test_index_groups_prior_rows_by_formula_in_mass_order(list_pack):
    index, pack = FormulaIndex(list_pack.path), list_pack
    assert (np.diff(index.mass) > 0).all() and len(index.mass) == 7
    np.testing.assert_allclose(index.mass, np.asarray(index.formula, np.float64) @ np.asarray(ELEMENT_MASSES))
    for f in range(len(index.mass)):
        rows = index.rows[index.start[f]:index.start[f + 1]]
        assert len(rows) and (np.asarray(pack.prior_formula)[rows] == index.formula[f]).all() and (np.asarray(index.prior_f)[rows] == f).all()
    assert index.start[-1] == len(pack.prior_off) - 1
    m_f = np.asarray(index.m_f)
    assert m_f[2] == -1 and (np.asarray(index.formula)[m_f[[0, 1]]] == np.asarray(pack.m_formula)[[0, 1]]).all()
    assert index.m_key[0] == index.prior_key[7] and index.m_key[1] not in np.asarray(index.prior_key)


def test_lists_hold_a_truth_its_formulas_rivals_and_a_turn(list_pack):
    pack, c = list_pack, small_config(board=3)
    buckets = (ListBucket(8, 2, cands=4), ListBucket(16, 2, cands=4))
    prior = {bytes(pack.prior_tok[pack.prior_off[r]:pack.prior_off[r + 1]]): r for r in range(len(pack.prior_off) - 1)}
    truths = {bytes(pack.sp_tok[pack.sp_off[pack.m_sp[m]]:pack.sp_off[pack.m_sp[m] + 1]]): m for m in (0, 1)}
    deltas = np.asarray(pack.adduct_deltas)
    stream = iter(Lists(pack.path, c, buckets))
    seen, turns, rivals = set(), set(), 0
    for _ in range(20):
        b, buf = next(stream)
        bucket = buckets[b]
        v = Shape(bucket, c).views(buf.numpy())
        strip = lambda tok: bytes(tok[: int((tok != VOCAB.pad).sum())])  # noqa: E731
        for li in range(bucket.lists):
            mol = truths[strip(v["tokens"][li, 0])]  # a canonical training molecule, canonically spelled
            seen.add(mol)
            np.testing.assert_array_equal(v["formula"][li], pack.m_formula[mol])
            held = [i for i in range(1, bucket.cands) if v["tokens"][li, i, 0] != VOCAB.pad]
            assert held == list(range(1, len(held) + 1)) and held  # a list has a rival; rivals fill from the front
            for i in held:
                r = prior[strip(v["tokens"][li, i])]
                assert strip(v["tokens"][li, i]) != strip(v["tokens"][li, 0])  # never the truth's spelling ...
                assert not (mol == 0 and r == 7)  # ... nor a row of its key
                np.testing.assert_array_equal(pack.prior_formula[r], pack.m_formula[mol])  # of the truth's formula
            rivals += len(held)
            assert sorted(v["order"][li].tolist()) == list(range(c.board)) and 0 <= v["turn"][li] < 1
            turns.add(float(v["turn"][li]))
            peak = v["p_slot"][li] != ABSENT
            assert peak.any()
            for s in np.unique(v["p_slot"][li][peak]):  # annotated under the formula, spectrum by spectrum
                mine = v["p_slot"][li] == s
                alt, err, kind, n = annotate(v["formula"][li].astype(np.int64), v["p_mz"][li][mine].astype(np.float64),
                                             deltas[v["s_adduct"][li, s]])
                np.testing.assert_array_equal(v["p_n"][li][mine], n)
                np.testing.assert_array_equal(v["p_alt"][li][mine], alt)
                np.testing.assert_array_equal(v["p_err"][li][mine], err)
    assert seen == {0, 1} and rivals and len(turns) > 1


def spelled(structures, length=16):
    tokens = torch.full((len(structures), length), VOCAB.pad, dtype=torch.uint8)
    for i, s in enumerate(structures):
        if s:
            ids = VOCAB.encode(s)
            tokens[i, :len(ids)] = torch.from_numpy(ids.astype(np.uint8))
    return tokens


def test_an_empty_board_is_the_writer_and_a_guess_on_it_is_read(pack):
    c = small_config(board=3)
    model = randomised(Writer(c, VOCAB))
    evidence = {k: torch.from_numpy(x) for k, x in evidence_rows(pack, c, [np.array([0, 1]), np.array([4])]).items()}
    formula = torch.from_numpy(np.asarray(pack.m_formula)[[0, 2]])
    tokens, owner = spelled(("CCO", "OCC", "c1ccccc1CCCCO")).long(), torch.tensor([0, 0, 1])
    read = lambda **board: model.read(tokens, owner, formula, *model.encode(formula, **evidence, **board))  # noqa: E731
    with torch.no_grad():
        plain = read()
        empty = torch.full((2, 3, 16), VOCAB.pad)
        torch.testing.assert_close(read(board=empty, ruled=torch.zeros(2, 3, dtype=torch.bool)), plain, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(read(board=empty, ruled=torch.ones(2, 3, dtype=torch.bool)), plain, rtol=1e-4, atol=1e-4)
        board = empty.clone()
        board[0, 1] = tokens[1]  # OCC shown to the first query alone
        shown = read(board=board, ruled=torch.zeros(2, 3, dtype=torch.bool))
        assert (shown[:2, 0] - plain[:2, 0]).abs().min() > 1e-4
        torch.testing.assert_close(shown[2], plain[2], rtol=1e-4, atol=1e-4)
        out = read(board=board, ruled=torch.tensor([[False, True, False], [False, False, False]]))
        assert (out[:2, 0] - shown[:2, 0]).abs().min() > 1e-5  # ruled out reads differently from open
        short = model.read(tokens[:2, :8], owner[:2], formula, *model.encode(formula, **evidence, board=board[:, :, :8],
                                                                             ruled=torch.zeros(2, 3, dtype=torch.bool)))
        torch.testing.assert_close(short, shown[:2], rtol=1e-4, atol=1e-4)  # the same board, less padding
    assert set(Writer(small_config(), VOCAB).state_dict()) == {k for k in model.state_dict() if not k.startswith("board")}


def test_a_training_turn_boards_the_networks_best_and_rules_out_misses_of_a_turn_the_game_reaches(pack, monkeypatch):
    c = small_config(board=3)
    model = randomised(Writer(c, VOCAB))
    evidence = {k: torch.from_numpy(x) for k, x in evidence_rows(pack, c, [np.array([0, 1]), np.array([4])]).items()}
    formula = torch.from_numpy(np.asarray(pack.m_formula)[[0, 0]])
    # Two lists of five: truth, rivals, and a missing row each.
    tokens = torch.stack([spelled(("CCO", "OCC", "COC", "C(C)O", "")), spelled(("COC", "CCO", "", "OCC", "C(O)C"))])
    base = torch.tensor([[3.0, 1.0, 2.0, 4.0, 0.0], [5.0, 4.0, 0.0, 1.0, 2.0]])  # negative log likelihoods: low is good
    boards = []
    encode, read = model.encode, model.read

    def spy(formula, board=None, ruled=None, **evidence):
        if board is not None:
            boards.append((board.clone(), ruled.clone()))
        return encode(formula, **evidence, board=board, ruled=ruled)

    def fixed(tok, owner, formula, memory, mask):
        out = read(tok, owner, formula, memory, mask)
        return torch.stack([base.flatten(), out[:, 1]], 1) if len(tok) == 10 else out

    monkeypatch.setattr(model, "encode", spy)
    monkeypatch.setattr(model, "read", fixed)
    order = torch.tensor([[2, 0, 1], [0, 1, 2]], dtype=torch.uint8)
    guess = Guess(model)
    torch.testing.assert_close(guess.turn_cdf, torch.tensor([1, 3 / 2, 11 / 6, 25 / 12]))
    # List 0 reaches turns 0..2 (shares 1, 1/2, 1/3 of 11/6): a draw of .6 is turn 1. List 1 reaches 0..3: .8 is turn 2.
    sums, alone, above, turn = guess(tokens, formula, evidence, torch.tensor([.6, .8]), order)
    assert alone.tolist() == [3.0, 5.0] and above.tolist() == [2, 3] and turn.tolist() == [1, 2]
    (board, ruled), = boards
    name = lambda row: VOCAB.decode(row[row != VOCAB.pad].numpy().astype(np.uint8))  # noqa: E731
    # List 0's best three: OCC (1), COC (2), the truth CCO (3), shown in slots 2, 0, 1 -> CCO, OCC, COC; one miss
    # ruled out, the network's first (OCC). The missing row is never shown.
    assert [name(r) for r in board[0]] == ["CCO", "OCC", "COC"] and ruled[0].tolist() == [False, True, False]
    # List 1's truth is fourth of four: off the board. Its best three are OCC, C(O)C, CCO; the first two ruled out.
    assert [name(r) for r in board[1]] == ["OCC", "C(O)C", "CCO"] and ruled[1].tolist() == [True, True, False]
    (sums[:, 0].sum() / sums[:, 1].sum()).backward()
    assert model.board_slot.weight.grad.abs().sum() > 0 and model.token.weight.grad.abs().sum() > 0
    assert sums[:, 1].tolist() == [4.0, 4.0]  # the truths' targets: three atoms and the end
    # No draw reaches past the truth: the last turn rules out every rival above it, and a truth ranked first none.
    base[0, 0] = 0.5
    assert guess(tokens, formula, evidence, torch.tensor([.999999, .999999]), order)[3].tolist() == [0, 3]
    assert boards[-1][1].tolist() == [[False, False, False], [True, True, True]]
    assert guess(tokens, formula, evidence, torch.tensor([0., 0.]), order)[3].tolist() == [0, 0]


def test_the_game_rules_out_each_guess_and_brings_outsiders_onto_the_board():
    real = np.array([[True] * 5, [True, True, False, False, False]])
    calls = []
    # Scores by turn for query 0 (pool of 5, board of 3): entry 3, off the board, is the first guess.
    table = [np.array([1.0, 2.0, 0.0, 9.0, 0.5]), np.array([1.0, 2.0, 0.0, 9.0, 0.5]), np.array([5.0, 2.0, 0.0, 9.0, 3.0])]

    def turn(slot, ruled):
        calls.append((slot.copy(), ruled.copy()))
        return np.stack([table[len(calls) - 1], np.array([0.0, 1.0, 7.0, 7.0, 7.0])])

    place, first = play(turn, real, board=3, turns=3)
    # Query 0 guesses 3, then 1, then 0; the rest (4 then 2) in the last turn's order.
    assert place[0].tolist() == [2, 1, 4, 0, 3]
    # Query 1 has two entries: 1, then 0; nothing is left for the third turn and the missing entries never place.
    assert place[1, :2].tolist() == [1, 0] and (place[1, 2:] >= 3).all()
    assert np.isinf(first[1, 2:]).all() and first[0].tolist() == table[0].tolist()
    assert calls[0][0].tolist() == [[0, 1, 2], [0, 1, 2]] and not calls[0][1].any()
    # The outsider took the last open slot and is ruled out; then entry 1 is ruled out where it stood.
    assert calls[1][0][0].tolist() == [0, 1, 3] and calls[1][1][0].tolist() == [False, False, True]
    assert calls[2][0][0].tolist() == [0, 1, 3] and calls[2][1][0].tolist() == [False, True, True]
    assert calls[1][1][1].tolist() == [False, True, False] and calls[2][1][1].tolist() == [True, True, False]


def test_pools_are_the_best_scored_rows_and_a_list_orders_them_above_the_rest():
    score = np.array([1.0, np.nan, 3.0, 2.0, 0.0, 5.0, 4.0])
    bounds = np.array([0, 5, 7])
    pools = pools_of(score, bounds, size=3)
    assert [p.tolist() for p in pools] == [[2, 3, 0], [5, 6]]
    out = listed(score, pools, [np.array([2, 0, 1]), np.array([1, 0])])
    assert np.argsort(-out[[0, 2, 3, 4]]).tolist() == [2, 0, 1, 3]  # rows 3, 0, 2 as placed, then row 4
    assert np.isnan(out[1]) and out[6] > out[5] and out[4] == 0.0


def test_a_checkpoints_configuration_drops_the_retired_head():
    saved = small_config().__dict__ | {"judge": False}
    assert config_of(saved) == small_config()
    with pytest.raises(ValueError):
        config_of(saved | {"judge": True})


def test_catalogued_truths_are_the_queries_the_database_holds(tmp_path, monkeypatch):
    from casmi.aligned import pack as packing

    pl.DataFrame({"ik14": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"], "in_coconut": [True, False, False],
                  "in_lotus": [False, False, True]}).write_parquet(tmp_path / "db.parquet")
    monkeypatch.setattr(packing, "DATABASE", tmp_path / "db.parquet")
    molecules = pl.DataFrame({"mol_id": [10, 11, 12, 13, 14, 15],
                              "key": [c * 14 for c in "ABCDEF"]})
    queries = pl.DataFrame({"set": ["eval", "eval", "eval", "s1", "s1", "eval", "eval", "s1"],
                            "pool": ["np", "np", "pub", "other", "e180", "pub", "np", "other"],
                            "cls": ["C2", "C3", "C1", "", "", "C2", "C2", ""],
                            "mol": [0, 1, 3, 2, 4, 5, -1, 0]})
    got = packing.catalogued(queries, molecules, {10, 11, 12, 13, 14})
    # A (C2, a natural product), D (C1; the database by its plain key lacks it: no flag), C (an S1 truth the database
    # holds). Not B (C3: plays an absent structure), E (S1, not a database row), F (no canonical spelling), the query
    # without a molecule, nor A again.
    assert got["mol"].to_list() == [0, 3, 2] and got["key"].to_list() == [c * 14 for c in "ADC"]
    assert got["np"].to_list() == [True, False, True] and got["cls"].to_list() == ["C2", "C1", ""]


def test_prior_rows_are_drawn_among_natural_products_at_their_share():
    from casmi.aligned.wdata import draw_rows

    rows, nps = np.arange(1000), np.array([3, 7])
    rng = np.random.default_rng(0)
    assert not np.isin(draw_rows(rng, rows, nps, 4000, 0.0), nps).mean() > 0.01  # 2 in 1,000 by chance
    assert np.isin(draw_rows(rng, rows, nps, 4000, 1.0), nps).all()
    half = np.isin(draw_rows(rng, rows, nps, 4000, 0.5), nps).mean()
    assert 0.46 < half < 0.54


def test_fp32_listwise_read_shares_cross_projection_without_changing_gradients():
    from scripts.c2rank.discriminative import objective, read

    model = Writer(small_config(), VOCAB).eval()
    with torch.no_grad():
        for block in model.decoder:
            block.cross_out.weight.copy_(torch.eye(model.config.d))
    formula = torch.as_tensor(formula_counts(["C2H6O", "CH4O"]))
    memory = torch.linspace(-1, 1, 6 * model.config.d).reshape(2, 3, -1).requires_grad_()
    mask = torch.tensor([[True, True, False], [True, True, True]])
    groups = [
        (torch.as_tensor(np.stack([VOCAB.encode("CCO"), VOCAB.encode("COC")])).long(), torch.tensor([0, 0])),
        (torch.as_tensor(VOCAB.encode("CO")[None]).long(), torch.tensor([1])),
    ]
    shared = read(model, groups, formula, memory, mask)
    serial = torch.cat([model.read(t, owner, formula, memory, mask) for t, owner in groups])
    torch.testing.assert_close(shared, serial)
    got = objective(shared, torch.tensor([0, 0, 1]), torch.tensor([0, 1, 0]), 2, 2)
    positive = serial[0, 0] + serial[2, 0]
    listwise = torch.nn.functional.cross_entropy(-serial[:2, 0][None], torch.tensor([0]))
    expected = (positive + listwise) / (serial[0, 1] + serial[2, 1])
    torch.testing.assert_close(got, expected)
    actual_grad, = torch.autograd.grad(got, memory, retain_graph=True)
    expected_grad, = torch.autograd.grad(expected, memory)
    assert expected_grad.abs().sum().item() > 0
    torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.gpu
def test_a_served_writers_reader_is_made_once_and_rereads_bit_for_bit(pack, monkeypatch):
    """`Served.reader` compiles the writer's `Scorer` once per (prior, fp32) and every later pass reuses it (kaggle
    v7 made one a pass: a cold compile each, and the class's recompile count grew past Dynamo's limit). Two passes
    of one plan through the cached reader equal a reader of their own, bit for bit; its batch count runs across them
    (`likelihoods` reports a pass's difference)."""
    from casmi.aligned import score, serve

    monkeypatch.setattr(score, "BUCKETS", (ScoreBucket(8, 4), ScoreBucket(16, 4)))
    c = small_config()
    device = torch.device("cuda")
    model = randomised(Writer(c, VOCAB)).to(device)
    n = len(pack.sp_off) - 1
    store = SimpleNamespace(sp=np.arange(n + 1), canonical=np.ones(n, bool), tok=pack.sp_tok, off=np.asarray(pack.sp_off),
                            vocab=VOCAB.tokens)
    cand, bounds = np.array([0, 1, 2, 3, 0, 2, 1]), np.array([0, 4, 6, 7])
    formula = np.asarray(pack.m_formula)[[0, 1, 0, 1, 0, 0, 2]]

    def read(reader):
        plan = score.plan(pack, c, store, cand, bounds, [np.array([0, 1]), np.array([4]), None], formula, False)
        return reader.read(plan)

    served = serve.Served(model, VOCAB, device, 0, pack, {})
    reader, other = served.reader(True), served.reader(False)
    assert other is not reader
    made = []  # compiles after the two readers' (`compile_static`): none
    static = score.compile_static
    monkeypatch.setattr(score, "compile_static", lambda *a, **kw: made.append(a) or static(*a, **kw))
    passes = [read(served.reader(True)) for _ in range(3)]  # a capture on the second, replays on the third
    assert served.reader(True) is reader and served.reader(False) is other
    assert made == []
    alone = read(score.ListReader(model, device, prior=True))
    for got in passes:
        assert got.keys() == alone.keys()
        for k in got:
            np.testing.assert_array_equal(got[k], alone[k], err_msg=k)
    batches = score.plan(pack, c, store, cand, bounds, [np.array([0, 1]), np.array([4]), None], formula, False).batches
    assert reader.batches == 3 * sum(1 for _ in batches)
