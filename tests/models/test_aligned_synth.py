"""Synthesised evidence (`casmi.aligned.synth`) on small fixtures: ions, conditions, transient records, alignment (CPU)."""

import numpy as np
import polars as pl
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors

from casmi.aligned import synth
from casmi.aligned.synth import (
    FORMULA,
    NO_GRAPH,
    OK,
    SHAPE,
    UNUSABLE,
    Conditions,
    PackedRecords,
    adduct_lines,
    draw_conditions,
    fit_shape,
    graph_record,
    item_offsets,
    open_arrays,
    precursor_mz,
    record_cost,
    select_ions,
)
from casmi.chem import ELEMENT_MASSES, parse_adduct
from casmi.forward.data import I_H, I_O, ITEMS, N_LOSS, item_costs, item_table
from casmi.forward.train import TrainConfig, make_collator
from casmi.inverse.annotate import formula_counts
from casmi.molstore import process_smiles
from casmi.spectra import MAX_CE_VALUES, AdductVocab
from casmi.structure.graph import drawn_graph

ADDUCTS = AdductVocab(["[M+H]+", "[M+Na]+", "[M-H]-", "[M-H2O+H]+", "[M+CH2O2-H]-"])
SMILES = ["CCO", "CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "OCC1OC(O)C(O)C(O)C1O", "c1ccccc1"]


def reference_ions(logp, mz, top_items, k, ppm, tol_abs):
    """One spectrum's ions, item by item: normalise, the heaviest items, merge neighbours in m/z, the heaviest runs."""
    valid = np.isfinite(logp)
    p, m = np.exp(logp[valid].astype(np.float64)), mz[valid]
    p /= p.sum()
    top = np.argsort(-p, kind="stable")[:top_items]
    p, m = p[top], m[top]
    order = np.argsort(m)
    p, m = p[order], m[order]
    runs = []
    for i in range(len(m)):
        if i and m[i] - m[i - 1] <= max(ppm * 1e-6 * m[i], tol_abs):
            runs[-1][0] += p[i]
            runs[-1][1] += p[i] * m[i]
        else:
            runs.append([p[i], p[i] * m[i]])
    runs.sort(key=lambda r: -r[0])
    return [(moment / mass, mass) for mass, moment in runs[:k]], p.sum()


@pytest.mark.parametrize("top_items,k", [(512, 8), (6, 4), (3, 3)])
def test_select_ions_merges_and_keeps_the_heaviest(top_items, k):
    rng = np.random.default_rng(0)
    rows, items, n_spec = 40, 6, 5
    row_spec = np.sort(rng.integers(0, n_spec + 1, rows))  # spectrum n_spec is padding
    row_spec[row_spec == 3] = 4  # spectrum 3 has no rows
    logp = rng.normal(0, 3, (rows, items))
    logp[rng.random((rows, items)) < 0.3] = -np.inf
    # Masses on a coarse grid with sub-tolerance jitter: many items coincide, some chain.
    mz = 100 + rng.integers(0, 12, (rows, items)) * 0.5 + rng.integers(0, 3, (rows, items)) * 0.0006
    got_mz, got_lp, held, cum = select_ions(torch.from_numpy(logp).float(), torch.from_numpy(mz), torch.from_numpy(row_spec),
                                       n_spec, top_items, k, 10.0, 0.001)
    assert got_mz.shape == got_lp.shape == (n_spec, k)
    for s in range(n_spec):
        sel = row_spec == s
        if not np.isfinite(logp[sel]).any():
            assert (got_mz[s] == 0).all() and torch.isinf(got_lp[s]).all()
            continue
        want, mass = reference_ions(logp[sel].astype(np.float32).ravel(), mz[sel].ravel(), top_items, k, 10.0, 0.001)
        n = len(want)
        np.testing.assert_allclose(np.exp(got_lp[s, :n].numpy()), [w[1] for w in want], rtol=1e-5)
        np.testing.assert_allclose(got_mz[s, :n].numpy(), [w[0] for w in want], rtol=0, atol=1e-7)
        assert (got_mz[s, n:] == 0).all() and torch.isinf(got_lp[s, n:]).all()
        assert held[s].item() == pytest.approx(mass, rel=1e-6)
        assert (np.diff(got_lp[s, :n].numpy()) <= 1e-12).all(), "descending mass"
        every, _ = reference_ions(logp[sel].astype(np.float32).ravel(), mz[sel].ravel(), top_items, top_items, 10.0, 0.001)
        want_cum = np.cumsum([w[1] for w in every] + [0.0] * top_items)
        np.testing.assert_allclose(cum[s].numpy(), [want_cum[min(r, top_items) - 1] for r in synth.RANKS], rtol=1e-6)


def test_select_ions_normalises_over_valid_items():
    logp = torch.tensor([[0.0, -torch.inf], [0.0, 0.0]]) + 7.0  # a shift, e.g. the noise gate's share
    mz = torch.tensor([[100.0, 0.0], [200.0, 300.0]], dtype=torch.float64)
    ion_mz, ion_lp, held, _ = select_ions(logp, mz, torch.tensor([0, 0]), 1, 8, 4)
    assert torch.exp(ion_lp[0, :3]).tolist() == pytest.approx([1 / 3] * 3)
    assert sorted(ion_mz[0, :3].tolist()) == pytest.approx([100.0, 200.0, 300.0], abs=1e-9) and held.item() == pytest.approx(1.0)


def test_item_offsets_are_the_item_table():
    off = item_offsets(ADDUCTS)
    carrier_h = synth.carrier_hydrogens(ADDUCTS)
    mass = np.array([18.010565, 120.0575, 300.1])
    h, o = np.array([2, 8, 20]), np.array([1, 2, 5])
    for a in range(len(ADDUCTS)):
        mz, valid = item_table(mass, h, o, int(ADDUCTS.charge[a]), float(ADDUCTS.carrier_mass[a]), int(carrier_h[a]), N_LOSS - 1)
        assert valid.any() and off.shape == (len(ADDUCTS), ITEMS)
        np.testing.assert_allclose((mass[:, None] + off[a])[valid], mz[valid], rtol=0, atol=1e-9)
        if np.isnan(ADDUCTS.carrier_mass[a]):
            assert np.isnan(off[a, 1::2]).all() and not valid[:, 1::2].any()


def test_precursor_mz_is_the_adducts():
    ids = np.array([[0, 1], [2, 4], [3, 0]])
    mass = np.array([180.0634, 46.0419, 500.25])
    got = precursor_mz(adduct_lines(ADDUCTS), ids, mass[:, None])
    for i in range(3):
        for c in range(2):
            assert got[i, c] == pytest.approx(parse_adduct(ADDUCTS.names[ids[i, c]]).ion_mz(mass[i]), abs=1e-9)


def test_draw_conditions_respects_water_and_shares():
    # Reference spectra 0..9: pool A (0..5) holds a water-loss adduct at 4, 5; pool B (6..9) one at 9 (two waters).
    water = np.array([0, 0, 0, 0, 1, 1, 0, 0, 0, 2])
    pools = [np.arange(6), np.arange(6, 10)]
    n_o = np.array([0, 1, 2, 5] * 5000)
    pick = draw_conditions(pools, [0.25, 0.75], water, n_o, 3, np.random.default_rng(0))
    assert pick.shape == (20000, 3) and (water[pick] <= n_o[:, None]).all()
    assert (pick >= 6).mean() == pytest.approx(0.75, abs=0.02)  # rejection moves a little mass between pools
    rich = pick[n_o == 5]
    assert np.bincount(rich.ravel(), minlength=10)[9] / rich.size == pytest.approx(0.75 / 4, abs=0.02)
    assert not np.isin(pick[n_o == 0], [4, 5, 9]).any() and np.isin(pick[n_o == 1], [4, 5]).any()
    assert np.array_equal(pick, draw_conditions(pools, [0.25, 0.75], water, n_o, 3, np.random.default_rng(0)))
    only_a = draw_conditions(pools, [1.0, 0.0], water, n_o, 2, np.random.default_rng(1))
    assert only_a.max() < 6


def test_graph_record_checks_the_formula():
    mol = Chem.MolFromSmiles(SMILES[1])
    atoms, bonds, feats = drawn_graph(mol)
    formula = formula_counts(["C9H8O4"])[0]
    record, state = graph_record(atoms, bonds, feats, formula)
    want = process_smiles(SMILES[1])
    assert state == OK
    np.testing.assert_array_equal(record.formula_mass, want.formula_mass)
    np.testing.assert_array_equal(record.frag_lo, want.frag_lo)
    np.testing.assert_array_equal(synth.graph_formula(atoms), formula)
    assert graph_record(atoms, bonds, feats, formula_counts(["C9H9O4"])[0]) == (None, FORMULA)
    assert graph_record(atoms[:0], bonds[:0], feats[:0], formula) == (None, NO_GRAPH)


class Records:
    """Unit i's record from a list (None: not usable), as `GraphRecords` gives them."""

    def __init__(self, records):
        self.records = records

    def __call__(self, units):
        return [(self.records[u], OK) if self.records[u] is not None else (None, UNUSABLE) for u in units.tolist()]


def conditions(n_units: int, per: int, masses: np.ndarray) -> Conditions:
    adduct = np.tile(np.arange(per) % 3, n_units).astype(np.int16)  # [M+H]+, [M+Na]+, [M-H]-
    pmz = precursor_mz(adduct_lines(ADDUCTS), adduct, np.repeat(masses, per))
    ce = np.full((n_units * per, MAX_CE_VALUES), np.nan, np.float32)
    ce[:, 0] = 20.0
    return Conditions(ADDUCTS, adduct, pmz, ce, np.zeros(n_units * per, np.int8), np.zeros(n_units * per, np.int8))


def packed(per: int, pair_budget: int, missing: tuple[int, ...] = (), chunk: int = 2):
    records = [None if i in missing else process_smiles(s) for i, s in enumerate(SMILES * 2)]
    masses = np.array([Descriptors.ExactMolWt(Chem.MolFromSmiles(s)) for s in SMILES * 2])
    source, n = Records(records), len(records)
    spec_n = np.full(n, per, np.int64)
    cfg = TrainConfig()
    cfg.row_len = cfg.chunk_len = 32
    conds = conditions(n, per, masses)
    shape = fit_shape(source, spec_n, cfg, pair_budget)
    return records, conds, PackedRecords(source, np.arange(n) * per, spec_n, make_collator(conds, shape, cfg), chunk)


def test_record_cost_is_item_costs():
    from types import SimpleNamespace

    records = [process_smiles(s) for s in SMILES]
    off = lambda name: np.r_[0, np.cumsum([len(getattr(r, name)) for r in records])]  # noqa: E731
    store = SimpleNamespace(atom_off=off("atom_feat"), frag_off=off("frag_lo"), bond_off=off("bonds"),
                            formula_off=off("formula_mass"))
    want = item_costs(store, np.ones(100, np.int64), [(m, list(range(3))) for m in range(len(records))], 128)
    np.testing.assert_array_equal(np.stack([record_cost(r, 3) for r in records]), want)


@pytest.mark.parametrize("per,pair_budget", [(2, 150), (3, 100_000)])
def test_packed_records_cover_every_spectrum_with_its_item_masses(per, pair_budget):
    """Every spectrum of every usable unit is in exactly one batch; each batch's `row_mass` plus the adduct's item
    offsets is the collator's item table wherever the batch says an item is valid; failures are reported once."""
    records, conds, ds = packed(per, pair_budget, missing=(3,))
    shape, offsets = ds.collator.shape, item_offsets(ADDUCTS)
    carrier_h = synth.carrier_hydrogens(ADDUCTS)
    seen, failed, batches = [], [], 0
    for batch in ds:
        failed += np.asarray(batch["failed"]).tolist()
        if batch["buf"] is None:
            continue
        batches += 1
        v = shape.views(batch["buf"].numpy())
        owner, n = batch["owner"].numpy(), batch["n_spectra"]
        assert len(owner) == n == len(batch["state"]) and (batch["state"].numpy() == OK).all()
        seen += owner.tolist()
        row_mass = batch["row_mass"].numpy()
        assert row_mass.shape == (shape.item_rows,)
        np.testing.assert_array_equal(v["adduct_id"][:n], conds.adduct_id[owner])
        np.testing.assert_allclose(v["precursor_mz"][:n], conds.precursor_mz[owner], rtol=1e-6)
        valid = ((v["item_valid"][:, None] >> np.arange(ITEMS)) & 1) == 1
        for i, s in enumerate(owner.tolist()):
            rec = records[s // per]
            rows = np.flatnonzero(v["row_spec"] == i)
            assert len(rows) == len(rec.formula_mass)
            np.testing.assert_array_equal(row_mass[rows], rec.formula_mass)
            a = int(conds.adduct_id[s])
            mz, ok = item_table(rec.formula_mass, rec.formulas[:, I_H].astype(np.int64), rec.formulas[:, I_O].astype(np.int64),
                                int(ADDUCTS.charge[a]), float(ADDUCTS.carrier_mass[a]), int(carrier_h[a]), N_LOSS - 1)
            got = row_mass[rows, None] + offsets[a]
            assert valid[rows].any() and not (valid[rows] & ~ok).any()
            np.testing.assert_allclose(got[valid[rows]], mz[valid[rows]], rtol=0, atol=1e-9)
    usable = [u for u, r in enumerate(records) if r is not None]
    assert sorted(seen) == [u * per + c for u in usable for c in range(per)]
    assert failed == [[3 * per, UNUSABLE]]
    assert batches > 1 if pair_budget == 150 else batches == 1


def test_packed_records_drop_a_structure_no_batch_holds():
    records, conds, ds = packed(2, 100_000)
    small = ds.collator.shape
    ds.collator.shape = type(small)(**(vars(small) | {"row_len": 12, "rows": 8}))  # aspirin's 13 atoms + 1 do not fit a row
    seen, failed = [], []
    for batch in ds:
        failed += np.asarray(batch["failed"]).tolist()
        if batch["buf"] is not None:
            seen += (batch["owner"].numpy() // 2).tolist()
    big = [u for u, r in enumerate(records) if len(r.atom_feat) + 1 > 12]
    assert big and sorted(f[0] // 2 for f in failed) == big and all(f[1] == SHAPE for f in failed)
    assert sorted(set(seen)) == [u for u in range(len(records)) if u not in big]


def test_model_ions_on_cpu():
    """A small untrained forward model through the stream and `select_ions`: each spectrum's kept ions are a
    sub-distribution at masses of its own item table."""
    from casmi.forward.model import ForwardConfig, ForwardModel

    records, conds, ds = packed(2, 100_000)
    shape = ds.collator.shape
    torch.manual_seed(0)
    model = ForwardModel(ForwardConfig(d_model=32, n_layers=1, n_heads=2, d_pair=16, n_adducts=len(ADDUCTS), zero_init=False)).eval()
    offsets = torch.from_numpy(item_offsets(ADDUCTS))
    (batch,) = list(ds)
    views = shape.views(batch["buf"])
    with torch.no_grad():
        out = model(views)
    row_spec = views["row_spec"].long()
    mz = batch["row_mass"][:, None] + offsets[views["adduct_id"].long()[row_spec]]
    ion_mz, ion_lp, held, _ = select_ions(out["log_item"].float(), mz, row_spec, batch["n_spectra"], 512, 16)
    mass = torch.exp(ion_lp).sum(1)
    assert ((mass > 0.05) & (mass <= 1 + 1e-9)).all() and (held <= 1 + 1e-9).all()
    for i, s in enumerate(batch["owner"].tolist()):
        present = ion_mz[i] > 0
        assert present.any() and (ion_mz[i][present] <= conds.precursor_mz[s] * (1 + 4e-5) + 0.004).all()


def test_prior_graph_rows_follow_the_packs_prior_keys(tmp_path, monkeypatch):
    from casmi.aligned import pack

    (tmp_path / "corpus").mkdir()
    pl.DataFrame({"ik14": ["BBBB", "ZZZZ", "AAAA", "CCCC", "DDDD"], "excluded": [False, True, False, False, False]}
                 ).write_parquet(tmp_path / "corpus/corpus.parquet")
    pl.DataFrame({"key": ["YYYY"]}).write_parquet(tmp_path / "prior_added.parquet")  # a catalogued truth: the last row
    pl.DataFrame({"ik14": ["AAAA", "BBBB", "CCCC", "ZZZZ", "YYYY"]}).write_parquet(tmp_path / "db.parquet")
    np.save(tmp_path / "db_to_row.npy", np.array([40, 10, -1, 30, 20], np.int32))  # CCCC: dropped from the isomer store
    monkeypatch.setattr(pack, "PRIOR", tmp_path / "corpus")
    monkeypatch.setattr(synth, "DATABASE", tmp_path / "db.parquet")
    monkeypatch.setattr(synth, "DB_TO_ROW", tmp_path / "db_to_row.npy")
    # BBBB, AAAA, CCCC (no store row), DDDD (no db row), then YYYY
    assert synth.prior_graph_rows(tmp_path).tolist() == [10, 40, -1, -1, 20]


def test_open_arrays_start_absent_and_reopen(tmp_path):
    a = open_arrays(tmp_path, 5, 2, 4)
    assert a["ion_mz"].shape == (5, 2, 4) and a["ion_mz"].dtype == np.float32 and (a["ion_mz"] == 0).all()
    assert a["ion_logp"].dtype == np.float16 and np.isneginf(a["ion_logp"]).all() and (a["state"] == 0).all()
    a["state"][2], a["ion_logp"][2, 0, 0] = OK, -1.5
    for x in a.values():
        x.flush()
    b = open_arrays(tmp_path, 5, 2, 4)
    assert b["state"][2] == OK and b["ion_logp"][2, 0, 0] == np.float16(-1.5)
    with pytest.raises(AssertionError):
        open_arrays(tmp_path, 5, 3, 4)


def test_element_order_is_the_packs():
    assert formula_counts(["CH4O"])[0] @ ELEMENT_MASSES == pytest.approx(32.026215, abs=1e-5)


def test_coverage_counts_annotated_peaks_near_an_ion():
    peak_mz = np.array([100.0, 200.0, 300.0, 400.0, 150.0])
    peak_w = np.array([1.0, 0.5, 0.25, 0.25, 1.0], np.float32)
    annotated = np.array([True, True, False, True, False])
    off = np.array([0, 4, 5, 5])
    ion_mz = np.array([[100.001, 0.0, 400.02, 300.0], [0.0, 0.0, 0.0, 0.0], [50.0, 0.0, 0.0, 0.0]])
    ion_p = np.array([[0.5, 0.0, 0.2, 0.1], [0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    got = synth.coverage(peak_mz, peak_w, annotated, off, ion_mz, ion_p)
    # Spectrum 0: annotated 100 (10 ppm: hit), 200 (miss), 400 (50 ppm: miss); the ions at 100.001 and 300 sit on peaks.
    assert got["annotated"].tolist() == [3, 0, 0]
    assert got["count"][0] == pytest.approx(1 / 3) and got["weight"][0] == pytest.approx(1.0 / 1.75)
    assert got["ion_mass"][0] == pytest.approx(0.6 / 0.8)
    assert np.isnan(got["count"][1:]).all() and np.isnan(got["ion_mass"][1:]).all()


def test_ion_statistics():
    logp = np.log(np.array([[0.5, 0.25, 0.05, 0.0], [1.0, 0.0, 0.0, 0.0]])).astype(np.float32)
    got = synth.ion_statistics(np.repeat(logp, 2, 1), 8)  # ranks 8 exist; each ion twice
    assert got["ions_present_hist"] == [0, 0, 1, 0, 0, 0, 1, 0, 0] and got["spectra"] == 2
    assert got["mass_at_rank"]["8"]["mean"] == pytest.approx((1.6 + 2.0) / 2)
    assert got["ions_at_least"]["0.3_of_heaviest"]["mean"] == pytest.approx((4 + 2) / 2)


def test_results_write_whole_rows_in_one_pass(tmp_path):
    arrays = open_arrays(tmp_path, 6, 2, 3)
    results = synth.Results(arrays, 2)
    ions = lambda *owners: np.array([[o + 0.5, o + 0.25, 0.0] for o in owners], np.float32)  # noqa: E731
    lp = lambda n: np.tile(np.array([-0.5, -1.5, -np.inf], np.float32), (n, 1))  # noqa: E731
    none = np.zeros((0, 2), np.int64)
    results.add(np.array([9, 8, 2]), np.array([OK, OK, synth.TRUNCATED], np.uint8), ions(9, 8, 2), lp(3), none)
    assert (arrays["state"] == 0).all() and results.held == 3  # nothing reaches the files before the flush
    # Row 1 complete (conditions 2, 3), row 0 only its first condition, row 5 simulated and then failed, row 3 failed.
    results.add(np.array([3, 0, 10, 11]), np.array([synth.TRUNCATED, OK, OK, OK], np.uint8), ions(3, 0, 10, 11), lp(4),
                np.array([[10, SHAPE], [6, UNUSABLE]]))
    results.flush()
    assert arrays["state"].tolist() == [0, synth.TRUNCATED, 0, UNUSABLE, OK, SHAPE]
    assert arrays["ion_mz"][4].tolist() == [[8.5, 8.25, 0.0], [9.5, 9.25, 0.0]] and arrays["ion_mz"][1, 0, 0] == 2.5
    assert arrays["ion_logp"][4, 1].tolist()[:2] == [-0.5, -1.5] and np.isneginf(arrays["ion_logp"][4, 1, 2])
    assert (arrays["ion_mz"][[3, 5]] == 0).all() and np.isneginf(arrays["ion_logp"][[3, 5]]).all()
    assert results.held == 0
    synth.save_whole(tmp_path / "ok.npy", np.array([True, False]))
    assert np.load(tmp_path / "ok.npy").tolist() == [True, False] and not (tmp_path / "ok.new").exists()
