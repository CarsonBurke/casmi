"""The forward readout F (`casmi.one.forward`) and its batches (`casmi.one.fdata`) on small fixtures."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from casmi.cuda_graph import compiled
from casmi.e2s.kpack import PackedSpectra
from casmi.forward.data import ITEMS, item_table
from casmi.molstore import process_smiles
from casmi.one import fdata, fread_resident
from casmi.one.forward import Forward, ForwardConfig, ItemMass, fragment_masks, segment_lse
from casmi.one.fread_runtime import SortedRecords

SMILES = ("CC(=O)Oc1ccccc1C(=O)O", "OC(=O)c1ccccc1OC(C)=O", "CCN(CC)CCOC(=O)c1ccc(N)cc1", "COc1cc(C=O)ccc1O")


class Store:
    """The `PackedStore` reads `fdata.record` makes, over in-memory records."""

    def __init__(self, smiles):
        self.recs = [process_smiles(s) for s in smiles]
        self.status = np.array([r.status for r in self.recs])

    def atoms(self, i):
        return self.recs[i].atom_feat

    def bond_arrays(self, i):
        return self.recs[i].bonds, self.recs[i].bond_feat

    def fragments(self, i):
        r = self.recs[i]
        return r.frag_lo, r.frag_hi, r.frag_cuts, r.frag_cut_bonds, r.frag_formula

    def formula_table(self, i):
        return self.recs[i].formulas, self.recs[i].formula_mass


def ions(rec: fdata.Record, k: int, rng) -> np.ndarray:
    """k random valid [M+H]+ item m/z of a record."""
    mz, ok = item_table(rec.u_mass, rec.u_h, rec.u_o, 1, np.nan, 0, fdata.MAX_WATER)
    return np.sort(rng.choice(mz[ok], k, replace=False))


def make_spectrum(mz: np.ndarray, rng, lib=2, domain=2) -> fdata.Spectrum:
    w = rng.random(len(mz)).astype(np.float32) + 0.1
    w /= w.sum()
    feat = fdata.peak_features(mz, w.astype(np.float64) ** 2, float(mz.max() + 20))
    return fdata.Spectrum(mz=mz, w=w, feat=feat, lib=lib, domain=domain, adduct=0, ce=np.array([20, 40, np.nan, np.nan, np.nan, np.nan], np.float32),
                          pmz=float(mz.max() + 20), charge=1, carrier_mass=np.nan, carrier_h=0)


SHAPE = fdata.Shape(atoms=24, rows=4, frags=256, formulas=192, spectra=8, edges=8 * 400)


@pytest.fixture(scope="module")
def batch():
    rng = np.random.default_rng(0)
    store = Store(SMILES)
    b = fdata.Batch.empty(SHAPE)
    recs = []
    for i in range(len(SMILES)):
        rec = fdata.record(store, i, SHAPE.frags)
        recs.append(rec)
        specs = [make_spectrum(np.r_[ions(rec, 6, rng), 33.3333], rng) for _ in range(2 if i < 3 else 1)]
        assert b.add(i, rec, specs)
    return b, recs


class Trunk(torch.nn.Module):
    """A permutation-equivariant stand-in for `casmi.one.trunk.Trunk` at t = 0: atoms from element and node class
    plus neighbour sums, pairs from bond classes, the molecule token a sum."""

    def __init__(self, d=512, dp=64):
        super().__init__()
        self.e, self.n, self.p = torch.nn.Embedding(20, d), torch.nn.Embedding(16, d), torch.nn.Embedding(6, dp)
        self.mix = torch.nn.Linear(d, d)

    def forward(self, b):
        real = b["element"] >= 0
        x = (self.e(b["element"].clamp(min=0)) + self.n(b["node"])) * real[..., None]
        adj = (b["edge"] > 0).float()
        x = x + self.mix(adj @ x)
        return x * real[..., None], self.p(b["edge"]), x.sum(1)


def tensors(b: fdata.Batch) -> dict:
    return {k: torch.as_tensor(v) for k, v in b.v.items()}


def test_record_cut_sides_and_formulas():
    store = Store(SMILES[:1])
    rec = fdata.record(store, 0, 10_000)
    bits = fragment_masks(torch.as_tensor(rec.lo.view(np.int64))[None], torch.as_tensor(rec.hi.view(np.int64))[None], len(rec.element))[0].numpy()
    has = rec.cut_in >= 0
    f, k = np.nonzero(has)
    assert bits[f, rec.cut_in[f, k]].all() and not bits[f, rec.cut_out[f, k]].any()
    assert (has.sum(1) == rec.cuts).all()
    assert (rec.cuts[:-1] <= rec.cuts[1:]).all()
    assert (bits.sum(1) == len(rec.element))[rec.cuts == 0].all()  # the intact molecule is a fragment
    # Each kept formula is its fragments' atoms and their hydrogens.
    hs = rec.node % (fdata.MAX_HS + 1)
    assert np.allclose([hs[bits[g]].sum() for g in range(len(rec.lo))], rec.u_h[rec.frag_u])


def test_edges_point_at_their_items(batch):
    b, recs = batch
    v, sh = b.v, b.shape
    e = np.flatnonzero(v["e_valid"])
    assert len(e) == b.edges > 0
    s, p = v["e_peak"][e] // sh.peaks, v["e_peak"][e] % sh.peaks
    assert (v["e_item"][e] // (sh.formulas * ITEMS) == s).all()
    u, item = (v["e_item"][e] // ITEMS) % sh.formulas, v["e_item"][e] % ITEMS
    for j in range(len(e)):
        rec = recs[v["spec_row"][s[j]]]
        mz, ok = item_table(rec.u_mass, rec.u_h, rec.u_o, 1, np.nan, 0, fdata.MAX_WATER)
        assert ok[u[j], item[j]] and v["item_valid"][s[j], u[j], item[j]]
        assert np.isclose(v["peak_mz"][s[j], p[j]] - mz[u[j], item[j]], v["e_dmz"][e[j]], atol=1e-4)
    # Every planted ion is matched, the 33.3333 peak is not (no formula of these molecules is that light).
    for si in range(b.spectra):
        k = v["peak_valid"][si].sum()
        hit = np.unique(p[s == si])
        assert set(hit) == set(range(k - 1)) and v["peak_mz"][si, k - 1] < 33.34


def test_full_batch_refuses_and_leaves_no_edges():
    rng = np.random.default_rng(1)
    store = Store(SMILES[:1])
    rec = fdata.record(store, 0, 256)
    b = fdata.Batch.empty(fdata.Shape(24, 2, 256, 192, 4, 3))
    assert not b.add(0, rec, [make_spectrum(ions(rec, 6, rng), rng)])
    assert b.rows == 0 and b.edges == 0 and not b.v["e_valid"].any()


def test_items_normalise_and_ll_is_finite(batch):
    b, _ = batch
    torch.manual_seed(0)
    trunk, model = Trunk(), Forward(ForwardConfig())
    t = tensors(b)
    atoms, pairs, mol = trunk(t)
    out = model.spectrum_ll(model.states(atoms, pairs, mol, t), t)
    valid = t["spec_valid"]
    assert torch.isfinite(out["ll"]).all() and (out["ll"][~valid] == 0).all()
    # Normalisation: the item distribution of each instance sums to one over its valid items.
    cond = model.acquisition(t["lib"], t["domain"], t["adduct"], t["mode"], t["ce"], t["pmz"])
    v = model.states(atoms, pairs, mol, t)
    row = t["spec_row"]
    item = segment_lse(model.emission(v[row], cond), t["frag_u"][row], SHAPE.formulas, t["frag_valid"][row])
    item = item.masked_fill(~t["item_valid"], -torch.inf).reshape(SHAPE.spectra, -1)
    total = torch.logsumexp(item - torch.logsumexp(item, -1, keepdim=True), -1)
    assert torch.allclose(total[valid], torch.zeros(int(valid.sum())), atol=1e-5)


def test_gradients_finite_with_padding(batch):
    b, _ = batch
    torch.manual_seed(0)
    trunk, model = Trunk(), Forward(ForwardConfig())
    t = tensors(b)
    nll = model(*trunk(t), t)
    nll.sum().backward()
    for p in [*trunk.parameters(), *model.parameters()]:
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
    assert trunk.e.weight.grad.abs().sum() > 0


def test_noise_reads_no_structure(batch):
    """The noise gate (and so every candidate-independent term) does not move when the structure does."""
    b, _ = batch
    torch.manual_seed(0)
    model = Forward(ForwardConfig())
    t = tensors(b)
    cond = model.acquisition(t["lib"], t["domain"], t["adduct"], t["mode"], t["ce"], t["pmz"])
    t0 = model.noise(t["peak_feat"], cond)
    torch.nn.init.normal_(model.noise.mlp[-1].weight)
    out1 = model.spectrum_ll(model.states(torch.randn(4, 24, 512), torch.randn(4, 24, 24, 64), torch.randn(4, 512), t), t)
    out2 = model.spectrum_ll(model.states(torch.randn(4, 24, 512), torch.randn(4, 24, 24, 64), torch.randn(4, 512), t), t)
    assert not torch.allclose(out1["ll"], out2["ll"])
    assert torch.equal(out1["noise_gate"], out2["noise_gate"])
    assert t0.shape == t["peak_w"].shape


def test_absent_ion_costs():
    """Raising the logits of a fragment whose ions the spectrum lacks lowers the likelihood: pi is normalised, so
    a predicted strong ion that is absent takes mass from the ions that are there."""
    rng = np.random.default_rng(2)
    rec = fdata.record(Store(SMILES[:1]), 0, 256)
    b = fdata.Batch.empty(SHAPE)
    assert b.add(0, rec, [make_spectrum(ions(rec, 5, rng), rng)])
    t = tensors(b)
    torch.manual_seed(0)
    model = Forward(ForwardConfig())
    v = torch.randn(SHAPE.rows, SHAPE.frags, 128)
    matched = set(((t["e_item"][t["e_valid"]] // ITEMS) % SHAPE.formulas).tolist())
    has_items = t["item_valid"][0].any(-1)
    lone = next(f for f in range(len(rec.lo)) if rec.frag_u[f] not in matched and has_items[rec.frag_u[f]])
    base = model.spectrum_ll(v, t)["ll"][0]
    orig = model.emission.forward

    def boosted(vv, cond):
        z = orig(vv, cond).clone()
        z[:, lone] += 10.0
        return z

    model.emission.forward = boosted
    assert model.spectrum_ll(v, t)["ll"][0] < base - 1e-3


def test_cap_keeps_every_formula_first():
    store = Store(SMILES[2:3])
    full = fdata.record(store, 0, 10_000)
    cap = len(full.u_mass) + 3
    assert cap < len(full.lo)
    rec = fdata.record(store, 0, cap)
    assert len(rec.lo) == cap and np.allclose(np.sort(rec.u_mass), np.sort(full.u_mass))
    order = fdata.cap_order(np.array([2, 0, 1, 1, 0]), np.array([7, 3, 7, 5, 3]))
    assert order.tolist() == [1, 2, 3, 4, 0]


def test_item_deltas_and_precursor_bound(batch):
    b, recs = batch
    v = b.v
    for s in range(b.spectra):
        rec = recs[v["spec_row"][s]]
        mz, ok = item_table(rec.u_mass, rec.u_h, rec.u_o, 1, np.nan, 0, fdata.MAX_WATER)
        valid = v["item_valid"][s, :len(rec.u_mass)]
        assert not (valid & (mz > v["pmz"][s] + 0.01)).any() and (valid <= ok).all()
        assert np.allclose((rec.u_mass[:, None] + v["item_delta"][s])[valid], mz[valid], atol=1e-3)


def test_item_mass_interpolates_its_grid():
    torch.manual_seed(0)
    m = ItemMass(ForwardConfig())
    torch.nn.init.normal_(m.out.weight)
    cond = torch.randn(2, ForwardConfig().d_cond)
    pmz = torch.tensor([300.0, 500.0])
    r = torch.linspace(0, m.R_MAX, m.GRID)
    on_grid = m(r[None, :, None].expand(2, -1, 1) * pmz[:, None, None], pmz, cond)[..., 0]
    h = torch.relu(m.mass(m.grid)[None] + m.cond(cond)[:, None]).square()
    assert torch.allclose(on_grid, m.out(h)[..., 0], atol=1e-4)
    mid = m(((r[3] + r[4]) / 2 * pmz)[:, None, None], pmz, cond)[:, 0, 0]
    assert torch.allclose(mid, (on_grid[:, 3] + on_grid[:, 4]) / 2, atol=1e-4)


def _plain_and_wire(shape, store, specs_of) -> tuple[fdata.Batch, fdata.Batch]:
    plain, wire = fdata.Batch.empty(shape), fdata.Batch.empty(shape, wire=True)
    for i in range(len(store.recs)):
        rec = fdata.record(store, i, shape.frags)
        specs = specs_of(i, rec)
        assert plain.add(i, rec, specs) and wire.add(i, rec, specs)
    return plain, wire


def test_wire_batch_is_the_plain_batch_on_the_device():
    """A wire batch, made whole by `on_device`, is the plain batch exactly: every field, dtype and value, with
    `item_valid` recomputed across charges, both carriers, precursor bounds that cut items, and empty slots."""
    rng = np.random.default_rng(3)
    store = Store(SMILES)
    ions_of = {1: (1, np.nan, 0), 2: (1, 22.989218, 0), 3: (-1, np.nan, 0), 4: (-1, 34.969402, 0),
               5: (1, 18.033823, 4), 6: (2, np.nan, 0)}  # [M+H]+, [M+Na]+, [M-H]-, [M+Cl]-, [M+NH4]+, 2+

    def specs_of(i, rec):
        out = []
        for c, (charge, carrier_mass, carrier_h) in ions_of.items():
            if (i + c) % 2:
                continue
            mz, ok = item_table(rec.u_mass, rec.u_h, rec.u_o, charge, carrier_mass, carrier_h, fdata.MAX_WATER)
            pick = np.sort(rng.choice(mz[ok], 5, replace=False))
            sp = make_spectrum(pick, rng)
            # A precursor inside the item range, so the bound cuts some items; one exactly at an item's m/z.
            sp.pmz = float(pick[-2]) if c % 3 else float(np.median(mz[ok]))
            sp.charge, sp.carrier_mass, sp.carrier_h = charge, carrier_mass, carrier_h
            out.append(sp)
        return out

    shape = fdata.Shape(atoms=24, rows=6, frags=256, formulas=192, spectra=16, edges=16 * 400)
    plain, wire = _plain_and_wire(shape, store, specs_of)
    assert plain.spectra < shape.spectra and plain.rows < shape.rows  # empty slots on both axes
    # Through the flat buffer, as the read sends it; the caller's slot ids pass through.
    wire.v["slot"][:3] = [7, 8, 9]
    a, b = tensors(plain), fdata.on_device(fdata.wire_of(shape).views(torch.from_numpy(wire.buf.copy())))
    assert b.keys() - a.keys() == {"slot"} and b["slot"][:4].tolist() == [7, 8, 9, -1]
    for k in a:
        torch.testing.assert_close(b[k], a[k], rtol=0, atol=0, equal_nan=True, msg=k)
    iv = a["item_valid"][:plain.spectra]
    assert 0 < iv.sum() < iv.numel() and iv[..., 1::2].any()  # rules and bound cut items; carrier items exist
    assert wire.buf.nbytes < sum(v.nbytes for v in plain.v.values())
    assert fdata.on_device(a) is a


def test_wire_batch_refuses_a_shape_its_dtypes_cannot_hold():
    with pytest.raises(OverflowError, match="cut_in"):
        fdata.Batch.empty(fdata.Shape(atoms=200, rows=2, frags=8, formulas=8, spectra=2, edges=8), wire=True)


def _brute_edges(peak_mz, mz, ok):
    out = []
    for p, x in enumerate(peak_mz):
        tol = max(fdata.MATCH_PPM * 1e-6 * x, fdata.MATCH_ABS)
        hits = sorted((mz.flat[i], i) for i in np.flatnonzero(ok) if np.isfinite(x) and x - tol <= mz.flat[i] <= x + tol)
        out += [(p, i, np.float32(x - m)) for m, i in hits]
    return out


def test_match_peaks_is_every_item_in_tolerance_per_peak_in_mz_order():
    """Peaks (unsorted, some duplicated, some on items and on tolerance edges) against brute force, including
    items of equal m/z (two formulas of one mass), and the capacity refusal writing the same prefix."""
    rng = np.random.default_rng(4)
    store = Store(SMILES)
    for i in range(len(SMILES)):
        rec = fdata.record(store, i, 10_000)
        u_mass = rec.u_mass.copy()
        u_mass[1] = u_mass[0]  # a tie
        by_mass = np.argsort(u_mass, kind="stable")
        for charge, carrier_mass, carrier_h in ((1, np.nan, 0), (1, 22.989218, 0), (-1, 34.969402, 0)):
            mz, ok = item_table(u_mass, rec.u_h, rec.u_o, charge, carrier_mass, carrier_h, fdata.MAX_WATER)
            on = rng.choice(mz[ok], 20)
            edge = on[:4] + np.maximum(fdata.MATCH_PPM * 1e-6 * on[:4], fdata.MATCH_ABS)
            peaks = np.r_[on, edge, rng.uniform(30, mz[ok].max(), 40), on[:3], np.nan, np.inf]
            rng.shuffle(peaks)
            want = _brute_edges(peaks, mz, ok)
            out = np.zeros(4000, np.int64), np.zeros(4000, np.int64), np.zeros(4000, np.float32)
            end = fdata.match_peaks(peaks, mz, ok, u_mass, by_mass, fdata.MATCH_PPM, fdata.MATCH_ABS, *out, 3)
            assert end - 3 == len(want) > 20
            assert list(zip(*(o[3:end].tolist() for o in out), strict=True)) == [(p, i, float(d)) for p, i, d in want]
            small = np.zeros(10, np.int64), np.zeros(10, np.int64), np.zeros(10, np.float32)
            assert fdata.match_peaks(peaks, mz, ok, u_mass, by_mass, fdata.MATCH_PPM, fdata.MATCH_ABS, *small, 3) == -1
            assert all((s[3:] == o[3:10]).all() for s, o in zip(small, out, strict=True))


def test_wire_batch_refuses_a_spectrum_its_dtypes_cannot_hold_and_writes_nothing():
    rng = np.random.default_rng(5)
    rec = fdata.record(Store(SMILES[:1]), 0, 256)
    b = fdata.Batch.empty(SHAPE, wire=True)
    sp = make_spectrum(ions(rec, 4, rng), rng)
    sp.adduct = 40_000
    before = b.buf.copy()
    with pytest.raises(OverflowError, match="adduct 40000"):
        b.add(0, rec, [sp])
    assert (b.buf == before).all() and b.rows == 0


def test_unseen_library_reads_the_unknown_row():
    from casmi.one.forward import N_LIBS, UNKNOWN_LIB, Acquisition

    torch.manual_seed(0)
    a = Acquisition(ForwardConfig()).eval()
    ce = torch.tensor([[20.0, 40.0, float("nan")]] * 3)
    args = (torch.tensor([0, 0, 0]), torch.tensor([2, 2, 2]), torch.tensor([1, 1, 1]), ce, torch.full((3,), 300.0))
    lib = torch.tensor([1, UNKNOWN_LIB, 0])
    before = a(lib, *args)
    assert not torch.allclose(before[0], before[1])  # every row its own: library 1 reads its (untrained) row
    a.lib_seen[1] = False
    after = a(lib, *args)
    assert torch.equal(after[0], after[1]) and torch.equal(after[2], before[2])
    # A checkpoint without the buffer loads with every library seen; one with it keeps its mask.
    old = {k: v for k, v in a.state_dict().items() if k != "lib_seen"}
    b = Acquisition(ForwardConfig())
    b.load_state_dict(old)
    assert b.lib_seen.all() and len(b.lib_seen) == N_LIBS
    b.load_state_dict(a.state_dict())
    assert not b.lib_seen[1] and b.lib_seen.sum() == N_LIBS - 1


def test_resident_match_boundaries():
    store = Store(SMILES)
    rng = np.random.default_rng(2026)
    # Identical formula masses create a tie, and adjacent representable peaks
    # test the inclusive absolute and ppm tolerances.
    shape = fdata.Shape(24, 2, 128, 128, 4, 1024)
    record = fdata.record(SortedRecords(store), 0, shape.frags)
    shifts = [35., 400.]
    u_mass = np.repeat(shifts, 2)
    record = replace(record, u_mass=u_mass, u_h=np.full(4, 10), u_o=np.full(4, 2),
                     u_formula=record.u_formula[:4], frag_u=record.frag_u % 4)
    mz, valid = fdata.item_table(record.u_mass, record.u_h, record.u_o, 1, np.nan, 0, fdata.MAX_WATER)
    proton = fdata.N_H // 2 * fdata.N_LOSS * fdata.N_CARRIER
    assert valid[0, proton] and valid[2, proton]
    ion = mz[[0, 2], proton]
    ppm = fdata.MATCH_PPM * 1e-6
    high = np.array([ion[0] + fdata.MATCH_ABS, ion[1] / (1.0 - ppm)])
    before = np.nextafter(high, -np.inf)
    after = np.nextafter(high, np.inf)
    m = np.sort(np.concatenate([before, high, after]))
    spectra = [make_spectrum(m, rng) for _ in range(2)]
    # Adjacent precursor limits also change row validity without moving peaks.
    target = ion[1] / (1.0 + ppm)
    spectra[0].pmz, spectra[1].pmz = np.nextafter(target, -np.inf), np.nextafter(target, np.inf)
    reference = fdata.Batch.empty(shape, wire=True)
    assert reference.add(0, record, spectra)
    t = tensors(reference)
    peaks = torch.zeros((shape.spectra, shape.peaks), dtype=torch.float64)
    peaks[:2, :len(m)] = torch.as_tensor(m)
    got, status = fread_resident.device_edges(t, peaks, 9, 2 * len(m) + 1, 4096, shape.edges)
    assert status.tolist() == [0] * 4
    for name in got:
        torch.testing.assert_close(got[name], t[name], atol=0, rtol=0, check_dtype=False)


@torch.no_grad()
def test_resident_wire_batch_matches_native():
    rng = np.random.default_rng(2026)
    store = Store(SMILES)
    shape = fdata.Shape(24, 5, 64, 64, 8, 8192)
    ref = fdata.Batch.empty(shape, wire=True)
    records = SortedRecords(store)
    scans, owners = [], []
    for i in range(len(SMILES)):
        record = fdata.record(records, i, shape.frags)
        current = []
        for charge in ((1, -1) if i < 3 else (2,)):
            carrier = np.nan if charge == 1 else 22.989769
            mz, valid = fdata.item_table(record.u_mass, record.u_h, record.u_o, charge, carrier, 0, fdata.MAX_WATER)
            picked = np.sort(rng.choice(mz[valid], 14, replace=False))
            scan = make_spectrum(np.r_[picked, 33.33333333], rng)
            scan.charge, scan.carrier_mass = charge, carrier
            current.append(scan)
        assert ref.add(i, record, current)
        scans.extend(current)
        owners.extend([i] * len(current))

    p = PackedSpectra(
        np.concatenate([s.mz for s in scans]), np.concatenate([s.w for s in scans]),
        np.r_[0, np.cumsum([len(s.mz) for s in scans])], np.concatenate([s.feat for s in scans]),
        *(np.array([getattr(s, field) for s in scans])
          for field in ("adduct", "lib", "domain", "ce", "pmz", "charge", "carrier_mass", "carrier_h")),
        np.ones(len(scans), bool),
    )
    columns = fread_resident.project(store, range(len(SMILES)), [shape.frags] * len(SMILES))
    assert any(len(r.frag_lo) > shape.frags for r in store.recs)
    resident = fread_resident.ResidentF0(*columns, p, torch.device("cpu"))
    ref.v["slot"][:len(scans)] = np.arange(len(scans))
    descriptor = (np.array([0, 1, 2, 3, -1]), ref.v["slot"],
                  np.array(list(range(len(scans))) + [-1]), np.array(owners + [0]))
    with pytest.raises(ValueError, match="drawing exceeds"):
        resident.descriptor(replace(shape, atoms=1), *descriptor)
    with pytest.raises(ValueError, match="spectrum exceeds"):
        resident.descriptor(replace(shape, peaks=14), *descriptor)
    args = resident.descriptor(shape, *descriptor)
    n_formula = int(ref.v["u_n"][ref.v["spec_row"]][ref.v["spec_valid"]].sum()) + 1
    n_peak = int(ref.v["peak_valid"].sum()) + 1
    exact = compiled(lambda *x: resident.gather(shape, *x, formula_slots=n_formula, peak_slots=n_peak,
                                                window_slots=8192),
                     variants=1, fullgraph=True, backend="eager")
    fields, overflow = exact(*args)
    assert overflow.tolist() == [0] * 8, overflow
    assert set(fields) == set(ref.v)
    for name, target in ref.v.items():
        torch.testing.assert_close(fields[name], torch.as_tensor(target), atol=0, rtol=0, equal_nan=True)
    _, overflow = resident.gather(shape, *args, formula_slots=n_formula-1, peak_slots=n_peak-1, window_slots=1)
    assert (overflow[:2] > 0).all() and overflow[3] > 0
