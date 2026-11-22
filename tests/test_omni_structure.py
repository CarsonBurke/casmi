"""`casmi.omni.structure` and `casmi.omni.lattice`: the lattice enumeration against a brute-force reference (every
subformula of the molecule's formula, every peak, every column), no lattice row a fragment row's reach, and S's
heads (`RowHead`, `LatticeHead`) on toy packed batches: the table layout, inert padding, rows valued by (c, u, a)
alone, static shapes (eager, and CUDA-graph replay on the GPU)."""

from __future__ import annotations

import dataclasses
import itertools
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_e2s_kpack import packed, setup  # noqa: F401  (module fixtures)
from test_e2s_ktrain import holding_shape, toy  # noqa: F401

from casmi.chem import ELECTRON, ELEMENT_INDEX, ELEMENT_MASSES, ELEMENTS
from casmi.e2s.gpumatch import columns, expand, item_table
from casmi.e2s.kpack import BatchOverflow, PackedSpectra, RaggedCollator
from casmi.forward.data import H_SHIFTS, I_H, I_O, M_H, MATCH_ABS, MATCH_PPM, N_LOSS
from casmi.forward.kinetics import adduct_tables
from casmi.forward.model import INDEX_FIELDS, ForwardConfig
from casmi.omni.contracts import (
    ADDUCT_CLASSES,
    CLASS_OUT,
    ROW_TERMS,
    OmniShape,
    RowTerms,
    lattice_index,
    structure_index,
)
from casmi.omni.lattice import GEN_MAX, Lattice, pair_seeds
from casmi.omni.structure import Structure

E = len(ELEMENTS)
TOY_ADDUCTS = ("[M+H]+", "[M+Na]+", "[M-H]-")  # `test_forward.ToySpectra`'s vocabulary
SAMPLE = {f.name: f.default for f in dataclasses.fields(OmniShape)}["lattice_sample"]  # the contract's

# ---------------------------------------------------------------------------------------------- enumeration


def device_plain(u, mu, mz, spectra, s) -> tuple[bool, bool]:
    """u's shift-0, loss-0 items under the device's matching (`gpumatch.item_table` and `_windows`' window test, on
    the CPU; u's mass mu as the host ships it): whether one is valid, and whether one finds a peak of spectrum s."""
    t = lambda x, dt: torch.tensor([x], dtype=dt)  # noqa: E731
    m, valid = item_table(t(mu, torch.float64), t(u[I_H], torch.int64), t(u[I_O], torch.int64),
                          t(int(spectra.charge[s]), torch.int64), t(float(spectra.carrier_mass[s]), torch.float64),
                          t(int(spectra.carrier_h[s]), torch.int64), t(float(spectra.precursor_mz[s]), torch.float64))
    shift, loss, _ = columns("cpu")
    plain = (shift == 0) & (loss == 0)
    w = torch.clamp(MATCH_PPM * 1e-6 * mz, min=MATCH_ABS)
    val, ok = m[0, plain], valid[0, plain]
    hit = ok[:, None] & (val[:, None] >= (mz - w)[None]) & (val[:, None] <= (mz + w)[None])
    return bool(ok.any()), bool(hit.any())


def reach_of(frags: np.ndarray) -> set:
    """Every u >= 0 a fragment row's items reach (H shifts, water losses)."""
    reach = set()
    for f in frags:
        for sh in H_SHIFTS:
            for loss in range(N_LOSS):
                u = f.copy()
                u[I_H] += sh - 2 * loss
                u[I_O] -= loss
                if (u >= 0).all():
                    reach.add(tuple(u))
    return reach


def brute_force(store, spectra, i_mol, i_spec):
    """Per instance by the definitions (`casmi.omni.lattice`'s docstring), over every u <= M: its selected rows
    (unreached by any fragment row's item, with a peak the device's matching finds), as (mass, lattice index, u) in
    (mass, lattice index) order; and its unselected lattice (unreached, unselected, with a valid plain item) as
    {lattice index: (mass, u)}, with its valid lattice's size. The lattice index is the mixed radix over M's non-H
    elements present (element order, the first slowest), then H."""
    out = []
    for m, s in zip(i_mol, i_spec, strict=True):
        frags = np.asarray(store.formulas[store.formula_off[m] : store.formula_off[m + 1]], np.int64)
        M = frags[-1]
        reach = reach_of(frags)
        heavy = [e for e in range(E) if e != I_H and M[e] > 0]
        mz = torch.as_tensor(spectra.mz[spectra.off[s] : spectra.off[s + 1]])
        rows, rest, n_valid = [], {}, 0
        for counts in itertools.product(*(range(M[e] + 1) for e in heavy + [I_H])):
            u = np.zeros(E, np.int64)
            u[heavy + [I_H]] = counts
            mu = 0.0
            for e in range(E):
                mu += u[e] * ELEMENT_MASSES[e]
            valid, hit = device_plain(u, mu, mz, spectra, s)
            n_valid += valid
            if tuple(u) in reach or not valid:
                continue
            c = 0
            for e in heavy:
                c = c * (M[e] + 1) + u[e]
            L = c * (M[I_H] + 1) + u[I_H]
            if hit:
                rows.append((mu, L, u))
            else:
                rest[L] = (mu, u)
        rows.sort(key=lambda r: (r[0], r[1]))
        out.append(SimpleNamespace(rows=rows, rest=rest, valid=n_valid))
    return out


def lattice_fields(k: int, cap: int, fill=0) -> dict[str, np.ndarray]:
    """A batch's lattice fields for k instance slots and cap rows (all `fill`: the buffer's bytes)."""
    return {"i_lattice": np.full(k, fill, np.int32), "i_lattice_rest": np.full(k, fill, np.int32),
            "i_lattice_unseen": np.full(k, fill, np.int32), "lattice": np.full((cap, E), fill, np.int16),
            "lattice_mass": np.full(cap, np.nan if fill else 0.0)}


def formula_store(formulas: np.ndarray, formula_off: np.ndarray) -> SimpleNamespace:
    """What `Lattice` reads of a molecule store: its formula offsets and its formulas column as held."""
    return SimpleNamespace(formulas=formulas, formula_off=formula_off, formula_counts=lambda: formulas)


def fill(lat: Lattice, i_mol, i_spec, seeds=None, cap: int | None = None, fill_byte=0):
    """`lat`'s fill of fresh fields (room for every row, or cap): (total, fields)."""
    seeds = pair_seeds(np.asarray(i_mol, np.int64), np.asarray(i_spec, np.int64)) if seeds is None else seeds
    v = lattice_fields(len(i_mol), int(lat.counts(i_mol, i_spec).sum()) if cap is None else cap, fill_byte)
    return lat(i_mol, i_spec, seeds, v), v


def formula(**kw) -> np.ndarray:
    u = np.zeros(E, np.int16)
    for e, n in kw.items():
        u[ELEMENT_INDEX[e]] = n
    return u


def ion(u, charge, delta):
    mu = sum(float(u[e]) * ELEMENT_MASSES[e] for e in range(E))
    return (mu + delta) - charge * ELECTRON


def synthetic(seed: int):
    """A store of a few molecules (formulas: random fragment subformulas, mass order, the molecule's own last) and
    spectra of both polarities and carriers (none, Na-like, a carrier taking two H), whose peaks sit on random
    subformulas' ions, some just inside or outside the window, plus noise."""
    rng = np.random.default_rng(seed)
    tops = [formula(C=9, H=11, N=1, O=3), formula(C=12, H=16, O=5, S=1), formula(C=7, H=6, Cl=1, N=2, O=1),
            formula(C=10, H=14, N=2, O=2, P=1), formula(C=9, H=11, N=1, O=3)]  # the last: an isomer of the first
    forms, off = [], [0]
    for M in tops:
        sub = {tuple(M)}
        while len(sub) < 12:
            sub.add(tuple((rng.random(E) * (M + 1)).astype(np.int16)))
        f = np.array(sorted(sub, key=lambda u: float(np.dot(u, ELEMENT_MASSES))), np.int16)
        f = np.r_[f[[i for i in range(len(f)) if tuple(f[i]) != tuple(M)]], M[None]]
        forms.append(f)
        off.append(off[-1] + len(f))
    store = formula_store(np.concatenate(forms), np.array(off, np.int64))
    na = ELEMENT_MASSES[ELEMENT_INDEX["Na"]]
    specs = [(1, np.nan, 0), (-1, np.nan, 0), (1, na, 0), (1, na - 2 * M_H, -2), (-1, 34.968853, 0)]
    mzs, offs, meta = [], [0], []
    for s in range(10):
        charge, carrier, ch = specs[s % len(specs)]
        M = tops[s % len(tops)]
        pmz = ion(M, charge, charge * M_H if np.isnan(carrier) else carrier)
        peaks = []
        for _ in range(25):
            u = (rng.random(E) * (M + 1)).astype(np.int64)
            k = int(not np.isnan(carrier) and rng.random() < .5)
            x = ion(u, charge, (1.0 if charge > 0 else -1.0) * M_H if k == 0 else carrier)
            w = max(MATCH_PPM * 1e-6 * x, MATCH_ABS)
            peaks.append(x + w * rng.choice([0.0, 0.5, -0.999, 0.999, 1.001, -1.001]))
        peaks += list(rng.uniform(20, pmz, 10))
        mz = np.sort(np.array([p for p in peaks if p > 1.5]))
        mzs.append(mz)
        offs.append(offs[-1] + len(mz))
        meta.append((charge, carrier, ch, pmz + rng.choice([0.0, -30.0])))  # some precursors cut items off
    charge, carrier, ch, pmz = (np.array(x) for x in zip(*meta, strict=True))
    spectra = SimpleNamespace(mz=np.concatenate(mzs), off=np.array(offs, np.int64), charge=charge.astype(np.int64),
                              carrier_mass=carrier.astype(np.float64), carrier_h=ch.astype(np.int64),
                              precursor_mz=pmz.astype(np.float64))
    return store, spectra, len(tops)


def lattice_index_of(u, M) -> int:
    heavy = [e for e in range(E) if e != I_H and M[e] > 0]
    c = 0
    for e in heavy:
        c = c * (M[e] + 1) + int(u[e])
    return c * (int(M[I_H]) + 1) + int(u[I_H])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_lattice_rows_equal_the_brute_force_reference(seed):
    """Every instance's selected rows (compositions, masses, order) and unselected count exactly; its sampled rows
    min(sample, unseen) distinct members of its unselected lattice (all of it when they fit), in (mass, index)
    order with their exact masses: for a sample that is all, most or a sliver of it (the scan, the rejection draw;
    `test_lattice_draws_are_uniform_and_seeded` has the Fisher-Yates one); instances of one formula and of one spectrum repeated (the shared annotation and reach
    paths), in an order that is neither, some precursors cutting the lattice (the per-combination intervals)."""
    store, spectra, n_mol = synthetic(seed)
    rng = np.random.default_rng(seed)
    i_mol = rng.integers(0, n_mol, 40)
    i_spec = rng.integers(0, len(spectra.off) - 1, 40)
    ref = brute_force(store, spectra, i_mol, i_spec)
    assert sum(len(r.rows) for r in ref) > 100
    assert any(len(r.rest) >= max(r.valid / 2, 3) for r in ref)  # the rejection draw at sample 2
    for sample in (2, 16, 10**6):
        lat = Lattice(store, spectra, sample=sample)
        total, v = fill(lat, i_mol, i_spec, cap=int(lat.counts(i_mol, i_spec).sum()) + 5, fill_byte=-7)
        n, rest, unseen = (v[f].astype(np.int64) for f in ("i_lattice", "i_lattice_rest", "i_lattice_unseen"))
        assert total == (n + rest).sum()
        sizes = lat.sizes(i_mol, i_spec)
        for a, b in zip(sizes, (n, rest, unseen), strict=True):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(lat.counts(i_mol, i_spec), n + rest)
        pos = np.r_[0, np.cumsum(n + rest)]
        for t, r in enumerate(ref):
            assert n[t] == len(r.rows) and unseen[t] == len(r.rest) and rest[t] == min(sample, len(r.rest)), t
            sel = slice(pos[t], pos[t] + n[t])
            np.testing.assert_array_equal(v["lattice"][sel], np.array([x[2] for x in r.rows]).reshape(-1, E))
            np.testing.assert_array_equal(v["lattice_mass"][sel], np.array([x[0] for x in r.rows]))
            drawn = v["lattice"][pos[t] + n[t] : pos[t + 1]].astype(np.int64)
            dm = v["lattice_mass"][pos[t] + n[t] : pos[t + 1]]
            M = store.formulas[store.formula_off[i_mol[t] + 1] - 1]
            keys = [lattice_index_of(u, M) for u in drawn]
            assert len(set(keys)) == len(keys) and set(keys) <= set(r.rest), t
            assert [r.rest[k][0] for k in keys] == list(dm) and all(
                (r.rest[k][1] == u).all() for k, u in zip(keys, drawn, strict=True))
            assert list(zip(dm, keys, strict=True)) == sorted(zip(dm, keys, strict=True))
            if sample >= len(r.rest):
                assert set(keys) == set(r.rest)
        assert (v["lattice"][total:] == 0).all() and (v["lattice_mass"][total:] == 0).all(), "the padding zeroed"


def test_lattice_draws_are_uniform_and_seeded():
    """The sampled rows are a uniform draw without replacement (each unselected subformula drawn with probability
    rest / unseen, over many seeds), for a lattice mostly unselected (the rejection draw) and one mostly reached
    (the scan's Fisher-Yates draw); one seed, one draw; `pair_seeds` deterministic."""
    M = formula(C=3, H=6, O=2)
    rng = np.random.default_rng(0)
    lat_all = [formula(C=c, H=h, O=o) for c in range(4) for h in range(7) for o in range(3)]
    sparse = [f for f in lat_all if rng.random() < 0.02 and tuple(f) != tuple(M)]
    dense = [f for f in lat_all if rng.random() < 0.06 and tuple(f) != tuple(M)]
    forms = [np.array(sparse + [M], np.int16), np.array(dense + [M], np.int16)]
    store = formula_store(np.concatenate(forms), np.r_[0, np.cumsum([len(f) for f in forms])])
    spectra = SimpleNamespace(mz=np.array([500.0]), off=np.array([0, 1]), charge=np.array([1]),
                              carrier_mass=np.array([np.nan]), carrier_h=np.array([0]),
                              precursor_mz=np.array([ion(M, 1, M_H)]))
    ref = brute_force(store, spectra, [0, 1], [0, 0])
    assert not ref[0].rows and not ref[1].rows
    assert len(ref[0].rest) >= ref[0].valid / 2 > 0 and 4 < len(ref[1].rest) < ref[1].valid / 2
    lat, draws = Lattice(store, spectra, sample=4), 4000
    seeds = pair_seeds(np.arange(draws, dtype=np.int64), np.full(draws, 7, np.int64))
    assert len(set(seeds.tolist())) == draws and (pair_seeds(np.arange(3), np.zeros(3, np.int64)) == pair_seeds(
        np.arange(3), np.zeros(3, np.int64))).all()
    for m in (0, 1):
        hits = dict.fromkeys(ref[m].rest, 0)
        rows = []
        for k in range(draws):
            _, v = fill(lat, [m], [0], seeds=seeds[k : k + 1])
            keys = [lattice_index_of(u, M) for u in v["lattice"]]
            rows.append(tuple(keys))
            for key in keys:
                hits[key] += 1
        p = 4 / len(ref[m].rest)
        freq = np.array(list(hits.values())) / draws
        assert np.abs(freq - p).max() < 5 * np.sqrt(p * (1 - p) / draws), m
        _, again = fill(lat, [m], [0], seeds=seeds[:1])
        assert tuple(lattice_index_of(u, M) for u in again["lattice"]) == rows[0]
        assert len(set(rows)) > 1


def test_no_lattice_row_is_a_fragment_rows_reach():
    store, spectra, n_mol = synthetic(3)
    i_mol = np.repeat(np.arange(n_mol), len(spectra.off) - 1)
    i_spec = np.tile(np.arange(len(spectra.off) - 1), n_mol)
    _, v = fill(Lattice(store, spectra, SAMPLE), i_mol, i_spec)
    n, rest = v["i_lattice"].astype(np.int64), v["i_lattice_rest"].astype(np.int64)
    pos = np.r_[0, np.cumsum(n + rest)]
    assert rest.sum() > 0
    for t, m in enumerate(i_mol):
        frags = store.formulas[store.formula_off[m] : store.formula_off[m + 1]].astype(np.int64)
        got = v["lattice"][pos[t] : pos[t + 1]].astype(np.int64)
        assert (got <= frags[-1]).all() and (got >= 0).all()
        assert len({tuple(r) for r in got}) == len(got), "a subformula twice in one instance"
        assert not {tuple(r) for r in got} & reach_of(frags), t
        assert (np.diff(v["lattice_mass"][pos[t] : pos[t] + n[t]]) >= 0).all()


def test_lattice_reads_a_compact_stores_narrow_formulas_as_the_full_ones():
    """A compact store holds its formulas as uint8 (`casmi.fragpart`): the lattice of the same values is the same,
    every field byte for byte."""
    store, spectra, _ = synthetic(2)
    assert store.formulas.max() <= 255
    narrow = formula_store(store.formulas.astype(np.uint8), store.formula_off)
    i_mol, i_spec = np.array([0, 1, 2, 4, 3]), np.array([0, 2, 1, 3, 5])
    (n_full, full), (n_narrow, compact) = fill(Lattice(store, spectra, SAMPLE), i_mol, i_spec), \
        fill(Lattice(narrow, spectra, SAMPLE), i_mol, i_spec)
    assert n_full == n_narrow > 0
    for k in full:
        assert np.array_equal(full[k].view(np.uint8), compact[k].view(np.uint8)), k


def test_lattice_capacity_overflow_raises():
    store, spectra, _ = synthetic(0)
    i_mol, i_spec = np.array([0, 1]), np.array([0, 2])
    lat = Lattice(store, spectra, SAMPLE)
    total = lat.counts(i_mol, i_spec).sum()
    assert total > 1
    with pytest.raises(BatchOverflow):
        fill(lat, i_mol, i_spec, cap=int(total) - 1)


def test_lattice_reused_across_calls_equals_fresh():
    """`Lattice` keeps its reach and instance tables across calls: a reused one (its tables grown, its generations
    wrapped) gives every batch what a fresh one gives."""
    store, spectra, _ = synthetic(1)
    batches = [(np.array([0, 1]), np.array([0, 2])), (np.array([4, 2, 3, 0]), np.array([1, 3, 0, 4])),
               (np.array([3, 3, 1]), np.array([2, 5, 1]))]
    lat = Lattice(store, spectra, SAMPLE)
    lat._stamp = lat._sel = np.zeros(1, np.int32)  # every new formula grows them
    for k, b in enumerate(batches * 2):
        if k == 3:
            lat._gen, lat._sgen, size = GEN_MAX - 1, GEN_MAX - 1, lat._stamp.shape[0]  # both wrap in this batch
        (got, gv), (ref, rv) = fill(lat, *b), fill(Lattice(store, spectra, SAMPLE), *b)
        assert got == ref and all(np.array_equal(gv[f], rv[f]) for f in rv)
        assert (lat.counts(*b) == rv["i_lattice"] + rv["i_lattice_rest"]).all()
    assert lat._stamp.shape[0] == size and lat._gen < 1000 and lat._sgen < 1000  # wrapped (no growth reset them)


def test_lattice_fills_the_whole_region_over_a_dirty_buffer():
    """The collator's buffer is uninitialised: `Lattice` writes every count (0 past the instances) and every row and
    mass (0 past the total), so a buffer of garbage reads the same as a fresh one."""
    store, spectra, _ = synthetic(0)
    i_mol, i_spec = np.array([0, 1, 2]), np.array([0, 2, 1])
    lat = Lattice(store, spectra, SAMPLE)
    counts = lat.counts(i_mol, i_spec)
    v = lattice_fields(5, int(counts.sum()) + 7, fill=99)
    v["lattice"][:] = -32768
    total = lat(i_mol, i_spec, pair_seeds(i_mol, i_spec), v)
    n = v["i_lattice"] + v["i_lattice_rest"]
    assert total == counts.sum() and (n[:3] == counts).all() and (n[3:] == 0).all() and (v["i_lattice_unseen"][3:] == 0).all()
    assert (v["lattice"][total:] == 0).all() and (v["lattice_mass"][total:] == 0).all()
    assert np.isfinite(v["lattice_mass"]).all() and (v["lattice"][:total] >= 0).all()


# ------------------------------------------------------------------------------------------------- the heads


def lattice_batch(store, ps, i_mol, i_spec, lattice: int | None = None):
    """A toy `OmniShape` batch with lattice rows (`Lattice` into the collator's buffer, read seeds): its shape and
    torch views."""
    rs = holding_shape(store, ps, i_mol, i_spec)
    lat = Lattice(store, ps, SAMPLE)
    total = int(lat.counts(i_mol, i_spec).sum())
    shape = OmniShape(**dataclasses.asdict(rs), lattice=lattice or -(-(total + 1) // 64) * 64)
    buf = RaggedCollator(store, ps, shape)(i_mol, i_spec)["buf"]
    lat(i_mol, i_spec, pair_seeds(i_mol, i_spec), shape.views(buf.numpy()))
    return shape, buf, total


def run(s: Structure, shape, buf):
    v = shape.views(buf)
    b, x = expand(v, shape)
    batch = {k: t.long() if k in INDEX_FIELDS else t for k, t in (b | x).items()}
    return s(batch, v, shape, structure_index(x) | lattice_index(v, shape)), v


def with_peaks_of(ps: PackedSpectra, dst: int, src: int) -> PackedSpectra:
    """`ps` with spectrum dst's peaks replaced by spectrum src's (dst keeps its own acquisition: CE, library, ...)."""
    lens = np.diff(ps.off)
    lens[dst] = lens[src]
    parts = [(src if i == dst else i) for i in range(len(lens))]
    take = np.concatenate([np.arange(ps.off[i], ps.off[i + 1]) for i in parts])
    return dataclasses.replace(ps, mz=np.asarray(ps.mz)[take], w=np.asarray(ps.w)[take],
                               off=np.r_[0, np.cumsum(lens)].astype(np.int64))


def structure(n_adducts: int, seed: int = 0) -> Structure:
    torch.manual_seed(seed)
    cfg = ForwardConfig(d_model=32, n_layers=1, n_heads=4, d_pair=16, n_adducts=n_adducts)
    s = Structure(cfg, kinetics=True, lattice=True, row_state=True, d_row=24, d_psi=8,
                  adducts=adduct_tables(TOY_ADDUCTS[:n_adducts]))
    for p in s.parameters():  # zero-initialised outputs would hide everything
        p.data.add_(0.1 * torch.randn_like(p))
    return s


def test_structure_table_layout_and_rows_valued_by_c_u_a(toy):  # noqa: F811
    """formulas | lattice rows, finite; a lattice row fills its instance's class block only, padding rows
    are 0; a lattice row's numbers depend on (c, u, a) alone (the same molecule's u in two instances, the same
    values); every head reaches the trunk's gradient."""
    store, ps, _, n_adducts = toy
    s = structure(n_adducts)
    ps = with_peaks_of(ps, 3, 0)  # spectra 0 and 3: one adduct, so one class; the same peaks, other energies
    ce = np.array(ps.ce)
    ce[3] = ce[3] + 15
    ps = dataclasses.replace(ps, ce=ce)
    assert ps.adduct_id[0] == ps.adduct_id[3]
    i_mol, i_spec = np.array([0, 2, 1, 3, 5, 5, 2]), np.array([0, 3, 6, 1, 7, 8, 0])
    shape, buf, total = lattice_batch(store, ps, i_mol, i_spec)
    assert total > 0
    out, v = run(s, shape, buf)
    F, L = shape.formulas, shape.lattice
    assert out.row_terms.shape == (F + L, ROW_TERMS) and out.row_state.shape == (F + L, 24)
    assert lattice_index(v, shape)["lattice_seen"].sum() < lattice_index(v, shape)["lattice_valid"].sum()
    assert out.row_terms.dtype == torch.float32 and torch.isfinite(out.row_terms).all()
    li = lattice_index(v, shape)
    lt = RowTerms.of(out.row_terms[F : F + L])
    blocks = out.row_terms[F : F + L, : len(ADDUCT_CLASSES) * CLASS_OUT].view(L, len(ADDUCT_CLASSES), CLASS_OUT)
    inst = li["lattice_inst"][li["lattice_valid"]]
    cls = s.lattice.adduct_class[v["s_adduct"].long()[v["i_spec"].long()[inst]]]
    real = blocks[li["lattice_valid"]]
    own = torch.zeros_like(real, dtype=torch.bool)
    own[torch.arange(len(cls)), cls] = True
    assert (real[~own] == 0).all()
    assert (real[own] != 0).any()
    assert (out.row_terms[F : F + L][~li["lattice_valid"]] == 0).all()
    assert (lt.barrier[~li["lattice_valid"]] == 0).all()
    # molecule 2 under spectra 3 and 0 (instances 1 and 6): every row of one has the other's numbers
    rows, mol = v["lattice"].long(), li["lattice_mol"]
    key = {}
    for r in torch.nonzero(li["lattice_valid"]).flatten().tolist():
        c = int(s.lattice.adduct_class[int(v["s_adduct"][int(v["i_spec"][int(li["lattice_inst"][r])])])])
        key.setdefault((int(mol[r]), c, tuple(rows[r].tolist())), []).append(r)
    shared = [rs for rs in key.values() if len(rs) > 1]
    assert len(shared) > 10, "molecule 2's rows under spectra 0 and 3"
    for rs in shared:
        for r in rs[1:]:
            torch.testing.assert_close(out.row_terms[F + r], out.row_terms[F + rs[0]], rtol=1e-6, atol=1e-6)  # GEMM rounding by row position
    out.row_terms[F:].square().sum().backward()
    assert s.encoder.mol.atom_emb[0].weight.grad.abs().sum() > 0 and s.lattice.e[0].weight.grad.abs().sum() > 0


def test_lattice_padding_bytes_reach_nothing(toy):  # noqa: F811
    """Whatever a padding lattice row holds (NaN mass, negative counts), S's outputs and every gradient are those of a
    zeroed padding: a product with the valid mask would keep the NaN."""
    store, ps, _, n_adducts = toy
    i_mol, i_spec = np.array([0, 1, 2, 3, 5, 5]), np.array([0, 3, 6, 1, 7, 8])
    shape, buf, total = lattice_batch(store, ps, i_mol, i_spec)
    assert total < shape.lattice
    dirty = buf.clone()
    v = shape.views(dirty.numpy())
    v["lattice"][total:] = -32768
    v["lattice_mass"][total:] = np.nan
    outs, threads = [], torch.get_num_threads()
    torch.set_num_threads(1)  # the CPU backward's threaded reductions are not bitwise reproducible
    try:
        for b in (buf, dirty):
            s = structure(n_adducts)
            out, _ = run(s, shape, b)
            (out.row_terms.square().sum() + out.row_state.float().square().sum()).backward()
            outs.append((out, [p.grad for p in s.parameters()]))
    finally:
        torch.set_num_threads(threads)
    (clean, g0), (out, g1) = outs
    torch.testing.assert_close(out.row_terms, clean.row_terms, rtol=0, atol=0)
    torch.testing.assert_close(out.row_state, clean.row_state, rtol=0, atol=0)
    assert all(a is None and b is None or torch.equal(a, b) for a, b in zip(g0, g1, strict=True))


def test_structure_shapes_are_static_and_padding_inert(toy):  # noqa: F811
    """Two different batches of one shape: the same output shapes; a batch's real rows do not depend on how much
    padding the shape has (a larger lattice capacity, the same rows)."""
    store, ps, _, n_adducts = toy
    s = structure(n_adducts).eval()
    a = (np.array([0, 1, 2, 3, 5, 5]), np.array([0, 3, 6, 1, 7, 8]))
    b = (np.array([5, 3, 1, 0, 2, 2]), np.array([8, 2, 4, 0, 6, 7]))
    lat = Lattice(store, ps, SAMPLE)
    total, tot_b = int(lat.counts(*a).sum()), int(lat.counts(*b).sum())
    assert total != tot_b
    shape, buf, _ = lattice_batch(store, ps, *a, lattice=64 * (1 + max(total, tot_b) // 64))
    with torch.no_grad():
        out, _ = run(s, shape, buf)
        buf2 = RaggedCollator(store, ps, shape)(*b)["buf"]
        v2 = shape.views(buf2.numpy())
        lat(*b, pair_seeds(*b), v2)
        out2, _ = run(s, shape, buf2)
        assert out2.row_terms.shape == out.row_terms.shape and out2.row_state.shape == out.row_state.shape
        big, bbuf, _ = lattice_batch(store, ps, *a, lattice=shape.lattice + 128)
        outb, _ = run(s, big, bbuf)
    F, L = shape.formulas, shape.lattice
    torch.testing.assert_close(outb.row_terms[: F + total], out.row_terms[: F + total], rtol=0, atol=0)
    assert out.row_terms.shape[0] == F + L and outb.row_terms.shape[0] == F + big.lattice
    assert (outb.row_terms[F + total :] == 0).all() and (out.row_terms[F + total :] == 0).all()


def test_fresh_heads_start_uniform():
    """Zero output projections: every kinetic number of a fresh S is 0 (every item uniform)."""
    s = Structure(ForwardConfig(d_model=32, n_layers=1, n_heads=4, d_pair=16, n_adducts=3), kinetics=True,
                  lattice=True, row_state=True, d_row=24, d_psi=8, adducts=adduct_tables(TOY_ADDUCTS))
    outs = s.output_layers
    assert len(outs) == 3 and all((m.weight == 0).all() and (m.bias == 0).all() for m in outs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_structure_replays_in_a_cuda_graph(toy):  # noqa: F811
    """S with lattice rows, captured once in a CUDA graph and replayed on a second batch of the same shape: the
    replay equals eager on that batch (static shapes, no host sync in the forward)."""
    store, ps, _, n_adducts = toy
    s = structure(n_adducts).cuda().eval()
    a = (np.array([0, 1, 2, 3, 5, 5]), np.array([0, 3, 6, 1, 7, 8]))
    b = (np.array([5, 3, 1, 0, 2, 2]), np.array([8, 2, 4, 0, 6, 7]))
    lat = Lattice(store, ps, SAMPLE)
    shape, buf, _ = lattice_batch(store, ps, *a, lattice=64 * (1 + max(lat.counts(*a).sum(), lat.counts(*b).sum()) // 64 + 1))
    rc = RaggedCollator(store, ps, shape)
    buf2 = rc(*b)["buf"]
    v2 = shape.views(buf2.numpy())
    lat(*b, pair_seeds(*b), v2)
    static = buf.cuda()
    with torch.no_grad():
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            run(s, shape, static)  # warm-up
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            captured, _ = run(s, shape, static)
        static.copy_(buf2.cuda())
        g.replay()
        ref, _ = run(s, shape, buf2.cuda())
    torch.testing.assert_close(captured.row_terms, ref.row_terms, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(captured.row_state.float(), ref.row_state.float(), rtol=1e-5, atol=1e-5)
