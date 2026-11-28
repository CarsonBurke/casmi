"""The fragment-kinetics loader (`casmi.e2s.kpack`) and its device side (`casmi.e2s.gpumatch`) against
`casmi.forward.data.Collator`: the same padded layout field for field, the same item validity, the same match
set and the same likelihood from a forward model; edges counted per instance and batches packed under every
capacity. Also checks that fp16 serving agrees with float32 and that the compiled, CUDA-graphed step equals
the eager one."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from test_forward import _shape, setup  # noqa: F401  (module fixture)

from casmi.e2s import kpack
from casmi.e2s.gpumatch import (
    MATCHED,
    EdgeCount,
    RaggedModel,
    _search,
    _windows,
    count_edges,
    count_rows,
    expand,
    match,
    peak_edges,
)
from casmi.e2s.kpack import (
    COSTS,
    Costs,
    CountCollator,
    CountShape,
    PackedSpectra,
    PackedStore,
    RaggedCollator,
    RaggedShape,
    Records,
    _grow_npy,
    append_records,
    append_store,
    copy_runs,
    first_fit,
    first_unique,
    instances,
    pack_instances,
    pack_store,
    permute_store,
    ranges,
    runs,
    same_graphs,
    size_class,
    source_rows,
    within,
)
from casmi.forward.data import (
    MATCH_ABS,
    MATCH_PPM,
    N_PEAK_FEATURES,
    BatchOverflow,
    BatchShape,
    Collator,
    MoleculeSource,
    item_costs,
)
from casmi.forward.model import ForwardConfig, ForwardModel
from casmi.forward.resident import ResidentCollator
from casmi.forward.resident_serve import _graph_page, resident_batches
from casmi.molstore import MolStore

ORDER = (2, 0, 1, 0, 2, 1)  # each molecule twice and shuffled: a packed store is any list of records


@pytest.fixture(scope="module")
def packed(setup, tmp_path_factory):  # noqa: F811
    store, spectra = setup
    out = tmp_path_factory.mktemp("packed")
    pack_store([(store, i) for i in ORDER], out)
    return PackedStore(out), spectra


def batches(packed):
    store, spectra = packed
    n = len(spectra.adduct_id)
    return [
        [(i, [3 * (i % 3), 3 * (i % 3) + 1, 3 * (i % 3) + 2]) for i in range(len(store))],
        [(1, [3, 5]), (4, [6]), (3, [0, 1, 2, 4])],  # spectra of another molecule (a swap) are allowed
        [(5, list(range(n)))],
    ]


def ragged_of(bs: BatchShape, store, ps: PackedSpectra, items) -> RaggedShape:
    """The `RaggedShape` whose device layout is `bs`, with room for `items`' distinct molecules and spectra."""
    mols = np.unique([m for m, _ in items])
    specs = np.unique([s for _, sp in items for s in sp])
    atoms = store.atom_off[mols + 1] - store.atom_off[mols]
    return RaggedShape(rows=bs.rows, row_len=bs.row_len, chunks=bs.chunks, chunk_len=bs.chunk_len, mols=bs.mols,
                       atoms=bs.tokens, bonds=bs.bonds, formulas=bs.formulas, frags=bs.slots, codes=int((atoms ** 2).sum()) + 8,
                       uspectra=len(specs) + 2, upeaks=int((ps.off[specs + 1] - ps.off[specs]).sum()) + 8,
                       spectra=bs.spectra, item_rows=bs.item_rows, pairs=bs.pairs, peaks=bs.peaks, edges=bs.edges,
                       peak_feats=bs.peak_feats)


def collate_both(packed, items, slack=3, device="cpu"):
    """Collator's batch (views) and the ragged path's expanded batch, matched, with the shapes and counts. Items
    go in by decreasing size, where Collator's first-fit-decreasing token rows and the ragged path's first-fit in
    arrival order (what its packer can admit by) are one placement."""
    store, spectra = packed
    items = sorted(items, key=lambda it: -int(store.atom_off[it[0] + 1] - store.atom_off[it[0]]))
    bs = _shape(store, spectra, items, slack=slack)
    ref = Collator(spectra, bs, max_peaks=64)([(MoleculeSource(store, m), s) for m, s in items])
    ps = PackedSpectra.build(spectra, max_peaks=64, power=0.5)
    rs = ragged_of(bs, store, ps, items)
    new = RaggedCollator(store, ps, rs)(*instances(items))
    v = rs.views(new["buf"].to(device))
    model = RaggedModel(torch.nn.Identity(), rs)
    b, info = model.expanded(v)
    return bs, rs, bs.views(ref["buf"]), ref["n_spectra"], new, b, info


def test_size_class_is_the_least_class_at_or_above():
    """`size_class(x, bits)`: x itself where it has at most `bits` significant binary digits, else the least such
    number above it (from 2**bits up, classes 1 / 2**bits to 2 / 2**bits apart); arrays elementwise, exact past float precision (bit lengths above 53)."""
    x = np.arange(1, 1 << 14)
    for bits in (1, 2, 3, 4):
        shift = [max(int(v).bit_length() - bits, 0) for v in range(1, 1 << 15)]
        classes = np.array([v for v, k in zip(range(1, 1 << 15), shift, strict=True) if (v >> k) << k == v])
        got = size_class(x, bits)
        np.testing.assert_array_equal(got, classes[np.searchsorted(classes, x)])
        assert all(size_class(int(v), bits) == int(c) for v, c in zip(x[::97], got[::97], strict=True))
        wide = np.unique(got[x >= 2**bits])  # below 2**bits every integer is a class
        assert (wide[1:] / wide[:-1]).max() <= 1 + 1 / 2 ** (bits - 1)
    assert size_class(3_000_065, 4) == 3_145_728 and size_class(2**62 + 1, 3) == 2**62 + 2**60
    assert size_class(0, 3) == 0


def test_ranges_runs_and_first_unique():
    off = np.array([0, 3, 3, 7, 9])
    idx, lens = ranges(off, np.array([2, 0, 1, 3]))
    np.testing.assert_array_equal(idx, [3, 4, 5, 6, 0, 1, 2, 7, 8])
    np.testing.assert_array_equal(lens, [4, 3, 0, 2])
    np.testing.assert_array_equal(within(np.array([2, 0, 3])), [0, 1, 0, 1, 2])
    rs = runs(np.array([0, 3, 3, 9, 2]), np.array([3, 0, 4, 1, 1]))
    assert rs == [(0, 7), (9, 10), (2, 3)]  # [0,3) [3,3) [3,7) merge; the rest do not
    src = np.arange(20)
    dst = np.zeros(10, np.int64)
    assert copy_runs(dst, src, rs) == 9
    np.testing.assert_array_equal(dst[:9], [0, 1, 2, 3, 4, 5, 6, 9, 2])
    u, inv = first_unique(np.array([7, 3, 7, 1, 3]))
    np.testing.assert_array_equal(u, [7, 3, 1])
    np.testing.assert_array_equal(inv, [0, 1, 0, 2, 1])


def test_packed_store_sorts_formulas_and_keeps_fragments(setup, packed):  # noqa: F811
    store, _ = setup
    p, _ = packed
    for i, src in enumerate(ORDER):
        fv, fm = p.formula_table(i)
        assert (np.diff(fm) >= 0).all()
        sv, sm = store.formula_table(src)
        # Every fragment keeps its formula (vector) through the remap.
        np.testing.assert_array_equal(fv[p.fragments(i)[4]], sv[store.fragments(src)[4]])
        np.testing.assert_array_equal(np.sort(fm), np.sort(sm))
        np.testing.assert_array_equal(p.atoms(i), store.atoms(src))
        n = p.atom_off[i + 1] - p.atom_off[i]
        assert len(p.code[p.code_off[i] : p.code_off[i + 1]]) == n * n


def test_source_rows_finds_each_records_own_row(setup, packed, tmp_path):  # noqa: F811
    """Each packed molecule's source rows are its own and those of equal graph arrays (a repeat of a SMILES made
    into a second row here), nothing else; and only among the first `n_source` rows."""
    store, _ = setup
    p, _ = packed
    twice = tmp_path / "twice"
    pack_store([(store, i) for i in (*range(len(store)), 0)], twice)  # row len(store) repeats row 0's arrays
    source = MolStore(twice)
    off, rows = source_rows(p, source, len(source))
    for i, src in enumerate(ORDER):
        expect = [src, len(store)] if src == 0 else [src]
        assert rows[off[i] : off[i + 1]].tolist() == expect
    off, rows = source_rows(p, source, len(store))
    assert np.array_equal(rows, np.asarray(ORDER)) and np.array_equal(np.diff(off), np.ones(len(ORDER)))
    a, b = np.arange(len(store)), np.roll(np.arange(len(store)), 1)
    assert same_graphs(store, a, source, a).all() and not same_graphs(store, a, source, b).any()


def test_pack_store_chunks_and_sources_agree(setup, tmp_path):  # noqa: F811
    """Chunked, from two source stores interleaved: the same store as one chunk from one source."""
    store, _ = setup
    other = MolStore(Path(store._mapped["status"].filename).parent)  # the same records, another source
    refs = [(store if k % 2 else other, i) for k, i in enumerate(ORDER)]
    pack_store(refs, tmp_path / "a", chunk=4)
    pack_store([(store, i) for i in ORDER], tmp_path / "b", chunk=100)
    a, b = PackedStore(tmp_path / "a"), PackedStore(tmp_path / "b")
    for name in ("status", "atom_feat", "bonds", "formulas", "formula_mass", "frag_lo", "frag_formula", "frag_cut_bonds",
                 "code", "code_off", "frag_off"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)


def test_expand_equals_collator(packed):
    """Without repeated molecules the device layout is `Collator`'s, field for field, but for the order of an
    instance's pairs: the same (row, fragment) pairs, sorted by row, so `pair_row` is nondecreasing."""
    for items in batches(packed):
        bs, _, a, n, new, b, _ = collate_both(packed, items)
        assert n == new["n_spectra"]
        for name in bs.fields():
            if name not in (*MATCHED, "pair_row", "pair_frag"):
                torch.testing.assert_close(b[name], a[name], rtol=0, atol=0, equal_nan=True, msg=name)
        assert (b["pair_row"].diff() >= 0).all()
        pairs = lambda v: sorted(zip(v["pair_row"].tolist(), v["pair_frag"].tolist(), strict=True))  # noqa: E731
        assert pairs(b) == pairs(a)


def edge_set(v):
    real = v["e_peak"] != v["peak_spec"].shape[0] - 1
    rows = zip(v["e_peak"][real].tolist(), v["e_item"][real].tolist(), v["e_dmz"][real].tolist(),
               v["e_mz"][real].tolist(), strict=True)
    return sorted(rows)


def test_device_matching_equals_collator(packed):
    for items in batches(packed):
        bs, _, a, _, _, b, info = collate_both(packed, items)
        assert info["edge_overflow"].item() == 0 and info["hit_overflow"].item() == 0
        torch.testing.assert_close(b["item_valid"], a["item_valid"], rtol=0, atol=0)
        assert edge_set(b) == edge_set(a)
        assert info["edges"].item() == len(edge_set(a)) > 0
        # Padding edges point at the dummy peak and row, as `Collator` pads them.
        pad = b["e_peak"] == bs.peaks - 1
        assert (b["e_item"][pad] == (bs.item_rows - 1) * 42).all() and (b["e_mz"][pad] == 100.0).all()


def test_native_order_matches_unsorted_collator(setup, tmp_path):  # noqa: F811
    source, spectra = setup
    pack_store([(source, i) for i in ORDER], tmp_path, sort_formulas=False)
    store = PackedStore(tmp_path, sort_formulas=False)
    items = [(1, [3, 5]), (4, [6]), (3, [0, 1, 2, 4])]
    shape = _shape(store, spectra, items, slack=3)
    exact = Collator(spectra, shape, max_peaks=64)([(MoleculeSource(store, m), s) for m, s in items])
    packed_spectra = PackedSpectra.build(spectra, max_peaks=64)
    ragged = ragged_of(shape, store, packed_spectra, items)
    packed = RaggedCollator(store, packed_spectra, ragged, native_placement=True)(*instances(items))
    rebuilt, info = RaggedModel(torch.nn.Identity(), ragged, hits=16, native_order=True).expanded(ragged.views(packed["buf"]))
    assert info["edge_overflow"].item() == 0 and info["hit_overflow"].item() == 0
    assert exact["n_spectra"] == packed["n_spectra"]
    for name, expected in shape.views(exact["buf"]).items():
        tolerance = 1e-7 if expected.is_floating_point() else 0.0
        torch.testing.assert_close(rebuilt[name], expected, rtol=0, atol=tolerance, equal_nan=True, msg=name)


@pytest.mark.gpu  # torch.compile initialises CUDA, which a CPU run inside mlq refuses
def test_resident_gather_preserves_native_repeated_molecule_slots(setup, tmp_path):  # noqa: F811
    source, spectra = setup
    pack_store([(source, i) for i in ORDER], tmp_path, sort_formulas=False)
    store = PackedStore(tmp_path, sort_formulas=False)
    items = [(1, [3, 5]), (4, [6]), (1, [0, 1, 2, 4])]
    shape = _shape(store, spectra, items, slack=3)
    exact = Collator(spectra, shape, max_peaks=64)([(MoleculeSource(store, m), s) for m, s in items])
    resident = ResidentCollator(store, PackedSpectra.build(spectra, max_peaks=64), shape, "cpu",
                                window_capacity=4 * shape.edges)
    plan, scans = resident.descriptor(items)
    fields, overflow = torch.compile(resident.expand, backend="aot_eager", fullgraph=True)(torch.from_numpy(plan))
    wire = resident.flatten(fields)
    assert not overflow.any()
    assert exact["n_spectra"] == scans
    for name, expected in shape.views(exact["buf"]).items():
        tolerance = 1e-7 if expected.is_floating_point() else 0.0
        torch.testing.assert_close(shape.views(wire)[name], expected, rtol=0, atol=tolerance, equal_nan=True, msg=name)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.slow(reason="cold Inductor collation compile")]),
])
def test_live_resident_pages_reuse_scans_and_preserve_native_batch_order(setup, device, monkeypatch):  # noqa: F811
    store, spectra = setup
    if device == "cpu":
        monkeypatch.setattr("casmi.forward.resident_serve.compiled", lambda fn, **kwargs: fn)
    items = [(1, [3, 5]), (0, [5, 6]), (1, [6, 3])]
    shape = replace(_shape(store, spectra, items, slack=3), mols=1, peak_feats=N_PEAK_FEATURES)
    costs = item_costs(store, np.diff(spectra.peak_off), items, 64)
    graph = _graph_page(store, np.array([1]), 1, 1 << 20)
    page_bytes = sum(a.nbytes for a in vars(graph).values())
    owners = [2, 1, 4]
    units = [(owner, mol, scans) for owner, (mol, scans) in zip(owners, items, strict=True)]
    cpu = Collator(spectra, shape, max_peaks=64)
    expected_batches = [cpu([(MoleculeSource(store, mol), scans)]) for mol, scans in items]
    accessed = []
    peaks = spectra.peaks

    def read_peaks(row):
        accessed.append(row)
        return peaks(row)

    monkeypatch.setattr(spectra, "peaks", read_peaks)
    actual = resident_batches(store, spectra, shape, units, costs, device, max_peaks=64, intensity_power=0.5,
                              workers=1, max_record_bytes=page_bytes)
    for (_, scans), owner, exact, batch in zip(items, owners, expected_batches, actual, strict=True):
        assert batch["n_spectra"] == exact["n_spectra"]
        assert batch["owner"].tolist() == [owner] * len(scans)
        for name, expected in shape.views(exact["buf"]).items():
            tolerance = 1e-7 if expected.is_floating_point() else 0.0
            torch.testing.assert_close(batch["views"][name].cpu(), expected, rtol=0, atol=tolerance,
                                       equal_nan=True, msg=name)
    assert accessed == [3, 5, 6]


def test_packed_match_includes_wide_windows_and_checks_raw_capacity():
    from casmi.e2s.gpumatch import columns, item_mz, match
    from scripts.bench.refit_forward_resident_profile import _raw_windows

    mass = torch.tensor([100.] * 7 + [0.], dtype=torch.float64)
    charge = torch.tensor([1, 0])
    carrier = torch.tensor([float("nan"), 0.], dtype=torch.float64)
    peak = item_mz(mass[0], charge[0], carrier[0], 0, 0, torch.tensor(0))
    values = {
        "spec_valid": torch.tensor([True, False]), "row_spec": torch.tensor([0] * 7 + [1]),
        "row_mass": mass, "row_h": torch.tensor([4] * 8), "row_o": torch.tensor([2] * 8),
        "spec_charge": charge, "spec_carrier_mass": carrier, "spec_carrier_h": torch.tensor([0, 0]),
        "spec_pmz": torch.tensor([200., 0.], dtype=torch.float64),
        "row_order": torch.arange(8), "peak_spec": torch.tensor([0, 1]),
        "peak_mz": torch.stack((peak, torch.zeros_like(peak))),
    }
    _, dense_limit = match(values, 64, hits=4)
    dense, reference = match(values, 64, hits=16)
    raw, widest, wide, _ = _raw_windows(np.array([0]), np.array([0]), mass[:-1].numpy(), np.array([0, 7]),
                                        peak.reshape(1).numpy(), np.array([0, 1]), charge.numpy(), carrier.numpy(),
                                        *(x.numpy() for x in columns("cpu")))
    assert widest == 7 and wide == dense_limit["hit_overflow"].item() > 0
    packed, status = match(values, 64, window_capacity=raw)
    assert {key: value.item() for key, value in status.items()} == {key: value.item() for key, value in reference.items()}
    for key in dense:
        torch.testing.assert_close(packed[key], dense[key], rtol=0, atol=0)
    _, rejected = match(values, 64, window_capacity=raw - 1)
    assert rejected["hit_overflow"].item() == 1


def test_count_edges_per_instance(packed):
    for items in batches(packed):
        _, rs, a, n, new, _, _ = collate_both(packed, items)
        counts, widest, trimmed = count_edges(rs.views(new["buf"]), rs)
        real = a["e_peak"] != a["peak_spec"].shape[0] - 1
        ref = torch.bincount(a["peak_spec"][a["e_peak"][real].long()].long(), minlength=rs.spectra)
        torch.testing.assert_close(counts, ref, rtol=0, atol=0)
        assert 0 < widest.item() <= 16 and trimmed.item() == 0



def test_count_batch_matches_the_ragged_batch(packed):
    """A `CountShape` batch of the same instances: `count_rows` gives `expand`'s matching fields bitwise (what the
    isotope and lattice rows read too), so the same counts, from a fraction of the bytes."""
    store, _ = packed
    for items in batches(packed):
        _, rs, *_, new, _, _ = collate_both(packed, items)
        cs = CountShape(rs)
        ps = PackedSpectra.build(packed[1], max_peaks=64, power=0.5)
        buf = CountCollator(store, ps, cs)(*instances(sorted(items, key=lambda it: -int(store.atom_off[it[0] + 1]
                                                                                     - store.atom_off[it[0]]))))["buf"]
        b, x = expand(rs.views(new["buf"]), rs)
        got = count_rows(cs.views(buf), cs)
        assert set(got) <= set(b | x)
        for k, t in got.items():
            torch.testing.assert_close(t, (b | x)[k], rtol=0, atol=0, equal_nan=True, msg=k)
        for c, r in zip(count_edges(cs.views(buf), cs), count_edges(rs.views(new["buf"]), rs), strict=True):
            torch.testing.assert_close(c, r, rtol=0, atol=0)
        assert cs.layout()[1] < rs.layout()[1] / 2


def test_a_gathered_store_collates_as_its_packed_store(setup, packed):  # noqa: F811
    """`GatheredStore`: a table's records read from the molecule cache a batch at a time (`gather_into`) collate the
    ragged batch and the count batch byte for byte as `pack_store`'s copy of the same refs does, and price the same
    costs: its offsets and status are the packed store's."""
    source, spectra = setup
    store, _ = packed
    gathered = kpack.GatheredStore(source, np.array(ORDER))
    for g in (*(g for g in kpack.GROUPS if g is not None), kpack.CODE_GROUP):
        np.testing.assert_array_equal(getattr(gathered, g), getattr(store, g), err_msg=g)
    np.testing.assert_array_equal(gathered.status, store.status)
    ps = PackedSpectra.build(spectra, max_peaks=64, power=0.5)
    for items in batches(packed):
        _, rs, *_ = collate_both(packed, items)
        items = sorted(items, key=lambda it: -int(store.atom_off[it[0] + 1] - store.atom_off[it[0]]))
        i_mol, i_spec = instances(items)
        # Into zeroed buffers, as `BatchRing`'s slots are: past their counts the columns are left as they were.
        zeros = lambda c: np.zeros(c.nbytes, np.uint8)  # noqa: E731
        want = RaggedCollator(store, ps, rs)
        got = RaggedCollator(gathered, ps, rs)
        assert got(i_mol, i_spec, zeros(got))["buf"].numpy().tobytes() == \
            want(i_mol, i_spec, zeros(want))["buf"].numpy().tobytes()
        cs = CountShape(rs)
        want = CountCollator(store, ps, cs)
        want = want(i_mol, i_spec, zeros(want))["buf"].numpy().tobytes()
        counted = CountCollator(gathered, ps, cs)
        for _ in range(2):  # the second batch into the same scratch room
            assert counted(i_mol, i_spec, zeros(counted))["buf"].numpy().tobytes() == want
        a, b = Costs.of(store, ps, i_mol, i_spec), Costs.of(gathered, ps, i_mol, i_spec)
        for k in ("mol", "spec", "inst"):
            np.testing.assert_array_equal(getattr(a, k), getattr(b, k))


def test_peak_edges_is_exact_inside_the_search_widening(packed):
    """Peaks moved to just outside a row's exact window, within `_search`'s 1e-6 Da widening of it (half below, half
    above): the prefix count less its trimmed ends is `match`'s count at an unbounded window cap, peak by peak."""
    for items in batches(packed):
        _, rs, *_, new, _, _ = collate_both(packed, items)
        b, x = expand(rs.views(new["buf"]), rs)
        bx = b | x
        valid, at, *_ = _search(bx, MATCH_PPM, MATCH_ABS)
        m = at(torch.arange(len(valid))[:, None], torch.arange(valid.shape[1])[None, :])
        rs_row, ps = bx["row_spec"].long(), bx["peak_spec"].long()
        mz = bx["peak_mz"].clone()
        moved = 0
        for q in range(len(mz)):
            cand = m[(rs_row == ps[q])[:, None] & valid]
            if not len(cand):
                continue
            t = cand[torch.argmin((cand - mz[q]).abs())]
            sign = 1.0 if q % 2 else -1.0  # the row sits above the window, or below it
            w = max(MATCH_PPM * 1e-6 * float(t), MATCH_ABS)
            for _ in range(3):  # w depends on the peak's m/z
                mz[q] = t + sign * (w + 4e-7)
                w = max(MATCH_PPM * 1e-6 * float(mz[q]), MATCH_ABS)
            moved += 1
        assert moved > 0
        bx = bx | {"peak_mz": mz}
        per_peak, widest, trimmed = peak_edges(bx)
        hits = int(_windows(bx, 1, MATCH_PPM, MATCH_ABS)[5].max())
        *_, ok, count, real = _windows(bx, hits, MATCH_PPM, MATCH_ABS)
        torch.testing.assert_close(per_peak, ok.sum((1, 2)), rtol=0, atol=0)
        assert trimmed.item() == 0 and widest.item() == (count * real[:, None]).max().item()
        valid, _, lo, hi, *_ = _search(bx, MATCH_PPM, MATCH_ABS)
        prefix = torch.nn.functional.pad(torch.cumsum(valid.T.long(), 1), (1, 0))
        widened = ((prefix.gather(1, hi) - prefix.gather(1, lo)) * real).sum()
        assert widened.item() > per_peak.sum().item()  # the moved rows were in the widening, and trimmed


@pytest.mark.gpu
def test_graphed_edge_count_equals_eager(packed):
    """`EdgeCount` (compiled, one CUDA graph) gives `count_edges`' eager counts on different batches through one
    graph, and accumulates the widest window."""
    store, spectra = packed
    ps = PackedSpectra.build(spectra, max_peaks=64, power=0.5)
    _, rs, *_ = collate_both(packed, batches(packed)[2])
    counter = EdgeCount(rs, torch.device("cuda"))
    collate = RaggedCollator(store, ps, rs)
    widest = 0
    for items in (batches(packed)[2], [(1, [3, 5]), (4, [6]), (1, [0])], batches(packed)[2], [(5, [0, 1])]):
        buf = collate(*instances(items))["buf"]
        got = counter(buf.cuda()).clone()
        ref, w, trimmed = count_edges(rs.views(buf.cuda()), rs)
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
        assert trimmed.item() == 0
        widest = max(widest, w.item())
    assert counter.graph is not None and counter.widest_max.item() == widest and counter.trimmed_total.item() == 0
    # The count's own batch, through its own graph: the same counts.
    cs = CountShape(rs)
    compact, collate_c = EdgeCount(cs, torch.device("cuda")), CountCollator(store, ps, cs)
    for items in (batches(packed)[2], [(1, [3, 5]), (4, [6]), (1, [0])], batches(packed)[2], [(5, [0, 1])]):
        ref = counter(collate(*instances(items))["buf"].cuda()).clone()
        torch.testing.assert_close(compact(collate_c(*instances(items))["buf"].cuda()).clone(), ref, rtol=0, atol=0)
    assert compact.graph is not None and compact.trimmed_total.item() == 0


def test_wider_match_windows_match_the_same_edges_in_the_same_order(packed):
    """`RaggedModel` rounds its window rows up to a size class (a graph constant shared across datasets): rows past
    a window's end match nothing, so every field, padding and order included, is the narrower windows' own."""
    for items in batches(packed):
        _, rs, _, _, new, _, _ = collate_both(packed, items)
        assert [RaggedModel(torch.nn.Identity(), rs, h).hits for h in (4, 8, 13, 20)] == [4, 8, 16, 24]
        b, x = expand(rs.views(new["buf"]), rs)
        narrow, wide = match(b | x, rs.edges, 4), match(b | x, rs.edges, 11)
        assert narrow[1]["hit_overflow"].item() == 0 and narrow[1]["edges"].item() > 0
        for k, t in narrow[0].items():
            torch.testing.assert_close(wide[0][k], t, rtol=0, atol=0, msg=k)
        assert all(wide[1][k].item() == t.item() for k, t in narrow[1].items())


def test_canonical_shapes_are_size_classes_at_or_above_the_fitted():
    """`canonical`: each snapped capacity (and the units) the least size class at or above the fitted, a multiple of
    64; what it does not snap kept; a canonical shape its own canonical shape."""
    from dataclasses import fields, replace

    from casmi.e2s.kpack import READ_SNAPPED, SIZE_BITS, canonical
    from casmi.e2s.ktrain import KShape

    rng = np.random.default_rng(0)
    for _ in range(50):
        caps = {f.name: int(rng.integers(1, 3_000_000)) for f in fields(RaggedShape) if f.type in ("int", int)}
        sh = KShape(**caps | {"units": int(rng.integers(1, 200))})
        for dims in ((), READ_SNAPPED):
            got = canonical(sh, dims) if dims else canonical(sh)
            snapped = dims or ("mols", "bonds", "formulas", "uspectra", "upeaks", "spectra", "item_rows", "peaks", "edges")
            assert got.units == size_class(sh.units, SIZE_BITS["units"])
            for f in fields(sh):
                x, y = getattr(sh, f.name), getattr(got, f.name)
                if f.name in snapped:
                    assert y >= x and y % 64 == 0 and y == -(-size_class(x, SIZE_BITS[f.name]) // 64) * 64, f.name
                elif f.name != "units":
                    assert y == x, f.name
            assert canonical(got, dims or snapped) == got
    assert canonical(replace(KShape(**dict.fromkeys(caps, 64)), units=0)).units == 0


def test_edge_overflow_is_counted(packed):
    items = batches(packed)[0]
    _, rs, a, _, new, _, _ = collate_both(packed, items)
    full = len(edge_set(a))
    small = RaggedShape(**vars(rs) | {"edges": full - 5})
    b, x = expand(small.views(new["buf"]), small)
    _, info = match(b | x, small.edges)
    assert info["edge_overflow"].item() == 5 and info["edges"].item() == full


def model_and_cfg(spectra, device="cpu"):
    torch.manual_seed(0)
    cfg = ForwardConfig(d_model=64, n_layers=2, n_heads=4, d_pair=32, n_adducts=len(spectra.adducts))
    return ForwardModel(cfg).to(device).eval()


def test_same_likelihood_with_repeated_molecules(packed):
    """A molecule repeated across items is shipped and encoded once; each instance's likelihood is the one
    `Collator` gives the duplicated items."""
    store, spectra = packed
    model = model_and_cfg(spectra)
    repeated = [(2, [0, 1]), (3, [4]), (2, [2, 3]), (5, [7]), (3, [4, 8])]
    for items in [*batches(packed), repeated]:
        bs, rs, a, n, new, _, _ = collate_both(packed, items)
        with torch.no_grad():
            la = model({k: a[k] for k in bs.fields()})["spec_ll"][:n]
            lb = RaggedModel(model, rs)(rs.views(new["buf"]))["spec_ll"][:n]
        torch.testing.assert_close(lb, la, rtol=1e-5, atol=1e-5)
    _, rs, *_ = collate_both(packed, repeated)
    v = rs.views(RaggedCollator(store, PackedSpectra.build(spectra, max_peaks=64), rs)(*instances(repeated))["buf"])
    assert v["n"].tolist() == [3, 8]  # three distinct molecules, eight instances


def test_pack_instances_respects_every_capacity_and_shares():
    # Three molecules, two spectra; mol costs (mols, tokens, frags, bonds, formulas, codes).
    mol = np.array([[1, 5, 10, 4, 3, 16], [1, 3, 6, 2, 2, 4], [1, 9, 20, 8, 5, 64]])
    spec = np.array([[1, 7], [1, 4]])
    i_mol = np.array([0, 0, 1, 2, 2, 1])
    i_spec = np.array([0, 1, 0, 0, 1, 1])
    inst = np.stack([np.ones(6, np.int64), mol[i_mol, 4], mol[i_mol, 2], spec[i_spec, 1], np.array([3, 2, 1, 5, 4, 2])], 1)
    costs = Costs(i_mol, i_spec, mol, spec, inst)
    limits = np.full(len(COSTS), 10**9)
    limits[COSTS.index("frags")] = 30  # molecules 0 and 2 (10 + 20) fit together, not with 1
    ends, totals = costs.pack(limits)
    assert ends.tolist() == [3, 6]  # [m0 s0, m0 s1, m1 s0] then [m2 s0, m2 s1, m1 s1]
    # The molecule shared by two instances of a batch counts once; so does a spectrum.
    assert totals[0, COSTS.index("frags")] == 16 and totals[1, COSTS.index("frags")] == 26
    assert totals[0, COSTS.index("uspectra")] == 2 and totals[0, COSTS.index("pairs")] == 26
    assert totals[1, COSTS.index("edges")] == 11
    limits[COSTS.index("edges")] = 4  # instance 3 alone has 5 edges
    with pytest.raises(BatchOverflow):
        pack_instances(costs, RaggedShape(rows=10**6, row_len=1, chunks=10**6, chunk_len=1, mols=10**6, atoms=10**6,
                                          bonds=10**6, formulas=10**6, frags=10**6, codes=10**6, uspectra=10**6,
                                          upeaks=10**6, spectra=10**6, item_rows=10**6, pairs=10**6, peaks=10**6, edges=4))


def test_packed_batches_place_in_token_rows():
    # Isomers of 86 tokens fit two to a 256-token row, wasting 84 a row: a total-token bound alone would admit
    # 11 to 5 rows (946 <= 1024 tokens) where only 10 place. The packer places them as the collator does.
    n = 40
    atoms = np.full(n, 85)
    mol = np.stack([np.ones(n, np.int64), atoms + 1, np.full(n, 10), np.full(n, 90), np.full(n, 5), atoms**2], 1)
    inst = np.stack([np.ones(n, np.int64), mol[:, 4], mol[:, 2], np.full(n, 20), np.full(n, 3)], 1)
    costs = Costs(np.arange(n), np.zeros(n, np.int64), mol, np.array([[1, 20]]), inst)
    big = 10**6
    shape = RaggedShape(rows=5, row_len=256, chunks=big, chunk_len=64, mols=big, atoms=1280, bonds=big, formulas=big,
                        frags=big, codes=big, uspectra=big, upeaks=big, spectra=big, item_rows=big, pairs=big, peaks=big,
                        edges=big)
    ends = pack_instances(costs, shape)
    assert np.diff(np.r_[0, ends]).tolist() == [10, 10, 10, 10]
    for a, e in zip(np.r_[0, ends[:-1]], ends, strict=True):
        row, _ = first_fit(atoms[a:e] + 1, 256, 5)
        assert (row >= 0).all()
    too_long = Costs(np.zeros(1, np.int64), np.zeros(1, np.int64), mol[:1] * [1, 4, 1, 1, 1, 1], np.array([[1, 20]]), inst[:1])
    with pytest.raises(BatchOverflow, match="tokens"):  # 344 tokens: no row holds it
        pack_instances(too_long, shape)
    empty = Costs(np.zeros(0, np.int64), np.zeros(0, np.int64), mol[:0], np.zeros((0, 2), np.int64), inst[:0])
    got_ends, got_totals = empty.pack(shape.limits(), shape.rows, shape.row_len)
    assert got_ends.shape == (0,) and got_totals.shape == (0, len(COSTS))


def test_spectra_left_out_of_a_build_are_refused(packed):
    store, spectra = packed
    ps = PackedSpectra.build(spectra, ids=np.array([0, 1]), max_peaks=64)
    Costs.of(store, ps, np.array([0, 0]), np.array([0, 1]))
    with pytest.raises(ValueError, match="did not keep"):
        Costs.of(store, ps, np.array([0]), np.array([2]))


def test_fit_and_pack_on_real_instances(packed):
    """A fitted shape packs instances (edges counted) into batches that collate without overflow, in order."""
    store, spectra = packed
    ps = PackedSpectra.build(spectra, max_peaks=64)
    items = [it for b in batches(packed) for it in b]
    i_mol, i_spec = instances(items)
    probe = RaggedShape.fit(Costs.of(store, ps, i_mol, i_spec), 10**6, 1.0, 64, 16)
    # The probe shape holds every instance in one batch: count each one's edges there.
    edges = count_edges(probe.views(RaggedCollator(store, ps, probe)(i_mol, i_spec)["buf"]), probe)[0][: len(i_mol)].numpy()
    costs = Costs.of(store, ps, i_mol, i_spec, edges)
    shape = RaggedShape.fit(costs, 400, 0.5, 64, 16)
    ends = pack_instances(costs, shape)
    assert len(ends) > 1 and ends[-1] == len(i_mol)
    collate = RaggedCollator(store, ps, shape)
    seen = 0
    for a, b in zip(np.r_[0, ends[:-1]], ends, strict=True):
        out = collate(i_mol[a:b], i_spec[a:b])
        _, info = RaggedModel(torch.nn.Identity(), shape).expanded(shape.views(out["buf"]))
        assert info["edge_overflow"].item() == 0 and info["hit_overflow"].item() == 0
        seen += out["n_spectra"]
    assert seen == len(i_mol)


@pytest.mark.gpu
def test_fp16_serving_matches_float32(packed):
    """Trained in bf16, served in fp16 on a T4: the device path in fp16 autocast must agree with float32."""
    _, spectra = packed
    model = model_and_cfg(spectra, "cuda")
    items = batches(packed)[2]
    _, rs, _, n, new, _, _ = collate_both(packed, items)
    wrapped = RaggedModel(model, rs)
    v = rs.views(new["buf"].cuda())
    with torch.no_grad():
        full = wrapped(v)["spec_ll"][:n]
        with torch.autocast("cuda", dtype=torch.float16):
            half = wrapped(v)["spec_ll"][:n].float()
    assert torch.isfinite(half).all()
    assert (half - full).abs().max().item() <= 1e-2
    assert torch.equal(torch.argsort(half), torch.argsort(full))


@pytest.mark.gpu
def test_compiled_graphed_step_equals_eager(packed):
    """The served path: `RaggedModel` compiled and captured as a CUDA graph (expansion and matching inside the
    step) gives the eager result, on two different batches through the same graph."""
    from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static

    store, spectra = packed
    model = model_and_cfg(spectra, "cuda")
    ps = PackedSpectra.build(spectra, max_peaks=64)
    items = batches(packed)[2]
    _, rs, *_ = collate_both(packed, items)
    wrapped = RaggedModel(model, rs)
    fwd = GraphedForward(wrapped, compile_static(wrapped), StaticBatch(rs, torch.device("cuda")), torch.float32)
    collate = RaggedCollator(store, ps, rs)
    for items in (batches(packed)[2], [(1, [3, 5]), (4, [6]), (1, [0])], batches(packed)[2]):
        buf = collate(*instances(items))
        out = fwd(buf["buf"].cuda())
        n = buf["n_spectra"]
        with torch.no_grad():
            ref = wrapped(rs.views(buf["buf"].cuda()))["spec_ll"][:n]
        torch.testing.assert_close(out["spec_ll"][:n], ref, rtol=1e-4, atol=1e-4)
        assert out["edge_overflow"].item() == 0 and out["hit_overflow"].item() == 0


def test_read_ahead_asks_for_exactly_the_records_and_peaks_and_leaves_them_as_they_are(packed, tmp_path, monkeypatch):
    """`PackedStore.read_ahead` covers every record column, the pair codes included; `PackedSpectra.read_ahead` every
    per-peak column of a loaded pack; each its rows' exact entry ranges, the maps advised random. Then for real."""
    import casmi.molstore as molstore
    from casmi.molstore import GROUPS

    store, spectra = packed
    ps = PackedSpectra.build(spectra, max_peaks=64, features=True)
    ps.save(tmp_path)
    ps = PackedSpectra.load(tmp_path)
    rows, specs = np.array([4, 1, 4, 0]), np.array([7, 2, 2])
    asked, randoms = {}, []
    monkeypatch.setattr(store, "_random", False)  # advised on a store's first read-ahead
    for mod in (kpack, molstore):
        monkeypatch.setattr(mod, "read_ahead", lambda col, a, b: asked.setdefault(Path(col.filename).stem, (a.tolist(), b.tolist())))
        monkeypatch.setattr(mod, "random_access", lambda col: randoms.append(Path(col.filename).stem))
    store.read_ahead(rows)
    ps.read_ahead(specs)
    u, s = np.unique(rows), np.unique(specs)
    want = {name: (off[u].tolist(), off[u + 1].tolist()) for g, names in GROUPS.items() if g is not None
            for name in names for off in [np.asarray(getattr(store, g))]}
    want["code"] = (store.code_off[u].tolist(), store.code_off[u + 1].tolist())
    want |= {k: (ps.off[s].tolist(), ps.off[s + 1].tolist()) for k in ("mz", "w", "feat")}
    assert asked == want and sorted(randoms) == sorted(want)
    monkeypatch.undo()
    before = [np.array(x) for x in (store.code, store.atom_feat, ps.mz, ps.feat)]
    store.read_ahead(rows)
    ps.read_ahead(specs)
    PackedSpectra.build(spectra, max_peaks=64).read_ahead(specs)  # in memory: nothing to ask for
    assert all((np.array(x) == b).all() for x, b in zip((store.code, store.atom_feat, ps.mz, ps.feat), before, strict=True))


@pytest.mark.parametrize("gather", [{}, {"block": 1, "threads": 3}, {"block": 600}])
def test_append_store_equals_packing_everything_at_once(packed, tmp_path, gather):
    """Packing some records then appending the rest (out of source order, one twice), in place, gives the store
    packing them all at once, file by file and byte for byte; the rows returned are the appended ones. Also a
    record a block, and blocks of several records on two processes."""
    store, _ = packed
    refs = [(store, i) for i in range(len(store))] + [(store, 1), (store, 0), (store, 1)]
    pack_store(refs, tmp_path / "whole")
    pack_store(refs[:3], tmp_path / "grown")
    tally = []
    rows = append_store(tmp_path / "grown", store, [m for _, m in refs[3:]], **gather, log=tally.append)
    assert tally[0]["records"] == len(refs) - 3 and tally[0]["bytes"] > 0
    assert rows.tolist() == list(range(3, len(refs)))
    for f in sorted((tmp_path / "whole").iterdir()):
        assert f.read_bytes() == (tmp_path / "grown" / f.name).read_bytes(), f.name
    assert len(PackedStore(tmp_path / "grown")) == len(refs)


def chunks_of(store, rows: list[int], per: int) -> list[tuple[dict, dict]]:
    """`store`'s records at `rows` as `molstore.featurise` yields them: chunks of `per` records, each (columns,
    each group's row lengths)."""
    from casmi.molstore import COLUMNS
    from casmi.molstore import GROUPS as MOL_GROUPS

    group = {name: g for g, cols in MOL_GROUPS.items() for name in cols}
    out = []
    for i in range(0, len(rows), per):
        part = rows[i : i + per]
        values = {name: np.concatenate([np.asarray(getattr(store, name))[r : r + 1] if group[name] is None else
                                        np.asarray(getattr(store, name))[getattr(store, group[name])[r]:getattr(store, group[name])[r + 1]]
                                        for r in part]).astype(dtype, copy=False).reshape(-1, *shape)
                  for name, (dtype, shape) in COLUMNS.items()}
        lengths = {g: np.diff(np.asarray(getattr(store, g)))[part] for g in MOL_GROUPS if g is not None}
        out.append((values, lengths))
    return out


@pytest.mark.parametrize("cut", [{"per": 1, "batch": 1}, {"per": 2, "batch": 1 << 30}, {"per": 3, "batch": 3000, "block": 1}])
def test_append_records_equals_packing_everything_at_once(setup, tmp_path, cut):  # noqa: F811
    """Records made in memory (`molstore.featurise`'s chunks) appended to a packed store give the store packing them
    all at once, file by file and byte for byte, however they are chunked and committed (a commit a record, all in
    one, a few); the rows returned are the appended ones."""
    store, _ = setup
    order = [m for m in ORDER] + [1, 0]
    pack_store([(store, i) for i in order], tmp_path / "whole")
    pack_store([(store, i) for i in order[:3]], tmp_path / "grown")
    tally = []
    per = cut.pop("per")
    rows = append_records(tmp_path / "grown", iter(chunks_of(store, order[3:], per)), **cut, log=tally.append)
    assert rows.tolist() == list(range(3, len(order))) and tally[0]["records"] == len(order) - 3
    for f in sorted((tmp_path / "whole").iterdir()):
        assert f.read_bytes() == (tmp_path / "grown" / f.name).read_bytes(), f.name
    recs = Records.of(chunks_of(store, [2, 0], 1))
    assert len(recs) == 2 and recs.atom_off.tolist() == [0, *np.cumsum(np.diff(store.atom_off)[[2, 0]]).tolist()]


def test_an_append_that_died_part_way_is_rolled_back_before_the_next(packed, tmp_path):
    """Columns and offsets grown past the committed rows (status grows last) are cut back before an append, so a
    retry after a crash gives the store packing everything at once, byte for byte."""
    store, _ = packed
    refs = [(store, i) for i in range(len(store))]
    pack_store(refs, tmp_path / "whole")
    pack_store(refs[:2], tmp_path / "grown")
    pack_store(refs[2:3], tmp_path / "dead")  # the dead attempt: some columns and an offset array grown, no status
    g = tmp_path / "grown"
    _grow_npy(g / "atom_feat.npy", np.load(tmp_path / "dead/atom_feat.npy"))
    _grow_npy(g / "bonds.npy", np.load(tmp_path / "dead/bonds.npy"))
    _grow_npy(g / "atom_off.npy", np.load(tmp_path / "dead/atom_off.npy")[1:] + np.load(g / "atom_off.npy")[-1])
    with open(g / "frag_lo.npy", "ab") as f:  # bytes written, header not yet rewritten
        f.write(b"\0" * 24)
    append_store(g, store, [m for _, m in refs[2:]])
    for f in sorted((tmp_path / "whole").iterdir()):
        assert f.read_bytes() == (g / f.name).read_bytes(), f.name


@pytest.mark.parametrize("cut", [{}, {"chunk": 1, "window": 1, "request": 1, "threads": 3}, {"chunk": 9000, "window": 20000}])
def test_permute_store_equals_packing_the_permuted_records(packed, tmp_path, cut):
    """Permuting a store's rows past `first` gives the store packing its records in the permuted order, file by file
    and byte for byte (packed.json aside, which gains a new rows id); the source is untouched. Also with every row
    its own sweep step and window, and with a few rows a step."""
    store, _ = packed
    refs = [(store, i) for i in range(len(store))] * 3
    first = 2
    order = np.r_[np.arange(first), first + np.random.default_rng(0).permutation(len(refs) - first)]
    pack_store(refs, tmp_path / "src")
    pack_store([refs[i] for i in order], tmp_path / "want")
    before = {f.name: f.read_bytes() for f in (tmp_path / "src").iterdir()}
    tally = []
    permute_store(tmp_path / "src", tmp_path / "got", order, first=first, **cut, log=tally.append)
    assert tally[0]["rows"] == len(refs) - first and tally[0]["written_bytes"] == tally[0]["swept_bytes"] > 0
    assert {f.name: f.read_bytes() for f in (tmp_path / "src").iterdir()} == before
    assert sorted(f.name for f in (tmp_path / "got").iterdir()) == sorted(before)
    for f in sorted((tmp_path / "want").iterdir()):
        if f.name != "packed.json":
            assert f.read_bytes() == (tmp_path / "got" / f.name).read_bytes(), f.name
    info, src_info = (json.loads((tmp_path / d / "packed.json").read_text()) for d in ("got", "src"))
    assert info.pop("rows_id") != src_info.get("rows_id") and info == src_info
    assert len(PackedStore(tmp_path / "got")) == len(refs)
    for bad in (order[::-1], np.r_[order[1:], order[:1]], order[:-1]):
        with pytest.raises(ValueError):
            permute_store(tmp_path / "src", tmp_path / "bad", bad, first=first)
    assert not (tmp_path / "bad").exists()


def test_a_packed_store_says_which_cache_row_each_of_its_rows_was_copied_from(setup, tmp_path):  # noqa: F811
    """`kpack.source_of`: `pack_store` from one store with a root (the molecule cache) records each packed row's
    row of it; `append_store` from that store extends it, `permute_store` permutes it, and an append from anything
    else (another store, records made in memory) drops it, as does a file that is not its rows' (a died append)."""
    import polars as pl

    from casmi import molstore
    from casmi.cache import CSRCache
    from casmi.e2s.kpack import SOURCE_ROWS, source_of

    smiles = ["CC(=O)Oc1ccccc1C(=O)O", "C[C@H](N)C(=O)O", "OCC1OC(O)C(O)C(O)C1O", "c1ccc2ccccc2c1"]
    CSRCache(tmp_path / "cache", molstore._record_columns, molstore.GROUPS).rows(pl.Series(smiles), workers=1,
                                                                                  chunk=4, commit_rows=4)
    cache = MolStore(CSRCache(tmp_path / "cache", None, molstore.GROUPS))
    root = (tmp_path / "cache").resolve()
    pack_store([(cache, i) for i in (2, 0, 1)], tmp_path / "p")
    assert source_of(tmp_path / "p")[0] == root and source_of(tmp_path / "p")[2].tolist() == [2, 0, 1]
    append_store(tmp_path / "p", cache, np.array([3, 0]))
    assert source_of(tmp_path / "p")[2].tolist() == [2, 0, 1, 3, 0]
    order = np.array([4, 2, 0, 3, 1])
    permute_store(tmp_path / "p", tmp_path / "q", order)
    assert source_of(tmp_path / "q")[0] == root and source_of(tmp_path / "q")[2].tolist() == [0, 1, 2, 3, 0]
    np.save(tmp_path / "q" / SOURCE_ROWS, np.array([0, 1, 2, 0]))  # not the store's 5 rows
    assert source_of(tmp_path / "q") is None
    store, _ = setup
    pack_store([(store, 0)], tmp_path / "unrooted")  # a store opened from a path names no cache
    assert source_of(tmp_path / "unrooted") is None
    append_store(tmp_path / "p", store, np.array([1]))
    assert source_of(tmp_path / "p") is None and not (tmp_path / "p" / SOURCE_ROWS).exists()
    assert "source" not in json.loads((tmp_path / "p" / "packed.json").read_text())
    pack_store([(cache, 1)], tmp_path / "r")
    append_records(tmp_path / "r", iter(chunks_of(cache, [2], 1)))
    assert source_of(tmp_path / "r") is None
    from casmi.e2s.kpack import name_source

    with pytest.raises(ValueError, match="not the named rows"):
        name_source(tmp_path / "r", cache, np.array([1, 3]))
    assert source_of(tmp_path / "r") is None
    name_source(tmp_path / "r", cache, np.array([1, 2]))  # a store packed before packs named their rows
    assert source_of(tmp_path / "r")[0] == root and source_of(tmp_path / "r")[2].tolist() == [1, 2]


@pytest.mark.parametrize("features", [False, True])
def test_written_pack_is_the_built_pack(setup, tmp_path, features):  # noqa: F811
    """`PackedSpectra.write` streams the same bytes `build` holds in memory (a cap below some spectra's peak counts,
    a subset of ids), in `save`'s layout."""
    _, spectra = setup
    n = len(spectra.adduct_id)
    ids = np.arange(0, n, 2)
    cap = int(np.diff(spectra.peak_off).max()) - 5
    assert (np.diff(spectra.peak_off)[ids] > cap).any()  # the cap cuts some
    built = PackedSpectra.build(spectra, ids, max_peaks=cap, features=features)
    written = PackedSpectra.write(spectra, tmp_path / "w", ids, max_peaks=cap, features=features)
    for k, v in vars(built).items():
        got = getattr(written, k)
        assert (got is None) == (v is None), k
        if v is not None:
            assert got.dtype == v.dtype and np.array_equal(got, v, equal_nan=v.dtype.kind == "f"), k
    assert not list((tmp_path / "w").glob("*.tmp.npy"))


def test_repack_rewrites_the_spectra_under_the_new_cap_and_links_the_rest(setup, tmp_path, monkeypatch):  # noqa: F811
    """The repack keeps the source's spectra, writes them under the new cap, links what the peaks do not determine,
    leaves out what they do (edge counts), and refuses a store or power that does not reproduce the source."""
    from casmi.e2s import repack as rp

    _, spectra = setup
    monkeypatch.setattr(rp, "SpectrumStore", lambda path: spectra)
    n = len(spectra.adduct_id)
    ids = np.arange(1, n, 3)
    full = int(np.diff(spectra.peak_off).max())
    src = tmp_path / "src"
    PackedSpectra.build(spectra, ids, max_peaks=full - 5).save(src / "spectra")
    (src / "packed").mkdir()
    for name in ("members.parquet", "edges.npz", "count.json"):
        (src / name).write_text("x")
    rec = rp.repack(src, tmp_path / "out", max_peaks=full)
    out = tmp_path / "out"
    assert sorted(p.name for p in out.iterdir()) == ["members.parquet", "packed", "repack.json", "spectra"]
    assert (out / "packed").is_symlink() and not (out / "spectra").is_symlink()
    want = PackedSpectra.build(spectra, ids, max_peaks=full)
    got = PackedSpectra.load(out / "spectra")
    assert np.array_equal(got.off, want.off) and np.array_equal(got.mz, want.mz) and np.array_equal(got.w, want.w)
    assert rec["spectra"] == len(ids) and rec["peaks"] == int(want.off[-1]) and rec["factor"] > 1
    with pytest.raises(ValueError, match="power"):
        rp.repack(src, tmp_path / "out2", max_peaks=full, power=1.0)



def test_past_cap_reads_what_a_narrower_pack_drops_per_query():
    """A query is cut when one of its spectra holds more peaks than the cap; `past` is the mean over its spectra of
    the weight share past the cap strongest (an uncut spectrum's is 0)."""
    from types import SimpleNamespace

    import polars as pl

    from casmi.e2s.repack import past_cap

    # Spectrum 0: five peaks (the cap keeps 3: the weights 5, 4, 3 of 15); spectrum 1: two; spectrum 2: three.
    pack = SimpleNamespace(off=np.array([0, 5, 7, 10]), w=np.array([1, 5, 2, 4, 3, 1, 1, 2, 2, 2], np.float32))
    t = past_cap(pack, pl.DataFrame({"qid": [0, 1, 2], "spectra": [[0, 1], [1], [2, 1]]}), cap=3)
    assert t["cut"].to_list() == [True, False, False] and t["n_cut"].to_list() == [1, 0, 0]
    assert np.allclose(t["past"].to_list(), [3 / 15 / 2, 0.0, 0.0])


def test_a_gathered_computed_store_gathers_in_a_worker_forked_after_polars_ran(tmp_path):
    """A compacted (computed) cache's records, gathered in a process forked from one whose polars pool ran (as
    `BatchRing`'s workers are), are what the parent gathers, in time: nothing a record's computation needs (the
    canary's verdict, the compiled pass) is left to open after the fork."""
    import os
    import signal
    import time

    import polars as pl

    from casmi import molstore
    from casmi.cache import CSRCache
    from scripts.maint import compact_molstore as compact

    smiles = sorted(["O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "CC(=O)Oc1ccccc1C(=O)O", "C[C@H](N)C(=O)O",
                     "OCC1OC(O)C(O)C(O)C1O", "CS(=O)(=O)c1ccc(Cl)cc1Br"])
    CSRCache(tmp_path / "store", molstore._record_columns, molstore.GROUPS).rows(pl.Series(smiles), workers=1,
                                                                                  chunk=4, commit_rows=4)
    compact.verify(tmp_path / "store", tmp_path / "out", workers=1, log=lambda _: None)
    compact.swap(tmp_path / "store", tmp_path / "out", workers=1, log=lambda _: None)
    store = MolStore(molstore.CSRCache(tmp_path / "store", None, molstore.STORED_GROUPS))
    assert store.computed
    pl.DataFrame({"a": np.arange(100_000)}).group_by(pl.col("a") % 7).len()  # the parent's polars pool runs
    rows = np.array([3, 0, 4, 1, 3])
    gathered = kpack.GatheredStore(store, rows)
    room = {name: np.zeros((int(getattr(gathered, g)[-1]), *kpack.COLUMNS[name][1]) if name != "code" else
                           int(getattr(gathered, g)[-1]), np.uint8 if name == "code" else kpack.COLUMNS[name][0])
            for name, g in kpack.GROUP_OF.items()}
    want = {k: v.copy() for k, v in room.items()}
    result = tmp_path / "gathered.bin"
    pid = os.fork()
    if pid == 0:  # pragma: no cover - the child
        try:
            gathered.gather(np.arange(len(rows)), room)
            result.write_bytes(b"".join(room[k].tobytes() for k in sorted(room)))
        finally:
            os._exit(0)
    gathered.gather(np.arange(len(rows)), want)  # after the fork: the worker had only what the store opened
    deadline = time.monotonic() + 60
    while os.waitpid(pid, os.WNOHANG) == (0, 0):
        if time.monotonic() > deadline:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            pytest.fail("the forked worker's gather hung")
        time.sleep(0.05)
    assert result.read_bytes() == b"".join(want[k].tobytes() for k in sorted(want))
