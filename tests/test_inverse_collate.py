"""The device collator (`casmi.inverse.collate`) writes `InverseShape.collate`'s batches byte for byte, from the compact
stores of `casmi.inverse.store`; the fragment kernels (`casmi.kernels.fragment_match`) are bit-exact against the numba
matcher, ties included. On the CPU the kernels run in Triton's interpreter."""

from __future__ import annotations

import dataclasses
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.chem import ELEMENT_MASSES, MONOISOTOPIC, PROTON, formula_vector, parse_formula
from casmi.inverse.annotate import N_ELEMENTS
from casmi.inverse.data import FingerprintStore, InverseShape, MolBatch, build_fp_store
from casmi.molgraph import GraphStore, encode
from casmi.spectra import MAX_CE_VALUES

SMILES = [
    "CCO", "c1ccccc1O", "CC(=O)Nc1ccc(O)cc1", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "OCC1OC(O)C(O)C(O)C1O",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "c1ccc2ccccc2c1", "C1CCC2(CC1)OCCO2", "OC(=O)c1ccccc1O", "CC(O)CC(C)O",
    "C" * 70,  # more than 64 atoms: fragments with a high mask word
    "OC1C(O)C(O)C(OC2OC(CO)C(O)C(O)C2O)C(O)C1" + "OCC" * 12 + "c1ccccc1",  # wide, rings and a chain
    "not a smiles",  # no graph: no fragments
]
OWNER, DECOY = 0, 1


def _formula(smiles: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    return np.zeros(N_ELEMENTS, np.int16) if mol is None else formula_vector(parse_formula(CalcMolFormula(mol)))


# Host tensors reach the Triton kernels only through Triton's interpreter, which the conftest turns on where the GPU is
# hidden. In a GPU job these tests skip; `test_device_collate_on_cuda_matches_host_collate` covers collation there.
host_triton = pytest.mark.skipif(not os.environ.get("TRITON_INTERPRET"),
                                 reason="host tensors in Triton kernels need Triton's interpreter")

FORMULAS = np.stack([_formula(s) for s in SMILES]).astype(np.int16)


@pytest.fixture(scope="module")
def graphs() -> GraphStore:
    parts = [encode(s) for s in SMILES]
    return GraphStore(np.concatenate(parts), np.r_[0, np.cumsum([len(p) for p in parts])].astype(np.int64))


@pytest.fixture(scope="module")
def fps(tmp_path_factory) -> FingerprintStore:
    out = tmp_path_factory.mktemp("fp")
    build_fp_store(SMILES, out, workers=2, chunk=4)
    return FingerprintStore.load(out)


class Spectra:
    """Toy spectra of the SMILES molecules: peaks at fragment ions of their structure and of others (so several
    molecules match, some at equal masses), noise, equal intensities (ties in every top-k cut)."""

    def __init__(self, graphs: GraphStore, n: int, rng: np.random.Generator, max_peaks: int):
        from casmi.inverse.fragments import molecule_fragments

        frag_off, masses, _, _ = molecule_fragments(*graphs.gather(np.arange(len(SMILES))), 2)
        self.mol_id = rng.integers(0, len(SMILES) - 1, n)
        mz, inten, counts = [], [], []
        for s in range(n):
            k = int(rng.integers(0, max_peaks + 12))  # some beyond max_peaks, some empty
            own = masses[frag_off[self.mol_id[s]] : frag_off[self.mol_id[s] + 1]]
            other = masses[rng.integers(0, len(masses), k)]
            pick = np.r_[rng.choice(own, min(k // 2, len(own))) if len(own) else [], other][:k]
            pick = pick + PROTON + rng.integers(-2, 3, len(pick)) * MONOISOTOPIC["H"] + rng.normal(0, 2e-4, len(pick))
            pick = np.sort(np.r_[pick, rng.uniform(40, 600, k - len(pick))])
            mz.append(pick)
            inten.append(rng.choice([1.0, 2.0, 2.0, 3.0, 5.0], k).astype(np.float32) * rng.choice([1, 7], k))
            counts.append(k)
        self.peak_off = np.r_[0, np.cumsum(counts)]
        self.mz, self.intensity = np.concatenate(mz), np.concatenate(inten).astype(np.float32)
        mono = (FORMULAS.astype(np.float64) * ELEMENT_MASSES).sum(1)
        self.precursor_mz = mono[self.mol_id] + PROTON + rng.choice([0.0, 0.01], n)
        self.adduct_id = rng.integers(0, 3, n)
        self.domain_id = rng.integers(0, 3, n).astype(np.int8)
        self.lib_id = rng.integers(0, 3, n).astype(np.int8)
        self.ce = np.full((n, MAX_CE_VALUES), np.nan, np.float32)
        self.ce[::2, 0] = 30.0
        self.adducts = SimpleNamespace(charge=np.array([1, -1, 1]), carrier_mass=np.array([np.nan, np.nan, 22.98977]))

    def peaks(self, s: int):
        sl = slice(self.peak_off[s], self.peak_off[s + 1])
        return self.mz[sl], self.intensity[sl]


def _parts(spectra: Spectra, graphs, fps, shape: InverseShape, decoy_rows: np.ndarray, mol_on_host: bool = False):
    from casmi.inverse.collate import MoleculeStore
    from casmi.inverse.store import (
        MoleculePart,
        SpectrumPart,
        molecule_arrays,
        molecule_part_arrays,
        spectrum_arrays,
        spectrum_part_arrays,
    )

    ids = np.arange(len(spectra.mol_id))
    formulas = FORMULAS[spectra.mol_id]
    chunks = [spectrum_arrays(spectra, ids[a : a + 5], formulas[a : a + 5], shape.peaks, shape.cross_peaks)
              for a in range(0, len(ids), 5)]
    part = SpectrumPart(spectrum_part_arrays(chunks, ids, formulas),
                        {"recipe": {"max_peaks": shape.peaks, "cross_peaks": shape.cross_peaks}})
    mparts = {}
    for source, rows in ((OWNER, np.arange(len(SMILES))), (DECOY, decoy_rows)):
        chunk = [molecule_arrays(*graphs.gather(rows[a : a + 4]), shape.fragment_cuts) for a in range(0, len(rows), 4)]
        mparts[source] = MoleculePart(molecule_part_arrays(rows, fps, chunk, shape.fragment_cuts), {})
    return part, MoleculeStore(mparts, {OWNER: len(SMILES), DECOY: len(SMILES)}, "cpu", mol_on_host)


def _shape(**kw) -> InverseShape:
    base = dict(spectra=4, rows=3, row_len=40, peaks=24, mols=4 * 5 + 1, entries=8192, ce_values=MAX_CE_VALUES,
                graph_rows=4, graph_row_len=136, cross_peaks=8, fragment_cuts=2)
    return InverseShape(**(base | kw))


def _assert_same(shape: InverseShape, ref: torch.Tensor, got: torch.Tensor) -> None:
    a, b = shape.views(ref.numpy()), shape.views(got.cpu().numpy())
    bad = [k for k in a if a[k].tobytes() != b[k].tobytes()]
    assert not bad, f"fields differ: {bad}"
    assert ref.numpy().tobytes() == got.cpu().numpy().tobytes()


def _molbatch(src, rows, slots, graphs, fps, hashes):
    order = np.argsort(src, kind="stable")
    src, rows, slots = src[order], rows[order], slots[order]
    return MolBatch(fps.gather(rows), slots, hashes[order], graphs, rows)


def _cases(rng, spectra, shape, n_batches: int, decoy_rows):
    """Random training-layout requests: spectra, molecules (owner of each spectrum, then decoys) and formulas."""
    C = shape.slots_per_spectrum
    for _ in range(n_batches):
        n = int(rng.integers(1, shape.spectra + 1))
        spec = rng.choice(len(spectra.mol_id), n, replace=False)
        src, rows, slots = [], [], []
        for i, s in enumerate(spec.tolist()):
            k = int(rng.integers(0, C))
            d = rng.choice(len(decoy_rows), k, replace=False)
            src += [OWNER] + [DECOY] * k
            rows += [int(spectra.mol_id[s]), *decoy_rows[d].tolist()]
            slots += [i * C, *(i * C + 1 + np.arange(k)).tolist()]
        src, rows, slots = np.array(src), np.array(rows, np.int64), np.array(slots, np.int64)
        formulas = np.repeat(FORMULAS[spectra.mol_id[spec]][:, None], C, 1)
        same = rng.random(len(src)) < 0.6  # the rest annotated as another formula: the host fallback
        formulas.reshape(n * C, -1)[slots[~same]] = FORMULAS[rows[~same]]
        yield spec, src, rows, slots, formulas


@host_triton
@pytest.mark.parametrize("dropout", [False, True])
@pytest.mark.parametrize("on_host,mol_on_host", [(False, False), (True, False), (True, True)])
def test_device_collate_matches_host_collate(graphs, fps, dropout, on_host, mol_on_host):
    from casmi.inverse.collate import DeviceCollator, SpectrumSide

    rng = np.random.default_rng(1 + dropout + 2 * on_host)
    shape = _shape(cross_only=True, graph_rows=2)
    spectra = Spectra(graphs, 23, rng, shape.peaks)
    decoy_rows = np.array([1, 3, 4, 6, 9, 10, 11, 12])
    part, mstore = _parts(spectra, graphs, fps, shape, decoy_rows, mol_on_host)
    dc = DeviceCollator(shape, spectra, SpectrumSide(part, len(spectra.mol_id), "cpu", on_host), mstore, "cpu")
    hashes = {OWNER: np.arange(len(SMILES)) * 7 + 1, DECOY: np.arange(len(SMILES)) * 7 + 1}
    dropped_any = False
    for spec, src, rows, slots, formulas in _cases(rng, spectra, shape, 12, decoy_rows):
        drop = rng.random((len(spec), shape.peaks)) < 0.4 if dropout else None
        mh = np.where(src == OWNER, hashes[OWNER][rows], hashes[DECOY][rows])
        target = hashes[OWNER][spectra.mol_id[spec]]
        cross_only = slots[src == DECOY][::3]
        ref, dropped = shape.collate(spectra, spec.tolist(), _molbatch(src, rows, slots, graphs, fps, mh),
                                     target_hash=target, drop=drop, formulas=formulas, cross_only=cross_only)
        dc.read_ahead(spec, (src, rows))  # advice only: the batch is the same
        got, d2 = dc.collate(spec, (src, rows, slots), mol_hash=mh, target_hash=target, drop=drop, formulas=formulas,
                             cross_only=cross_only)
        assert dropped == d2
        dropped_any |= dropped > 0
        _assert_same(shape, ref, got.buf)
    assert dropped_any, "the cases should overflow the graph rows at least once"


def test_molecule_part_streamed_to_disk_equals_the_part_in_memory(graphs, fps, tmp_path):
    """A part written chunk by chunk (`_PartWriter`, fingerprints a slice of rows at a time) reads back as the
    arrays built whole in memory."""
    from casmi.inverse.store import (
        _load_part,
        _PartWriter,
        molecule_arrays,
        molecule_part_arrays,
        write_molecule_part,
    )

    rows = np.array([0, 2, 3, 5])
    chunks = [molecule_arrays(*graphs.gather(rows[a : a + 3]), 2) for a in range(0, len(rows), 3)]
    whole = molecule_part_arrays(rows, fps, chunks, 2)
    stale = tmp_path / ".part.tmp1"  # a killed build's
    stale.mkdir()
    with pytest.raises(RuntimeError), _PartWriter(tmp_path / "part") as writer:
        write_molecule_part(writer, rows, fps, iter(chunks), 2, fp_chunk=3)
        raise RuntimeError("the build fails before its commit")
    assert not list(tmp_path.iterdir()), "the failed and the stale builds' directories are removed"
    with _PartWriter(tmp_path / "part") as writer:
        write_molecule_part(writer, rows, fps, iter(chunks), 2, fp_chunk=3)
        writer.commit({})
    disk = _load_part(tmp_path / "part")
    assert sorted(disk) == sorted(whole)
    for k, a in whole.items():
        assert disk[k].dtype == a.dtype and disk[k].shape == a.shape and np.array_equal(disk[k], a), k


def test_spectrum_part_streamed_to_disk_equals_its_chunks_concatenated(graphs, tmp_path):
    """A spectrum part written chunk by chunk (`_PartWriter`) reads back as its chunks' arrays concatenated, with
    offsets from their lengths."""
    from casmi.inverse.store import _load_part, _PartWriter, spectrum_arrays, write_spectrum_part

    shape = _shape()
    spectra = Spectra(graphs, 9, np.random.default_rng(0), shape.peaks)
    ids = np.arange(len(spectra.mol_id))
    formulas = FORMULAS[spectra.mol_id]
    chunks = [spectrum_arrays(spectra, ids[a : a + 4], formulas[a : a + 4], shape.peaks, shape.cross_peaks)
              for a in range(0, len(ids), 4)]
    with _PartWriter(tmp_path / "part") as writer:
        write_spectrum_part(writer, iter(chunks), ids, formulas)
        writer.commit({})
    disk = _load_part(tmp_path / "part")
    cat = {k: np.concatenate([c[k] for c in chunks]) for k in ("mz", "inten", "base", "q_idx", "ann", "ann_prec")}
    whole = cat | {"spec": ids, "formula": formulas,
                   "peak_off": np.r_[0, np.cumsum(np.concatenate([c["n_peaks"] for c in chunks]))],
                   "q_off": np.r_[0, np.cumsum(np.concatenate([c["q_len"] for c in chunks]))]}
    assert sorted(disk) == sorted(whole)
    for k, a in whole.items():
        assert disk[k].dtype == a.dtype and disk[k].shape == a.shape and np.array_equal(disk[k], a), k


@host_triton
@pytest.mark.parametrize("mol_on_host", [False, True])
def test_device_collate_without_formulas_or_molecules(graphs, fps, mol_on_host):
    """Queries without annotations (formulas None), spectra alone, molecules alone."""
    from casmi.inverse.collate import DeviceCollator, SpectrumSide

    rng = np.random.default_rng(5)
    shape = _shape(graph_rows=8)
    spectra = Spectra(graphs, 9, rng, shape.peaks)
    decoy_rows = np.array([2, 5, 7, 8, 9])
    part, mstore = _parts(spectra, graphs, fps, shape, decoy_rows, mol_on_host)
    dc = DeviceCollator(shape, spectra, SpectrumSide(part, len(spectra.mol_id), "cpu", False), mstore, "cpu")
    spec, src, rows, slots, _ = next(_cases(rng, spectra, shape, 1, decoy_rows))
    mh = np.zeros(len(src), np.int64)
    ref, _ = shape.collate(spectra, spec.tolist(), _molbatch(src, rows, slots, graphs, fps, mh))
    _assert_same(shape, ref, dc.collate(spec, (src, rows, slots), mol_hash=mh)[0].buf)
    ref, _ = shape.collate(spectra, spec.tolist(), None)
    _assert_same(shape, ref, dc.collate(spec)[0].buf)
    ref, _ = shape.collate(None, [], _molbatch(src, rows, slots, graphs, fps, mh))
    _assert_same(shape, ref, dc.collate([], (src, rows, slots), mol_hash=mh)[0].buf)


@host_triton
@pytest.mark.parametrize("mol_on_host", [False, True])
def test_device_collate_shared_lists(graphs, fps, mol_on_host):
    """The evaluation layout with shared lists (`pairs`): spectra of a structure share a unit's molecules, empty
    slots annotate as the zero formula, and the fallback cache serves a repeated batch."""
    from casmi.inverse.collate import DeviceCollator, SpectrumSide

    rng = np.random.default_rng(9)
    C = 4
    shape = _shape(spectra=4, mols=2 * C + 1, pairs=C, graph_rows=6)
    spectra = Spectra(graphs, 11, rng, shape.peaks)
    decoy_rows = np.array([0, 2, 5, 8, 11])
    part, mstore = _parts(spectra, graphs, fps, shape, decoy_rows, mol_on_host)
    dc = DeviceCollator(shape, spectra, SpectrumSide(part, len(spectra.mol_id), "cpu", False), mstore, "cpu")
    spec = np.array([3, 4, 7])
    src = np.array([OWNER, DECOY, DECOY, OWNER, DECOY])
    rows = np.array([spectra.mol_id[3], 2, 8, spectra.mol_id[7], 11])
    slots = np.array([0, 1, 2, C, C + 1])
    unit_formulas = np.zeros((2, C, N_ELEMENTS), np.int16)
    unit_formulas.reshape(-1, N_ELEMENTS)[slots] = FORMULAS[rows]
    row_unit = np.array([0, 0, 1])
    pair_mol = np.full((2, C), -1, np.int64)
    pair_mol.reshape(-1)[slots] = slots
    pair_mol = pair_mol[row_unit]
    mh = np.arange(len(src)) + 100
    ref, _ = shape.collate(spectra, spec.tolist(), _molbatch(src, rows, slots, graphs, fps, mh),
                           formulas=unit_formulas[row_unit], pair_mol=pair_mol)
    for _ in range(2):
        got, _ = dc.collate(spec, (src, rows, slots), mol_hash=mh, formulas=unit_formulas[row_unit], pair_mol=pair_mol,
                            fallback_key=("eval", 0))
        _assert_same(shape, ref, got.buf)
    assert ("eval", 0) in dc.fallback_cache


THIRD = 2  # a third molecule source, holding a few of its table's rows


def _molecule_store_pair(graphs, fps, cuts: int, sources: dict[int, np.ndarray], tmp_path=None, resident=False):
    """The same molecule parts as two stores, on the "device" (here the CPU) and on the host; with `tmp_path` the
    parts are written as .npy files and opened as memory maps, as training opens them; with `resident` the host
    store copies their values out of the maps."""
    from casmi.inverse.collate import MoleculeStore
    from casmi.inverse.store import MoleculePart, molecule_arrays, molecule_part_arrays

    parts = {}
    for source, rows in sources.items():
        chunk = [molecule_arrays(*graphs.gather(rows[a : a + 3]), cuts) for a in range(0, len(rows), 3)]
        part = MoleculePart(molecule_part_arrays(rows, fps, chunk, cuts), {})
        if tmp_path is not None:
            path = tmp_path / f"mols{source}"
            path.mkdir()
            for k, a in part.arrays.items():
                np.save(path / f"{k}.npy", a)
            (path / "manifest.json").write_text("{}")
            part = MoleculePart.open(path)
            assert isinstance(part.fp_idx, np.memmap)
        parts[source] = part
    table = dict.fromkeys(sources, len(SMILES))
    host = MoleculeStore(parts, table, "cpu", on_host=True, resident=resident)
    if resident:
        assert not any(isinstance(a, np.memmap) for p in host.parts for a in p.arrays.values())
    return MoleculeStore(parts, table, "cpu"), host


@host_triton
@pytest.mark.parametrize("part_cuts,cuts,cross_peaks,graph_rows",
                         [(2, 2, 8, 2), (2, 0, 8, 2), (0, 0, 8, 2), (0, 0, 0, 2), (0, 0, 8, 0), (0, 0, 0, 0)])
@pytest.mark.parametrize("mapped", [False, True, "resident"])
def test_molecules_on_host_collate_the_device_stores_batches_byte_for_byte(graphs, fps, tmp_path, part_cuts, cuts,
                                                                           cross_peaks, graph_rows, mapped):
    """A collator over the molecule store on the host (`MoleculeStore(on_host=True)`: each batch's values gathered
    from the parts, by default their memory maps, or `resident` copies of them) writes the device store's batches byte for byte: three sources,
    fragments read (high mask words too), held but unread, or absent, with and without the graph tower and cross head, a molecule
    repeated in a batch, graphs left out of full graph rows. A molecule a store does not hold is an error in both,
    and an announcement (`read_ahead`) of one is ignored."""
    from casmi.inverse.collate import DeviceCollator, SpectrumSide

    rng = np.random.default_rng(17 + part_cuts + cuts + cross_peaks + graph_rows + bool(mapped))  # resident: the mapped cases
    shape = _shape(cross_only=True, graph_rows=graph_rows, cross_peaks=cross_peaks, fragment_cuts=cuts)
    spectra = Spectra(graphs, 19, rng, shape.peaks)
    decoy_rows = np.array([1, 3, 4, 6, 9, 10, 11, 12])
    third_rows = np.array([0, 10, 11])
    sources = {OWNER: np.arange(len(SMILES)), DECOY: decoy_rows, THIRD: third_rows}
    spectrum_part, _ = _parts(spectra, graphs, fps, shape, decoy_rows)
    device_store, host_store = _molecule_store_pair(graphs, fps, part_cuts, sources, tmp_path if mapped else None,
                                                    resident=mapped == "resident")
    assert host_store.nbytes() == 0 and device_store.nbytes() > 0
    side = SpectrumSide(spectrum_part, len(spectra.mol_id), "cpu", True)
    on_device = DeviceCollator(shape, spectra, side, device_store, "cpu")
    on_host = DeviceCollator(shape, spectra, side, host_store, "cpu")
    C = shape.slots_per_spectrum
    dropped = 0
    for b, (spec, src, rows, slots, formulas) in enumerate(_cases(rng, spectra, shape, 10, decoy_rows)):
        if b % 2:  # some slots from the third source, one of them a molecule already in the batch
            third = np.flatnonzero(src == DECOY)[:2]
            src[third], rows[third] = THIRD, third_rows[rng.integers(0, len(third_rows), len(third))]
            if len(src) > 1:
                src[-1], rows[-1] = src[0], rows[0]
        mh = rows * 7 + src
        request = dict(mol_hash=mh, target_hash=mh[slots % C == 0][: len(spec)],
                       formulas=formulas if cross_peaks else None, cross_only=slots[src == DECOY][::3])
        on_host.read_ahead(spec, (src, rows))
        ref, d1 = on_device.collate(spec, (src, rows, slots), **request)
        got, d2 = on_host.collate(spec, (src, rows, slots), **request)
        assert d1 == d2
        dropped += d1
        _assert_same(shape, ref.buf, got.buf)
    assert not graph_rows or dropped > 0, "the cases should overflow the graph rows at least once"
    bad = (np.array([THIRD]), np.array([5]), np.array([0]))  # row 5 of the third table: not in its part
    on_host.read_ahead([], bad[:2])
    on_host.read_ahead([], (np.array([7]), np.array([0])))  # a source the store has no part of
    for collator in (on_device, on_host):
        with pytest.raises(KeyError, match="not in the store"):
            collator.collate([], bad)


def test_molecule_store_gathers_each_batchs_values_and_their_batch_local_offsets(graphs, fps):
    """`MoleculeStore.gather`: the values of a batch's distinct molecules, and offsets into them that index the same
    values the device store's offsets index there (fingerprints, graph records, fragments and high words)."""
    sources = {OWNER: np.arange(len(SMILES)), DECOY: np.array([2, 10, 11, 12])}
    device, host = _molecule_store_pair(graphs, fps, 2, sources)
    uid = host.ids(np.array([DECOY, OWNER, DECOY, OWNER, DECOY]), np.array([10, 11, 12, 3, 10]))
    values, at = host.gather(uid, graphs=True, fragments=True)
    store = {k: v.numpy() for k, v in device.dev.items()}
    assert len(values["fp_idx"]) == (host.fp_off[np.unique(uid) + 1] - host.fp_off[np.unique(uid)]).sum()
    for i, u in enumerate(uid.tolist()):
        n = host.fp_off[u + 1] - host.fp_off[u]
        for k in ("fp_idx", "fp_val"):
            assert values[k][at["fp"][i] :][:n].tobytes() == store[k][host.fp_off[u] :][:n].tobytes()
        g = host.g_end[u] - host.g_off[u]
        assert values["g_data"][at["g"][i] :][:g].tobytes() == store["g_data"][host.g_off[u] :][:g].tobytes()
        f = host.f_off[u + 1] - host.f_off[u]
        for k in ("f_lo", "f_cuts"):
            assert values[k][at["f"][i] :][:f].tobytes() == store[k][host.f_off[u] :][:f].tobytes()
        assert (at["h"][i] >= 0) == (host.f_hi_off[u] >= 0)
        if at["h"][i] >= 0:
            assert values["f_hi"][at["h"][i] :][:f].tobytes() == store["f_hi"][host.f_hi_off[u] :][:f].tobytes()
    assert (at["h"] >= 0).any() and (at["h"] < 0).any(), "the batch should hold wide and narrow molecules"
    values, at = host.gather(uid[1:2], graphs=False, fragments=True)  # one narrow molecule: no high words
    assert "g_data" not in values and len(values["f_hi"]) == 1 and (at["h"] == -1).all()
    values, at = host.gather(np.zeros(0, np.int64), graphs=True, fragments=False)
    assert all(len(v) == 0 for v in values.values()) and all(len(a) == 0 for a in at.values())


def test_a_device_molecule_store_keeps_no_part_and_a_host_one_reads_them_alone(graphs, fps, tmp_path):
    """A device store drops its parts once uploaded (no maps kept alive, nor their touched pages); a host store keeps
    them, refuses parts whose values differ in dtype, and ignores announcements of a table with no rows."""
    import gc
    import weakref

    from casmi.inverse.collate import MoleculeStore
    from casmi.inverse.store import MoleculePart

    sources = {OWNER: np.arange(len(SMILES)), DECOY: np.array([2, 10])}
    device, host = _molecule_store_pair(graphs, fps, 2, sources, tmp_path)
    assert device.parts == [] and len(host.parts) == 2
    held = [weakref.ref(p) for p in host.parts]
    del host
    gc.collect()
    assert all(r() is None for r in held), "only the host store held the parts"

    parts = {OWNER: MoleculePart.open(tmp_path / f"mols{OWNER}"), DECOY: MoleculePart.open(tmp_path / f"mols{DECOY}")}
    arrays = parts[DECOY].arrays
    parts[DECOY] = MoleculePart(arrays | {"fp_val": np.asarray(arrays["fp_val"]).astype(np.float64)}, {})
    with pytest.raises(AssertionError, match="parts of one fp_val"):
        MoleculeStore(parts, dict.fromkeys(parts, len(SMILES)), "cpu", on_host=True)
    with pytest.raises(AssertionError, match="parts of one array"):  # on the device: `_to_device`'s same check
        MoleculeStore(parts, dict.fromkeys(parts, len(SMILES)), "cpu")
    empty = MoleculeStore({OWNER: MoleculePart.open(tmp_path / f"mols{OWNER}")}, {OWNER: len(SMILES), DECOY: 0}, "cpu",
                          on_host=True)
    empty.uid[DECOY] = np.zeros(0, np.int64)  # a source whose table has no rows
    empty.read_ahead(np.array([DECOY, OWNER]), np.array([0, 1]))


@host_triton
@pytest.mark.parametrize("mol_on_host", [False, True])
def test_host_placed_stores_unmap_their_pages_every_few_batches(graphs, fps, monkeypatch, mol_on_host):
    """A collator over a host-placed store calls `release_random` every RELEASE_EVERY batches, one over device stores
    never; the batches are the same either way."""
    from casmi import cache
    from casmi.inverse import collate
    from casmi.inverse.collate import DeviceCollator, SpectrumSide

    calls = []
    monkeypatch.setattr(cache, "release_random", lambda: calls.append(1))
    monkeypatch.setattr(collate, "RELEASE_EVERY", 3)
    rng = np.random.default_rng(23)
    shape = _shape(graph_rows=8)
    spectra = Spectra(graphs, 9, rng, shape.peaks)
    part, mstore = _parts(spectra, graphs, fps, shape, np.array([2, 5, 7, 8, 9]), mol_on_host)
    dc = DeviceCollator(shape, spectra, SpectrumSide(part, len(spectra.mol_id), "cpu", False), mstore, "cpu")
    spec, src, rows, slots, _ = next(_cases(rng, spectra, shape, 1, np.array([2, 5, 7, 8, 9])))
    first = None
    for _ in range(7):
        got = dc.collate(spec, (src, rows, slots))[0].buf.clone()
        first = got if first is None else first
        assert torch.equal(got, first)
    assert len(calls) == (2 if mol_on_host else 0)


@host_triton
def test_fragment_kernels_match_numba_with_ties(graphs):
    """Masses recomputed from the stored masks equal the enumeration's; matches at equal masses (symmetric atoms,
    queries exactly on fragment ions) keep the numba matcher's first-smallest-error code and union."""
    from casmi.inverse.fragments import match_fragments as numba_match
    from casmi.inverse.fragments import molecule_fragments, unpack_atoms
    from casmi.kernels.fragment_match import fragment_masses, log1p_table, match_fragments
    from casmi.molgraph import MAX_ATOMS
    from casmi.molstore import N_ATOM_FEAT

    rows = np.arange(len(SMILES))
    data, off = graphs.gather(rows)
    frag_off, masses, cuts, masks = molecule_fragments(data, off, 2)
    nm, cnt = len(rows), np.diff(frag_off)
    assert (np.diff(masses)[np.diff(np.repeat(rows, cnt)) == 0] == 0).any(), "the fixture should have tied masses"
    atom_mass = np.zeros((nm, MAX_ATOMS))
    for i in range(nm):
        o = off[i]
        if off[i + 1] > o:
            for a in range(data[o]):
                at = o + 3 + a * N_ATOM_FEAT
                atom_mass[i, a] = ELEMENT_MASSES[data[at]] + data[at + 2] * MONOISOTOPIC["H"]
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a))  # noqa: E731
    lo, hi = t(masks[:, 0].view(np.int64)), t(masks[:, 1].view(np.int64))
    got = fragment_masses(lo, hi, t(np.arange(len(masses))), t(np.arange(len(masses))), t(np.repeat(rows, cnt)),
                          t(atom_mass))
    assert got.numpy().tobytes() == masses.tobytes()
    rng = np.random.default_rng(3)
    S, Q = 5, 12
    mz = masses[rng.integers(0, len(masses), (S, Q))] + PROTON  # exactly on ions: ties of |error| across shifts
    mz[:, ::3] += rng.normal(0, 0.004, (S, 4))
    n_mz = np.array([Q, 7, 0, Q, Q])
    deltas = np.array([[PROTON, np.nan], [PROTON, 22.98922], [-PROTON, np.nan], [PROTON, PROTON], [PROTON, np.nan]])
    pm, ps = np.repeat(rows, S), np.tile(np.arange(S), nm)
    P = len(pm)
    code, mask, stat = np.zeros((P, Q), np.uint8), np.zeros((P, Q, 2), np.uint64), np.zeros((P, Q, 3), np.float32)
    numba_match(frag_off, masses, cuts, masks, pm, ps, mz, n_mz, deltas, code, mask, stat)
    assert (code > 0).sum() > 50
    oc, oa, os_ = torch.zeros(P, Q, dtype=torch.uint8), torch.zeros(P, Q, 128, dtype=torch.bool), torch.zeros(P, Q, 3)
    dest = rng.permutation(P)
    match_fragments(t(pm), t(ps), t(dest), t(frag_off[:-1]), t(cnt), t(frag_off[:-1]), t(frag_off[:-1]), got,
                    t(cuts), lo, hi, t(mz), t(n_mz.astype(np.int32)), t(deltas), log1p_table("cpu"), oc, oa, os_,
                    20.0, 0.002)
    assert oc.numpy()[dest].tobytes() == code.tobytes()
    assert np.array_equal(oa.numpy()[dest], unpack_atoms(mask))
    assert os_.numpy()[dest].tobytes() == stat.tobytes()


def test_log1p_table_is_the_matchers():
    from numba import njit

    from casmi.kernels.fragment_match import MAX_MATCHES, log1p_table

    @njit
    def reference(n):
        out = np.zeros(n + 1, np.float32)
        for i in range(n + 1):
            out[i] = np.log1p(i)
        return out

    assert log1p_table("cpu").numpy().tobytes() == reference(MAX_MATCHES).tobytes()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (an mlq job)")
def test_device_collate_on_cuda_matches_host_collate(graphs, fps):
    """The CUDA path (collation stream, compiled kernels without contraction) is the CPU path's."""
    from casmi.inverse.collate import DeviceCollator, MoleculeStore, SpectrumSide

    assert not os.environ.get("TRITON_INTERPRET")
    rng = np.random.default_rng(11)
    shape = _shape(cross_only=True)
    spectra = Spectra(graphs, 23, rng, shape.peaks)
    decoy_rows = np.array([1, 3, 4, 6, 9, 10, 11, 12])
    part, cpu_store = _parts(spectra, graphs, fps, shape, decoy_rows)
    del cpu_store
    from casmi.inverse.store import MoleculePart, molecule_arrays, molecule_part_arrays

    mparts = {}
    for source, rows in ((OWNER, np.arange(len(SMILES))), (DECOY, decoy_rows)):
        chunk = [molecule_arrays(*graphs.gather(rows), shape.fragment_cuts)]
        mparts[source] = MoleculePart(molecule_part_arrays(rows, fps, chunk, shape.fragment_cuts), {})
    for on_host, mol_on_host in ((False, False), (True, False), (True, True)):
        mstore = MoleculeStore(mparts, {OWNER: len(SMILES), DECOY: len(SMILES)}, "cuda", mol_on_host)
        dc = DeviceCollator(shape, spectra, SpectrumSide(part, len(spectra.mol_id), "cuda", on_host), mstore, "cuda")
        hashes = np.arange(len(SMILES)) * 7 + 1
        for spec, src, rows, slots, formulas in _cases(rng, spectra, shape, 8, decoy_rows):
            mh = hashes[rows]
            drop = rng.random((len(spec), shape.peaks)) < 0.3
            ref, _ = shape.collate(spectra, spec.tolist(), _molbatch(src, rows, slots, graphs, fps, mh),
                                   target_hash=hashes[spectra.mol_id[spec]], drop=drop, formulas=formulas)
            got, _ = dc.collate(spec, (src, rows, slots), mol_hash=mh, target_hash=hashes[spectra.mol_id[spec]],
                                drop=drop, formulas=formulas)
            got.ready.synchronize()
            _assert_same(shape, ref, got.buf)


def _store_requests(cfg, monkeypatch) -> dict:
    """What `casmi.inverse.train.store_parts` asks the batch stores for under `cfg`: the spectrum recipe and, per
    molecule source, (rows, cuts); over a toy population (structures 0..5 train, 6 and 7 validation, each owning two
    rows of every owned decoy table)."""
    from casmi.inverse import store, train

    requests = {}
    monkeypatch.setattr(store.SpectrumPart, "load", classmethod(lambda cls, path, recipe, s: requests.setdefault(
        "spectra", recipe)))
    monkeypatch.setattr(store.MoleculePart, "load", classmethod(lambda cls, source, rows, cuts: requests.setdefault(
        source, (rows.tolist(), cuts))))
    n = 8
    owned = {k: (np.arange(n) * 2, np.arange(n) * 2 + 2, None) for k in (train.FOREIGN, train.HARD, train.MINED)}
    mols = SimpleNamespace(enabled_sources=train.enabled_training_sources(cfg), owned=owned,
                           hashes=[np.arange(n), np.arange(20), *(np.arange(2 * n) for _ in range(4))],
                           graph_rows=[None] * 6)
    spectra = SimpleNamespace(path="spectra", mol_id=np.arange(n))
    pop = SimpleNamespace(groups={m: np.array([m]) for m in range(6)}, val=np.array([6, 7]), npx=np.zeros(0, np.int64))
    train.store_parts(cfg, spectra, mols, pop)
    return requests


def test_one_store_serves_arms_that_differ_in_training_recipe_alone(monkeypatch):
    """Arms that differ in what the model does with a batch (S0 and S1: domain dropout, the served domain) read the same
    store parts; what changes the batches' contents (sampling hard decoys, the peak cut) asks for other parts."""
    from casmi.inverse import train

    def arm(**changes):
        cfg = train.InverseTrainConfig(decoys=7, hard=0, mined=0, foreign=0)
        for k, v in changes.items():
            setattr(cfg.model if k in ("domain_dropout", "serve_domain") else cfg, k, v)
        return _store_requests(cfg, monkeypatch)

    s0 = arm()
    assert s0 == arm(domain_dropout=0.1, serve_domain="unknown")
    assert s0[train.HARD][0] == [12, 13, 14, 15]  # validation owners only: S0 samples no hard decoys
    hard = arm(hard=2)
    assert hard[train.HARD][0] == list(range(16)) and hard["spectra"] == s0["spectra"]
    assert {k: v for k, v in hard.items() if k != train.HARD} == {k: v for k, v in s0.items() if k != train.HARD}
    peaks = arm(max_peaks=64)
    assert peaks["spectra"] != s0["spectra"] and {k: v for k, v in peaks.items() if k != "spectra"} == \
        {k: v for k, v in s0.items() if k != "spectra"}


def _sealed_pairs(store: GraphStore, rows: np.ndarray, row: np.ndarray, start: np.ndarray, R: int, L: int) -> np.ndarray:
    """Pair codes as the host collation of the sealed bench runtime wrote them (`casmi.molgraph._fill` before the
    device build, f268987a): per molecule a breadth-first `shortest_paths`, its global token's codes, then its bonds'
    types added."""
    from casmi.forward.data import (
        N_BOND_CODES,
        NO_BOND,
        SPD_GLOBAL_IN,
        SPD_GLOBAL_OUT,
        SPD_MASKED,
        SPD_SELF,
        shortest_paths,
    )
    from casmi.molgraph import HEADER, MAX_ATOMS
    from casmi.molstore import N_ATOM_FEAT, N_BOND_FEAT

    pair = np.full((R, L, L), SPD_MASKED * N_BOND_CODES + NO_BOND, np.int64)
    pair[:, np.arange(L), np.arange(L)] = SPD_SELF * N_BOND_CODES + NO_BOND
    spd = np.empty((MAX_ATOMS, MAX_ATOMS), np.int64)
    data, off = store.gather(rows)
    for i in range(len(rows)):
        r, o, rec = row[i], start[i], off[i]
        if r < 0:
            continue
        n, m = int(data[rec]), int(data[rec + 1]) + 256 * int(data[rec + 2])
        bd = rec + HEADER + n * N_ATOM_FEAT
        bonds = np.asarray(data[bd : bd + 2 * m], np.int64).reshape(m, 2)
        shortest_paths(n, bonds, spd)
        pair[r, o + 1 : o + 1 + n, o + 1 : o + 1 + n] = spd[:n, :n] * N_BOND_CODES
        pair[r, o, o + 1 : o + 1 + n] = SPD_GLOBAL_OUT * N_BOND_CODES + NO_BOND
        pair[r, o + 1 : o + 1 + n, o] = SPD_GLOBAL_IN * N_BOND_CODES + NO_BOND
        for b in range(m):
            u, v, t = bonds[b, 0], bonds[b, 1], int(data[bd + 2 * m + b * N_BOND_FEAT])
            pair[r, o + 1 + u, o + 1 + v] += t
            pair[r, o + 1 + v, o + 1 + u] += t
    return pair.astype(np.uint8)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_graph_pairs_equal_the_sealed_runtimes_host_pair_codes(graphs, device):
    """`casmi.molgraph.graph_pairs` (the tower's pair codes, built on the device from a batch's bonds) equals the pair
    codes the sealed bench runtime's host collation wrote, with several molecules packed per token row, one past 64
    atoms, and an empty graph."""
    from casmi.inverse.data import pack_first_fit
    from casmi.molgraph import graph_fields, graph_pairs, pack_graphs, reset_graphs

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    R, L, M = 6, 136, 2 * len(SMILES) + 1
    rows = np.r_[np.arange(len(SMILES)), np.arange(len(SMILES))[::-1]]
    out = {k: np.zeros(s, t) for k, (t, s) in graph_fields(R, L, M, 4).items()}
    reset_graphs(out, M - 1)
    packed = []
    fit = pack_graphs(graphs, rows, np.arange(len(rows)), out, lambda *a: packed.append(pack_first_fit(*a)) or packed[-1])
    assert fit.all() and len(np.unique(packed[0][0])) < len(rows)  # rows shared
    expect = _sealed_pairs(graphs, rows, *packed[0], R, L)
    got = graph_pairs({k: torch.from_numpy(v).to(device) for k, v in out.items()}).cpu().numpy()
    np.testing.assert_array_equal(got, expect)


@pytest.mark.parametrize("mol_on_host", [False, True])
def test_tower_embeddings_equal_the_models_on_one_host_batch(graphs, fps, monkeypatch, mol_on_host):
    """casmi.inverse.towers: spectra and molecules embedded alone, over several device batches, equal the model's
    embeddings of all of them in one host-collated batch."""
    from casmi.inverse import towers
    from casmi.inverse.collate import DeviceCollator, SpectrumSide
    from casmi.inverse.model import InverseConfig, InverseModel

    monkeypatch.setattr(towers, "SPECTRA", 3)
    monkeypatch.setattr(towers, "MOLS", 4)
    torch.manual_seed(0)
    rng = np.random.default_rng(7)
    full = _shape(cross_peaks=0, fragment_cuts=0)
    spectra = Spectra(graphs, 11, rng, full.peaks)
    part, mstore = _parts(spectra, graphs, fps, full, np.array([1, 3]), mol_on_host)
    model = InverseModel(InverseConfig(d_model=32, n_layers=2, n_heads=4, d_embed=16, mol_hidden=64, n_adducts=3,
                                       zero_init=False, mol_tower="graph", graph_d=32, graph_layers=2,
                                       graph_heads=4)).eval()
    shape = towers.tower_shape(full.row_len, full.peaks, True, full.graph_row_len)
    dc = DeviceCollator(shape, spectra, SpectrumSide(part, len(spectra.mol_id), "cpu", True), mstore, "cpu")

    ids = rng.permutation(len(spectra.mol_id))
    got = towers.spectrum_embeddings(dc, model.spec, ids)
    one = dataclasses.replace(full, spectra=len(ids), rows=len(ids), mols=1, graph_rows=0)
    ref = model.spec(one.views(one.collate(spectra, ids.tolist(), None)[0]))
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=0)

    rows = rng.permutation(len(SMILES) - 1)  # every molecule with a graph
    got = towers.molecule_embeddings(dc, lambda v: model.molecules(v)[0], OWNER, rows)
    one = dataclasses.replace(full, spectra=0, rows=0, mols=len(rows) + 1, graph_rows=len(rows))
    batch = _molbatch(np.zeros(len(rows), np.int64), rows, np.arange(len(rows)), graphs, fps, np.zeros(len(rows)))
    ref = model.molecules(one.views(one.collate(spectra, [], batch)[0]))[0][: len(rows)]
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=0)
