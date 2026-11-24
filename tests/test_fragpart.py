"""Fragment parts (`casmi.fragpart`) and the compact packed store on them (`casmi.e2s.kpack.compact_store`): a part
gathers back the dense columns it was written from, losslessly or is refused; a reader asking for fewer cuts gets
what a fresh enumeration to that many gives, in its order; and a compacted store's batches (ragged, count and the
forward collator's) are the full store's byte for byte."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from test_forward import SMILES, ToySpectra, _shape

from casmi import fragpart
from casmi.e2s.kpack import (
    CountCollator,
    CountShape,
    PackedSpectra,
    PackedStore,
    RaggedCollator,
    append_records,
    append_store,
    compact_store,
    instances,
    pack_store,
    permute_store,
    roll_back,
)
from casmi.forward.data import Collator, MoleculeSource
from casmi.molstore import MAX_K, MolStore, build_store, process_smiles

# Two molecules of more than 64 atoms: a chain (fragments to 3 cuts) and a glycoside whose enumeration overflows at
# 3 cuts (status 1: fragments to 2), each with high words.
WIDE = ["C" * 66 + "O",
        "OCC1OC(OC2C(O)C(O)C(CO)OC2OC2C(O)C(O)C(CO)OC2OC2C(O)C(O)C(CO)OC2OC2C(O)C(O)C(CO)OC2OC2C(O)C(O)C(CO)OC2O)"
        "C(O)C(O)C1O"]
PRODUCER = fragpart.Producer("casmi.molstore.process_smiles", "test", "enumeration", MAX_K)


def dense(rng: np.random.Generator, m: int = 40, k: int = MAX_K) -> tuple[dict, np.ndarray]:
    """Random dense columns of `m` molecules (some wide, some without fragments) in the full store's dtypes."""
    atoms = rng.choice([3, 20, 64, 65, 90], m)
    n = rng.integers(0, 12, m) * (rng.random(m) > 0.1)
    f_off = np.r_[0, np.cumsum(n)].astype(np.int64)
    f = int(f_off[-1])
    owner = np.repeat(np.arange(m), n)
    lo = rng.integers(0, 2**63, f, dtype=np.uint64)
    # High words over the whole 64 bits (atoms 64-127: a float round trip would lose the low bits of those past 2^53).
    hi = np.where(atoms[owner] > 64, rng.integers(0, 2**64 - 1, f, dtype=np.uint64, endpoint=True), 0).astype(np.uint64)
    cuts = rng.integers(1, k + 1, f).astype(np.int8)
    bonds = np.full((f, k), -1, np.int16)
    for j in range(k):
        bonds[:, j] = np.where(j < cuts, rng.integers(0, 120, f), -1)
    u = rng.integers(1, 6, m)
    u_off = np.r_[0, np.cumsum(u)].astype(np.int64)
    formulas = rng.integers(0, 200, (int(u_off[-1]), 16)).astype(np.int16)
    mass = rng.random(int(u_off[-1]))
    frag_formula = rng.integers(0, u[owner]).astype(np.int32) if f else np.zeros(0, np.int32)
    return {"frag_off": f_off, "frag_lo": lo, "frag_hi": hi, "frag_cuts": cuts, "frag_cut_bonds": bonds,
            "frag_formula": frag_formula, "formula_off": u_off, "formulas": formulas, "formula_mass": mass}, atoms


def rows_of(cols: dict, rows: np.ndarray, max_cuts: int = MAX_K) -> dict:
    """The dense columns' fragments of molecules `rows`, in order, those of at most `max_cuts` cuts."""
    off = cols["frag_off"]
    idx = np.concatenate([np.arange(off[r], off[r + 1]) for r in rows]) if len(rows) else np.zeros(0, np.int64)
    idx = idx[cols["frag_cuts"][idx] <= max_cuts]
    return {k: cols[f"frag_{k}"][idx] for k in ("lo", "hi", "cuts", "cut_bonds", "formula")}


def gather_all(part: fragpart.Part, rows: np.ndarray, max_cuts=None) -> tuple[dict, np.ndarray]:
    total = int(part.counts(rows, max_cuts).sum())
    d = fragpart.DENSE
    out = {"lo": np.full(total + 2, 7, d["lo"]), "hi": np.full(total + 2, 7, d["hi"]),
           "cuts": np.full(total + 2, 7, d["cuts"]), "cut_bonds": np.full((total + 2, MAX_K), 7, d["cut_bonds"]),
           "formula": np.full(total + 2, 7, d["frag_formula"])}
    n = part.gather(rows, lo=out["lo"], hi=out["hi"], cuts=out["cuts"], cut_bonds=out["cut_bonds"],
                    frag_formula=out["formula"], max_cuts=max_cuts)
    assert (out["lo"][total:] == 7).all()  # nothing past the fragments is touched
    return {k: v[:total] for k, v in out.items()}, n


def test_a_part_gathers_back_the_dense_columns(tmp_path):
    cols, atoms = dense(np.random.default_rng(0))
    layout = fragpart.write(tmp_path / "part", cols, atoms, PRODUCER, chunk=7)
    assert (layout.cut_bonds, layout.formulas, layout.frag_formula) == ("int8", "uint8", "uint16")
    part = fragpart.Part(tmp_path / "part")
    assert part.layout == layout and part.digest == "test" and len(part) == len(atoms)
    assert len(part.f_hi) == int(np.diff(cols["frag_off"])[atoms > 64].sum()) > 0
    assert ((part.f_hi_off == fragpart.NARROW) == (atoms <= 64)).all()
    assert np.array_equal(part.cuts(), cols["frag_cuts"].astype(np.uint8))
    rng = np.random.default_rng(1)
    for rows in (np.arange(len(atoms)), rng.permutation(len(atoms)), rng.integers(0, len(atoms), 25), np.zeros(0, int)):
        for k in (None, 1, 2, MAX_K):
            got, n = gather_all(part, rows, k)
            want = rows_of(cols, rows, MAX_K if k is None else k)
            for name, x in want.items():
                assert got[name].dtype == x.dtype and np.array_equal(got[name], x), (name, k)
            assert n.sum() == len(want["lo"])
        assert np.array_equal(part.cuts(rows), rows_of(cols, rows)["cuts"].astype(np.uint8))
    for name in ("formulas", "formula_mass"):
        assert np.array_equal(getattr(part, name), cols[name])


def test_a_part_of_cut_counts_alone_and_no_formulas(tmp_path):
    cols, atoms = dense(np.random.default_rng(2))
    keep = {k: cols[k] for k in ("frag_off", "frag_lo", "frag_hi", "frag_cuts")}
    layout = fragpart.write(tmp_path / "part", keep, atoms, PRODUCER)
    assert layout.cut_bonds is None and layout.formulas is None
    part = fragpart.Part(tmp_path / "part")
    rows = np.random.default_rng(3).permutation(len(atoms))
    lo, cuts = np.empty(len(cols["frag_lo"]), np.int64), np.empty(len(cols["frag_lo"]), np.uint8)
    part.gather(rows, lo=lo, cuts=cuts, max_cuts=2)
    want = rows_of(cols, rows, 2)
    n = len(want["lo"])
    assert np.array_equal(lo[:n].view(np.uint64), want["lo"]) and np.array_equal(cuts[:n], want["cuts"])
    with pytest.raises(ValueError, match="cut counts"):
        part.gather(rows, lo=lo, cut_bonds=np.empty((n, MAX_K), np.int16))
    with pytest.raises(ValueError, match="formula part"):
        part.gather(rows, lo=lo, frag_formula=np.empty(n, np.int32))


def test_a_column_outgrowing_its_dtype_is_written_wider(tmp_path):
    cols, atoms = dense(np.random.default_rng(4))
    cols["formulas"][3, 1] = 300
    cols["frag_cut_bonds"][5, 0] = 200
    layout = fragpart.write(tmp_path / "part", cols, atoms, PRODUCER)
    assert (layout.cut_bonds, layout.formulas, layout.frag_formula) == ("int16", "int16", "uint16")
    part = fragpart.Part(tmp_path / "part")
    got, _ = gather_all(part, np.arange(len(atoms)))
    assert np.array_equal(got["cut_bonds"], cols["frag_cut_bonds"]) and np.array_equal(part.formulas, cols["formulas"])


@pytest.mark.parametrize("break_", ["narrow high word", "cut count", "padding", "cut range"])
def test_a_lossy_part_is_refused_and_leaves_nothing(tmp_path, break_):
    cols, atoms = dense(np.random.default_rng(5))
    narrow = np.flatnonzero(np.repeat(atoms, np.diff(cols["frag_off"])) <= 64)
    if break_ == "narrow high word":
        cols["frag_hi"][narrow[0]] = 1
    elif break_ == "cut count":
        cols["frag_cuts"][0] += 1 if cols["frag_cuts"][0] < MAX_K else -1
    elif break_ == "padding":
        cols["frag_cut_bonds"][0] = (-1, 4, -1)
    else:
        cols = {k: cols[k] for k in ("frag_off", "frag_lo", "frag_hi", "frag_cuts")}
        cols["frag_cuts"][0] = MAX_K + 1
    with pytest.raises(ValueError):
        fragpart.write(tmp_path / "part", cols, atoms, PRODUCER)
    assert list(tmp_path.iterdir()) == []


def test_a_part_without_wide_molecules_or_fragments(tmp_path):
    cols, atoms = dense(np.random.default_rng(6))
    atoms[:] = 10
    cols["frag_hi"][:] = 0
    fragpart.write(tmp_path / "part", cols, atoms, PRODUCER)
    part = fragpart.Part(tmp_path / "part")
    assert len(part.f_hi) == 0 and (part.f_hi_off == fragpart.NARROW).all()
    got, _ = gather_all(part, np.arange(len(atoms)))
    assert (got["hi"] == 0).all() and np.array_equal(got["lo"], cols["frag_lo"])


@pytest.mark.parametrize("smiles", [SMILES[0], SMILES[2], *WIDE])
def test_fewer_cuts_are_a_fresh_enumeration_to_that_many_in_its_order(tmp_path, smiles):
    """The K-filter: a molecule's fragments of at most K' cuts, in the part's order, are those `process_smiles`
    enumerates to K' cuts, in its order (the tie order a reader's masses depend on); a molecule whose enumeration
    overflowed at K (status 1: fragments to K - 1) too."""
    full = process_smiles(smiles, MAX_K)
    top = MAX_K - full.status
    cols = {"frag_off": np.array([0, len(full.frag_lo)]), "frag_lo": full.frag_lo, "frag_hi": full.frag_hi,
            "frag_cuts": full.frag_cuts.astype(np.int8), "frag_cut_bonds": full.frag_cut_bonds}
    fragpart.write(tmp_path / "part", cols, np.array([len(full.atom_feat)]), PRODUCER)
    part = fragpart.Part(tmp_path / "part")
    assert part.counts(np.array([0]), 1)[0] < len(full.frag_lo)
    for k in range(1, top):
        fresh = process_smiles(smiles, k)
        assert fresh.status == 0
        n = int(part.counts(np.array([0]), k)[0])
        lo, hi = np.empty(n, np.uint64), np.empty(n, np.uint64)
        bonds, cuts = np.empty((n, MAX_K), np.int16), np.empty(n, np.uint8)
        part.gather(np.array([0]), lo=lo, hi=hi, cut_bonds=bonds, cuts=cuts, max_cuts=k)
        assert n == len(fresh.frag_lo) <= len(full.frag_lo)  # a chain's third cut makes no new fragment
        assert np.array_equal(lo, fresh.frag_lo) and np.array_equal(hi, fresh.frag_hi)
        assert np.array_equal(cuts, fresh.frag_cuts) and np.array_equal(bonds, fresh.frag_cut_bonds)


# ---------------------------------------------------------------------------------------------- compact store


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    """A packed store with wide molecules (each molecule twice, shuffled) and its compaction, with spectra."""
    root = tmp_path_factory.mktemp("compact")
    build_store([*SMILES, *WIDE], root / "mol", workers=1)
    mol = MolStore(root / "mol")
    assert (np.diff(mol.atom_off) > fragpart.WIDE_ATOMS).sum() == 2
    order = [3, 0, 4, 1, 2, 4, 0, 3, 2, 1]
    pack_store([(mol, i) for i in order], root / "full")
    info = compact_store(root / "full", root / "compact", PRODUCER, chunk=3)  # chunks with and without wide ones
    assert info["bytes_after"] < info["bytes_before"] and info["wide_molecules"] == 4
    full, compact = PackedStore(root / "full"), PackedStore(root / "compact")
    return full, compact, ToySpectra(full, np.random.default_rng(0)), root


def test_compact_store_clones_the_unchanged_columns_and_is_refused_again(stores):
    """The unchanged columns are clones, never hard links: a writer of the full store in place (`pack_store` over
    its own path) leaves the compact store as it was."""
    full, compact, _, root = stores
    for name, source in (("atom_feat", "atom_feat"), ("bonds", "bonds"), ("code", "code"), ("status", "status"),
                         ("f_lo", "frag_lo"), ("formula_mass", "formula_mass")):
        a, b = root / "compact" / f"{name}.npy", root / "full" / f"{source}.npy"
        assert a.stat().st_ino != b.stat().st_ino and a.read_bytes() == b.read_bytes()
    assert json.loads((root / "compact" / "packed.json").read_text())["compact"] is True
    assert compact.part is not None and compact.part.layout.producer == PRODUCER
    with pytest.raises(ValueError, match="compacted already"):
        compact_store(root / "compact", root / "again", PRODUCER)


def test_the_full_store_writers_refuse_a_compact_store_before_touching_it(stores, tmp_path):
    """The writers in place and the permute work on the full columns file by file: given a compact store (to write,
    or as `append_store`'s source), they refuse it, its files as they were."""
    full, compact, _, root = stores
    before = {p.name: p.read_bytes() for p in (root / "compact").iterdir()}
    for write in (lambda: append_store(root / "compact", full, np.arange(2)),
                  lambda: append_records(root / "compact", iter(())),
                  lambda: roll_back(root / "compact"),
                  lambda: permute_store(root / "compact", tmp_path / "permuted", np.arange(len(compact))[::-1])):
        with pytest.raises(ValueError, match="compact store"):
            write()
    assert {p.name: p.read_bytes() for p in (root / "compact").iterdir()} == before
    assert not (tmp_path / "permuted").exists() and not (tmp_path / "permuted.partial").exists()
    pack_store([(full, 0)], tmp_path / "grown")
    with pytest.raises(ValueError, match="compact store"):
        append_store(tmp_path / "grown", compact, np.arange(2))


def test_a_compact_store_has_no_full_columns(stores):
    """A reader of the full columns that does not know the part fails on the name, never reads a narrower dtype."""
    _, compact, _, _ = stores
    for name in ("formulas", "frag_hi", "frag_cuts", "frag_cut_bonds", "frag_formula"):
        with pytest.raises(AttributeError, match="compact store"):
            getattr(compact, name)
    full = stores[0]
    for name in ("frag_lo", "formula_mass"):  # the columns it holds as they are
        assert getattr(compact, name).dtype == getattr(full, name).dtype
        assert np.array_equal(getattr(compact, name), getattr(full, name))
    with pytest.raises(AttributeError):
        compact.nothing  # noqa: B018
    with pytest.raises(AttributeError):
        pack_store([(compact, 0)], stores[3] / "from-compact")


def test_a_compact_stores_records_are_the_full_stores(stores):
    full, compact, _, _ = stores
    assert len(full) == len(compact)
    for i in range(len(full)):
        for a, b in zip(full.fragments(i), compact.fragments(i), strict=True):
            assert a.dtype == b.dtype and np.array_equal(a, b)
        for a, b in zip(full.formula_table(i), compact.formula_table(i), strict=True):
            assert a.dtype == b.dtype and np.array_equal(a, b)
    assert np.array_equal(full.formula_counts(), compact.formula_counts())
    assert compact.formula_counts().dtype == np.uint8 and full.formula_counts().dtype == np.int16
    for name in ("atom_off", "frag_off", "formula_off", "status", "code", "code_off"):
        assert np.array_equal(getattr(full, name), getattr(compact, name)), name
    compact.read_ahead(np.arange(len(compact)))  # every column, the high words too


def item_sets(store, spectra):
    n = len(spectra.adduct_id)
    return [[(i, [(3 * i) % n, (3 * i + 1) % n]) for i in range(len(store))],
            [(1, [3, 5]), (4, [6]), (3, [0, 1, 2, 4]), (9, [7])],
            [(5, list(range(n)))]]


def ragged(store, ps, items, bs):
    from test_e2s_kpack import ragged_of

    return ragged_of(bs, store, ps, items)


def test_compact_batches_are_the_full_stores_byte_for_byte(stores):
    full, compact, spectra, _ = stores
    ps = PackedSpectra.build(spectra, max_peaks=64, power=0.5)
    for items in item_sets(full, spectra):
        items = sorted(items, key=lambda it: -int(full.atom_off[it[0] + 1] - full.atom_off[it[0]]))
        bs = _shape(full, spectra, items, slack=3, row_len=128)
        rs = ragged(full, ps, items, bs)
        # Into buffers of stale bytes (a reused ring's): a region the compact copies skipped would show.
        a = RaggedCollator(full, ps, rs)(*instances(items), out=np.full(rs.layout()[1], 0xA5, np.uint8))["buf"]
        b = RaggedCollator(compact, ps, rs)(*instances(items), out=np.full(rs.layout()[1], 0xA5, np.uint8))["buf"]
        assert torch.equal(a, b)
        wide = any(full.atom_off[m + 1] - full.atom_off[m] > fragpart.WIDE_ATOMS for m, _ in items)
        # A wide molecule's high words are in its batch (padding rows are left as found, so into zeros here).
        z = RaggedCollator(compact, ps, rs)(*instances(items), out=np.zeros(rs.layout()[1], np.uint8))["buf"]
        assert bool(rs.views(z)["frag_hi"].any()) == wide
        cs = CountShape(rs)
        a = CountCollator(full, ps, cs)(*instances(items), out=np.full(cs.layout()[1], 0xA5, np.uint8))["buf"]
        b = CountCollator(compact, ps, cs)(*instances(items), out=np.full(cs.layout()[1], 0xA5, np.uint8))["buf"]
        assert torch.equal(a, b)
        ref = Collator(spectra, bs, max_peaks=64)([(MoleculeSource(full, m), s) for m, s in items])["buf"]
        got = Collator(spectra, bs, max_peaks=64)([(MoleculeSource(compact, m), s) for m, s in items])["buf"]
        assert torch.equal(ref, got)


def test_a_compact_stores_row_bytes_are_what_it_holds(stores):
    """`kio.row_bytes` (the loader's read accounting) reads a compact store: each record's bytes as held, fewer
    than the full store's wherever the record has fragments or formulas."""
    from casmi.e2s.kio import row_bytes

    full, compact, _, _ = stores
    a, b = row_bytes(full), row_bytes(compact)
    assert (b < a).all() and (b > 0).all()
    want = sum(int(np.prod(x.shape)) * x.itemsize for x in compact.part.mapped.values()
               if x.ndim and x is not compact.part.mapped["f_off"] and x is not compact.part.mapped["formula_off"]
               and x is not compact.part.mapped["f_hi_off"])
    want += sum(compact._mapped[n].nbytes for n in ("atom_feat", "bonds", "bond_feat", "status", "code"))
    assert b.sum() == want


def test_a_reflinked_source_written_in_place_leaves_the_compact_store(tmp_path, stores):
    full, _, _, root = stores
    pack_store([(full, i) for i in range(len(full))], tmp_path / "src")
    compact_store(tmp_path / "src", tmp_path / "compact", PRODUCER)
    before = PackedStore(tmp_path / "compact").fragments(1)
    pack_store([(full, i) for i in reversed(range(len(full)))], tmp_path / "src")  # in place, over its own files
    after = PackedStore(tmp_path / "compact").fragments(1)
    assert all(np.array_equal(x, y) for x, y in zip(before, after, strict=True))


def test_gather_refuses_outputs_it_would_overrun(tmp_path):
    cols, atoms = dense(np.random.default_rng(7))
    fragpart.write(tmp_path / "part", cols, atoms, PRODUCER)
    part = fragpart.Part(tmp_path / "part")
    rows = np.arange(len(atoms))
    f = len(cols["frag_lo"])
    lo = np.empty(f, np.uint64)
    for bad in ({"cut_bonds": np.empty((f, MAX_K - 1), np.int16)}, {"cut_bonds": np.empty(f, np.int16)},
                {"hi": np.empty(f, np.int32)}, {"hi": np.empty(f - 1, np.uint64)}, {"cuts": np.empty(f, np.float32)}):
        with pytest.raises(ValueError):
            part.gather(rows, lo=lo, **bad)
    with pytest.raises(ValueError):
        part.gather(rows, lo=np.empty((f, 1), np.uint64))
    with pytest.raises(IndexError):
        part.gather(np.array([len(atoms)]), lo=lo)
    signed = np.empty(f, np.int64)  # a signed 64-bit mask holds the same bits
    part.gather(rows, lo=lo, hi=signed)
    assert np.array_equal(signed.view(np.uint64), cols["frag_hi"])


def test_fragment_formulas_past_uint16_are_written_wider(tmp_path):
    cols, atoms = dense(np.random.default_rng(8))
    cols["frag_formula"][-1] = 70_000
    layout = fragpart.write(tmp_path / "part", cols, atoms, PRODUCER, chunk=5)
    assert layout.frag_formula == "int32"
    part = fragpart.Part(tmp_path / "part")
    got, _ = gather_all(part, np.arange(len(atoms)))
    assert np.array_equal(got["formula"], cols["frag_formula"])


def test_a_dead_builds_leftovers_are_removed(tmp_path):
    cols, atoms = dense(np.random.default_rng(9))
    stale = tmp_path / ".part.tmp999999999"
    stale.mkdir()
    (stale / "f_hi.npy").write_bytes(b"x")
    fragpart.write(tmp_path / "part", cols, atoms, PRODUCER)
    assert not stale.exists() and (tmp_path / "part" / fragpart.MANIFEST).exists()


def test_a_layout_that_disagrees_with_its_arrays_is_refused(tmp_path):
    cols, atoms = dense(np.random.default_rng(10))
    fragpart.write(tmp_path / "part", cols, atoms, PRODUCER)
    meta = json.loads((tmp_path / "part" / fragpart.MANIFEST).read_text())
    (tmp_path / "part" / fragpart.MANIFEST).write_text(json.dumps(meta | {"formulas": "int16"}))
    with pytest.raises(ValueError, match="layout says"):
        fragpart.Part(tmp_path / "part")
