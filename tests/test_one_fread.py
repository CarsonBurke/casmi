"""F's table read (`casmi.one.fread`) and ftrain's run bindings, on small fixtures."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, replace

import numpy as np
import polars as pl
import pytest
from rdkit import Chem

from casmi.molstore import process_smiles
from casmi.one import fdata, fread, ftrain
from casmi.structure.graph import drawn_graph

SMILES = ("CC(=O)Oc1ccccc1C(=O)O", "CCN(CC)CCOC(=O)c1ccc(N)cc1", "C[N+](C)(C)CC(=O)[O-]", "OCC1OC(O)C(O)C(O)C1O")


def graph_cols(smiles) -> dict[str, np.ndarray]:
    """A drawn-graph store's columns (`casmi.structure.graph.GROUPS`) over these SMILES."""
    gs = [drawn_graph(Chem.MolFromSmiles(s)) for s in smiles]
    return {"status": np.zeros(len(gs), np.uint8), "atom": np.concatenate([a for a, _, _ in gs]),
            "atom_off": np.r_[0, np.cumsum([len(a) for a, _, _ in gs])], "bond": np.concatenate([b for _, b, _ in gs]),
            "bond_off": np.r_[0, np.cumsum([len(b) for _, b, _ in gs])], "bond_feat": np.concatenate([f for _, _, f in gs])}


class Packed:
    """A `PackedStore`'s reads of `process_smiles` records, formulas in mass order as `pack_store` lays them out."""

    def __init__(self, smiles, *, sort_mass=True):
        self.recs = []
        for s in smiles:
            r = process_smiles(s)
            if sort_mass:
                order = np.argsort(r.formula_mass, kind="mergesort")
                rank = np.empty(len(order), np.int64)
                rank[order] = np.arange(len(order))
                r.formulas, r.formula_mass, r.frag_formula = r.formulas[order], r.formula_mass[order], rank[r.frag_formula]
            self.recs.append(r)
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


@pytest.mark.parametrize("max_frags", [64, 4096])
def test_graph_record_is_the_packed_record(max_frags):
    """A record made from the drawn graph is field for field the one a packed store of the same SMILES gives,
    capped or not (so F reads a table's structures as it read its training structures)."""
    recs, packed = fread.GraphRecords(graph_cols(SMILES)), Packed(SMILES)
    registered = fread.RegisteredRecords(Packed(SMILES[::-1], sort_mass=False),
                                         {i: len(SMILES) - 1 - i for i in range(len(SMILES))})
    for i in range(len(SMILES)):
        a, b = fdata.record(recs, i, max_frags), fdata.record(packed, i, max_frags)
        c = fdata.record(registered, i, max_frags)
        assert (a is None) == (b is None)
        assert (b is None) == (c is None)
        if a is None:
            continue
        for name in a.__dataclass_fields__:
            x, y = getattr(a, name), getattr(b, name)
            assert np.array_equal(np.asarray(x), np.asarray(y)), (SMILES[i], name)
            assert np.array_equal(np.asarray(y), np.asarray(getattr(c, name))), (SMILES[i], name)


def test_graph_support():
    """Charge beyond +-1 or more hydrogens than the trunk's node classes leave a graph unread; the rest read."""
    cols = graph_cols(("CCO", "[O-2]", "C[N+](C)(C)C", "[NH4+]"))
    assert fread.graph_supported(cols, np.arange(4)).tolist() == [True, False, True, True]
    cols["status"][0] = 1
    assert not fread.graph_supported(cols, np.array([0]))[0]


def test_chunks_cover_each_instance_once_in_its_bucket():
    cols = graph_cols(("C" * 10, "C" * 30, "CCO"))
    rows = np.array([0, 0, 1, 2, 2, 2])
    out = fread.chunks(rows, cols["atom_off"])
    assert sorted(np.concatenate([inst for _, inst in out]).tolist()) == list(range(6))
    n_atoms = np.diff(cols["atom_off"])
    assert all(k == fdata.bucket_of(int(n_atoms[r])) for k, inst in out for r in rows[inst])
    assert len({k for k, _ in out}) > 1


def test_wide_wire_batch_preserves_peak_axis_and_output_slots():
    native = fdata.SHAPES[0]
    wide = replace(native, peaks=512, edges=4 * native.edges)
    batch = fdata.Batch.empty(wide, wire=True)

    output = fread.Stream._out(batch, [8, 3], shapes=(wide,))

    assert int(output["bucket"]) == 0
    view = fdata.wire_of(wide).views(output["buf"])
    assert view["peak_w"].shape == (wide.spectra, 512)
    assert view["slot"][:3].tolist() == [8, 3, -1]


def test_row_scores_sum_own_spectra_and_null_the_unread():
    t = pl.DataFrame({"graph": [0, 1, None, 2], "supported": [True, True, None, False],
                      "spec_id": [[5, 6], [5, 6], [5, 6], [5, 6]]})
    rows, specs = np.array([0, 0, 1, 1]), np.array([5, 6, 5, 6])
    ll = np.array([-1.0, -2.0, -0.5, np.nan])
    s = fread.row_scores(t, rows, specs, ll).to_list()
    assert s[0] == -3.0 and s[1] is None and s[2] is None and s[3] is None


def test_spellings_strip_specials(tmp_path):
    import json

    (tmp_path / "vocab.json").write_text(json.dumps({"tokens": ["<pad>", "<bos>", "<eos>", "C", "O", "c1"]}))
    np.save(tmp_path / "sp_tok.npy", np.array([1, 3, 3, 4, 2, 1, 3, 2], np.uint8))
    np.save(tmp_path / "sp_off.npy", np.array([0, 5, 8], np.int64))
    np.save(tmp_path / "c_sp.npy", np.array([0, 1, 2, 2], np.int64))
    pl.DataFrame({"ik14": ["A", "B", "C"], "spellings": [1, 1, 0], "canonical": [True, True, False]}).write_parquet(tmp_path / "cands.parquet")
    assert fread.spellings(tmp_path)["smiles"].to_list() == ["CCO", "C", None]


def test_full_due():
    r = ftrain.Recipe(steps=100, full_every=40)
    assert not ftrain.full_due(30, 0, r)
    assert ftrain.full_due(45, 0, r) and not ftrain.full_due(45, 45, r)
    assert not ftrain.full_due(70, 45, r) and ftrain.full_due(100, 45, r)
    r0 = ftrain.Recipe(steps=100, full_every=0)
    assert not ftrain.full_due(99, 0, r0) and ftrain.full_due(100, 0, r0) and not ftrain.full_due(100, 100, r0)


def test_holdout_bound_by_content(tmp_path, monkeypatch):
    p = tmp_path / "h.parquet"
    p.write_bytes(b"v3 table")
    monkeypatch.setattr(ftrain, "ROOT", tmp_path)
    ftrain.check_holdout(ftrain.Recipe(holdout="h.parquet", holdout_sha256=hashlib.sha256(b"v3 table").hexdigest()))
    with pytest.raises(AssertionError, match="binds"):
        ftrain.check_holdout(ftrain.Recipe(holdout="h.parquet"))


def test_drawing_smiles_is_the_writers_canonical_string():
    """The string `casmi.aligned.pack._spell` spells canonically: canonical drawing, stereo removed."""
    from casmi.chem import canonical_drawing
    from casmi.denovo.tokens import stereo_free

    for s in ("C[C@H](N)C(=O)O", "O=c1cccc[nH]1", "C[S+](C)[O-]", "[CH2]C=O"):
        want = Chem.MolToSmiles(stereo_free(canonical_drawing(Chem.MolFromSmiles(s))))
        assert fread.drawing_smiles([s]) == [want]
    assert fread.drawing_smiles(["not a smiles", None]) == [None, None]


def test_fill_scores_only_the_null_rows(tmp_path):
    import json

    def write(d, scores, step=7):
        (d / "scores").mkdir(parents=True)
        pl.DataFrame({"qid": [1, 1, 2], "ik14": ["A", "B", "C"], "score": scores},
                     schema={"qid": pl.UInt32, "ik14": pl.String, "score": pl.Float64}).write_parquet(d / "scores" / "f_ll.parquet")
        (d / "scores" / "f.json").write_text(json.dumps({"step": step, "run": "r", "prepare": {"cands": "c"}, "reads": []}))

    main, part = tmp_path / "main", tmp_path / "part"
    write(main, [-1.0, None, -3.0])
    write(part, [None, -2.0, None])
    fread.fill(main, part)
    assert pl.read_parquet(main / "scores" / "f_ll.parquet")["score"].to_list() == [-1.0, -2.0, -3.0]
    rec = json.loads((main / "scores" / "f.json").read_text())
    assert rec["unscored_rows"] == 0 and rec["fills"][0]["rows"] == 1
    write(other := tmp_path / "other", [-9.0, None, None])
    with pytest.raises(AssertionError, match="both"):
        fread.fill(main, other)


def test_lib_drops_are_a_function_of_the_step():
    r = ftrain.Recipe(lib_dropout=0.25)
    a = ftrain.lib_drops(r, 7, 4000)
    assert np.array_equal(a, ftrain.lib_drops(r, 7, 4000)) and not np.array_equal(a, ftrain.lib_drops(r, 8, 4000))
    assert abs(a.mean() - 0.25) < 0.03
    assert not ftrain.lib_drops(ftrain.Recipe(lib_dropout=0.0), 7, 100).any()
    assert ftrain.lib_drops(ftrain.Recipe(lib_dropout=1.0), 7, 100).all()


def test_restore_reads_a_predating_recipe_as_it_ran():
    old = {k: v for k, v in asdict(ftrain.Recipe()).items() if k != "lib_dropout"}
    assert ftrain.restore({"recipe": old}).lib_dropout == 0.0
    assert ftrain.restore({"recipe": asdict(ftrain.Recipe(lib_dropout=0.3))}).lib_dropout == 0.3


@pytest.mark.parametrize("save", [np.savez, np.savez_compressed])
def test_instance_arrays_keep_existing_layout(tmp_path, save):
    from casmi.one.fread_runtime import instance_arrays

    path = tmp_path / "instances.npz"
    rows = np.array([1, 2, 2, 4], dtype=np.int64)
    specs = np.array([9, 5, 8, 9], dtype=np.int32)
    save(path, row=rows, spec=specs)
    a, b = instance_arrays(path, "row", "spec")
    np.testing.assert_array_equal(a, rows, strict=True)
    np.testing.assert_array_equal(b, specs, strict=True)
    assert isinstance(a, np.memmap) == (save is np.savez)
    assert isinstance(b, np.memmap) == (save is np.savez)


def test_dynamic_workers_claim_each_chunk_once():
    from multiprocessing import get_context

    from casmi.one.fread_runtime import assigned_jobs

    jobs = list(range(9))
    cursor = get_context("forkserver").Value("q", 0)
    workers = [assigned_jobs(jobs, cursor, i, 2) for i in range(2)]
    # The second worker is free to pick up the next job while the first is busy.
    assert next(workers[0]) == 0
    assert list(workers[1]) == jobs[1:]
    assert list(workers[0]) == []


def test_serialized_raw_guard_preserves_compile_fallback():
    from casmi.one.fread_runtime import guarded_raw

    class Package:
        def guard_check(self, batch):
            return False

        def __call__(self, batch):
            pytest.fail("an incompatible package ran")

    packaged = {0: "raw.ptd"}
    made = []

    def fallback():
        made.append(True)
        return lambda batch: batch + 1

    forward = guarded_raw(Package(), fallback, packaged, 0)
    assert forward(3) == 4
    assert forward(4) == 5
    assert not packaged and len(made) == 1


def test_shared_jobs_keep_order_and_slot_dtype():
    from casmi.one.fread_runtime import SharedJobs

    original = [(2, np.array([3, 1, 4], np.int32)), (0, np.array([9], np.int32))]
    shared = SharedJobs(original)
    assert shared.indices.is_shared()
    assert len(shared) == len(original)
    for i, (bucket, slots) in enumerate(original):
        actual_bucket, actual_slots = shared[i]
        assert actual_bucket == bucket
        np.testing.assert_array_equal(actual_slots, slots, strict=True)


def test_coalesced_jobs_preserve_shapes_slots_and_worker_supply():
    from casmi.one.fread_runtime import coalesce_jobs

    tiny = [(1, np.array([i], dtype=np.int32)) for i in range(7)]
    dense = [(0, np.array([i], dtype=np.int32)) for i in range(7, 41)]
    last = [(1, np.array([41], dtype=np.int32))]
    result = coalesce_jobs(tiny + dense + last, workers=4)
    assert [bucket for bucket, _ in result] == [1] * 7 + [0] * 9 + [1]
    slots = np.concatenate([slot for _, slot in result])
    np.testing.assert_array_equal(slots, np.arange(42, dtype=np.int32), strict=True)
    assert max(len(slot) for _, slot in result) == 4


def test_fixed_lookup_padding_keeps_active_acquisitions(monkeypatch):
    import torch

    from casmi.one import fread_fixed

    monkeypatch.setattr(fread_fixed, "MAX_VIEWS", 4)
    monkeypatch.setattr(fread_fixed, "MAX_ACQUISITIONS", 3)
    model = torch.nn.Module()
    model.f = torch.nn.Module()
    ids = torch.tensor([1, 0, 0])
    cond = torch.tensor([[20.], [10.]], requires_grad=True)
    noise = torch.tensor([[5., 6.], [7., 8.]], requires_grad=True)
    slots = fread_fixed.bind(model, ids, cond, noise)
    torch.testing.assert_close(slots, torch.tensor([1, 0, 0, 0, 0]))
    torch.testing.assert_close(model.f.acquisition(slots[:2]), cond.flip(0))
    torch.testing.assert_close(model.f.noise(slots[:2]), noise.flip(0))
    assert not model.f.acquisition.values.requires_grad
    assert not model.f.noise.values.requires_grad
    with pytest.raises(ValueError, match="exceeds"):
        fread_fixed.bind(model, torch.zeros(6, dtype=torch.long), cond, noise)


def test_raw_package_model_shares_weights_and_preserves_fallback_guards():
    import torch

    from casmi.one.fread_runtime import shared_model

    fallback = torch.nn.Linear(3, 2).eval()
    package = shared_model(fallback, requires_grad=False)
    assert not package.training and not fallback.training
    for original, compiled in zip(fallback.parameters(), package.parameters(), strict=True):
        assert original.data_ptr() == compiled.data_ptr()
        assert original.requires_grad and not compiled.requires_grad


def test_frozen_cache_replaces_inductor_default_but_keeps_custom_cache(tmp_path, monkeypatch):
    import os

    from torch._inductor.runtime.cache_dir_utils import default_cache_dir

    monkeypatch.setattr(fread, "ROOT", tmp_path)
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", default_cache_dir())
    cache = fread.frozen_cache_dir()
    assert cache == tmp_path / "data/cache/torchinductor_f0_step4737"
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(cache)

    custom = tmp_path / "custom"
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(custom))
    assert fread.frozen_cache_dir() == cache
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(custom)

def test_fragment_manifest_must_cover_each_requested_graph(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from casmi import molstore

    np.savez(tmp_path / "instances.npz", row=np.array([4, 12]), spec=np.array([0, 1]))
    np.savez(tmp_path / "fragment_rows.npz", sid=np.array([4, 7]), mrow=np.array([8, 14]))
    monkeypatch.setattr(molstore, "mol_cache", lambda: None)
    monkeypatch.setattr(molstore, "MolStore", lambda cache: SimpleNamespace(
        status=None, atoms=None, bond_arrays=None,
    ))
    with pytest.raises(ValueError, match="missing a requested graph"):
        next(iter(fread.Stream(tmp_path, [])))
