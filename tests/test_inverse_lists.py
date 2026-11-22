"""The same-formula list objective of the inverse model (`casmi.inverse.lists`) and what it needs elsewhere: shared
candidate lists in the batch layout and model, mined/generated decoy sources, the evaluation's shared units,
domain dropout and the serving domain, and the split binding of a run started from a whole model."""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from test_inverse import JOINT, SMILES, TOY, ToySpectra, plant_fragment_ions, slot_formulas

from casmi.data.domains import DOMAIN_INDEX
from casmi.inverse.data import FingerprintStore, InverseShape, MolBatch, build_fp_store, collate_spectra
from casmi.inverse.model import InverseConfig, InverseModel
from casmi.molgraph import GraphStore, encode
from casmi.spectra import LIB_INDEX, MAX_CE_VALUES


@pytest.fixture(scope="module")
def store(tmp_path_factory) -> FingerprintStore:
    out = tmp_path_factory.mktemp("fp")
    build_fp_store(SMILES, out, workers=2, chunk=2)
    return FingerprintStore.load(out)


@pytest.fixture(scope="module")
def graphs() -> GraphStore:
    parts = [encode(s) for s in SMILES]
    return GraphStore(np.concatenate(parts), np.r_[0, np.cumsum([len(p) for p in parts])].astype(np.int64))


def test_shared_lists_score_each_pair_as_the_training_layout(store, graphs):
    """A (spectrum, molecule) pair's cross logit, fragment evidence included, is the same whether the spectrum owns
    its slots (training layout) or names them in a list it shares with other spectra (`pair_mol`)."""
    torch.manual_seed(0)
    model = InverseModel(InverseConfig(**TOY, dropout=0.0, zero_init=False, **JOINT, fragment_cuts=2)).eval()
    spectra = ToySpectra(4, np.random.default_rng(7))
    plant_fragment_ions(spectra, 0, SMILES[1], 4, np.random.default_rng(0))
    own = InverseShape(spectra=2, rows=2, row_len=40, peaks=32, mols=7, entries=1024, ce_values=MAX_CE_VALUES,
                       graph_rows=3, graph_row_len=24, cross_peaks=8, fragment_cuts=2)
    shared = InverseShape(spectra=2, rows=2, row_len=40, peaks=32, mols=4, entries=1024, ce_values=MAX_CE_VALUES,
                          graph_rows=3, graph_row_len=24, cross_peaks=8, fragment_cuts=2, pairs=3)
    rows = np.array([1, 4, 6])
    formulas = slot_formulas(np.r_[rows, rows], np.arange(6), 2, 3)
    buf, _ = own.collate(spectra, [0, 2], MolBatch(store.gather(np.r_[rows, rows]), np.arange(6), None, graphs,
                                                   np.r_[rows, rows]), formulas=formulas)
    pair_mol = np.array([[0, 1, 2], [2, 0, -1]])  # spectrum 2's list: molecules 6, 1 and an empty slot
    buf2, _ = shared.collate(spectra, [0, 2], MolBatch(store.gather(rows), np.arange(3), None, graphs, rows),
                             formulas=formulas, pair_mol=pair_mol, pair_pos=np.array([0, 1]))
    with torch.no_grad():
        a, b = model(own.views(buf)), model(shared.views(buf2))
    assert torch.allclose(a["cross"][0], b["cross"][0], atol=1e-5)
    assert torch.allclose(a["cross"][1, 2], b["cross"][1, 0], atol=1e-5)
    assert torch.allclose(a["cross"][1, 0], b["cross"][1, 1], atol=1e-5)
    assert torch.allclose(a["mol"][:3], b["mol"][:3], atol=1e-5)
    v = shared.views(buf2.numpy())
    assert (v["pair_mol"][1] == [2, 0, 3]).all() and (v["pair_pos"][:2] == [0, 1]).all()  # empty: the dummy
    assert (v["x_frag"][0, 0] == own.views(buf.numpy())["x_frag"][0, 0]).all()


def test_list_loss_matches_brute_force():
    """List: the own structure among the list's valid slots not sharing its key, by the joint score, each part
    alone and the in-batch retrieval score; spectra without a rival, invalid ones and ones with an invalid
    structure add nothing."""
    from casmi.inverse.lists import list_loss

    torch.manual_seed(0)
    S, C, M = 4, 3, 7
    out = {"spec": F.normalize(torch.randn(S, 8), dim=-1), "mol": F.normalize(torch.randn(M, 8), dim=-1),
           "cross": torch.randn(S, C)}
    pair_mol = torch.tensor([[0, 1, 2], [0, 1, 2], [3, 4, 6], [5, 6, 6]])
    pair_pos = torch.tensor([0, 1, 0, 0])
    mol_valid = torch.tensor([True, True, True, True, True, True, False])
    mol_hash = torch.tensor([10, 11, 12, 13, 13, 15, 0])  # molecule 4 shares spectrum 2's key
    batch = {"pair_mol": pair_mol, "pair_pos": pair_pos, "mol_valid": mol_valid, "mol_hash": mol_hash,
             "target_hash": torch.tensor([10, 11, 13, 15]), "spec_valid": torch.tensor([True, True, True, True])}
    scale = torch.tensor(10.0)
    loss, stats = list_loss(out, scale, batch, inv_weight=0.5, cross_weight=0.25, batch_weight=0.1)
    joint, inv, cross, full = [], [], [], []
    for i in range(2):  # spectrum 2's only rival shares its key, spectrum 3's list has no valid rival
        keep = [c for c in range(C) if mol_valid[pair_mol[i, c]] and
                (c == pair_pos[i] or mol_hash[pair_mol[i, c]] != batch["target_hash"][i])]
        bi = scale * out["mol"][pair_mol[i, keep]] @ out["spec"][i]
        x = out["cross"][i, keep]
        t = keep.index(int(pair_pos[i]))
        joint.append(-torch.log_softmax(bi + x, 0)[t])
        inv.append(-torch.log_softmax(bi, 0)[t])
        cross.append(-torch.log_softmax(x, 0)[t])
        target = int(pair_mol[i, pair_pos[i]])
        every = [m for m in range(M) if mol_valid[m] and (m == target or mol_hash[m] != batch["target_hash"][i])]
        full.append(-torch.log_softmax(scale * out["mol"][every] @ out["spec"][i], 0)[every.index(target)])
    expect = [torch.stack(x).mean() for x in (joint, inv, cross, full)]
    assert torch.allclose(stats[1], expect[0]) and torch.allclose(stats[3], expect[1])
    assert torch.allclose(stats[4], expect[2]) and torch.allclose(stats[5], expect[3])
    assert torch.allclose(loss, expect[0] + 0.5 * expect[1] + 0.25 * expect[2] + 0.1 * expect[3])
    assert torch.allclose(stats[6], torch.tensor(3.0))


class ToyMolecules:
    """A MoleculeData stand-in: structures 0..n-1 (formula m // 4, so four per formula; hash m), each with five
    generated, three hard and six mined same-formula rows and a formula decoy pool, hashes unique per row."""

    def __init__(self, n: int = 12, store: FingerprintStore | None = None):
        self.n, self.store = n, store
        self.formulas = [np.repeat(np.arange(n) // 4, 1)[:, None].astype(np.int16)] + [None] * 5
        self.hashes = [np.arange(n), 1000 + np.arange(40 * n), np.zeros(0, np.int64), 2000 + np.arange(3 * n),
                       3000 + np.arange(6 * n), 4000 + np.arange(5 * n)]
        self.enabled_sources = frozenset(range(6))
        self.ok = {k: np.ones(len(h), bool) for k, h in enumerate(self.hashes)}
        self.ok[5][::5] = False  # every structure's first generated row is held out

    @property
    def formula(self):
        return self.formulas[0]

    def _per_source(self, table, src, rows):
        return np.array([table[s][r] for s, r in zip(src.tolist(), rows.tolist(), strict=True)], np.int64)

    def owned_rows(self, source, m, train=True, same_formula=False):
        per = {3: 3, 4: 6, 5: 5}[source]
        rows = np.arange(per * m, per * m + per)
        return rows[self.ok[source][rows]] if train else rows

    def hard_rows(self, m, train=True):
        return self.owned_rows(3, m, train)

    def decoy_rows(self, m, train=True):
        f = m // 4
        return np.arange(40 * 4 * f, 40 * 4 * f + 40)


def test_list_batches_hold_group_structures_then_distinct_rivals():
    from casmi.inverse.lists import GENERATED, OWNER, ListBatches, Rivals
    from casmi.inverse.train import InverseTrainConfig

    mols = ToyMolecules()
    groups = {m: np.array([2 * m, 2 * m + 1]) for m in range(12)}
    cfg = InverseTrainConfig(objective="lists", batch_mols=8, list_groups=2, group_spectra=4, list_size=12,
                             list_hard=0.5, list_generated=0.6)
    ds = ListBatches(groups, mols, None, cfg, seed=0, weights=np.full(12, 1 / 12))
    # Mined rivals: four generated rows of each structure's own (row 5 m ..), the first of them held out, as in a
    # round mined under other masks: lists must never train it.
    lo = np.arange(12) * 4
    ds.rivals = Rivals(lo, lo + 4, np.full(48, GENERATED, np.int8), (5 * np.arange(12)[:, None] + np.arange(4)).ravel(), 0)
    for b in range(len(ds)):
        p = ds.plan(b)
        assert len(p["spec"]) == 8 and all(len(set(p["spec"][4 * a : 4 * a + 4])) == 4 for a in range(2))
        for a in range(2):
            mine = (p["slots"] >= a * 12) & (p["slots"] < (a + 1) * 12)
            src, rows = p["src"][mine], p["rows"][mine]
            members = rows[src == OWNER][:4]
            assert (src[:4] == OWNER).all() and len(set((members // 4).tolist())) == 1  # one formula
            keys = mols._per_source(mols.hashes, src, rows)
            assert len(set(keys.tolist())) == len(keys) == 12  # full list, one entry per metric key
            assert not (src == GENERATED).any() or mols.ok[5][rows[src == GENERATED]].all()
        for i in range(8):
            target_slot = p["pair_mol"][i, p["pair_pos"][i]]
            k = np.flatnonzero(p["slots"] == target_slot)[0]
            assert p["src"][k] == OWNER and mols.hashes[0][p["rows"][k]] == p["target"][i]
            assert groups[int(p["rows"][k])].tolist().count(p["spec"][i]) == 1  # its own structure's spectrum


def test_anchor_weights_balance_novelty_bins(tmp_path):
    import polars as pl

    from casmi.inverse.lists import anchor_weights
    from casmi.inverse.train import InverseTrainConfig

    pl.DataFrame({"mol_id": np.arange(10), "maxsim_train": [0.9] * 8 + [0.3, 0.5]}).write_parquet(tmp_path / "n.parquet")
    cfg = InverseTrainConfig(novelty="n.parquet", novelty_balance=1.0)
    w = anchor_weights(np.arange(10), cfg, np.zeros(0, np.int64), tmp_path)
    assert np.isclose(w[:8].sum(), 1 / 3) and np.isclose(w[8], 1 / 3) and np.isclose(w[9], 1 / 3)
    cfg.novelty_balance = 0.0
    assert np.allclose(anchor_weights(np.arange(10), cfg, np.zeros(0, np.int64), tmp_path), 0.1)


def test_shared_evaluation_units_score_every_candidate_of_every_spectrum(store, tmp_path):
    """IsomerEval with shared lists: the spectra of a structure share units, and every (spectrum, candidate) score
    lands at that spectrum's candidate, as with one spectrum per unit."""
    import pyarrow as pa

    from casmi import receipt
    from casmi.inverse.provenance import file_stat
    from casmi.inverse.train import (
        DECOY,
        OWNER,
        InverseTrainConfig,
        IsomerEval,
        StagedContrastiveInputs,
        staged_batch_recipe,
    )

    class Mols(ToyMolecules):
        def fp_lengths(self, src, rows):
            return np.full(len(src), 4)

        def atoms(self, src, rows):
            return np.full(len(src), 3)

        def formula_of(self, src, rows):
            return np.zeros((len(src), 1), np.int16)

        def foreign_rows(self, m, train=True):
            return np.zeros(0, np.int64)

        def batch(self, src, rows, slots):
            return MolBatch(self.store.gather(np.zeros(len(src), np.int64)), slots, self._per_source(self.hashes, src, rows))

    mols = Mols(store=store)
    mols.enabled_sources = frozenset({0, 1, 3})
    spectra = ToySpectra(30, np.random.default_rng(3))
    mol_id = np.repeat(np.arange(10), 3)  # three spectra per structure
    shapes = {"own": InverseShape(spectra=8, rows=8, row_len=40, peaks=32, mols=8 * 5 + 1, entries=4096,
                                  ce_values=MAX_CE_VALUES),
              "shared": InverseShape(spectra=8, rows=8, row_len=40, peaks=32, mols=2 * 5 + 1, entries=4096,
                                     ce_values=MAX_CE_VALUES, pairs=5)}

    def forward(buf):  # spectrum embedding from its precursor m/z, molecule embedding from its key, as one-hots
        v = shape.views(buf)
        spec = torch.stack([torch.cos(v["precursor_mz"]), torch.sin(v["precursor_mz"])], 1)
        mol = torch.stack([torch.cos(v["mol_hash"].double() * 0.37), torch.sin(v["mol_hash"].double() * 0.37)], 1)
        return {"spec": spec.float(), "mol": mol.float()}

    results = {}
    for name, shape in shapes.items():
        ev = IsomerEval(np.arange(30), mol_id, mols, spectra, shape, per_mol=3, workers=0)
        if name == "shared":
            assert len(ev.units) < len(IsomerEval(np.arange(30), mol_id, mols, spectra, shapes["own"], 3, 0).units)
        bi, _ = ev.scores(forward, 1.0, "cpu")
        hashes = mols._per_source(mols.hashes, ev.cand_src, ev.cand_row)
        prec = spectra.precursor_mz[ev.specs[ev.cand_spec]].astype(np.float32)
        expect = np.cos(prec) * np.cos(hashes * 0.37) + np.sin(prec) * np.sin(hashes * 0.37)
        assert np.allclose(bi.numpy(), expect, atol=1e-4)
        assert (ev.cand_src[ev.first] == OWNER).all() and (ev.cand_src == DECOY).sum() == 30 * 40
        stage = tmp_path / name
        stage.mkdir()
        files = {}
        for i in range(len(ev)):
            path = stage / f"{i:08d}.lz4"
            path.write_bytes(pa.compress(ev[i]["buf"].numpy(), codec="lz4", asbytes=True))
            files[path.name] = {"stat": file_stat(path)}
        cfg = InverseTrainConfig()
        binding = ev.staged_binding({"split": "val"})
        receipt.write(stage / "manifest.json", {
            "format": 1, "codec": "lz4", "shape": shape.record(), "binding": binding,
            "recipe": staged_batch_recipe(cfg), "batch_bytes": shape.layout()[1],
            "steps_per_epoch": len(ev), "start_step": 0, "stop_step": len(ev), "outputs": files,
        })
        ev.staged = StagedContrastiveInputs(stage, cfg, shape, binding, len(ev))
        staged_bi, _ = ev.scores(forward, 1.0, "cpu")
        torch.testing.assert_close(staged_bi, bi, rtol=0.0, atol=0.0)
        results[name] = bi
    assert torch.allclose(results["own"], results["shared"])


def test_domain_dropout_and_serving_domain():
    """Joint dropout conditions both the library and the domain as unknown; serving conditions every spectrum as
    `serve_domain` (scoring-time state, not a checkpoint tensor)."""
    torch.manual_seed(0)
    cfg = InverseConfig(**TOY, zero_init=False, domain_dropout=1.0, lib_dropout=0.0, dropout=0.0)
    model = InverseModel(cfg)
    spectra = ToySpectra(4, np.random.default_rng(5))
    spectra.lib_id[:] = LIB_INDEX["enveda-180"]
    spectra.domain_id[:] = DOMAIN_INDEX["timstof"]

    def embed() -> torch.Tensor:
        with torch.no_grad():
            return model.spec(collate_spectra(spectra, [0, 1, 2, 3], 32, 64))

    dropped = embed()  # training mode, every spectrum dropped to unknown library and domain
    model.eval()
    model.spec.condition_all_as_unseen()
    model.spec.condition_domain_as("unknown")
    assert torch.allclose(dropped, embed())
    native = InverseModel(cfg).eval()
    native.load_state_dict(model.state_dict())  # strict: domain_as is no tensor of the checkpoint
    assert "spec.domain_as" not in model.state_dict()
    model.spec.condition_domain_as("")
    assert not torch.allclose(dropped, embed())
    with pytest.raises(AssertionError):
        InverseConfig(serve_domain="nowhere")


def test_run_from_a_whole_model_records_its_weaker_exclusions(tmp_path):
    from casmi.holdout import initialised_binding

    run = {"splits": {"a": "1"}, "held_out": "h", "queries": "q", "negatives": "manifest", "selected_on": None}
    masks = {"split_binding": run | {"negatives": ""}, "config": {"splits": "data/splits"}}
    assert initialised_binding(tmp_path / "x.pt", masks, run, "data/splits", "")["negatives"] == ""
    same = {"split_binding": dict(run), "config": {"splits": "data/splits"}}
    assert initialised_binding(tmp_path / "x.pt", same, run, "data/splits", "")["negatives"] == "manifest"
    legacy = {"config": {"splits": "data/splits"}}  # before bindings: its trainer's held-out-key masks
    assert initialised_binding(tmp_path / "x.pt", legacy, run, "data/splits", "")["negatives"] == ""
    other = {"split_binding": run | {"negatives": "another"}, "config": {"splits": "data/splits"}}
    with pytest.raises(ValueError):
        initialised_binding(tmp_path / "x.pt", other, run, "data/splits", "")
    with pytest.raises(ValueError):
        initialised_binding(tmp_path / "x.pt", masks, run | {"held_out": "other"}, "data/splits", "")


def test_run_under_a_containing_manifest_records_the_initialisers_exclusions(tmp_path):
    from casmi.holdout import initialised_binding
    from casmi.receipt import file_digest

    def record(path, value):
        np.save(path, value) if isinstance(value, np.ndarray) else path.write_bytes(value)
        return {"path": str(path), "sha256": file_digest(path)["sha256"]}

    split = record(tmp_path / "queries.parquet", b"q")
    table = record(tmp_path / "hard.parquet", b"t")

    def manifest(name, train, selection, extra=None):
        masks = {"corrected_exclusion_mask": record(tmp_path / f"{name}-train.npy", np.array(train)),
                 "selection_exclusion_mask": record(tmp_path / f"{name}-selection.npy", np.array(selection))}
        sources = {"hard": {"rows": 4, "table": table} | masks} | (extra or {})
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({"corrected_splits": {"queries.parquet": split}, "sources": sources}))
        return path, file_digest(path)["sha256"]

    initial, seen = manifest("initial", [True, False, False, False], [True, True, False, False])
    generated = {"rows": 2, "table": table, "corrected_exclusion_mask": {"path": "unread", "sha256": ""}}
    wider, wider_digest = manifest("wider", [True, True, False, False], [True, True, True, False], generated)
    narrower, narrower_digest = manifest("narrower", [False, True, False, False], [True, True, False, False])
    identity = {"splits": {"a": "1"}, "held_out": "h", "queries": "q", "selected_on": None}
    state = {"split_binding": identity | {"negatives": seen},
             "config": {"splits": "data/splits", "negative_exclusions": str(initial)}}

    run = identity | {"negatives": wider_digest}  # a source only the run masks is its own, never the initialiser's
    assert initialised_binding(tmp_path / "x.pt", state, run, "data/splits", None, wider)["negatives"] == seen
    with pytest.raises(ValueError, match="hard/corrected_exclusion_mask: 1 rows"):
        initialised_binding(tmp_path / "x.pt", state, identity | {"negatives": narrower_digest}, "data/splits",
                            None, narrower)
    initial.write_text(initial.read_text() + " ")  # no longer the manifest the initialiser trained under
    with pytest.raises(ValueError, match="cannot be checked"):
        initialised_binding(tmp_path / "x.pt", state, run, "data/splits", None, wider)


def test_v3_mined8x_recipe_parses_and_old_configs_canonicalise():
    from casmi.inverse.train import OBJECTIVE_DEFAULTS, InverseTrainConfig, canonical_objective_config

    cfg = InverseTrainConfig(mined=8, mined_retrieval=False)
    recorded = {k: v for k, v in asdict(cfg).items() if k not in OBJECTIVE_DEFAULTS or k in ("mined", "mined_retrieval")}
    assert canonical_objective_config(recorded) == asdict(cfg)
    shape = InverseShape(spectra=2, rows=1, row_len=8, peaks=1, mols=5, entries=8, ce_values=1)
    assert "pairs" not in shape.record() and "cross_only" not in shape.record()
    assert InverseShape(**shape.record()) == shape


def test_list_recipes_need_a_manifest_and_never_select_on_evaluation_queries():
    from casmi.inverse.train import InverseTrainConfig, validate_objective_config

    lists = dict(objective="lists", batch_mols=256, list_groups=64, group_spectra=4,
                 model=InverseConfig(mol_tower="graph"))
    validate_objective_config(InverseTrainConfig(**lists, negative_exclusions="exclusions.json"))
    with pytest.raises(ValueError, match="manifest"):
        validate_objective_config(InverseTrainConfig(**lists))
    with pytest.raises(ValueError, match="evaluation queries"):
        validate_objective_config(InverseTrainConfig(select="npx_sf_mrr"))


def test_rival_rounds_belong_to_their_attempt(tmp_path):
    from casmi.inverse.lists import GENERATED, Rivals

    lo = np.arange(3)
    for step in (0, 1500):
        Rivals(lo, lo + 1, np.full(3, GENERATED, np.int8), lo + step, step).save(Rivals.path(tmp_path, "a", step))
    assert Rivals.latest(tmp_path, "b", 3000) is None  # a fresh start never reads an earlier attempt's rounds
    assert Rivals.latest(tmp_path, "a", 1499).step == 0
    latest = Rivals.latest(tmp_path, "a", 3000)
    assert latest.step == 1500 and latest.of(2)[1].tolist() == [1502]


@pytest.mark.gpu
def test_mined_rivals_are_trainable_distinct_and_best_first(store, graphs):
    """`mine_rivals` (compiled, bf16, loader workers): each structure's rivals are trainable molecules of its mining
    pool, one per metric key and never its own, at most `refresh_keep`, in decreasing retrieval score."""
    from casmi.inverse.lists import ListBatches, Rivals, _MiningBlocks, mine_rivals
    from casmi.inverse.train import InverseTrainConfig, MoleculeData

    valid = np.array([0, 1, 2, 3, 4, 6])  # SMILES rows with a graph

    class Fingerprints:  # a source's rows, as the SMILES of their graph rows (one molecule per graph row)
        def __init__(self, graph_rows):
            self.graph_rows = graph_rows

        def gather(self, rows):
            return store.gather(self.graph_rows[rows])

    class Mols(ToyMolecules):
        _per_source, fp_lengths, atoms, batch = (MoleculeData._per_source, MoleculeData.fp_lengths,
                                                 MoleculeData.atoms, MoleculeData.batch)

        def __init__(self):
            super().__init__()
            self.graphs = graphs
            self.graph_rows = [valid[(h % 7) % len(valid)].astype(np.int64) for h in self.hashes]
            self.fps = [Fingerprints(g) for g in self.graph_rows]
            self.fp_len = [store.lengths(g) for g in self.graph_rows]

    torch.manual_seed(0)
    device = torch.device("cuda")
    model = InverseModel(InverseConfig(**TOY, **JOINT)).to(device)
    mols = Mols()
    spectra = ToySpectra(24, np.random.default_rng(5))
    groups = {m: np.array([2 * m, 2 * m + 1]) for m in range(12)}
    cfg = InverseTrainConfig(objective="lists", batch_mols=8, list_groups=2, group_spectra=4, list_size=12,
                             refresh_keep=5, refresh_spectra=2, max_peaks=32, row_len=40)
    ds = ListBatches(groups, mols, spectra, cfg, seed=0, weights=np.full(12, 1 / 12))
    rivals = mine_rivals(model, ds, cfg, device, step=0, workers=2)
    assert isinstance(rivals, Rivals) and rivals.step == 0 and model.training

    # The reference: fp32 eager scores of every pool molecule against the same query spectra.
    model.eval()
    rng = np.random.default_rng((cfg.seed, 0))
    chosen = {m: rng.choice(groups[m], 2, replace=False) for m in ds.by_class.tolist()}
    with torch.no_grad():
        query = {m: F.normalize(model.spec.encode({k: v.to(device) for k, v in collate_spectra(
            spectra, c.tolist(), 32, 40).items()})[0].sum(0), dim=-1) for m, c in chosen.items()}
    blocks = _MiningBlocks(ds, InverseShape(spectra=1, rows=1, row_len=8, peaks=1, mols=1, entries=1, ce_values=1),
                           2048, cfg.seed * 1_000_003)
    pool_rng = np.random.default_rng((blocks.seed, 0))
    shape = InverseShape(spectra=1, rows=1, row_len=8, peaks=1, mols=257, entries=1 << 14, ce_values=1,
                         graph_rows=64, graph_row_len=24)
    for m in ds.by_class.tolist():
        pool_src, pool_rows = blocks.pool(m, pool_rng)
        src, row = rivals.of(m)
        assert 0 < len(src) <= cfg.refresh_keep and ds.trainable(src.astype(np.int64), row).all()
        keys = mols._per_source(mols.hashes, src.astype(np.int64), row)
        assert len(set(keys.tolist())) == len(keys) and mols.hashes[0][m] not in keys
        assert set(zip(src.tolist(), row.tolist(), strict=True)) <= set(zip(pool_src.tolist(), pool_rows.tolist(), strict=True))
        buf, _ = shape.collate(None, [], mols.batch(src.astype(np.int64), row, np.arange(len(src))))
        with torch.no_grad():
            emb = model.molecules(shape.views(buf.to(device)))[0][: len(src)]
        score = (emb @ query[m]).cpu().numpy()
        assert (np.diff(score) <= 2e-2).all(), score  # best first, up to bf16
    model.train()
