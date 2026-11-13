"""E2S masks, corruption, batches and model on toy molecules: every entry scored once, nothing leaking through
padding, atom order, the unconditional role or the other copies of a slot."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from rdkit import Chem

from casmi.chem import PROTON
from casmi.data.domains import DOMAIN_INDEX
from casmi.e2s import data as ed
from casmi.e2s import flow as fl
from casmi.e2s import graphs as gr
from casmi.e2s.coupling import couple_tensors, permuted
from casmi.e2s.model import E2SConfig, E2SModel
from casmi.e2s.score import contrast_sums, copy_sums, model_inputs, top_pairs, tournament
from casmi.e2s.train import STATS, flow_stats, summarise
from casmi.inverse.annotate import formula_counts
from casmi.spectra import LIB_INDEX, MAX_CE_VALUES, AdductVocab

MOLS = {  # SMILES -> formula
    "CC(=O)Oc1ccccc1C(=O)O": "C9H8O4",  # aspirin
    "O=C(O)c1ccccc1OC(C)=O": "C9H8O4",  # the same structure, drawn otherwise
    "COC(=O)c1ccccc1C(=O)O": "C9H8O4",  # an isomer
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C": "C8H10N4O2",  # caffeine
    "C1CC1CCN": "C5H11N",
    "CC[N+](=O)[O-]": "C2H5NO2",
}
ATOMS = 16


def molecule(smiles: str) -> gr.MolTensors:
    t = gr.tensors(smiles)
    assert not isinstance(t, str)
    return t


class ToySpectra:
    """Minimal stand-in for SpectrumStore: `per` random spectra per molecule."""

    def __init__(self, masses: list[float], per: int, rng: np.random.Generator):
        self.adducts = AdductVocab(["[M+H]+", "[M+Na]+"])
        n = len(masses) * per
        self.mol_id = np.repeat(np.arange(len(masses)), per)
        self.adduct_id = rng.integers(0, 2, n)
        self.lib_id = np.full(n, LIB_INDEX["gnps"])
        self.domain_id = np.full(n, DOMAIN_INDEX["qtof"])
        self.precursor_mz = np.repeat(masses, per) + PROTON
        self.ce = np.full((n, MAX_CE_VALUES), np.nan, np.float32)
        self.ce[:, 0] = 30.0
        self._peaks = [(np.sort(rng.uniform(40, p, 12)), rng.uniform(0.01, 1, 12).astype(np.float32))
                       for p in self.precursor_mz]

    def peaks(self, s: int):
        return self._peaks[s]


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """Graphs and spectra of `MOLS`, a train loader over them and a small random model."""
    monkey = pytest.MonkeyPatch()
    monkey.setattr(gr, "CACHE", tmp_path_factory.mktemp("cache"))
    graphs = gr.Graphs()
    smiles = pl.Series("smiles", list(MOLS))
    rows = graphs.rows(smiles, workers=2)
    monkey.undo()
    rng = np.random.default_rng(0)
    spectra = ToySpectra([100.0 + 10 * i for i in range(len(MOLS))], 3, rng)
    mols = SimpleNamespace(graphs=graphs, rows=rows, atoms=graphs.atoms(rows), formula=formula_counts(list(MOLS.values())),
                           e180_only=np.zeros(len(MOLS), bool))
    shape = ed.E2SShape(queries=2, copies=6, atoms=ATOMS, spectra=2, peaks=12, cross=8)
    groups = {m: np.flatnonzero(spectra.mol_id == m) for m in range(len(MOLS))}
    batches = ed.TrainBatches(groups, mols, spectra, None, [shape], fl.FlowConfig(), twins=2, e180_share=1.0, seed=0)
    torch.manual_seed(0)
    cfg = E2SConfig(trunk_model={"d_model": 32, "n_layers": 1, "n_heads": 2, "d_embed": 16}, d_single=32, d_pair=16,
                    blocks=2, heads=2, d_tri=8, d_peak_atom=8, rrwp=4)
    model = E2SModel(cfg).eval()
    for p in model.parameters():  # the zero-initialised outputs too: every path carries signal
        torch.nn.init.normal_(p, std=0.2)
    return SimpleNamespace(graphs=graphs, rows=rows, spectra=spectra, mols=mols, shape=shape, batches=batches, model=model)


def tensors(buf: np.ndarray, shape: ed.E2SShape) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v.copy()) for k, v in shape.views(buf).items()}


@pytest.mark.parametrize("smiles", list(MOLS))
@pytest.mark.parametrize("how", fl.PARTITIONS)
def test_partition_scores_every_entry_exactly_once(smiles, how):
    bonds = molecule(smiles).bonds
    n = len(bonds)
    steps = fl.partition(bonds, fl.FlowConfig(partition=how, parts=4), np.random.default_rng(1))
    hidden, masks = [h for h, _ in steps], [s for _, s in steps]
    assert 0 < len(masks) <= 4 and all(len(m) for m in masks)
    assert all(np.array_equal(m.pair, m.pair.T) and not m.pair.diagonal().any() for m in masks + hidden)
    assert (sum(m.pair.astype(int) for m in masks) == 1 - np.eye(n, dtype=int)).all()
    assert (sum(m.node.astype(int) for m in masks) == 1).all()
    assert sum(len(m) for m in masks) == fl.n_entries(n)
    assert all((h.pair >= s.pair).all() and (h.node >= s.node).all() for h, s in steps)  # scored among the hidden


@pytest.mark.parametrize("smiles", list(MOLS))
def test_nested_steps_are_the_chain_rule_over_blocks_grown_from_the_first(smiles):
    bonds = molecule(smiles).bonds
    n = len(bonds)
    steps = fl.partition(bonds, fl.FlowConfig(parts=4), np.random.default_rng(2))
    assert len(steps[0][0]) == fl.n_entries(n)  # the first step sees nothing of the molecule
    placed = np.zeros(n, bool)
    for b, (hidden, scored) in enumerate(steps):
        block = scored.node
        # Hidden: every entry touching an atom not placed yet; scored: those of them that touch no later block.
        assert np.array_equal(hidden.node, ~placed)
        assert np.array_equal(hidden.pair, (~placed[:, None] | ~placed[None]) & ~np.eye(n, dtype=bool))
        later = ~placed & ~block
        assert np.array_equal(scored.pair, hidden.pair & ~later[:, None] & ~later[None])
        if b + 1 < len(steps):  # what is left after a step is what the next one hides
            assert np.array_equal(steps[b + 1][0].pair, hidden.pair & ~scored.pair)
        placed |= block
    assert placed.all()
    # Each block is bonded to those before it wherever the molecule lets it be (one component here).
    order = fl.ordered_blocks(bonds, 4, np.random.default_rng(3))
    for b in range(1, order.max() + 1):
        assert (bonds[order == b][:, order < b] > 0).any()


def test_block_training_masks_are_steps_of_the_chain_rule():
    bonds = molecule("CC(=O)Oc1ccccc1C(=O)O").bonds
    cfg = fl.FlowConfig(kinds=(0.0, 0.0, 1.0, 0.0), parts=4)
    sizes = set()
    for seed in range(40):
        mask, kind = fl.training_mask(bonds, cfg, np.random.default_rng(seed))
        assert kind == fl.BLOCK
        # An atom set with every entry touching it: a suffix of some block order.
        assert np.array_equal(mask.pair, (mask.node[:, None] | mask.node[None]) & ~np.eye(len(bonds), dtype=bool))
        sizes.add(int(mask.node.sum()))
    assert len(bonds) in sizes and min(sizes) < len(bonds) / 2  # from the whole molecule down to its last block


def test_ring_classes_read_visible_bonds_only():
    t = molecule("C1CC1CCc1ccccc1")
    n = len(t)
    ring = np.zeros((n, n), np.uint8)
    fl.ring_classes(t.bonds, n, ring)
    assert set(ring[:3, :3][t.bonds[:3, :3] > 0]) == {1}  # the three-ring
    assert ring[2, 3] == ring[3, 4] == 0  # the chain
    assert set(ring[5:, 5:][t.bonds[5:, 5:] > 0]) == {4}  # the six-ring
    hidden = t.bonds.copy()
    hidden[0, 1] = hidden[1, 0] = fl.MASK_BOND
    ring[:] = 0
    fl.ring_classes(hidden, n, ring)
    assert not ring[:3, :3].any()  # a masked bond closes no ring


def test_corruption_hides_masked_entries_and_keeps_their_values_as_targets():
    t = molecule("CC[N+](=O)[O-]")
    n = len(t)
    shape = ed.E2SShape(queries=1, copies=1, atoms=8)
    _, v = shape.empty()
    inside = np.zeros(n, bool)
    inside[[2, 3]] = True
    mask = fl.region_mask(inside)
    fl.Corruption(fl.FlowConfig()).write(v, 0, t.element, t.hs, t.charge, t.bonds, mask, np.random.default_rng(0))
    pair_in, pair_out = v["pair_in"][0, :n, :n], v["pair_out"][0, :n, :n]
    assert (pair_in[mask.pair] == fl.MASK_BOND).all()
    assert (pair_in[~mask.pair] % fl.PAIR_RING == t.bonds[~mask.pair]).all()
    assert (pair_out % fl.SCORED == t.bonds).all() and ((pair_out >= fl.SCORED) == mask.pair).all()
    assert (v["atom_in"][0, :n, 0] == t.element).all()
    assert (v["atom_in"][0, :n, 1][mask.node] == fl.MASK_HS).all() and (v["atom_in"][0, :n, 2][mask.node] == fl.MASK_CHARGE).all()
    assert (v["atom_in"][0, :n, 1][~mask.node] == t.hs[~mask.node]).all()
    out = v["atom_out"][0, :n]
    assert (out % fl.HS_RADIX == t.hs).all() and (out % fl.SCORED // fl.HS_RADIX == t.charge + fl.MAX_CHARGE).all()
    assert ((out >= fl.SCORED) == mask.node).all()
    assert v["c_atoms"][0] == n and v["c_frac"][0] == pytest.approx(len(mask) / fl.n_entries(n))
    assert not v["pair_out"][0, n:].any() and not v["atom_out"][0, n:].any()  # padding is never scored


def test_log_likelihood_counts_each_masked_entry_once():
    t = molecule("CC(=O)Oc1ccccc1C(=O)O")
    shape = ed.E2SShape(queries=1, copies=1, atoms=ATOMS)
    _, v = shape.empty()
    hidden, mask = fl.partition(t.bonds, fl.FlowConfig(parts=3), np.random.default_rng(0))[1]
    assert len(mask) < len(hidden)
    fl.Corruption(fl.FlowConfig()).write(v, 0, t.element, t.hs, t.charge, t.bonds, hidden, np.random.default_rng(0), mask)
    assert ((v["pair_in"][0, :len(t), :len(t)] % fl.PAIR_RING == fl.MASK_BOND) == hidden.pair).all()
    assert v["c_frac"][0] == pytest.approx(len(hidden) / fl.n_entries(len(t)))
    ll = fl.log_likelihood(torch.zeros(1, ATOMS, ATOMS, gr.N_BOND_TYPES), torch.zeros(1, ATOMS, fl.N_HS),
                           torch.zeros(1, ATOMS, fl.N_CHARGE), torch.from_numpy(v["pair_out"]), torch.from_numpy(v["atom_out"]))
    pairs, nodes = int(np.triu(mask.pair, 1).sum()), int(mask.node.sum())
    assert ll["bonds"].item() == pairs and ll["nodes"].item() == nodes
    assert ll["n_bonded"].item() == int(np.triu(mask.pair & (t.bonds > 0), 1).sum())
    assert ll["bond"].item() == pytest.approx(-pairs * np.log(gr.N_BOND_TYPES), rel=1e-5)
    assert ll["node"].item() == pytest.approx(-nodes * (np.log(fl.N_HS) + np.log(fl.N_CHARGE)), rel=1e-5)


def test_rival_mask_holds_the_rival_region():
    t = molecule("CC(=O)Oc1ccccc1C(=O)O")
    rival = np.zeros(len(t), bool)
    rival[[1, 2]] = True
    cfg = fl.FlowConfig(kinds=(1.0, 0.0, 0.0, 0.0))
    rng = np.random.default_rng(0)
    for _ in range(20):
        mask, kind = fl.training_mask(t.bonds, cfg, rng, rival)
        assert kind == fl.RIVAL and mask.node[rival].all() and mask.pair[1, 2]
        assert (mask.node <= (rival | (t.bonds[:, rival] > 0).any(1))).all()  # the region and a margin of its neighbours
    assert fl.training_mask(t.bonds, cfg, rng, None)[1] == fl.BALL


def test_masks_without_a_rival_are_sized_by_the_edits_at_the_molecules_size():
    t = molecule("CC(=O)Oc1ccccc1C(=O)O")  # 13 atoms: the second row
    sized = {"edit_sizes": ((12, (60,) * 11), (18, (5,) * 11), (96, (60,) * 11)), "kinds": (0.0, 0.0, 0.0, 1.0)}
    rng = np.random.default_rng(0)
    assert {len(fl.training_mask(t.bonds, fl.FlowConfig(small=0.0, **sized), rng)[0]) for _ in range(20)} == {5}
    small = {len(fl.training_mask(t.bonds, fl.FlowConfig(small=1.0, small_sizes=(2, 3), **sized), rng)[0]) for _ in range(40)}
    assert small == {2, 3}


def test_canonical_order_does_not_depend_on_the_atom_order():
    t = molecule("CN1C=NC2=C1C(=O)N(C(=O)N2C)C")
    rank, digest = gr.canonical(t)
    perm = np.random.default_rng(0).permutation(len(t))
    moved = gr.MolTensors(t.element[perm], t.charge[perm], t.hs[perm], t.bonds[perm][:, perm])
    moved_rank, moved_digest = gr.canonical(moved)
    assert digest == moved_digest and digest != gr.canonical(molecule("C1CC1CCN"))[1]
    # The same molecule in canonical order from either, so a mask made there is the same mask of the structure.
    order, moved_order = np.argsort(rank), np.argsort(moved_rank)
    assert np.array_equal(t.bonds[order][:, order], moved.bonds[moved_order][:, moved_order])
    assert np.array_equal(t.hs[order], moved.hs[moved_order])
    mask = fl.region_mask(np.arange(len(t)) < 4)
    back = mask.of_atoms(rank)
    assert np.array_equal(back.node[order], mask.node) and np.array_equal(back.pair[order][:, order], mask.pair)


def test_flow_loss_is_the_mean_over_copies_of_their_per_entry_means():
    ll = {"bond": torch.tensor([-10.0, -2.5, -7.0]), "bonds": torch.tensor([10.0, 5.0, 7.0]),
          "node": torch.tensor([-4.0, 0.0, -3.0]), "nodes": torch.tensor([2.0, 0.0, 1.0])}
    weight = torch.tensor([1.0, 1.0, 0.0])
    # Copy 0: pairs 1 nat an entry, nodes 2; copy 1 has pair entries alone; copy 2 has no weight.
    assert fl.flow_loss(ll, weight).item() == pytest.approx(((1 + 2) / 2 + 0.5) / 2)
    assert fl.flow_loss(ll, weight, node_weight=0.5).item() == pytest.approx(((1 + 0.5 * 2) / 1.5 + 0.5) / 2)
    assert fl.flow_loss(ll, torch.zeros(3)).item() == 0


def test_molecules_read_their_roles_from_the_corpus_and_the_splits(toy, tmp_path):
    keys = ["A", "A", "B", "C", "D", "E"]  # the two drawings of aspirin share a key
    libs = [["gnps"], ["enveda-180"], ["enveda-180", "gnps"], ["enveda-180"], ["gnps"], ["gnps"]]
    structures = tmp_path / "structures.parquet"
    pl.DataFrame({"mol_id": np.arange(len(MOLS)), "key": keys, "smiles": list(MOLS), "formula": list(MOLS.values()),
                  "libs": libs}).write_parquet(structures)
    pl.DataFrame({"key": ["C"]}).write_parquet(tmp_path / "queries.parquet")
    np.save(tmp_path / "train_excluded_mols.npy", np.array([0]))
    mols = ed.Molecules(tmp_path, structures, toy.graphs, workers=2)
    assert np.array_equal(mols.rows, toy.rows) and np.array_equal(mols.atoms, toy.mols.atoms)
    assert mols.e180_only.tolist() == [False, True, False, True, False, False]
    assert mols.held_out.tolist() == [True, True, False, True, False, False]  # by key: the other drawing too
    assert mols.queried.tolist() == [False, False, False, True, False, False]
    assert np.array_equal(mols.formula, toy.mols.formula)


def test_train_batches_are_reproducible_and_twins_share_their_input(toy):
    order = toy.batches.order()
    assert sorted(m for _, chunk in order for m in chunk.tolist()) == list(range(len(MOLS)))
    bucket, buf = toy.batches.build(1)
    assert bucket == 0 and np.array_equal(buf, toy.batches.build(1)[1])
    assert not np.array_equal(buf, toy.batches.build(0)[1])
    v = toy.shape.views(buf)
    M, U = toy.shape.copies, toy.batches.twins
    for q in range(toy.shape.queries):
        first, twin = slice(q * M, q * M + U), slice((q + 1) * M - U, (q + 1) * M)
        assert (v["c_role"][first] == ed.TWINNED).all() and (v["c_role"][twin] == ed.UNCOND).all()
        assert (v["c_role"][q * M + U : (q + 1) * M - U] == ed.COND).all()
        for name in ed.COPY_FIELDS:
            assert np.array_equal(v[name][first], v[name][twin])
    assert (v["c_weight"] == 1).all()
    assert ((v["pair_out"] >= fl.SCORED).any((1, 2)) | (v["atom_out"] >= fl.SCORED).any(1)).all()


def test_whole_batches_hold_every_molecule(toy):
    shape = ed.E2SShape(queries=4, copies=4, atoms=ATOMS, spectra=2, peaks=12, cross=8)
    groups = toy.batches.groups
    dropped = ed.TrainBatches(groups, toy.mols, toy.spectra, None, [shape], fl.FlowConfig(), 2, 1.0, 0)
    whole = ed.TrainBatches(groups, toy.mols, toy.spectra, None, [shape], fl.FlowConfig(), 2, 1.0, 0, whole=True)
    assert len(dropped) == len(dropped.order()) == 1 and len(whole) == len(whole.order()) == 2
    assert sorted(m for _, chunk in whole.order() for m in chunk.tolist()) == list(range(len(MOLS)))
    last = next(b for b, (_, chunk) in enumerate(whole.order()) if len(chunk) == 2)
    v = shape.views(whole.build(last)[1])
    filled = np.repeat(np.arange(shape.queries) < 2, shape.copies)
    assert (v["c_weight"] == filled).all() and not v["c_atoms"][~filled].any() and not v["x_valid"][2:].any()


def test_a_copy_reads_neither_padding_nor_the_other_copies(toy):
    buf = toy.batches.build(0)[1]
    batch = tensors(buf, toy.shape)
    with torch.no_grad():
        out = toy.model(batch)
        other = {k: v.clone() for k, v in batch.items()}
        n = int(batch["c_atoms"][0])
        # Copy 0's padding and every other copy's graph replaced by noise.
        for name in ("atom_in", "pair_in"):
            noise = torch.randint_like(other[name], 0, 3)
            other[name][1:] = noise[1:]
            other[name][0, n:] = noise[0, n:]
            if name == "pair_in":
                other[name][0, :, n:] = noise[0, :, n:]
        got = toy.model(other)
    assert torch.allclose(out["bond"][0, :n, :n], got["bond"][0, :n, :n], atol=1e-4)
    assert torch.allclose(out["hs"][0, :n], got["hs"][0, :n], atol=1e-4)
    assert not torch.allclose(out["bond"][1], got["bond"][1], atol=1e-4)


def test_a_batch_scores_the_same_in_a_wider_bucket(toy):
    """The atom bucket is only padding: a batch's outputs and its sums are those of the same copies at a wider
    shape, so the buckets of a run are a matter of speed."""
    batch = tensors(toy.batches.build(0)[1], toy.shape)
    wide_shape = replace(toy.shape, atoms=ATOMS + 8)
    wide = tensors(wide_shape.empty()[0], wide_shape)
    for name, value in batch.items():
        wide[name][tuple(slice(n) for n in value.shape)] = value
    with torch.no_grad():
        out, got = toy.model(batch), toy.model(wide)
    for name, value in out.items():
        assert torch.allclose(value, got[name][tuple(slice(n) for n in value.shape)], atol=1e-4), name
    assert torch.allclose(copy_sums(out, batch), copy_sums(got, wide), atol=1e-3)


def test_logits_follow_a_permutation_of_the_atoms(toy):
    batch = tensors(toy.batches.build(0)[1], toy.shape)
    n = int(batch["c_atoms"][0])
    perm = torch.cat([torch.randperm(n, generator=torch.Generator().manual_seed(0)), torch.arange(n, ATOMS)])
    moved = {k: v.clone() for k, v in batch.items()}
    moved["atom_in"][0] = batch["atom_in"][0][perm]
    moved["pair_in"][0] = batch["pair_in"][0][perm][:, perm]
    with torch.no_grad():
        out, got = toy.model(batch), toy.model(moved)
    assert torch.allclose(out["bond"][0][perm][:, perm], got["bond"][0], atol=1e-4)
    assert torch.allclose(out["charge"][0][perm], got["charge"][0], atol=1e-4)
    assert torch.allclose(out["bond"][0], out["bond"][0].transpose(0, 1), atol=1e-5)


def test_only_conditional_copies_read_the_spectrum(toy):
    batch = tensors(toy.batches.build(0)[1], toy.shape)
    swapped = {k: v.clone() for k, v in batch.items()}
    for name in ("tok_mz", "tok_int", "precursor_mz", "adduct_id"):
        swapped[name] = batch[name].flip(0)
    swapped["x_ann"][..., :2] += 1  # another subformula for every read token
    with torch.no_grad():
        out, got = toy.model(batch), toy.model(swapped)
    uncond = batch["c_role"] == ed.UNCOND
    assert uncond.any() and torch.equal(out["bond"][uncond], got["bond"][uncond])
    assert torch.equal(out["hs"][uncond], got["hs"][uncond])
    assert not torch.allclose(out["bond"][~uncond], got["bond"][~uncond], atol=1e-4)


def test_a_lit_prefix_reads_the_spectrum_as_the_roles_do(toy):
    batch = tensors(toy.batches.build(0)[1], toy.shape)
    lit = (batch["c_role"] < ed.UNCOND).view(toy.shape.queries, -1)
    n = int(lit[0].sum())
    assert 0 < n < lit.shape[1] and bool((lit == (torch.arange(lit.shape[1]) < n)).all())
    dark = batch | {"c_role": torch.full_like(batch["c_role"], ed.UNCOND)}
    with torch.no_grad():
        for by_role, by_prefix in ((toy.model(batch), toy.model(batch, n)), (toy.model(dark), toy.model(dark, 0))):
            for name in ("bond", "hs", "charge"):
                assert torch.allclose(by_role[name], by_prefix[name], atol=1e-4)


def test_every_loader_lights_the_prefix_of_a_slot_it_says(toy, judging):
    """What the training and scoring steps pass the model as `lit` is what the roles of the batch say, for
    every kind of batch: the copies holding a structure read the spectrum exactly in each slot's first
    `lit`, and the model's outputs on them are the role-masked ones."""
    flow = fl.FlowConfig(parts=4)
    table = ed.score_table(pl.DataFrame({"qid": [7, 7, 7, 9], "formula": ["C9H8O4"] * 3 + ["C5H11N"],
                                         "smiles": [list(MOLS)[i] for i in (0, 2, 1, 4)]}), toy.graphs, ATOMS)
    table = table.with_columns(pl.col("qid").cast(pl.UInt32))
    queries = pl.DataFrame({"qid": [7, 9], "spectra": [[0, 1], [12]]}, schema_overrides={"qid": pl.UInt32})
    duel = replace(toy.shape, alt=True)
    cases = [(judging.model, toy.shape, judging.batches.build(b)[1], judging.batches.lit(b)) for b in (0, 1)]
    for model, shape, ds in (
            (toy.model, toy.shape, ed.ScoreBatches(table, queries, toy.graphs, toy.spectra, toy.shape, flow, ed.COND)),
            (toy.model, toy.shape, ed.ScoreBatches(table, queries, toy.graphs, toy.spectra, toy.shape, flow, ed.UNCOND)),
            (judging.model, toy.shape, ed.JudgeBatches(table, queries, toy.graphs, toy.spectra, toy.shape, flow)),
            (toy.model, duel, ed.ContrastBatches(table, top_pairs(table, np.arange(4.0), 4), queries, toy.graphs,
                                                 toy.spectra, duel, flow))):
        cases.append((model, shape, ds.build(0), ds.lit))
    assert sorted({lit for *_, lit in cases}) == [0, 3, 4, 6]
    for model, shape, buf, lit in cases:
        batch = tensors(buf, shape)
        held = batch["c_atoms"] > 0
        prefix = (torch.arange(shape.copies) < lit).repeat(shape.queries)
        assert held.any() and bool(((batch["c_role"] < ed.UNCOND) == prefix)[held].all())
        with torch.no_grad():
            by_role, by_prefix = model(model_inputs(batch)), model(model_inputs(batch), lit)
        for name in by_role:
            assert torch.allclose(by_role[name][held], by_prefix[name][held], atol=1e-4), name


def test_gain_is_the_twins_log_likelihood_difference(toy):
    batch = tensors(toy.batches.build(0)[1], toy.shape)
    with torch.no_grad():
        out = toy.model(batch)
        _, stats = flow_stats(out, batch, 1.0)
        ll = fl.log_likelihood(out["bond"], out["hs"], out["charge"], batch["pair_out"], batch["atom_out"])
    total = (ll["bond"] + ll["node"]).numpy()
    role = batch["c_role"].numpy()
    want = (total[role == ed.TWINNED].sum() - total[role == ed.UNCOND].sum()) / (role == ed.TWINNED).sum()
    got = summarise(stats.tolist(), 1)
    assert len(stats) == len(STATS) and got["gain"] == pytest.approx(want, rel=1e-4, abs=1e-4)
    entries = (ll["bonds"] + ll["nodes"]).numpy()
    assert got["ce_uncond"] == pytest.approx(-total[role == ed.UNCOND].sum() / entries[role == ed.UNCOND].sum(), rel=1e-4)


def test_score_batches_score_each_row_once_under_masks_of_the_structure(toy):
    smiles = list(MOLS)[:3]
    table = pl.DataFrame({"qid": [0, 0, 1], "formula": ["C9H8O4"] * 3, "smiles": smiles}, schema_overrides={"qid": pl.UInt32})
    table = table.with_row_index("row").with_columns(pl.Series("graph", toy.rows[:3]),
                                                     pl.Series("n_atoms", toy.mols.atoms[:3].astype(np.int64)))
    queries = pl.DataFrame({"qid": [0, 1], "spectra": [[0, 1, 2], [3]], "key": ["a", "b"], "formula": ["C9H8O4"] * 2,
                            "mass": [180.0, 180.0]}, schema_overrides={"qid": pl.UInt32})
    flow = fl.FlowConfig(parts=4)
    shape = ed.E2SShape(queries=2, copies=8, atoms=ATOMS, spectra=2, peaks=12, cross=8)
    donors = ed.swap_donors(queries)
    assert donors == {0: 1, 1: 0}
    passes = {}
    for name, role, given in (("cond", ed.COND, None), ("uncond", ed.UNCOND, None), ("swap", ed.COND, donors)):
        ds = ed.ScoreBatches(table, queries, toy.graphs, toy.spectra, shape, flow, role, given)
        assert len(ds) == 1
        passes[name] = shape.views(ds.build(0))
    v = passes["cond"]
    entries = np.zeros(3, np.int64)
    scored = (np.triu(v["pair_out"] >= fl.SCORED, 1).sum((1, 2)) + (v["atom_out"] >= fl.SCORED).sum(1))
    np.add.at(entries, v["c_row"][v["c_row"] >= 0], scored[v["c_row"] >= 0])
    assert (entries == fl.n_entries(toy.mols.atoms[:3])).all()
    assert (v["c_weight"][v["c_row"] < 0] == 0).all() and (v["c_role"][v["c_row"] >= 0] == ed.COND).all()
    for name in ed.COPY_FIELDS:  # the same masks whatever the role and the spectra
        assert np.array_equal(v[name], passes["uncond"][name]) and np.array_equal(v[name], passes["swap"][name])
    assert (passes["uncond"]["c_role"][v["c_row"] >= 0] == ed.UNCOND).all()
    assert not np.array_equal(v["tok_mz"], passes["swap"]["tok_mz"])
    # Read through the usable spectra of a query that has any, through all of them otherwise.
    usable = np.zeros(len(toy.spectra.mol_id), bool)
    usable[1] = True
    ds = ed.ScoreBatches(table, queries, toy.graphs, toy.spectra, shape, flow, usable=usable)
    assert ds.unusable == {1} and [spec for _, spec, _ in ds.slots] == [[1], [3]]
    small, large = ed.by_bucket(table, [ed.E2SShape(1, 8, 12), shape])
    assert small[1]["n_atoms"].to_list() == [0, 0, 0] and large[1]["n_atoms"].to_list() == [13, 13, 13]


def test_a_structure_scores_the_same_however_its_smiles_is_written(toy):
    mol = Chem.MolFromSmiles("CN1C=NC2=C1C(=O)N(C(=O)N2C)C")
    smiles = ["CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "Cn1c(=O)c2c(ncn2C)n(C)c1=O", "O=c1n(C)c(=O)n(C)c2ncn(C)c12",
              Chem.MolToSmiles(mol, rootedAtAtom=5, canonical=False)]
    table = pl.DataFrame({"qid": [0] * 4, "formula": ["C8H10N4O2"] * 4, "smiles": smiles}, schema_overrides={"qid": pl.UInt32})
    table = ed.score_table(table, toy.graphs, ATOMS, workers=2)
    assert table["graph"].n_unique() == 4 and (table["n_atoms"] == 14).all()
    queries = pl.DataFrame({"qid": [0], "spectra": [[9, 10]]}, schema_overrides={"qid": pl.UInt32})
    flow = fl.FlowConfig(parts=4)
    shape = ed.E2SShape(queries=1, copies=16, atoms=ATOMS, spectra=2, peaks=12, cross=8)
    v = shape.views(ed.ScoreBatches(table, queries, toy.graphs, toy.spectra, shape, flow).build(0))
    assert not np.array_equal(v["pair_out"][:4], v["pair_out"][4:8])  # other atom orders
    batch = {k: torch.from_numpy(a.copy()) for k, a in v.items()}
    with torch.no_grad():
        sums = copy_sums(toy.model(batch), batch).numpy()
    rows = np.zeros((4, 4))
    np.add.at(rows, v["c_row"], sums)
    assert (rows[:, 2] + rows[:, 3] == fl.n_entries(14)).all()
    assert np.allclose(rows[:, :2], rows[0, :2], rtol=1e-4, atol=1e-3) and abs(rows[0, :2]).min() > 1
    # Mask by mask, not only in total: copy p of every drawing has the same entries and likelihood.
    per = sums.reshape(4, flow.parts, 4)
    assert np.allclose(per, per[0], rtol=1e-4, atol=1e-3)


def test_a_contrast_is_the_difference_of_two_chain_rule_scores_that_place_the_shared_part_first(toy):
    a, b = molecule("CC(C)C1CC1CCN"), molecule("CC(C)CC=CCCN")  # a ring opened into a double bond
    n = len(a)
    perm = couple_tensors(a, b, rounds=4).perm
    r = permuted(b, perm)  # b on a's atoms
    hidden, scored = fl.contrast(a, r)
    assert 0 < len(scored) < len(hidden) < fl.n_entries(n)
    assert (hidden.pair >= scored.pair).all() and not (a.bonds != r.bonds)[~hidden.pair].any()
    shape = ed.E2SShape(queries=1, copies=12, atoms=ATOMS, spectra=2, peaks=12, cross=8, alt=True)
    _, v = shape.empty()
    ed.write_query(v, 0, shape, toy.spectra, [0, 1], formula_counts(["C8H17N"])[0])
    corruption, rng = fl.Corruption(fl.FlowConfig()), np.random.default_rng(0)
    assert ed.write_contrast(v, 0, 1, corruption, a, r, rng)
    # The reversed pair as it would be run: b on its own atoms, a coupled to them by the same coupling.
    assert ed.write_contrast(v, 2, 3, corruption, b, permuted(a, np.argsort(perm)), rng)
    # Brute force: each of the two in two steps, the entries outside the region from nothing, then the region.
    everything = fl.region_mask(np.ones(n, bool))
    shared = fl.Mask(~hidden.pair & ~np.eye(n, dtype=bool), ~hidden.node)
    c = 4
    for t in (a, r):
        for role in (ed.COND, ed.UNCOND):
            for mask, target in ((everything, shared), (hidden, hidden)):
                corruption.write(v, c, t.element, t.hs, t.charge, t.bonds, mask, rng, target)
                v["c_role"][c], v["c_weight"][c] = role, 1.0
                c += 1
    assert np.array_equal(v["pair_in"][0], v["pair_in"][9]) and np.array_equal(v["atom_in"][0], v["atom_in"][9])
    batch = {k: torch.from_numpy(x.copy()) for k, x in v.items()}
    with torch.no_grad():
        out = toy.model(model_inputs(batch))
        d = contrast_sums(out, batch).numpy()
        ll = copy_sums(out, batch).numpy()
    assert (d[0, 2:] == [len(scored), 0]).all() and (d[1, 2:] == [0, len(scored)]).all()
    assert (d[0, 1], d[1, 0]) == (0, 0) and abs(d[0, 0]) > 0.1 and abs(d[0, 0] - d[1, 1]) > 0.01
    # Antisymmetric: the reversed pair's copies give the negative.
    assert d[2, 0] == pytest.approx(-d[0, 0], rel=1e-4, abs=1e-4) and d[3, 1] == pytest.approx(-d[1, 1], rel=1e-4, abs=1e-4)
    assert (ll[4:, 2] + ll[4:, 3]).reshape(4, 2).sum(1).tolist() == [fl.n_entries(n)] * 4  # every entry once
    score = ll[4:, :2].sum(1).reshape(2, 2, 2).sum(2)  # (molecule, role)
    assert score[0, 0] - score[1, 0] == pytest.approx(d[0, 0], rel=1e-4, abs=1e-4)
    assert score[0, 1] - score[1, 1] == pytest.approx(d[1, 1], rel=1e-4, abs=1e-4)
    # The shared part's step is the same for both: what they share is predicted from the same input.
    assert np.allclose(ll[[4, 6], :2], ll[[8, 10], :2], rtol=1e-5, atol=1e-5)
    # Two drawings of one structure differ nowhere: no copy.
    a, same = molecule("CC(=O)Oc1ccccc1C(=O)O"), molecule("O=C(O)c1ccccc1OC(C)=O")
    assert not ed.write_contrast(v, 0, 1, corruption, a, permuted(same, couple_tensors(a, same, rounds=4).perm), rng)


def test_contrast_batches_hold_a_querys_pairs_in_both_roles(toy):
    smiles = list(MOLS)[:4]
    table = pl.DataFrame({"qid": [0, 0, 0, 0], "formula": ["C9H8O4"] * 3 + ["C8H10N4O2"], "smiles": smiles},
                         schema_overrides={"qid": pl.UInt32})
    table = table.with_row_index("row").with_columns(pl.Series("graph", toy.rows[:4]),
                                                     pl.Series("n_atoms", toy.mols.atoms[:4].astype(np.int64)))
    queries = pl.DataFrame({"qid": [0], "spectra": [[0, 1, 2]]}, schema_overrides={"qid": pl.UInt32})
    pairs = top_pairs(table, np.array([1.0, 3.0, 2.0, 4.0]), 4)
    assert pairs.tolist() == [[0, 1], [0, 2], [1, 2]]  # every two of a formula; the other formula's row meets none
    assert top_pairs(table, np.array([1.0, 3.0, 2.0, 4.0]), 3).tolist() == [[1, 2]]  # of the top rows only
    assert top_pairs(table, np.array([1.0, np.nan, 2.0, 4.0]), 4).tolist() == [[0, 2]]  # of the scored rows only
    shape = ed.E2SShape(queries=1, copies=4, atoms=ATOMS, spectra=2, peaks=12, cross=8, alt=True)
    ds = ed.ContrastBatches(table, pairs, queries, toy.graphs, toy.spectra, shape, fl.FlowConfig())
    assert len(ds) == 2 and [list(members) for _, _, members in ds.slots] == [[0, 1], [2]]
    first, second = (shape.views(ds.build(b)) for b in range(2))
    # A slot's copies with the spectrum first (`lit` of them), their twins without it after, in the same order.
    assert ds.lit == 2 and first["c_row"].tolist() == [-1, 1, -1, 1]  # rows 0 and 1 are one structure: no contrast
    assert second["c_row"].tolist() == [2, -1, 2, -1]
    assert first["c_role"][[1, 3]].tolist() == [ed.COND, ed.UNCOND] and (first["c_weight"] == [0, 1, 0, 1]).all()
    for name in (*ed.COPY_FIELDS, "pair_alt", "atom_alt"):
        assert np.array_equal(first[name][1], first[name][3])
    differs = (first["pair_out"][1] >= fl.SCORED)
    assert differs.any() and np.array_equal(differs, first["pair_alt"][1] >= fl.SCORED)
    assert (first["pair_out"][1][differs] != first["pair_alt"][1][differs]).all()
    hidden = first["pair_in"][1] % fl.PAIR_RING == fl.MASK_BOND
    assert (hidden >= differs).all() and hidden.sum() > differs.sum()
    # A table whose bucket does not hold the pair's rows takes none of them.
    none = ed.ContrastBatches(table.with_columns(n_atoms=pl.lit(0)), pairs, queries, toy.graphs, toy.spectra, shape,
                              fl.FlowConfig())
    assert len(none) == 0


def test_tournament_reorders_the_rows_that_met_and_no_others():
    # Rows 0-2 of one class, 3-4 of another, 5 alone; D[a, b] > 0: a beats b.
    pairs = np.array([[0, 1], [0, 2], [1, 2], [3, 4]])
    d = np.array([-1.0, -3.0, 2.0, 0.0])
    score = np.array([5.0, 4.0, 3.0, 2.5, 6.0, 1.0])
    tour, combined = tournament(pairs, d, score)
    assert tour[:5].tolist() == [-2.0, 1.5, 0.5, 0.0, 0.0] and np.isnan(tour[5])
    # Row 1 wins its class and takes its best score, row 0 its worst; the tied class and the lone row stay.
    assert combined.tolist() == [3.0, 5.0, 4.0, 2.5, 6.0, 1.0]
    assert sorted(combined[:3]) == sorted(score[:3])
    none = tournament(np.zeros((0, 2), np.int64), np.zeros(0), score)
    assert np.isnan(none[0]).all() and np.array_equal(none[1], score)


def test_selected_spectra_span_adducts_and_energies():
    spectra = SimpleNamespace(adduct_id=np.array([0, 0, 0, 0, 0, 1, 1]),
                              ce=np.array([[10, np.nan], [20, np.nan], [30, 50], [60, np.nan], [np.nan, np.nan], [15, np.nan], [35, np.nan]]))
    ids = np.arange(7)
    assert ed.select_spectra(spectra, ids[:3], 4) == [0, 1, 2]
    chosen = ed.select_spectra(spectra, ids, 4)
    assert chosen == [0, 4, 5, 6]  # both adducts, each from its lowest energy to its highest (unknown last)
    assert ed.select_spectra(spectra, ids[::-1], 4) == chosen  # a function of the set
    assert ed.select_spectra(spectra, ids[:5], 3) == [0, 2, 4]


class ToyWrongs:
    """Stand-in for `casmi.e2s.wrongs.Wrongs`: per molecule, graph rows of its wrong structures (uncoupled)."""

    coupled = False

    def __init__(self, rows: dict[int, list[int]]):
        self.rows = rows

    def count(self, mol: int) -> int:
        return len(self.rows.get(mol, []))

    def draw(self, mol: int, k: int, rng: np.random.Generator):
        return [(self.rows[mol][i], None) for i in rng.permutation(self.count(mol))[:k]]


@pytest.fixture(scope="module")
def judging(toy):
    """Train batches whose every second batch is of judge copies: aspirin and its isomer are each other's wrong
    structure (the isomer has aspirin's other drawing too); a model with the judge's heads."""
    wrongs = ToyWrongs({0: [int(toy.rows[2])], 2: [int(toy.rows[0]), int(toy.rows[1])]})
    batches = ed.TrainBatches(toy.batches.groups, toy.mols, toy.spectra, None, [toy.shape], fl.FlowConfig(), twins=2,
                              e180_share=1.0, seed=0, wrongs=wrongs, judge_period=2)
    torch.manual_seed(1)
    cfg = E2SConfig(trunk_model={"d_model": 32, "n_layers": 1, "n_heads": 2, "d_embed": 16}, d_single=32, d_pair=16,
                    blocks=2, heads=2, d_tri=8, d_peak_atom=8, rrwp=4, judge=True)
    model = E2SModel(cfg).eval()
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.2)
    return SimpleNamespace(batches=batches, wrongs=wrongs, model=model)


def test_judge_batches_alternate_with_the_slots_of_a_run_without_them(toy, judging):
    order = judging.batches.order()
    assert [chunk.tolist() for _, chunk in order] == [chunk.tolist() for _, chunk in toy.batches.order()]
    assert np.array_equal(judging.batches.build(1)[1], toy.batches.build(1)[1])  # the same stream, batch by batch
    M = toy.shape.copies
    seen = 0
    for b in (0, 2):
        v = toy.shape.views(judging.batches.build(b)[1])
        for q, m in enumerate(order[b][1].tolist()):
            slot = slice(q * M, (q + 1) * M)
            n = judging.wrongs.count(m)
            held = 1 + n if n else 0
            assert v["c_weight"][slot].tolist() == [1.0] * held + [0.0] * (M - held)
            assert not v["c_atoms"][slot][held:].any() and v["x_valid"][q].any()
            if not n:
                continue
            seen += 1
            assert (v["c_role"][slot][:held] == ed.JUDGE).all()
            # Whole graphs: nothing hidden, nothing scored, no error target (an uncoupled build).
            assert not (v["pair_out"][slot] >= fl.SCORED).any() and not (v["atom_out"][slot] >= fl.SCORED).any()
            assert not (v["pair_in"][slot] % fl.PAIR_RING == fl.MASK_BOND).any() and not v["c_frac"][slot].any()
            truth = toy.graphs.tensors(int(toy.rows[m]))
            k = len(truth)
            assert np.array_equal(v["pair_out"][q * M, :k, :k], truth.bonds)
            got = sorted(v["pair_out"][c, :k, :k].tobytes() for c in range(q * M + 1, q * M + held))
            assert got == sorted(toy.graphs.tensors(r).bonds.tobytes() for r in judging.wrongs.rows[m])
    assert seen == 2


def test_judge_loss_is_the_cross_entropy_of_each_slots_first_judge_copy(toy, judging):
    from casmi.e2s.train import judge_loss

    order = judging.batches.order()
    b = next(b for b in (0, 2) if any(judging.wrongs.count(m) for m in order[b][1].tolist()))
    batch = tensors(judging.batches.build(b)[1], toy.shape)
    M = toy.shape.copies
    out = judging.model(batch)
    listwise, error, stats = judge_loss(out, batch, M)
    logit = out["judge"].detach().double().numpy().reshape(-1, M)
    held = [judging.wrongs.count(m) for m in order[b][1].tolist()]
    want = [np.log(np.exp(row[: 1 + n]).sum()) - row[0] for row, n in zip(logit, held, strict=True) if n]
    assert listwise.item() == pytest.approx(np.mean(want), rel=1e-4)
    assert stats[2].item() == len(want) and stats[5].item() == sum(1 + n for n in held if n)
    # An empty copy's logit is in no slot's softmax.
    grad, = torch.autograd.grad(listwise, out["judge"])
    assert (grad[batch["c_weight"] == 0] == 0).all() and (grad[batch["c_weight"] > 0] != 0).all()
    # The error heads: no wrong entry is marked here, so the target is zero at every atom and pair of a judge copy.
    c = int(np.flatnonzero(batch["c_weight"].numpy() > 0)[0])
    n = int(batch["c_atoms"][c])
    judged = batch["c_weight"] > 0
    atom = torch.nn.functional.softplus(out["atom_err"].detach().float())
    per_copy = torch.stack([atom[i, : int(batch["c_atoms"][i])].mean() for i in judged.nonzero()[:, 0]])
    pair = torch.nn.functional.softplus(out["pair_err"].detach().float())
    upper = torch.ones(n, n, dtype=torch.bool).triu(1)
    assert stats[3].item() == pytest.approx(per_copy.sum().item(), rel=1e-4)
    assert pair[c, :n, :n][upper].mean().item() > 0 and error.item() > per_copy.mean().item()
    # In a step's statistics the judge copies are in no flow group, and the loss is the judge's alone.
    loss, flow = flow_stats(out, batch, 1.0, M, judge_weight=2.0, error_weight=0.25)
    got = dict(zip(STATS, flow.tolist(), strict=True))
    assert loss.item() == pytest.approx(2.0 * listwise.item() + 0.25 * error.item(), rel=1e-4)
    assert not any(got[f"{g}/bonds"] or got[f"{g}/nodes"] for g in ("cond", "uncond", "edit", "structure"))
    assert summarise(flow.tolist(), 1)["judge_loss"] == pytest.approx(np.mean(want), rel=1e-4)


def test_a_checkpoint_of_fewer_roles_loads_by_role_name(judging):
    from casmi.e2s.score import NEW_WEIGHTS, load_weights

    cfg = E2SConfig(trunk_model={"d_model": 32, "n_layers": 1, "n_heads": 2, "d_embed": 16}, d_single=32, d_pair=16,
                    blocks=2, heads=2, d_tri=8, d_peak_atom=8, rrwp=4)
    old = {k: v.clone() for k, v in E2SModel(cfg).state_dict().items()}
    rows = torch.randn(len(ed.ROLES_BEFORE_JUDGE), 32)
    old["candidate.role.weight"] = rows
    model = E2SModel(E2SConfig(**{**cfg.__dict__, "judge": True, "self_condition": True}))
    with pytest.raises(SystemExit):  # the judge's weights are missing: not a checkpoint of this model
        load_weights(model, old, ed.ROLES_BEFORE_JUDGE)
    load_weights(model, old, ed.ROLES_BEFORE_JUDGE, NEW_WEIGHTS)
    got = model.candidate.role.weight
    before = dict(zip(ed.ROLES_BEFORE_JUDGE, rows, strict=True))
    for i, name in enumerate(ed.ROLES):
        assert torch.equal(got[i], before.get(name, before["cond"])), name
    assert ed.JUDGE < ed.UNCOND and ed.EDIT < ed.UNCOND  # the model lights the roles below UNCOND
    assert not model.candidate.judge[-1].weight.any() and not model.candidate.prev.weight.any()
    # A checkpoint of the model's own roles loads strictly.
    load_weights(model, model.state_dict())
    with pytest.raises(SystemExit):
        load_weights(model, {k: v for k, v in model.state_dict().items() if "bond_out" not in k}, ed.ROLES, NEW_WEIGHTS)


def test_judge_score_batches_hold_each_candidate_whole_once(toy):
    table = pl.DataFrame({"qid": [7, 7, 7, 9], "formula": ["C9H8O4"] * 3 + ["C5H11N"],
                          "smiles": [list(MOLS)[0], list(MOLS)[2], list(MOLS)[1], list(MOLS)[4]]})
    table = ed.score_table(table, toy.graphs, ATOMS)
    queries = pl.DataFrame({"qid": [7, 9], "spectra": [[0, 1], [12]]})
    truth = np.where(np.array([False, True, True, False]), table["graph"][0], -1)
    ds = ed.JudgeBatches(table, queries, toy.graphs, toy.spectra, toy.shape, fl.FlowConfig(), truth=truth)
    assert len(ds) == 1
    v = toy.shape.views(ds.build(0))
    scored = v["c_row"] >= 0
    assert sorted(v["c_row"][scored].tolist()) == [0, 1, 2, 3] and (v["c_role"][scored] == ed.JUDGE).all()
    assert not (v["pair_out"] & fl.SCORED).any() and not (v["pair_in"] % fl.PAIR_RING == fl.MASK_BOND).any()
    wrong = {int(r): bool((v["atom_out"][c] & fl.WRONG).any()) for c, r in zip(np.flatnonzero(scored), v["c_row"][scored], strict=True)}
    assert wrong == {0: False, 1: True, 2: False, 3: False}  # the isomer differs; the other drawing does not
    c = int(np.flatnonzero(v["c_row"] == 1)[0])
    t, w = molecule(list(MOLS)[0]), molecule(list(MOLS)[2])
    # Under any coupling the two differ in at least the entries a minimal one leaves: the marks are symmetric,
    # on the wrong structure's own pairs, and each marked pair's two atoms are marked.
    pair = (v["pair_out"][c] & fl.WRONG) > 0
    assert np.array_equal(pair, pair.T) and pair.sum() // 2 >= couple_tensors(t, w).n_bond
    assert ((v["atom_out"][c] & fl.WRONG) > 0)[np.nonzero(pair)[0]].all()
    assert np.array_equal(v["pair_out"][c, : len(w), : len(w)] % fl.SCORED, w.bonds)


def test_graphs_are_the_string_as_drawn(tmp_path, monkeypatch):
    """No tautomer search: an enol and its keto form are two graphs, each the string's, stereo removed, and the
    round trip still gives each its (tautomer-canonical) metric key."""
    monkeypatch.setattr(gr, "CACHE", tmp_path)
    enol, keto = "C=C(O)CC", "CCC(C)=O"
    assert Chem.MolToSmiles(gr.graph_mol(enol)) == enol and Chem.MolToSmiles(gr.graph_mol("C[C@H](N)O")) == "CC(N)O"
    graphs = gr.Graphs()
    assert graphs.cache.root == tmp_path / f"e2s_graphs_{gr.READING}_max{gr.MAX_ATOMS}"
    rows = graphs.rows(pl.Series("smiles", [enol, keto, "not a molecule"]), workers=1)
    assert len(graphs) == 3 and graphs.status(rows).tolist() == [0, 0, gr.STATUS.index(gr.UNPARSABLE)]
    assert graphs.tensors(int(rows[0])).hs.tolist() == [2, 0, 1, 2, 3]
    assert graphs.tensors(int(rows[1])).hs.tolist() == [3, 2, 0, 3, 0]
    assert all(gr.round_trip(s, graphs.tensors(int(r))) == gr.OK for s, r in zip((enol, keto), rows[:2].tolist(), strict=True))


def test_artefacts_of_another_reading_are_refused(tmp_path):
    gr.check_reading(gr.READING, "an artefact")
    for recorded in (None, "canonical"):
        with pytest.raises(ValueError, match="reads structures as drawn"):
            gr.check_reading(recorded, "an artefact")
    fl.Regions.write(tmp_path / "drawn", [[np.array([0, 1])], []])
    assert fl.Regions(tmp_path / "drawn").count(0) == 1
    fl.Regions.write(tmp_path / "old", [[np.array([0, 1])], []])
    (tmp_path / "old" / "graph.json").unlink()  # a set written before the record: of canonical tautomers
    with pytest.raises(ValueError, match="canonical tautomers"):
        fl.Regions(tmp_path / "old")
    # A wrong-structure build holds graph cache rows: its `pairs.json` names the reading.
    from casmi.e2s.wrongs import StructurePool, Wrongs

    build = tmp_path / "wrongs"
    build.mkdir()
    for name, a in {"off": np.array([0, 1]), "rival": np.array([3]), "source": np.array([0], np.uint8),
                    "structures": np.array([3]), "structure_atoms": np.array([2], np.uint8)}.items():
        np.save(build / f"{name}.npy", a)
    for recorded, accepted in (({"graph": gr.READING}, True), ({}, False)):
        (build / "pairs.json").write_text(json.dumps({"build": {"seed": 0} | recorded}))
        for kind in (Wrongs, StructurePool):
            if accepted:
                kind(build)
            else:
                with pytest.raises(ValueError, match="canonical tautomers"):
                    kind(build)
