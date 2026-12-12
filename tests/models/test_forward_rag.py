"""Retrieval-augmented forward model: formula join, atom correspondence, reference collation, and the model's
fwd-v2 equivalence at initialisation and on its no-reference path."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from test_forward import ToySpectra, _shape

from casmi.chem import ELEMENTS
from casmi.forward.data import ITEMS, BatchOverflow, BatchShape, MoleculeSource
from casmi.forward.model import ForwardConfig, ForwardModel
from casmi.forward.rag import (
    CHANNELS,
    N_LEVELS,
    RagForwardModel,
    RagSettings,
    RefBatchShape,
    RefCollator,
    ReferenceContext,
    shape_from,
    transfer,
)
from casmi.forward.reference import (
    WL_RADIUS,
    Neighbours,
    annotate_pool,
    correspondence,
    formula_keys,
    molecule_formula,
    molecule_hashes,
)
from casmi.molstore import MolStore, build_store

SMILES = [
    "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",  # quercetin
    "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",  # kaempferol: quercetin less one OH
    "CC(=O)Oc1ccccc1C(=O)O",  # aspirin
    "COC(=O)c1ccccc1O",  # methyl salicylate
]
QUERCETIN, KAEMPFEROL, ASPIRIN, METHYL_SALICYLATE = range(4)


class Spectra(ToySpectra):
    """Toy spectra (three adducts per molecule) with the molecule ids a pool groups by."""

    def __init__(self, store, rng):
        super().__init__(store, rng)
        self.mol_id = np.repeat(np.arange(len(store)), len(self.adducts))


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    out = tmp_path_factory.mktemp("ragstore")
    build_store(SMILES, out, workers=2)
    store = MolStore(out)
    spectra = Spectra(store, np.random.default_rng(0))
    pool = annotate_pool(spectra, store, np.arange(len(spectra.adduct_id)), 64, 0.5)
    return store, spectra, pool


def context(toy, neighbour_of: dict[int, int], **settings) -> ReferenceContext:
    store, _, pool = toy
    mol = np.full((len(store), 2), -1, np.int32)
    sim = np.zeros((len(store), 2), np.float32)
    for t, r in neighbour_of.items():
        mol[t, 0], sim[t, 0] = r, 0.7
    return ReferenceContext(RagSettings(**settings), Neighbours(mol, sim), ref_store=store, pool=pool)


def collate(toy, ctx, items, entries=4096, slack=0):
    store, spectra, _ = toy
    shape = RefBatchShape.extend(_shape(store, spectra, items, slack=slack), entries)
    out = RefCollator(spectra, shape, ctx, max_peaks=64, intensity_power=0.5)(
        [(MoleculeSource(store, m), specs) for m, specs in items])
    return shape, out["n_spectra"], shape.views(out["buf"])


def dense_reference(batch, shape) -> np.ndarray:
    dense = np.zeros((shape.item_rows, CHANNELS * ITEMS))
    np.add.at(dense, (batch["ref_row"].numpy(), batch["ref_item"].numpy()), batch["ref_val"].numpy().astype(np.float64))
    return dense


def test_formula_keys_are_linear():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 40, (200, len(ELEMENTS)))
    d = rng.integers(-5, 5, (200, len(ELEMENTS)))
    np.testing.assert_array_equal(formula_keys(a - d), formula_keys(a) - formula_keys(d))
    assert len(np.unique(formula_keys(a))) == len(np.unique(a, axis=0))


def test_correspondence_maps_the_shared_part(toy):
    store = toy[0]
    q, k = molecule_hashes(store, QUERCETIN), molecule_hashes(store, KAEMPFEROL)
    assert (correspondence(q, q) == WL_RADIUS + 1).all()
    level = correspondence(q, k)
    assert level.min() < WL_RADIUS + 1 < level.max() + 1
    # The flavone A/C core lies beyond the extra hydroxyl's radius-3 reach and matches whole; the B-ring
    # carbons beside the extra hydroxyl differ already at radius 1 (their neighbours' hydrogens differ).
    assert (level == WL_RADIUS + 1).sum() >= 12 and (level == 1).sum() >= 2
    assert correspondence(molecule_hashes(store, ASPIRIN), q).max() <= WL_RADIUS


def test_transfer_matches_dense_join():
    rng = np.random.default_rng(3)
    n_ref, n_target = 30, 25
    formula = rng.integers(0, n_ref, 400).astype(np.int32)
    item = rng.integers(0, ITEMS, 400).astype(np.uint8)
    weight = rng.uniform(0, 1, 400).astype(np.float16).astype(np.float32)
    same = np.where(rng.uniform(size=n_target) < 0.6, rng.integers(0, n_ref, n_target), -1)
    shift = np.where(rng.uniform(size=n_target) < 0.4, rng.integers(0, n_ref, n_target), -1)
    rows, cols, vals = transfer(same, shift, formula, item, weight, n_ref, 0.5)
    ref = np.zeros((n_ref, ITEMS))
    np.add.at(ref, (formula, item), weight.astype(np.float64))
    expect = np.zeros((n_target, CHANNELS * ITEMS))
    for u in range(n_target):
        for c, v in enumerate((same[u], shift[u])):
            if v >= 0:
                expect[u, c * ITEMS : (c + 1) * ITEMS] = 0.5 * ref[v]
    got = np.zeros_like(expect)
    np.add.at(got, (rows, cols), vals)
    np.testing.assert_allclose(got, expect, rtol=1e-6, atol=1e-6)
    assert len(rows) == np.count_nonzero(expect)


def test_self_reference_reproduces_the_spectrum(toy):
    """A molecule referencing itself gets, per item row, exactly its own spectrum's annotated peak weights."""
    ctx = context(toy, {QUERCETIN: QUERCETIN}, n_ref_spectra=1)
    shape, n, batch = collate(toy, ctx, [(QUERCETIN, [0, 1, 2]), (ASPIRIN, [6, 8])])
    assert n == 5 and batch["mol_ref"][:2].tolist() == [True, False]
    dense = dense_reference(batch, shape)
    expect = np.zeros((shape.item_rows * ITEMS,))
    e_item, w = batch["e_item"].numpy(), batch["peak_w"].numpy()[batch["e_peak"].numpy()]
    np.maximum.at(expect, e_item, w)
    expect = expect.reshape(shape.item_rows, ITEMS)
    rows = batch["row_spec"].numpy() < 3  # quercetin's spectra
    np.testing.assert_allclose(dense[rows, :ITEMS], expect[rows], rtol=2e-3, atol=1e-4)
    assert dense[~rows].sum() == 0 and dense[:, ITEMS:].sum() == 0  # no shift for an identical reference
    assert ((batch["row_ref_bits"].numpy()[rows] & 1) == 1).all()
    tok = batch["tok_ref"].numpy()[batch["tok_kind"].numpy() == 2]
    atoms = int(batch["mol_atoms"][0])
    assert (tok[:atoms] == N_LEVELS - 1).all() and (tok[atoms:] == 0).all()
    spec = batch["spec_ref"].numpy()
    assert (spec[:3, 0] == 1).all() and (spec[3:, 0] == 0).all() and (spec[:3, 7] == 1).all()
    assert (batch["frag_unm"].numpy() == 0).all()


def test_analog_reference_uses_the_shifted_formula(toy):
    """Quercetin referencing kaempferol (delta = +O): fragments holding the extra oxygen's site read the
    reference at u - O, and only fragments with unmapped atoms can need it."""
    store = toy[0]
    ctx = context(toy, {QUERCETIN: KAEMPFEROL})
    shape, n, batch = collate(toy, ctx, [(QUERCETIN, [0])])
    delta = molecule_formula(store, QUERCETIN) - molecule_formula(store, KAEMPFEROL)
    assert delta[ELEMENTS.index("O")] == 1 and np.abs(delta).sum() == 1
    U = len(store.formula_table(QUERCETIN)[0])
    bits = batch["row_ref_bits"].numpy()[:U]
    assert (bits & 1).any() and (bits & 2).any()
    dense = dense_reference(batch, shape)
    assert dense[:U, ITEMS:].sum() > 0 and dense[U:].sum() == 0
    # Channel weights only where the reference has the channel's formula.
    assert (dense[:U, :ITEMS].sum(1)[(bits & 1) == 0] == 0).all()
    assert (dense[:U, ITEMS:].sum(1)[(bits & 2) == 0] == 0).all()
    unm, size = batch["frag_unm"].numpy(), batch["frag_size"].numpy()
    F = len(store.fragments(QUERCETIN)[0])
    assert 0 < int(batch["mol_unm"][0]) < int(batch["mol_atoms"][0])
    assert (unm[:F] <= size[:F]).all() and (unm[:F] > 0).any() and (unm[:F] == 0).any()
    assert batch["spec_ref"][0, 7] == 0 and batch["spec_ref"][0, 9] == pytest.approx(0.1)


def test_reference_entries_overflow(toy):
    ctx = context(toy, {QUERCETIN: QUERCETIN})
    with pytest.raises(BatchOverflow):
        collate(toy, ctx, [(QUERCETIN, [0, 1, 2])], entries=1)


def _cfg():
    return ForwardConfig(d_model=32, n_layers=2, n_heads=4, d_pair=16, n_adducts=3)


def test_initialised_model_is_fwd_v2(toy):
    """Zero-initialised reference inputs: the same seed gives fwd-v2's parameters and outputs."""
    ctx = context(toy, {QUERCETIN: KAEMPFEROL, ASPIRIN: METHYL_SALICYLATE})
    _, n, batch = collate(toy, ctx, [(QUERCETIN, [0, 1]), (ASPIRIN, [6, 8])])
    torch.manual_seed(0)
    base = ForwardModel(_cfg())
    torch.manual_seed(0)
    rag = RagForwardModel(_cfg(), RagSettings(ref_dropout=0.0))
    for (name, p), q in zip(base.named_parameters(), rag.parameters(), strict=False):
        torch.testing.assert_close(p, q, msg=name)
    a, b = base(batch), rag(batch)
    torch.testing.assert_close(a["spec_ll"][:n], b["spec_ll"][:n])
    # Every reference input carries gradient into its (zero) entry layer.
    (-b["spec_ll"].sum()).backward()
    for module in (rag.copy, rag.ref_in, rag.ref_cond, rag.atom_ref, rag.frag_ref):
        assert module.weight.grad.abs().sum() > 0, module


def test_no_reference_path_ignores_reference_fields(toy):
    """After training, a batch without references equals one whose references are all dropped."""
    items = [(QUERCETIN, [0, 1]), (ASPIRIN, [6, 8])]
    _, n, with_ref = collate(toy, context(toy, {QUERCETIN: KAEMPFEROL, ASPIRIN: METHYL_SALICYLATE}), items)
    _, _, without = collate(toy, context(toy, {}), items)
    torch.manual_seed(0)
    model = RagForwardModel(_cfg(), RagSettings(ref_dropout=0.5))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(10):
        loss = -model(with_ref)["spec_ll"].sum() / n
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    dropped = dict(with_ref) | {"mol_ref": torch.zeros_like(with_ref["mol_ref"])}
    with torch.no_grad():
        a, b, c = model(without), model(dropped), model(with_ref)
    torch.testing.assert_close(a["spec_ll"][:n], b["spec_ll"][:n])
    assert not torch.allclose(a["spec_ll"][:n], c["spec_ll"][:n])


def test_reference_padding_is_inert(toy):
    ctx = context(toy, {QUERCETIN: KAEMPFEROL, ASPIRIN: METHYL_SALICYLATE})
    items = [(ASPIRIN, [6]), (QUERCETIN, [0, 1, 2])]
    torch.manual_seed(0)
    model = RagForwardModel(_cfg(), RagSettings(ref_dropout=0.0))
    for module in (model.copy, model.ref_in, model.ref_cond, model.atom_ref, model.frag_ref):
        torch.nn.init.normal_(module.weight, std=0.1)
    outs = []
    for entries, slack in ((2048, 0), (6000, 23)):
        _, n, batch = collate(toy, ctx, items, entries=entries, slack=slack)
        with torch.no_grad():
            outs.append(model(batch)["spec_ll"][:n])
    torch.testing.assert_close(outs[0], outs[1], rtol=1e-5, atol=1e-4)


def test_shape_from_round_trips():
    base = BatchShape(*range(1, 13))
    ref = RefBatchShape.extend(base, 100)
    from dataclasses import asdict

    assert shape_from(asdict(base)) == base and shape_from(asdict(ref)) == ref
    assert ref.ref_entries % 64 == 0 and ref.ref_entries >= 100 * (base.spectra - 1)


def test_initialises_from_its_base_model(tmp_path):
    from casmi.forward.train import TrainConfig, initialise

    recipe = _cfg()
    torch.manual_seed(0)
    base = ForwardModel(recipe)
    ckpt = tmp_path / "best.pt"
    cfg = TrainConfig(model=recipe, architecture="rag")
    torch.save({"model": base.state_dict(), "config": {"model": vars(recipe), "splits": cfg.splits}}, ckpt)
    torch.manual_seed(1)
    model = RagForwardModel(recipe, cfg.rag)
    initialise(model, ckpt, cfg, {"negatives": None, "selected_on": None})
    state = model.state_dict()
    assert all(torch.equal(state[k], v) for k, v in base.state_dict().items())
    other = ForwardConfig(**vars(recipe) | {"relu2": False})
    with pytest.raises(ValueError, match="another recipe"):
        initialise(RagForwardModel(other, cfg.rag), ckpt, TrainConfig(model=other, architecture="rag"),
                   {"negatives": None, "selected_on": None})


def test_exclude_listed_drops_references_listed_with_the_candidate():
    import polars as pl

    from casmi.forward.rag_eval import exclude_listed

    keys = pl.DataFrame({"mol_id": np.arange(6), "metric_key": [f"K{i}" for i in range(6)]})
    # Store rows 10 and 20; row 10 is listed in query 0 with K1 (the truth, a pool molecule) and in query 1.
    nb = Neighbours(np.array([[1, 2, 3], [1, 4, -1]], np.int32), np.array([[.9, .8, .7], [.6, .5, 0]], np.float32),
                    np.array([10, 20]))
    cands = pl.DataFrame({"qid": [0, 0, 1, 1], "store_row": [10, 30, 10, 20], "metric_key": ["KA", "K1", "KA", "K4"]})
    out = exclude_listed(nb, cands, keys)
    np.testing.assert_array_equal(out.mol, [[2, 3, -1], [1, -1, -1]])
    np.testing.assert_allclose(out.sim, [[.8, .7, 0], [.6, 0, 0]])
    assert out.of(20) == 1 and out.of(15) is None
