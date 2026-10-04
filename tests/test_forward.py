"""Forward-model plumbing: collation, likelihood normalisation and gradient flow on toy data."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from casmi.chem import ELECTRON, PROTON
from casmi.data.domains import DOMAIN_INDEX
from casmi.forward.data import (
    COSTS,
    ITEMS,
    BatchOverflow,
    BatchShape,
    Collator,
    MoleculeSource,
    item_costs,
    item_table,
    match_peaks,
    pack_greedy,
    shortest_paths,
)
from casmi.forward.model import ForwardConfig, ForwardModel
from casmi.molstore import MolStore, build_store
from casmi.spectra import LIB_INDEX, MAX_CE_VALUES, AdductVocab

SMILES = [
    "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",  # quercetin
    "COC(=O)C1C(OC(=O)c2cc(OC)c(OC)c(OC)c2)CC2CN3CCc4c([nH]c5cc(OC)ccc45)C3CC2C1OC",  # reserpine
    "CC(=O)Oc1ccccc1C(=O)O",  # aspirin
]


class ToySpectra:
    """Minimal stand-in for SpectrumStore: spectra synthesised from the true molecule's item table."""

    def __init__(self, store: MolStore, rng: np.random.Generator):
        self.adducts = AdductVocab(["[M+H]+", "[M+Na]+", "[M-H]-"])
        self.adduct_id, self.lib_id, self.domain_id, self.precursor_mz, self.ce, self._peaks = [], [], [], [], [], []
        for i in range(len(store)):
            fv, fm = store.formula_table(i)
            for a in range(len(self.adducts)):
                charge = int(self.adducts.charge[a])
                carrier_h = 0 if a != 1 else 0
                mz, valid = item_table(np.asarray(fm), fv[:, 1].astype(np.int64), fv[:, 3].astype(np.int64), charge,
                                       float(self.adducts.carrier_mass[a]), carrier_h, 2)
                cand = mz[valid]
                pick = rng.choice(cand, size=min(20, len(cand)), replace=False)
                peaks = np.concatenate([pick + rng.normal(0, 2e-6 * pick), rng.uniform(50, cand.max(), 5)])
                order = np.argsort(peaks)
                self._peaks.append((peaks[order], rng.uniform(0.01, 1, len(peaks)).astype(np.float32)[order]))
                full = fm.max() + (PROTON if charge > 0 else -PROTON)
                self.adduct_id.append(a)
                self.lib_id.append(LIB_INDEX["gnps"])
                self.domain_id.append(DOMAIN_INDEX["qtof"])
                self.precursor_mz.append(full)
                ce = np.full(MAX_CE_VALUES, np.nan, np.float32)
                ce[0] = 30.0
                self.ce.append(ce)
        self.adduct_id = np.array(self.adduct_id)
        self.lib_id = np.array(self.lib_id)
        self.domain_id = np.array(self.domain_id)
        self.precursor_mz = np.array(self.precursor_mz)
        self.ce = np.stack(self.ce)
        self.peak_off = np.r_[0, np.cumsum([len(mz) for mz, _ in self._peaks])]

    def peaks(self, s: int):
        return self._peaks[s]


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    out = tmp_path_factory.mktemp("molstore")
    build_store(SMILES, out, workers=2)
    store = MolStore(out)
    spectra = ToySpectra(store, np.random.default_rng(0))
    return store, spectra


def test_match_peaks_equals_brute_force(setup):
    store, spectra = setup
    rng = np.random.default_rng(1)
    for i in range(len(store)):
        fv, fm = store.formula_table(i)
        base = np.asarray(fm, np.float64)
        for charge, carrier in ((1, np.nan), (1, 22.989218), (-1, np.nan)):
            mz, valid = item_table(base, fv[:, 1].astype(np.int64), fv[:, 3].astype(np.int64), charge, carrier, 0, 2)
            valid &= mz <= base.max()  # a precursor cap, as in collation
            # Peaks on items (some within, some at the edge of the window) and random ones.
            on = rng.choice(mz[valid], 40)
            peaks = np.sort(np.concatenate([on, on * (1 + 29.9e-6), on + 0.0031, rng.uniform(50, mz.max(), 40)]))
            pk, item, d = match_peaks(mz, valid, base, np.argsort(base, kind="stable"), peaks, 30.0, 0.003)
            w = np.maximum(30e-6 * peaks, 0.003)
            flat, fvalid = mz.ravel(), valid.ravel()
            p_ref, i_ref = np.nonzero((np.abs(peaks[:, None] - flat[None]) <= w[:, None]) & fvalid[None])
            ref = np.lexsort((i_ref, flat[i_ref], p_ref))
            assert len(pk) == len(ref) > 0
            np.testing.assert_array_equal(pk, p_ref[ref])
            np.testing.assert_array_equal(item, i_ref[ref])
            np.testing.assert_array_equal(d, peaks[pk] - flat[item])


def test_shortest_paths_chain():
    bonds = np.array([[0, 1], [1, 2], [2, 3]], np.int64)
    out = np.zeros((5, 5), np.int64)
    shortest_paths(5, bonds, out)
    assert out[0, 3] == 3 and out[3, 0] == 3 and out[1, 1] == 0
    assert out[0, 4] == 17 and out[4, 4] == 0


def test_item_table_protonated_precursor():
    mz, valid = item_table(np.array([100.0]), np.array([4]), np.array([1]), 1, np.nan, 0, 2)
    j = (3 * 3 + 0) * 2 + 0  # h=0, no loss, protonation
    assert valid[0, j] and mz[0, j] == pytest.approx(100.0 + PROTON)
    assert not valid[0, j + 1]  # no adduct carrier
    assert not valid[0, (3 * 3 + 2) * 2]  # two waters need two oxygens
    assert ELECTRON > 0


def _shape(store, spectra, items, slack: int = 0, **kw) -> BatchShape:
    """A shape that fits `items` in one batch, every dimension `slack` larger than needed."""
    costs = item_costs(store, np.diff(spectra.peak_off), items, 64)
    shape = BatchShape.fit(costs, int(costs[:, COSTS.index("pairs")].sum()), 1.0, kw.get("row_len", 64), kw.get("chunk_len", 16), 64.0)
    return BatchShape(**{k: v + slack if k not in ("row_len", "chunk_len") else v for k, v in vars(shape).items()})


def _collate(store, spectra, items, shape=None):
    shape = shape or _shape(store, spectra, items)
    out = Collator(spectra, shape, max_peaks=64)([(MoleculeSource(store, m), specs) for m, specs in items])
    return shape, out["n_spectra"], shape.views(out["buf"])


def test_forward_normalised_and_trainable(setup):
    store, spectra = setup
    items = [(i, [3 * i, 3 * i + 1, 3 * i + 2]) for i in range(len(store))]
    shape, n, batch = _collate(store, spectra, items)
    assert n == 9 and batch["spec_valid"].sum() == 9
    torch.manual_seed(0)
    cfg = ForwardConfig(d_model=64, n_layers=2, n_heads=4, d_pair=32, n_adducts=len(spectra.adducts))
    model = ForwardModel(cfg)
    out = model(batch)
    assert torch.isfinite(out["spec_ll"]).all() and (out["spec_ll"][n:] == 0).all()
    # Mixed precision (as trained): bf16 autocast with the float32 islands must run and agree.
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mixed = model(batch)
    mixed["spec_ll"].sum().backward()
    model.zero_grad(set_to_none=True)
    assert torch.allclose(mixed["spec_ll"].float(), out["spec_ll"], rtol=0.05, atol=0.5)
    with torch.no_grad():
        frag, glob = model.fragment_states({k: v.long() if v.dtype in (torch.int32, torch.uint8) else v
                                            for k, v in batch.items()})
    assert frag.shape[0] == shape.slots and glob.shape[0] == shape.mols
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(60):
        loss = -model(batch)["spec_ll"].sum() / n
        first = loss.item() if first is None else first
        opt.zero_grad()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        opt.step()
    assert loss.item() < first - 1.0
    assert (model(batch)["explained"][:n] > 0.5).all()


def test_item_distribution_normalised(setup):
    store, spectra = setup
    _, n, batch = _collate(store, spectra, [(0, [0, 1, 2]), (2, [6, 7])])
    model = ForwardModel(ForwardConfig(d_model=32, n_layers=1, n_heads=4, d_pair=16, n_adducts=3))
    with torch.no_grad():
        out = model(batch)
    valid = ((batch["item_valid"][:, None] >> torch.arange(ITEMS)) & 1) == 1
    per_row = torch.logsumexp(out["log_item"].masked_fill(~valid, -torch.inf), -1)
    mass = torch.zeros(len(batch["spec_valid"])).index_add_(0, batch["row_spec"].long(), per_row.exp()) + out["log_noise"].exp()
    torch.testing.assert_close(mass[:n], torch.ones(n))
    assert n == 5 and out["log_item"].shape[1] == ITEMS


def test_padding_is_inert(setup):
    """Outputs and gradients do not depend on how much padding the batch carries, or where molecules sit."""
    store, spectra = setup
    items = [(1, [3, 4]), (0, [0, 1, 2]), (2, [7])]
    tight = _shape(store, spectra, items)
    loose = _shape(store, spectra, items, slack=37, row_len=192, chunk_len=8)
    torch.manual_seed(0)
    model = ForwardModel(ForwardConfig(d_model=32, n_layers=2, n_heads=4, d_pair=16, n_adducts=3))
    results = []
    for shape in (tight, loose):
        _, n, batch = _collate(store, spectra, items, shape)
        model.zero_grad(set_to_none=True)
        out = model(batch)
        out["spec_ll"].sum().backward()
        results.append((out["spec_ll"][:n].detach(), out["explained"][:n].detach(), [p.grad.clone() for p in model.parameters()]))
    (ll_a, ex_a, g_a), (ll_b, ex_b, g_b) = results
    torch.testing.assert_close(ll_a, ll_b, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(ex_a, ex_b, rtol=1e-5, atol=1e-5)
    for a, b in zip(g_a, g_b, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def test_overflow_splits(setup):
    from casmi.forward.train import collate_fitting

    store, spectra = setup
    items = [(i, [3 * i, 3 * i + 1, 3 * i + 2]) for i in range(len(store))]
    small = _shape(store, spectra, [(1, [3, 4])])  # fits reserpine with two spectra, not everything
    coll = Collator(spectra, small, max_peaks=64)
    sources = [(MoleculeSource(store, m), specs) for m, specs in items]
    with pytest.raises(BatchOverflow):
        coll(sources)
    parts = collate_fitting(coll, sources)
    assert len(parts) > 1
    assert [(src.index, s) for part, _ in parts for src, specs in part for s in specs] == [(m, s) for m, specs in items for s in specs]
    assert sum(b["n_spectra"] for _, b in parts) == 9


def test_pack_greedy_respects_limits():
    rng = np.random.default_rng(0)
    costs = rng.integers(1, 50, (500, 3))
    limits = np.array([400, 300, 10_000])
    ends = pack_greedy(costs, limits)
    starts = np.r_[0, ends[:-1]]
    assert ends[-1] == 500
    for a, b in zip(starts, ends, strict=True):
        assert (costs[a:b].sum(0) <= limits).all()
        if b < 500:  # closed because the next item did not fit
            assert ((costs[a : b + 1].sum(0)) > limits).any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("optimizer", ["muon", "normuon"])
def test_transformer_recipe_trains_with_muon_and_ema(setup, optimizer):
    from casmi.forward.train import TrainConfig, hidden_matrices
    from casmi.training import EMA, make_optimizers, set_lr_scale

    store, spectra = setup
    items = [(i, [3 * i, 3 * i + 1]) for i in range(len(store))]
    _, n, batch = _collate(store, spectra, items)
    batch = {k: v.cuda() for k, v in batch.items()}
    torch.manual_seed(0)
    cfg = TrainConfig(model=ForwardConfig(d_model=64, n_layers=2, n_heads=4, d_pair=32, n_adducts=len(spectra.adducts),
                                          qk_norm=True, zero_init=True, relu2=True), optimizer=optimizer, muon_lr=0.02, lr=3e-3)
    model = ForwardModel(cfg.model).cuda()
    opts = make_optimizers(model, hidden_matrices(model), cfg)
    set_lr_scale(opts, 1.0)
    owned = [id(p) for opt in opts for g in opt.param_groups for p in g["params"]]
    assert sorted(owned) == sorted(id(p) for p in model.parameters())  # every parameter exactly once
    hidden = hidden_matrices(model)
    assert all(p.ndim == 2 for p in hidden) and all(p is not model.item_out.weight for p in hidden)
    ema = EMA(list(model.parameters()), 0.9)
    first = None
    for _ in range(60):
        loss = -model(batch)["spec_ll"].sum() / n
        first = loss.item() if first is None else first
        for opt in opts:
            opt.zero_grad()
        loss.backward()
        for opt in opts:
            opt.step()
        ema.update()
    assert loss.item() < first - 1.0
    before = [p.detach().clone() for p in model.parameters()]
    with ema.applied():
        assert any(not torch.equal(p, b) for p, b in zip(model.parameters(), before, strict=True))
        ema_loss = -model(batch)["spec_ll"].sum().item() / n
    assert all(torch.equal(p, b) for p, b in zip(model.parameters(), before, strict=True))
    assert np.isfinite(ema_loss)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_captured_step_matches_eager_steps(setup, deterministic):
    """The CUDA-graph train step follows the schedule and does exactly what the same steps do eagerly
    (bitwise, with deterministic kernels; otherwise atomics make even two eager runs drift apart)."""
    from casmi.cuda_graph import StaticBatch
    from casmi.forward.graph import TrainStep
    from casmi.forward.train import TrainConfig, hidden_matrices
    from casmi.training import EMA, make_optimizers, set_lr_scale

    store, spectra = setup
    batches = [[(i, [3 * i + k]) for i in range(len(store))] for k in range(3)]
    shape = _shape(store, spectra, [(i, [3 * i, 3 * i + 1]) for i in range(len(store))])
    bufs = [Collator(spectra, shape, max_peaks=64)([(MoleculeSource(store, m), s) for m, s in b])["buf"] for b in batches]
    cfg = TrainConfig(model=ForwardConfig(d_model=32, n_layers=2, n_heads=4, d_pair=16, n_adducts=len(spectra.adducts)),
                      optimizer="normuon")
    results = []
    for warmup in (1, 100):  # graph from the second step on; never
        torch.manual_seed(0)
        model = ForwardModel(cfg.model).cuda()
        opts = make_optimizers(model, hidden_matrices(model), cfg)
        ema = EMA(list(model.parameters()), 0.9)
        step = TrainStep(model, model, opts, ema, StaticBatch(shape, torch.device("cuda")), 3.0, warmup=warmup)
        norms = []
        for i in range(8):
            set_lr_scale(opts, 0.5 + 0.1 * i)
            step(bufs[i % 3])
            norms.append(step.grad_norm.clone())
        assert (step.graph is not None) == (warmup == 1)
        results.append([p.detach().clone() for p in model.parameters()] + [a.clone() for a in ema.avg]
                       + norms + [step.diag.clone(), step.totals.clone()])
    for a, b in zip(*results, strict=True):
        assert torch.equal(a, b)
