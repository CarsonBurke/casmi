"""Inverse-model plumbing: fingerprint rows, the dense first layer, molecular graphs, peak annotation,
static batches, the joint loss and the captured step."""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from inverse_toys import SMILES, ToySpectra, fp_store
from rdkit import Chem

from casmi.chem import ELEMENTS, MONOISOTOPIC, PROTON, formula_vector, parse_formula
from casmi.forward.data import N_BOND_CODES, NO_BOND, SPD_GLOBAL_IN, SPD_GLOBAL_OUT, SPD_MASKED, SPD_SELF
from casmi.inverse.annotate import (
    A_ERR,
    A_KIND,
    A_MATCHED,
    A_MATCHES,
    N_ANN,
    RDBE_WEIGHT,
    annotate,
    ion_deltas,
)
from casmi.inverse.data import (
    FingerprintRows,
    FingerprintStore,
    InverseShape,
    MolBatch,
    collate_fingerprints,
    collate_spectra,
    pack_first_fit,
    pack_spectra,
    spectrum_peaks,
    spectrum_sizes,
)
from casmi.inverse.model import (
    FP_DIM,
    InverseConfig,
    InverseModel,
    fingerprint_matrix,
    hidden_matrices,
)
from casmi.molgraph import GraphStore, encode, graph_pairs, pack_graphs, reset_graphs
from casmi.spectra import LIB_INDEX, MAX_CE_VALUES
from casmi.transformer import TransformerBlock

SMILES_FORMULAS = np.stack([formula_vector(parse_formula(f)) for f in
                            ("C2H6O", "C6H6O", "C2H4O2", "C2H7N", "C7H6O2", "C", "C6H14")])


def slot_formulas(rows: np.ndarray, slots: np.ndarray, spectra: int, per: int) -> np.ndarray:
    """(spectra, per, elements) formulas of SMILES `rows` in molecule `slots` (zeros elsewhere)."""
    out = np.zeros((spectra * per, SMILES_FORMULAS.shape[1]), SMILES_FORMULAS.dtype)
    out[slots] = SMILES_FORMULAS[rows]
    return out.reshape(spectra, per, -1)


@pytest.fixture(scope="module")
def store(tmp_path_factory) -> FingerprintStore:
    return fp_store(tmp_path_factory.mktemp("fp"))


@pytest.fixture(scope="module")
def graphs() -> GraphStore:
    parts = [encode(s) for s in SMILES]
    return GraphStore(np.concatenate(parts), np.r_[0, np.cumsum([len(p) for p in parts])].astype(np.int64))


def _same(a: FingerprintRows, b: FingerprintRows) -> bool:
    return a.n == b.n and all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("idx", "val", "row"))


def test_gather_and_concat_match_rowwise(store):
    assert len(store) == len(SMILES)
    rows = np.array([4, 0, 5, 2, 2])  # 5 has no entries
    assert _same(store.gather(rows), collate_fingerprints([store.get(int(r)) for r in rows]))
    a, b = np.array([3, 5]), np.array([0, 4, 4])
    got = FingerprintRows.concat(store.gather(a), store.gather(b))
    assert _same(got, collate_fingerprints([store.get(int(r)) for r in np.r_[a, b]]))
    assert got.n == 5 and set(got.row.tolist()) == {0, 2, 3, 4}  # the empty row 1 survives concatenation


def test_dense_first_layer_matches_embedding_bag(store):
    """The densified GEMM computes what the sparse bag did: sum over entries of log1p(count) * table row."""
    torch.manual_seed(0)
    model = InverseModel(InverseConfig(d_model=32, n_layers=1, n_heads=4, d_embed=16, mol_hidden=64, dropout=0.0))
    fps = store.gather(np.arange(len(SMILES)))
    inputs = fps.to("cpu")
    x = fingerprint_matrix(inputs["fp_idx"], inputs["fp_val"], inputs["fp_row"], fps.n, torch.float64)
    lens = np.bincount(fps.row, minlength=fps.n)
    ref = F.embedding_bag(inputs["fp_idx"], model.mol.fp_weight.double(), torch.from_numpy(np.r_[0, np.cumsum(lens)[:-1]]),
                          mode="sum", per_sample_weights=torch.log1p(inputs["fp_val"].double()))
    assert torch.allclose(x @ model.mol.fp_weight.double(), ref)
    assert x.shape == (len(SMILES), FP_DIM) and (x[5] == 0).all()
    params = {id(p) for p in hidden_matrices(model)}
    assert id(model.mol.fp_weight) not in params and id(model.spec.layers[0].qkv.weight) in params


def test_pack_first_fit_decreasing():
    row, off = pack_first_fit(np.array([5, 3, 8, 2, 7, 1]), 10, 3)
    assert row.tolist() == [2, 1, 0, 0, 1, 2] and off.tolist() == [0, 7, 0, 8, 0, 5]
    row, _ = pack_first_fit(np.array([5, 3, 8, 2, 7, 1]), 10, 1)
    assert row.tolist() == [-1, -1, 0, 0, -1, -1]  # the largest first; the rest fit no row


def test_collate_packs_spectra_and_pads_onto_the_dummy(store):
    spectra = ToySpectra(5, np.random.default_rng(0))
    shape = InverseShape(spectra=4, rows=2, row_len=24, peaks=16, mols=9, entries=4096, ce_values=MAX_CE_VALUES)
    fps = store.gather(np.array([0, 1, 2]))
    ids = [2, 0, 4]
    buf, dropped = shape.collate(spectra, ids, MolBatch(fps, np.arange(3), np.array([7, 8, 9])), target_hash=np.array([7, 8, 9]))
    v = shape.views(buf.numpy())
    assert dropped == 0
    sizes = spectrum_sizes(spectra, np.array(ids), 16)
    valid = pack_first_fit(sizes, 24, 2)[0] >= 0
    assert v["spec_valid"].tolist() == [*valid, False] and v["target_hash"][:3].tolist() == [7, 8, 9]
    for k, s in enumerate(ids):
        tokens = np.flatnonzero(v["tok_spec"].ravel() == k)
        if not valid[k]:
            assert len(tokens) == 0
            continue
        m, i = spectrum_peaks(spectra, s, 16)
        assert len(tokens) == sizes[k] and (np.diff(tokens) == 1).all() and v["spec_tok"][k] == tokens[0]
        assert v["tok_cond"].ravel()[tokens].tolist() == [True] + [False] * len(m)
        assert (v["tok_mz"].ravel()[tokens[1:]] == m).all() and (v["tok_int"].ravel()[tokens[1:]] == i).all()
        assert (v["tok_int"].ravel()[tokens[1:]].max() == 1) and v["precursor_mz"][k] == spectra.precursor_mz[s]
    assert (v["tok_spec"] >= 0).sum() == sizes[valid].sum() and v["tok_cond"].sum() == valid.sum()
    assert v["mol_valid"].sum() == 3 and v["mol_hash"][:3].tolist() == [7, 8, 9]
    e = len(fps.idx)
    assert (v["fp_row"][:e] == fps.row).all() and (v["fp_row"][e:] == shape.mols - 1).all() and (v["fp_val"][e:] == 0).all()


def test_block_diagonal_attention_is_each_spectrum_alone():
    """A block over packed rows computes, for each spectrum, the block over that spectrum on its own."""
    torch.manual_seed(0)
    block = TransformerBlock(32, 4, 2, zero_init=False).double().eval()
    seg = torch.tensor([[0, 0, 0, 1, 1, -1], [2, 2, 2, 2, 2, -1]])
    x = torch.randn(2, 6, 32, dtype=torch.float64)
    got = block(x, (seg[:, :, None] == seg[:, None, :])[:, None])
    flat, s = got.flatten(0, 1), seg.flatten()
    for k in range(3):
        alone = x.flatten(0, 1)[s == k][None]
        assert torch.allclose(flat[s == k], block(alone, torch.ones(1, 1, len(alone[0]), len(alone[0]), dtype=torch.bool))[0],
                              atol=1e-12)


def test_block_without_recipe_is_the_torch_layer():
    """With the recipe off, the block is nn.TransformerEncoderLayer (pre-norm, GELU) under renamed
    parameters, the layout old inverse checkpoints are migrated to."""
    torch.manual_seed(0)
    ref = torch.nn.TransformerEncoderLayer(32, 4, 64, 0.0, activation="gelu", batch_first=True, norm_first=True)
    block = TransformerBlock(32, 4, 2, qk_norm=False, zero_init=False, relu2=False)
    names = {"self_attn.in_proj_weight": "qkv.weight", "self_attn.in_proj_bias": "qkv.bias",
             "self_attn.out_proj.weight": "out.weight", "self_attn.out_proj.bias": "out.bias", "linear1.weight": "ffn.0.weight",
             "linear1.bias": "ffn.0.bias", "linear2.weight": "ffn.2.weight", "linear2.bias": "ffn.2.bias",
             "norm1.weight": "ln1.weight", "norm1.bias": "ln1.bias", "norm2.weight": "ln2.weight", "norm2.bias": "ln2.bias"}
    block.load_state_dict({names[k]: v for k, v in ref.state_dict().items()})
    ref.eval(), block.eval()
    x = torch.randn(3, 7, 32)
    with torch.no_grad():
        assert torch.allclose(block(x, None), ref(x), atol=1e-5)


def test_zero_init_blocks_start_as_the_identity():
    x = torch.randn(2, 5, 32)
    assert torch.equal(TransformerBlock(32, 4, 2)(x, None), x)


def test_spectrum_embeddings_do_not_depend_on_packing():
    """The same spectra packed into rows of different lengths or in another order embed identically."""
    torch.manual_seed(0)
    spectra = ToySpectra(9, np.random.default_rng(3))
    model = InverseModel(InverseConfig(d_model=32, n_layers=2, n_heads=4, d_embed=16, mol_hidden=64, dropout=0.0,
                                       n_adducts=3, zero_init=False)).eval()
    ids = list(range(9))
    with torch.no_grad():
        dense = model.spec(collate_spectra(spectra, ids, 32, 64))
        assert collate_spectra(spectra, ids, 32, 64)["tok_spec"].shape[0] < 9  # really packed
        tight = model.spec(collate_spectra(spectra, ids, 32, 33))
        perm = np.random.default_rng(4).permutation(9)
        shuffled = model.spec(collate_spectra(spectra, perm.tolist(), 32, 128))
    assert torch.allclose(dense, tight, atol=1e-5) and torch.allclose(dense[perm], shuffled, atol=1e-5)


def test_residual_stream_stays_float32_under_autocast():
    seen = []
    model = InverseModel(InverseConfig(d_model=32, n_layers=2, n_heads=4, d_embed=16, mol_hidden=64, n_adducts=3))
    for layer in model.spec.layers:
        layer.register_forward_pre_hook(lambda _, args: seen.append(args[0].dtype))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        model.spec(collate_spectra(ToySpectra(3, np.random.default_rng(0)), [0, 1, 2], 32, 64))
    assert seen == [torch.float32] * 2



def test_unseen_libraries_are_conditioned_as_unknown_or_a_proxy():
    torch.manual_seed(0)
    spectra = ToySpectra(4, np.random.default_rng(5))
    model = InverseModel(InverseConfig(d_model=32, n_layers=2, n_heads=4, d_embed=16, mol_hidden=64, n_adducts=3,
                                       zero_init=False)).eval()
    model.spec.set_seen_libs(np.array([LIB_INDEX["enveda-180"], LIB_INDEX["pluskal_ms2"]]))

    def embed(lib: str) -> torch.Tensor:
        spectra.lib_id[:] = LIB_INDEX[lib]
        with torch.no_grad():
            return model.spec(collate_spectra(spectra, [0, 1, 2, 3], 32, 64))

    assert torch.equal(embed("enveda-np-examples"), embed("unknown"))
    assert not torch.allclose(embed("enveda-np-examples"), embed("enveda-180"))
    model.spec.condition_unseen_as("enveda-180")
    assert torch.equal(embed("enveda-np-examples"), embed("enveda-180"))
    assert torch.equal(embed("pluskal_ms2"), embed("pluskal_ms2"))
    with pytest.raises(AssertionError):
        model.spec.condition_unseen_as("riken")  # no training spectra: not a usable proxy
    model.spec.condition_all_as_unseen()  # as at test: a training library's spectra too
    assert torch.equal(embed("pluskal_ms2"), embed("enveda-180"))
    assert torch.equal(embed("enveda-np-examples"), embed("enveda-180"))


def test_physics_conditioning_cannot_read_the_library_or_domain():
    """condition="physics": no library or domain parameters, embeddings blind to both fields, the conditioning API
    refused."""
    torch.manual_seed(0)
    spectra = ToySpectra(4, np.random.default_rng(5))
    cfg = InverseConfig(**TOY, zero_init=False, condition="physics", lib_dropout=0.0)
    model = InverseModel(cfg).eval()
    assert not any(n.startswith(("spec.domain", "spec.lib")) for n in model.state_dict())

    def embed() -> torch.Tensor:
        with torch.no_grad():
            return model.spec(collate_spectra(spectra, [0, 1, 2, 3], 32, 64))

    base = embed()
    spectra.lib_id[:] = LIB_INDEX["enveda-180"]
    spectra.domain_id[:] = (spectra.domain_id + 1) % 3
    assert torch.equal(embed(), base)
    for call in (lambda: model.spec.set_seen_libs(np.array([0])), lambda: model.spec.condition_domain_as("qtof"),
                 lambda: model.spec.condition_unseen_as("unknown")):
        with pytest.raises(ValueError, match="physics"):
            call()
    model.spec.condition_all_as_unseen()  # every spectrum is conditioned so already: a no-op (scoring, e2s trunks)
    assert torch.equal(embed(), base)
    with pytest.raises(AssertionError, match="physics"):
        InverseConfig(**TOY, condition="physics")  # lib_dropout left on


TOY = dict(d_model=32, n_layers=2, n_heads=4, d_embed=16, mol_hidden=64, n_adducts=3)
JOINT = dict(mol_tower="graph", graph_d=32, graph_layers=2, graph_heads=4, cross_layers=2, cross_peaks=8, cross_heads=4)


def _toy_batches(store, graphs, joint: bool, n: int, rng, fragment_cuts: int = 0,
                 fragment_alternatives: int = 0) -> tuple[InverseShape, list[torch.Tensor]]:
    """`n` training-layout batches of 3 spectra, each owning C = 2 slots: its positive, then a decoy;
    with fragment evidence, half the spectra carry fragment ions of a molecule."""
    spectra = ToySpectra(12, np.random.default_rng(1))
    for s in range(0, 12, 2):
        plant_fragment_ions(spectra, s, SMILES[[1, 4, 6][s % 3]], 4, np.random.default_rng(s))
    shape = InverseShape(spectra=3, rows=2, row_len=40, peaks=32, mols=3 * 2 + 1, entries=2048, ce_values=MAX_CE_VALUES,
                         graph_rows=2 if joint else 0, graph_row_len=40, cross_peaks=8 if joint else 0,
                         fragment_cuts=fragment_cuts, fragment_alternatives=fragment_alternatives)
    bufs = []
    for _ in range(n):
        mols = rng.choice([0, 1, 2, 3, 4, 6], 6, replace=False)  # 3 positives, then 3 decoys
        hashes = mols.astype(np.int64) * 11
        slots = np.array([0, 2, 4, 1, 3, 5])
        batch = MolBatch(store.gather(mols), slots, hashes, graphs if joint else None, mols if joint else None)
        buf, dropped = shape.collate(spectra, rng.choice(12, 3, replace=False).tolist(), batch, target_hash=hashes[:3],
                                     formulas=slot_formulas(mols, slots, 3, 2) if joint else None)
        assert dropped == 0
        bufs.append(buf.pin_memory() if torch.cuda.is_available() else buf)
    return shape, bufs


@pytest.mark.gpu
@pytest.mark.parametrize(("optimizer", "joint", "fragment_cuts", "fragment_alternatives"),
                         [("muon", False, 0, 0), ("normuon", False, 0, 0), ("normuon", True, 0, 0),
                          ("normuon", True, 2, 0), ("normuon", True, 2, 32)])
def test_captured_step_matches_eager_steps(store, graphs, deterministic, optimizer, joint, fragment_cuts,
                                          fragment_alternatives):
    """The CUDA-graph train step does exactly what the same steps do eagerly (bitwise), and so does the
    graphed evaluation forward; for the fingerprint model and the joint one (graph tower, cross head,
    optionally fragment evidence)."""
    from casmi.cuda_graph import GraphedForward, StaticBatch
    from casmi.inverse.train import ContrastiveStep, InverseTrainConfig, contrastive_loss, stats_names
    from casmi.training import EMA, make_optimizers, set_lr_scale

    shape, bufs = _toy_batches(store, graphs, joint, 3, np.random.default_rng(2), fragment_cuts, fragment_alternatives)
    model_cfg = InverseConfig(**TOY, dropout=0.0, **(JOINT if joint else {}), fragment_cuts=fragment_cuts,
                              fragment_alternatives=fragment_alternatives)
    cfg = InverseTrainConfig(model=model_cfg, optimizer=optimizer)
    names = stats_names(joint)
    results = []
    for warmup in (1, 100):  # graph from the second step on; never
        torch.manual_seed(0)
        model = InverseModel(cfg.model).cuda()
        opts = make_optimizers(model, hidden_matrices(model), cfg)
        ema = EMA(list(model.parameters()), 0.9)
        compiled = torch.compile(model, dynamic=False) if fragment_alternatives else model
        loss = torch.compile(partial(contrastive_loss, cross_weight=0.5), dynamic=False) if fragment_alternatives else partial(contrastive_loss, cross_weight=0.5)
        step = ContrastiveStep(model, compiled, loss, opts, ema,
                               StaticBatch(shape, torch.device("cuda")), len(names), warmup=warmup)
        norms, gradients = [], []
        for i in range(8):
            set_lr_scale(opts, 0.5 + 0.1 * i)
            step(bufs[i % 3])
            norms.append(step.grad_norm.clone())
            if fragment_alternatives:
                gradients.extend(p.grad.clone() for p in model.parameters() if p.grad is not None)
        assert (step.graph is not None) == (warmup == 1)
        forward = GraphedForward(model, compiled, step.batch, torch.bfloat16, warmup=1 if warmup == 1 else 100,
                                 pool=step.graph_pool)
        outs = [forward(bufs[0]) for _ in range(2)]  # eager, then captured (warmup 1)
        results.append([p.detach().clone() for p in model.parameters()] + [a.clone() for a in ema.avg] + norms
                       + gradients + [step.totals.clone()] + [v.clone() for v in outs[-1].values()])
    for a, b in zip(*results, strict=True):
        assert torch.equal(a, b)
    *totals, n = results[0][-len(outs[-1]) - 1].tolist()
    assert n == 8 and len(totals) == len(names) and all(np.isfinite(totals))
    assert all(0 <= v <= n for name, v in zip(names, totals, strict=True) if name.endswith("acc"))


@pytest.mark.gpu
def test_dropout_masks_change_between_replays(store, deterministic):
    """Captured dropout (and library dropout) draws fresh masks on every replay: at learning rate 0 the
    same batch gives a new gradient each step with dropout, and the same gradient without."""
    from casmi.cuda_graph import StaticBatch
    from casmi.inverse.train import ContrastiveStep, InverseTrainConfig, contrastive_loss
    from casmi.training import make_optimizers, set_lr_scale

    spectra = ToySpectra(3, np.random.default_rng(1))
    shape = InverseShape(spectra=3, rows=2, row_len=40, peaks=32, mols=7, entries=2048, ce_values=MAX_CE_VALUES)
    mols = np.array([0, 1, 2, 3, 4, 6])
    buf, _ = shape.collate(spectra, [0, 1, 2], MolBatch(store.gather(mols), np.array([0, 2, 4, 1, 3, 5]), mols),
                           target_hash=mols[:3])
    buf = buf.pin_memory()
    for dropout in (0.0, 0.3):
        cfg = InverseTrainConfig(model=InverseConfig(d_model=32, n_layers=1, n_heads=4, d_embed=16, mol_hidden=64,
                                                     dropout=dropout, lib_dropout=dropout, n_adducts=3))
        torch.manual_seed(0)
        model = InverseModel(cfg.model).cuda()
        opts = make_optimizers(model, hidden_matrices(model), cfg)
        set_lr_scale(opts, 0.0)
        step = ContrastiveStep(model, torch.compile(model, dynamic=False), partial(contrastive_loss, cross_weight=1.0), opts,
                               None, StaticBatch(shape, torch.device("cuda")), 2, warmup=1)
        norms = []
        for _ in range(4):
            step(buf)
            norms.append(step.grad_norm.item())
        assert step.graph is not None
        assert (len(set(norms[1:])) == 3) if dropout else (len(set(norms)) == 1), norms


def test_graphs_pack_as_the_forward_model_lays_them_out(graphs):
    """Packed graphs: each molecule a global token then its atoms, pair codes from RDKit's topological
    distances and bond types, global-token codes both ways, everything across molecules masked; slots
    that do not fit are reported and keep the empty layout."""
    rows = np.array([4, 0, 1, 2, 6, 5])  # 5: unparsable (an empty graph: the global token alone)
    shape = InverseShape(spectra=1, rows=1, row_len=8, peaks=4, mols=8, entries=64, ce_values=MAX_CE_VALUES,
                         graph_rows=2, graph_row_len=16)
    v = shape.views(np.zeros(shape.layout()[1], np.uint8))
    reset_graphs(v, shape.mols - 1)
    slots = np.array([3, 0, 1, 2, 4, 5])
    fit = pack_graphs(graphs, rows, slots, v, pack_first_fit)
    # 10, 4, 8, 5, 7 and 1 tokens, first-fit decreasing into two rows of 16: ethanol fits neither.
    assert fit.tolist() == [True, False, True, True, True, True]
    L = shape.graph_row_len
    pairs = graph_pairs({k: torch.from_numpy(v[k]) for k in ("g_kind", "g_mol", "g_bond_pos", "g_bond")}).numpy()
    for r, s, ok in zip(rows, slots, fit, strict=True):
        n = int(graphs.atoms(np.array([r]))[0])
        if not ok:
            assert v["g_len"][s] == 1
            continue
        t = int(v["g_mol_tok"][s])
        row, o = divmod(t, L)
        assert v["g_len"][s] == 1 + n and v["g_kind"][t] == 1 and (v["g_kind"][t + 1 : t + 1 + n] == 2).all()
        assert (v["g_mol"][t : t + 1 + n] == s).all() and (v["g_tok"][s, : 1 + n] == t + np.arange(1 + n)).all()
        assert (v["g_tok"][s, 1 + n :] == t).all()
        code = pairs[row]
        if n:
            mol = Chem.MolFromSmiles(SMILES[r])
            dist = Chem.GetDistanceMatrix(mol).astype(np.int64)
            bond = np.zeros((n, n), np.int64)
            types = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3, Chem.BondType.AROMATIC: 4}
            for b in mol.GetBonds():
                bond[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] = bond[b.GetEndAtomIdx(), b.GetBeginAtomIdx()] = types[b.GetBondType()]
            assert (code[o + 1 : o + 1 + n, o + 1 : o + 1 + n] == dist * N_BOND_CODES + bond).all()
            assert (v["g_feat"][t + 1 : t + 1 + n, 0] == [ELEMENTS.index(a.GetSymbol()) for a in mol.GetAtoms()]).all()
        assert (code[o, o + 1 : o + 1 + n] == SPD_GLOBAL_OUT * N_BOND_CODES + NO_BOND).all()
        assert (code[o + 1 : o + 1 + n, o] == SPD_GLOBAL_IN * N_BOND_CODES + NO_BOND).all()
        assert code[o, o] == SPD_SELF * N_BOND_CODES + NO_BOND
        own = np.zeros(L, bool)
        own[o : o + 1 + n] = True
        assert (code[np.ix_(own, ~own)] == SPD_MASKED * N_BOND_CODES + NO_BOND).all()
    # Everything not owned by a packed molecule is the dummy's padding, attending to itself only.
    owned = np.zeros(shape.graph_rows * L, bool)
    for s, ok in zip(slots, fit, strict=True):
        if ok:
            owned[v["g_tok"][s, : v["g_len"][s]]] = True
    assert (v["g_mol"][~owned] == shape.mols - 1).all() and (v["g_kind"][~owned] == 0).all()


def test_graph_rows_overflow_leaves_molecules_out(graphs, store):
    spectra = ToySpectra(1, np.random.default_rng(0))
    shape = InverseShape(spectra=1, rows=1, row_len=40, peaks=32, mols=8, entries=512, ce_values=MAX_CE_VALUES,
                         graph_rows=1, graph_row_len=12)
    rows = np.array([4, 6, 1])  # 9 + 1, 6 + 1 and 7 + 1 tokens: only the largest fits one row of 12
    buf, dropped = shape.collate(spectra, [0], MolBatch(store.gather(rows), np.arange(3), None, graphs, rows))
    v = shape.views(buf.numpy())
    assert dropped == 2 and v["mol_valid"][:3].tolist() == [True, False, False]


def _brute_annotation(formula: np.ndarray, mz: float, deltas: np.ndarray, tol_ppm: float, tol_abs: float):
    """(matches, best |error|, its subformula) over every subformula and ion delta, by enumeration."""
    tol = max(tol_ppm * 1e-6 * mz, tol_abs)
    found = []
    for f in np.ndindex(*(formula + 1)):
        f = np.array(f)
        rdbe = 1 + (RDBE_WEIGHT * f).sum()
        if rdbe < -1:
            continue
        mass = sum(MONOISOTOPIC[e] * c for e, c in zip(ELEMENTS, f, strict=True))
        for k, d in enumerate(deltas):
            if np.isfinite(d) and abs(mz - d - mass) <= tol:
                found.append((abs(mz - d - mass), k, f))
    return found


def test_annotation_equals_brute_force():
    """Every subformula of C5H9NO2S within tolerance is counted and the closest is reported, for peaks at
    true fragment ions (protonated and sodiated), near misses and nothing."""
    formula = formula_vector(parse_formula("C5H9NO2S")).astype(np.int64)
    def ion(counts: dict, delta: float) -> float:
        return sum(MONOISOTOPIC[e] * c for e, c in counts.items()) + delta

    deltas = ion_deltas(1, 22.98977)  # [M+Na]+: protonation and the sodium carrier
    mz = np.array([ion({"C": 2, "H": 4, "N": 1}, PROTON), ion({"C": 3, "H": 5, "O": 2}, deltas[1]),
                   ion({"C": 5, "H": 9, "N": 1, "O": 2, "S": 1}, PROTON) + 0.01, 77.5, ion({"C": 1, "H": 3, "S": 1}, PROTON)])
    out = np.zeros((len(mz), N_ANN), np.int16)
    annotate(formula, mz, deltas, out)
    for q in range(len(mz)):
        found = _brute_annotation(formula, mz[q], deltas, 20.0, 0.002)
        assert out[q, A_MATCHES] == min(len(found), 64) and out[q, A_MATCHED] == bool(found)
        if not found:
            assert (out[q, : 2 * len(ELEMENTS)] == 0).all()
            continue
        err, kind, f = min(found, key=lambda x: x[0])
        assert (out[q, : len(ELEMENTS)] == f).all() and out[q, A_KIND] == kind
        assert (out[q, len(ELEMENTS) : 2 * len(ELEMENTS)] == formula - f).all()
        assert abs(out[q, A_ERR]) == round(err / mz[q] * 1e7)
    assert out[0, A_MATCHED] and out[0, ELEMENTS.index("N")] == 1 and out[1, A_KIND] == 1 and not out[3, A_MATCHED]


def test_joint_loss_layout():
    """Retrieval: each spectrum's positive is slot i * C among all valid slots not sharing its key; cross
    head: among its own valid slots only. Uncounted spectra (invalid, or an invalid positive) add nothing."""
    from casmi.inverse.train import contrastive_loss

    torch.manual_seed(0)
    B, C = 3, 4
    M = B * C + 1
    out = {"spec": F.normalize(torch.randn(B, 8), dim=-1), "mol": F.normalize(torch.randn(M, 8), dim=-1),
           "cross": torch.randn(B, C)}
    mol_valid = torch.ones(M, dtype=torch.bool)
    mol_valid[[2, 7, M - 1]] = False  # a decoy of spectrum 0, a decoy of 1, the dummy
    mol_hash = torch.arange(M)
    mol_hash[5] = 4  # spectrum 1's decoy shares its key
    batch = {"mol_valid": mol_valid, "spec_valid": torch.tensor([True, True, False]), "mol_hash": mol_hash,
             "target_hash": torch.tensor([0, 4, 8])}
    scale = torch.tensor(10.0)
    loss, stats = contrastive_loss(out, scale, batch, cross_weight=0.5)
    bi, cross = [], []
    for i in range(2):
        keep = [m for m in range(M) if mol_valid[m] and (m == i * C or mol_hash[m] != batch["target_hash"][i])]
        logits = scale * out["mol"][keep] @ out["spec"][i]
        bi.append(-torch.log_softmax(logits, 0)[keep.index(i * C)])
        own = [c for c in range(C) if mol_valid[i * C + c]]
        cross.append(-torch.log_softmax(out["cross"][i, own], 0)[0])
    assert torch.allclose(stats[0], torch.stack(bi).mean()) and torch.allclose(stats[2], torch.stack(cross).mean())
    assert torch.allclose(loss, stats[0] + 0.5 * stats[2])


@pytest.mark.parametrize("fragment_cuts", [0, 2])
def test_joint_scores_do_not_depend_on_the_batch(store, graphs, fragment_cuts):
    """A (spectrum, molecule) pair's cross logit and the molecule's embedding are the same whatever else
    is in the batch and wherever it is packed."""
    torch.manual_seed(0)
    model = InverseModel(InverseConfig(**TOY, dropout=0.0, zero_init=False, **JOINT, fragment_cuts=fragment_cuts)).eval()
    spectra = ToySpectra(4, np.random.default_rng(7))
    plant_fragment_ions(spectra, 0, SMILES[1], 4, np.random.default_rng(0))
    shape = InverseShape(spectra=2, rows=2, row_len=40, peaks=32, mols=7, entries=1024, ce_values=MAX_CE_VALUES,
                         graph_rows=3, graph_row_len=24, cross_peaks=8, fragment_cuts=fragment_cuts)

    def run(spec_ids, mol_rows, slots):
        buf, dropped = shape.collate(spectra, spec_ids, MolBatch(store.gather(mol_rows), slots, None, graphs, mol_rows),
                                     formulas=slot_formulas(mol_rows, slots, 2, 3))
        assert dropped == 0
        with torch.no_grad():
            return model(shape.views(buf))

    a = run([0, 1], np.array([1, 4, 0, 2, 3, 6]), np.arange(6))
    b = run([3, 0], np.array([6, 2, 3, 4, 1]), np.array([0, 1, 2, 3, 5]))
    # spectrum 0: slots 0 (row 1), 1 (row 4) in a; slots 5 (row 1), 3 (row 4) of spectrum 1 in b
    assert torch.allclose(a["cross"][0, 0], b["cross"][1, 2], atol=1e-5)
    assert torch.allclose(a["cross"][0, 1], b["cross"][1, 0], atol=1e-5)
    assert torch.allclose(a["mol"][0], b["mol"][5], atol=1e-5) and torch.allclose(a["mol"][1], b["mol"][3], atol=1e-5)
    assert torch.allclose(a["spec"][0], b["spec"][1], atol=1e-5)
    assert not torch.allclose(a["cross"][0, 0], a["cross"][0, 1])


def test_peak_dropout_keeps_the_base_peak_and_matches_capacity_sizes():
    spectra = ToySpectra(30, np.random.default_rng(5))
    rng = np.random.default_rng(6)
    ids = np.arange(30)
    drop = rng.random((30, 32)) < 0.5
    for s in ids:
        m, i = spectrum_peaks(spectra, int(s), 32)
        md, id_ = spectrum_peaks(spectra, int(s), 32, drop[s])
        assert set(md.tolist()) <= set(m.tolist()) and m[np.argmax(i)] in md and id_.max() == 1
        assert len(md) == max(1, (~drop[s, : len(m)]).sum() + drop[s, np.argmax(i)])
    sizes = spectrum_sizes(spectra, ids, 32, drop)
    packed = pack_spectra(spectra, ids.tolist(), 32, 40, drop=drop)
    assert (np.bincount(packed["tok_spec"][packed["tok_spec"] >= 0], minlength=30) == sizes).all()
    assert (sizes < spectrum_sizes(spectra, ids, 32)).any()


@pytest.mark.gpu
@pytest.mark.parametrize("fragment_cuts", [0, 2])
def test_joint_scoring_matches_the_training_forward(graphs, monkeypatch, fragment_cuts):
    """`score_candidates` for the joint model (blocks of distinct molecules, per-pair annotations) gives
    what the training forward gives for each (spectrum, candidate) pair, averaged and maxed per query
    (both in float32: CUDA autocast to float32 is disabled autocast)."""
    import polars as pl

    import casmi.inverse.score as score
    from casmi.inverse.annotate import formula_counts
    from casmi.inverse.data import fp_cache
    from casmi.inverse.score import score_candidates
    from casmi.molgraph import graph_cache

    torch.manual_seed(0)
    model = InverseModel(InverseConfig(**TOY, dropout=0.0, zero_init=False, **JOINT, fragment_cuts=fragment_cuts)).cuda().eval()
    spectra = ToySpectra(3, np.random.default_rng(8))
    plant_fragment_ions(spectra, 0, "CCCCCC", 4, np.random.default_rng(0))
    plant_fragment_ions(spectra, 2, "O=C(O)c1ccccc1", 4, np.random.default_rng(1))
    smiles = ["CCO", "CCN", "CCCCCC", "CC(=O)O", "c1ccccc1O", "O=C(O)c1ccccc1", "CCO"]
    formulas = ["C2H6O", "C2H7N", "C6H14", "C2H4O2", "C6H6O", "C7H6O2", "C2H6O"]
    cands = pl.DataFrame({"qid": [0, 0, 0, 0, 1, 1, 1], "ik14": [f"K{i}" for i in range(7)], "smiles": smiles,
                          "formula": formulas})
    queries = pl.DataFrame({"qid": [0, 1], "spectra": [[0, 1], [2]]})
    monkeypatch.setattr(score, "amp_dtype", lambda *_: torch.float32)
    monkeypatch.setattr(score, "BLOCK_CANDS", 3)  # several blocks, each a stretch of the cache order
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    got = score_candidates(model, {"max_peaks": 32}, cands, queries, spectra, torch.device("cuda"))

    fps = FingerprintStore.cached(fp_cache())
    store = GraphStore.cached(graph_cache())
    fp_rows, g_rows = fp_cache().rows(cands["smiles"]), graph_cache().rows(cands["smiles"])
    shape = InverseShape(spectra=1, rows=1, row_len=40, peaks=32, mols=2, entries=512, ce_values=MAX_CE_VALUES,
                         graph_rows=1, graph_row_len=136, cross_peaks=8, fragment_cuts=fragment_cuts)
    counts = formula_counts(formulas)
    for i, qid in enumerate(cands["qid"].to_list()):
        inv, xe = [], []
        for s in queries["spectra"][qid].to_list():
            buf, _ = shape.collate(spectra, [s], MolBatch(fps.gather(fp_rows[i : i + 1]), np.array([0]), None, store,
                                                          g_rows[i : i + 1]), formulas=counts[i : i + 1, None])
            with torch.no_grad():
                out = model(shape.views(buf.cuda()))
            inv.append((model.scale() * (out["spec"][0].float() @ out["mol"][0].float())).item())
            xe.append(out["cross"][0, 0].item())
        row = got.row(i, named=True)
        assert row["inv_mean"] == pytest.approx(np.mean(inv), abs=1e-3) and row["inv_max"] == pytest.approx(max(inv), abs=1e-3)
        assert row["xe_mean"] == pytest.approx(np.mean(xe), abs=1e-3) and row["xe_max"] == pytest.approx(max(xe), abs=1e-3)



def test_batched_annotation_equals_per_spectrum():
    """`annotate_keys` (every (spectrum, formula) key in parallel) writes what `annotate_spectrum` writes
    for each key, with ragged peak counts and adducts with and without a carrier."""
    from casmi.inverse.annotate import annotate_keys, annotate_spectrum, formula_counts

    rng = np.random.default_rng(4)
    formulas = formula_counts(["C5H9NO2S", "C7H6O2", "C2H6O", "C10H16N5O13P3"])
    n_spec, width = 5, 9
    n_mz = rng.integers(0, width + 1, n_spec)
    mz = np.zeros((n_spec, width))
    for s in range(n_spec):
        mz[s, : n_mz[s]] = np.sort(rng.uniform(15, 400, n_mz[s]))
    prec = rng.uniform(40, 500, n_spec)
    deltas = np.stack([ion_deltas(1, 22.98977) if s % 2 else ion_deltas(1, np.nan) for s in range(n_spec)])
    key_spec = np.repeat(np.arange(n_spec), len(formulas))
    key_formula = np.tile(np.arange(len(formulas)), n_spec)
    got = np.zeros((len(key_spec), 1 + width, N_ANN), np.int16)
    annotate_keys(formulas, prec, mz, n_mz, deltas, key_spec, key_formula, got)
    for k, (s, f) in enumerate(zip(key_spec, key_formula, strict=True)):
        want = np.zeros((1 + width, N_ANN), np.int16)
        annotate_spectrum(formulas[f].astype(np.int64), float(prec[s]), mz[s, : n_mz[s]], deltas[s], want[: 1 + n_mz[s]])
        assert (got[k] == want).all()
    assert got[:, 1:, A_MATCHED].any()


def test_cross_annotations_follow_each_slot_formula(store):
    """Each (spectrum, slot) pair is annotated against that slot's formula: the precursor as an ion of
    it (matched, with its mass error, for the right formula only) and the peaks; slots sharing a formula
    share the annotation."""
    from casmi.inverse.annotate import KIND_PRECURSOR, annotate_spectrum

    spectra = ToySpectra(1, np.random.default_rng(3))
    spectra.adduct_id[:] = 0  # [M+H]+
    benzoic = SMILES_FORMULAS[4].astype(np.int64)
    spectra.precursor_mz[0] = (benzoic * np.array([MONOISOTOPIC[e] for e in ELEMENTS])).sum() + PROTON
    shape = InverseShape(spectra=1, rows=1, row_len=40, peaks=32, mols=5, entries=512, ce_values=MAX_CE_VALUES,
                         cross_peaks=8)
    rows, slots = np.array([4, 0, 4, 6]), np.arange(4)
    buf, _ = shape.collate(spectra, [0], MolBatch(store.gather(rows), slots), formulas=slot_formulas(rows, slots, 1, 4))
    v = shape.views(buf.numpy())
    q = int(v["x_len"][0])
    for c, r in enumerate(rows):
        m, i = spectrum_peaks(spectra, 0, 32)
        from casmi.inverse.data import cross_top

        want = np.zeros((q, N_ANN), np.int16)
        annotate_spectrum(SMILES_FORMULAS[r].astype(np.int64), float(spectra.precursor_mz[0]), m[cross_top(i, 8)],
                          np.array([PROTON, np.nan]), want)
        assert (v["x_ann"][0, c, :q] == want).all() and (v["x_ann"][0, c, q:] == 0).all()
    assert (v["x_ann"][0, 0] == v["x_ann"][0, 2]).all()
    assert v["x_ann"][0, 0, 0, A_MATCHED] and (v["x_ann"][0, 0, 0, : len(ELEMENTS)] == benzoic).all()
    assert v["x_ann"][0, 0, 0, A_KIND] == KIND_PRECURSOR and abs(v["x_ann"][0, 0, 0, A_ERR]) <= 1
    assert not v["x_ann"][0, 1, 0, A_MATCHED]  # ethanol: the precursor is no ion of it


def test_foreign_windows_sample_other_formulas_within_the_window():
    from casmi.data.foreign import sample_windows

    rng = np.random.default_rng(0)
    mono = np.sort(rng.uniform(100, 101, 20000))
    formula = rng.integers(0, 5, len(mono))
    mass = np.array([100.2, 100.7, 150.0])
    own = np.array([1, 3, 0])
    q, rows = sample_windows(mono, formula, mass, own, 10.0, 8, np.random.default_rng(1))
    assert np.bincount(q, minlength=3).tolist() == [8, 8, 0]  # nothing within 10 ppm of 150
    assert (np.abs(mono[rows] - mass[q]) <= mass[q] * 1e-5).all() and (formula[rows] != own[q]).all()
    assert all(len(np.unique(rows[q == i])) == 8 for i in range(2))


def test_batches_put_hard_decoys_first_and_downsample_e180():
    from casmi.inverse.train import DECOY, HARD, OWNER, ContrastiveBatches, InverseTrainConfig

    # Six molecules (4 and 5 e180-only), each with 20 same-formula decoys (hashes 1000 m + row) and 10
    # hard decoys, the first three of which are also among its same-formula decoys.
    hashes = [np.arange(6), 1000 * np.repeat(np.arange(6), 20) + np.tile(np.arange(20), 6), np.zeros(0, np.int64),
              1000 * np.repeat(np.arange(6), 10) + np.tile(np.r_[0:3, 500:507], 6)]
    mols = SimpleNamespace(hashes=hashes, decoy_rows=lambda m: np.arange(20 * m, 20 * m + 20),
                           hard_rows=lambda m: np.arange(10 * m, 10 * m + 10), foreign_rows=lambda m: np.zeros(0, np.int64))
    cfg = InverseTrainConfig(batch_mols=2, decoys=6, hard=4, foreign=0, e180_share=0.5)
    ds = ContrastiveBatches({m: np.array([m]) for m in range(6)}, mols, cfg, seed=0, downsampled=np.array([4, 5]))
    assert len(ds) == 6 // 2  # as many steps as without downsampling
    for epoch in range(4):
        ds.epoch = epoch
        order = ds.order()
        # A pass of 0-3 and one of 4, 5, then the start of the next pass.
        assert len(order) == 6 and set(order[:5].tolist()) >= {0, 1, 2, 3} and len(set(order[:5].tolist()) & {4, 5}) == 1
        for b in range(len(ds)):
            chunk, _, src, rows, slots, _ = ds.plan(b)
            C = 1 + cfg.decoys
            for i, m in enumerate(chunk.tolist()):
                mine = (slots >= i * C) & (slots < (i + 1) * C)
                s, r = src[mine], rows[mine]
                assert s[0] == OWNER and r[0] == m and (s == HARD).sum() == 4 and (s == DECOY).sum() == 2
                keys = [int(hashes[k][j]) for k, j in zip(s[1:], r[1:], strict=True)]
                assert len(set(keys)) == 6 and all(k // 1000 == m for k in keys)
                assert sorted(slots[mine].tolist()) == list(range(i * C, (i + 1) * C))


def test_matched_negatives_share_formula_and_acquisition_domain():
    from casmi.inverse.train import DECOY, OWNER, ContrastiveBatches, InverseTrainConfig, MatchedPools

    # Eight structures: 0-3 of formula A, 4-7 of formula B. Spectra 2m and 2m + 1 are structure m's; domains by
    # spectrum make structures 0, 1, 4, 5 domain 0 only, 2 and 6 domain 1 only, 3 and 7 both. Structure 1 shares
    # structure 0's metric key.
    formula = np.repeat(np.array([[6, 12], [7, 14]], np.int16), 4, 0)
    groups = {m: np.array([2 * m, 2 * m + 1]) for m in range(8)}
    domain = np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1])
    pools = MatchedPools(groups, formula, domain)
    assert sorted(pools.pool(0, 0).tolist()) == [0, 1, 3] and sorted(pools.pool(3, 1).tolist()) == [2, 3]
    assert sorted(pools.pool(6, 1).tolist()) == [6, 7] and len(pools.pool(0, 1)) == 0
    hashes = [np.array([0, 0, 2, 3, 4, 5, 6, 7]), 1000 * np.repeat(np.arange(8), 20) + np.tile(np.arange(20), 8),
              np.zeros(0, np.int64), np.zeros(0, np.int64)]
    mols = SimpleNamespace(hashes=hashes, formula=formula, decoy_rows=lambda m: np.arange(20 * m, 20 * m + 20),
                           hard_rows=lambda m: np.zeros(0, np.int64), foreign_rows=lambda m: np.zeros(0, np.int64))
    cfg = InverseTrainConfig(batch_mols=8, decoys=4, matched_negatives=2, foreign=0)
    ds = ContrastiveBatches(groups, mols, cfg, seed=0, domain=domain)
    C = 1 + cfg.decoys
    for epoch in range(3):
        ds.epoch = epoch
        chunk, spec, src, rows, slots, _ = ds.plan(0)
        for i, m in enumerate(chunk.tolist()):
            mine = (slots >= i * C) & (slots < (i + 1) * C)
            s, r = src[mine], rows[mine]
            assert s[0] == OWNER and r[0] == m and len(s) == C
            matched = r[1:][s[1:] == OWNER]
            expected = {o for o in pools.pool(m, domain[spec[i]]).tolist() if hashes[0][o] != hashes[0][m]}
            assert set(matched.tolist()) <= expected and len(matched) == min(2, len(expected))
            assert (s[1:] == DECOY).sum() == cfg.decoys - len(matched)  # the short pool falls back to decoys


FRAGMENT_SMILES = ["CCO", "c1ccccc1O", "O=C(O)c1ccccc1", "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "C1CC2CCC1C2", "C" * 70 + "O"]


def _graph_store(smiles: list[str]) -> GraphStore:
    parts = [encode(s) for s in smiles]
    return GraphStore(np.concatenate(parts), np.r_[0, np.cumsum([len(p) for p in parts])].astype(np.int64))


def test_fragments_equal_the_reference_enumeration():
    """From graph records: the fragments `casmi.fragments` enumerates from the RDKit molecule (atom
    sets, neutral masses, cuts), mass-sorted; atoms past 64 use the second mask word."""
    from casmi.fragments import fragment, mol_graph
    from casmi.inverse.fragments import molecule_fragments

    store = _graph_store(FRAGMENT_SMILES)
    for cuts in (1, 2):
        off, masses, n_cuts, masks = molecule_fragments(*store.gather(np.arange(len(FRAGMENT_SMILES))), cuts)
        for i, s in enumerate(FRAGMENT_SMILES):
            ref = fragment(mol_graph(Chem.MolFromSmiles(s)), cuts, 8192)
            sl = slice(off[i], off[i + 1])
            assert (np.diff(masses[sl]) >= 0).all()
            got = sorted(zip(masks[sl, 0].tolist(), masks[sl, 1].tolist(), np.round(masses[sl], 6).tolist(), n_cuts[sl].tolist(), strict=True))
            assert got == sorted(zip(ref.lo.tolist(), ref.hi.tolist(), np.round(ref.masses, 6).tolist(), ref.n_cuts.tolist(), strict=True))
    assert masks[off[-2] : off[-1], 1].any()


def test_fragment_matches_equal_brute_force():
    """Each m/z's evidence is the brute force over all fragments, both ion deltas and hydrogen shifts
    within tolerance: the code of the least-error match among those of the fewest cuts plus |shift|, the
    union of those fragments' atoms, the count of all matches, the union's share of the atoms and the
    error over the tolerance; m/z values past n_mz stay unmatched."""
    from casmi.inverse.annotate import TOL_ABS, TOL_PPM
    from casmi.inverse.fragments import (
        MAX_DH,
        N_FRAGMENT_STATS,
        fragment_code,
        match_fragments,
        molecule_fragments,
    )

    rng = np.random.default_rng(0)
    store = _graph_store(FRAGMENT_SMILES)
    off, masses, cuts, masks = molecule_fragments(*store.gather(np.arange(len(FRAGMENT_SMILES))), 2)
    deltas = np.stack([ion_deltas(1, np.nan), ion_deltas(1, 22.98977), ion_deltas(-1, np.nan)])
    pair_mol, pair_spec = np.repeat(np.arange(len(FRAGMENT_SMILES)), 3), np.tile(np.arange(3), len(FRAGMENT_SMILES))
    # Per pair: fragment ions (shifted by -3..3 H, jittered within and beyond tolerance) and random m/z.
    mz = np.zeros((len(pair_mol), 40))
    for p, (i, s) in enumerate(zip(pair_mol, pair_spec, strict=True)):
        f = rng.integers(off[i], off[i + 1], 30)
        mz[p, :30] = masses[f] + deltas[s, 0] + rng.integers(-3, 4, 30) * MONOISOTOPIC["H"] + rng.normal(0, 3e-3, 30)
        mz[p, 30:] = rng.uniform(20, 1100, 10)
    n_mz = np.full(len(pair_mol), 38)
    code = np.zeros((len(pair_mol), 40), np.uint8)
    mask = np.zeros((len(pair_mol), 40, 2), np.uint64)
    stat = np.zeros((len(pair_mol), 40, N_FRAGMENT_STATS), np.float32)
    match_fragments(off, masses, cuts, masks, pair_mol, np.arange(len(pair_mol)), mz, n_mz, deltas[pair_spec], code, mask,
                    stat)
    bits = lambda w: bin(int(w[0])).count("1") + bin(int(w[1])).count("1")  # noqa: E731
    matched = 0
    for p, (i, s) in enumerate(zip(pair_mol, pair_spec, strict=True)):
        for q in range(40):
            tol = max(TOL_PPM * 1e-6 * mz[p, q], TOL_ABS)
            hits = [(int(cuts[j]) + abs(dh), mz[p, q] - d - dh * MONOISOTOPIC["H"] - masses[j], j, dh, k)
                    for j in range(off[i], off[i + 1]) if q < 38 for k, d in enumerate(deltas[s]) if not np.isnan(d)
                    for dh in range(-MAX_DH, MAX_DH + 1)
                    if abs(mz[p, q] - d - dh * MONOISOTOPIC["H"] - masses[j]) <= tol]
            if not hits:
                assert code[p, q] == 0 and not mask[p, q].any() and not stat[p, q].any()
                continue
            matched += 1
            pen = min(h[0] for h in hits)
            best = [h for h in hits if h[0] == pen]
            union = np.bitwise_or.reduce(masks[[h[2] for h in best]], axis=0)
            err = min(abs(h[1]) for h in best)
            assert any(code[p, q] == fragment_code(int(cuts[j]), dh, k) for _, e, j, dh, k in best if abs(e) == err)
            assert (mask[p, q] == union).all()
            assert stat[p, q, 0] == pytest.approx(np.log1p(len(hits)))
            assert stat[p, q, 1] == pytest.approx(bits(union) / bits(masks[off[i + 1] - 1]))
            assert abs(stat[p, q, 2]) == pytest.approx(err / tol, abs=1e-5)
    assert matched > len(pair_mol) * 10


def test_fragment_atoms_expand_the_masks():
    """Atom a is bit a % 64 of word a // 64, unpacked alike on the CPU (collation) and the GPU (scoring)."""
    from casmi.inverse.data import _scatter_fragment_atoms
    from casmi.inverse.fragments import unpack_atoms
    from casmi.inverse.model import fragment_atoms

    rng = np.random.default_rng(1)
    words = rng.integers(0, 2**63, (5, 7, 2), dtype=np.uint64) | (rng.integers(0, 2, (5, 7, 2), dtype=np.uint64) << np.uint64(63))
    atoms = np.arange(128)
    want = ((words[..., atoms // 64] >> (atoms % 64).astype(np.uint64)) & np.uint64(1)).astype(bool)
    assert (unpack_atoms(words) == want).all()
    assert (fragment_atoms(torch.from_numpy(words.view(np.int64))).numpy() == want).all()
    destinations = np.array([8, 2, 5, 0, 9], np.int64)
    observed = np.zeros((10, 7, 128), bool)
    expected = observed.copy()
    expected[destinations] = want
    _scatter_fragment_atoms(destinations, words, observed)
    np.testing.assert_array_equal(observed, expected, strict=True)


def plant_fragment_ions(spectra, s: int, smiles: str, k: int, rng) -> None:
    """Makes `k` of spectrum `s`'s peaks [M+H]+ ions of fragments of `smiles` (single cuts, shifted by up
    to one hydrogen) and the most intense, so they are cross queries."""
    from casmi.inverse.fragments import molecule_fragments

    off, masses, cuts, _ = molecule_fragments(*_graph_store([smiles]).gather(np.array([0])), 1)
    spectra.adduct_id[s] = 0
    lo = spectra.peak_off[s]
    n = min(k, spectra.peak_off[s + 1] - lo)
    f = rng.choice(np.flatnonzero(cuts == 1), n)
    spectra.mz[lo : lo + n] = masses[f] + PROTON + rng.integers(-1, 2, n) * MONOISOTOPIC["H"]
    spectra.intensity[lo : lo + n] = 2.0


def test_collated_fragment_evidence_is_each_slot_molecules(store, graphs):
    """x_frag, x_fstat and x_fatoms of each (spectrum, slot) pair: the queries (precursor, then the cross peaks)
    matched against that slot's molecule; a planted fragment ion is matched."""
    from casmi.inverse.data import cross_top
    from casmi.inverse.fragments import match_fragments, molecule_fragments, unpack_atoms

    rng = np.random.default_rng(2)
    spectra = ToySpectra(2, rng)
    plant_fragment_ions(spectra, 0, SMILES[4], 5, rng)
    spectra.adduct_id[1] = 0
    spectra.precursor_mz[1] = (SMILES_FORMULAS[1] * np.array([MONOISOTOPIC[e] for e in ELEMENTS])).sum() + PROTON
    shape = InverseShape(spectra=2, rows=2, row_len=40, peaks=32, mols=7, entries=1024, ce_values=MAX_CE_VALUES,
                         graph_rows=3, graph_row_len=24, cross_peaks=8, fragment_cuts=2)
    rows, slots = np.array([4, 0, 1, 1, 2, 4]), np.array([0, 1, 2, 3, 4, 5])
    buf, _ = shape.collate(spectra, [0, 1], MolBatch(store.gather(rows), slots, None, graphs, rows),
                           formulas=slot_formulas(rows, slots, 2, 3))
    v = shape.views(buf.numpy())
    for slot, r in zip(slots, rows, strict=True):
        s = slot // 3
        m, inten = spectrum_peaks(spectra, s, 32)
        mz = np.r_[spectra.precursor_mz[s], m[cross_top(inten, 8)]][None]
        code = np.zeros((1, 9), np.uint8)
        mask = np.zeros((1, 9, 2), np.uint64)
        stat = np.zeros((1, 9, 3), np.float32)
        frags = molecule_fragments(*graphs.gather(np.array([r])), 2)
        delta = ion_deltas(int(spectra.adducts.charge[spectra.adduct_id[s]]), float(spectra.adducts.carrier_mass[spectra.adduct_id[s]]))
        match_fragments(*frags, np.array([0]), np.array([0]), mz, np.array([mz.shape[1]]), delta[None], code, mask, stat)
        assert (v["x_frag"][s, slot % 3] == code[0]).all() and (v["x_fatoms"][s, slot % 3] == unpack_atoms(mask[0])).all()
        assert (v["x_fstat"][s, slot % 3] == stat[0]).all()
    assert (v["x_frag"][0, 0, 1:] > 0).sum() >= 5  # benzoic acid explains its planted ions
    assert v["x_frag"][1, 0, 0] > 0 and v["x_frag"][1, 1, 0] == 0  # spectrum 1: the precursor is phenol, no acetic acid


def test_batches_draw_switch_decoys_into_decoy_slots_and_only_when_configured():
    from casmi.inverse.train import DECOY, HARD, OWNER, SWITCH, ContrastiveBatches, InverseTrainConfig

    # Four molecules, each with 20 same-formula decoys (hashes 1000 m + row), 6 hard decoys and 6 switch decoys; the
    # first two switch decoys share keys with hard decoys 0 and 1 and the third with same-formula decoy 2.
    n = 4
    empty = np.zeros(0, np.int64)
    hashes = [np.arange(n), 1000 * np.repeat(np.arange(n), 20) + np.tile(np.arange(20), n), empty,
              1000 * np.repeat(np.arange(n), 6) + np.tile(np.arange(500, 506), n), empty, empty,
              1000 * np.repeat(np.arange(n), 6) + np.tile(np.r_[500, 501, 2, 700:703], n)]
    calls = []

    def owned_rows(source, m):
        calls.append(source)
        return np.arange(6 * m, 6 * m + 6)

    mols = SimpleNamespace(hashes=hashes, decoy_rows=lambda m: np.arange(20 * m, 20 * m + 20),
                           hard_rows=lambda m: np.arange(6 * m, 6 * m + 6), foreign_rows=lambda m: empty,
                           owned_rows=owned_rows)
    groups = {m: np.array([m]) for m in range(n)}
    cfg = InverseTrainConfig(batch_mols=2, decoys=10, hard=2, switch_decoys=4, foreign=0)
    ds = ContrastiveBatches(groups, mols, cfg, seed=0)
    C = 1 + cfg.decoys
    for epoch in range(5):
        ds.epoch = epoch
        for b in range(len(ds)):
            chunk, _, src, rows, slots, _ = ds.plan(b)
            for i, m in enumerate(chunk.tolist()):
                mine = (slots >= i * C) & (slots < (i + 1) * C)
                s, r = src[mine], rows[mine]
                assert s[0] == OWNER and (s == HARD).sum() == 2 and (s == SWITCH).sum() == 4 and (s == DECOY).sum() == 4
                assert (s[1:3] == HARD).all() and (s[3:7] == SWITCH).all()  # hard, then switch, then same-formula
                keys = [int(hashes[k][j]) for k, j in zip(s[1:], r[1:], strict=True)]
                assert len(set(keys)) == cfg.decoys and all(k // 1000 == m for k in keys)
                assert sorted(slots[mine].tolist()) == list(range(i * C, (i + 1) * C))
    assert set(calls) == {SWITCH}
    # Off: the switch table is never read, so no draw is made from it and the plan's random stream is the old one.
    calls.clear()
    off = ContrastiveBatches(groups, mols, InverseTrainConfig(batch_mols=2, decoys=10, hard=2, foreign=0), seed=0)
    off.plan(0)
    assert calls == []


def test_table_arrays_hash_a_keyless_row_by_its_smiles(tmp_path, monkeypatch):
    import polars as pl

    from casmi.inverse import train
    from casmi.inverse.data import key_hash

    pl.DataFrame({"key": ["K1", None], "formula": ["C6H6", "C6H6"], "smiles": ["c1ccccc1", "C1=CC=CCC1"]}).write_parquet(
        tmp_path / "t.parquet")
    cache = SimpleNamespace(rows=lambda s: np.arange(len(s)), generation=lambda: None)
    monkeypatch.setattr(train.GraphStore, "cached", classmethod(lambda cls, c: SimpleNamespace(atoms=lambda r: r + 6)))
    got = train.table_arrays(tmp_path / "t.parquet", cache)
    assert got["hash"].tolist() == [key_hash("K1"), key_hash("C1=CC=CCC1")]


def test_bit_head_reads_each_spectrum_structures_bits_and_starts_at_the_prior():
    from casmi.inverse.objectives import BitHead

    rng = np.random.default_rng(0)
    bits = rng.random((5, 64)) < np.linspace(0.05, 0.9, 64)
    packed = np.packbits(bits, axis=1, bitorder="little")
    hashes = np.array([-7, 3, 10, 11, 40])
    head = BitHead(torch.from_numpy(hashes), torch.from_numpy(packed), d_embed=8, hidden=16)
    y, found = head.targets(torch.tensor([10, 5, -7, 40, 99]))
    assert found.tolist() == [True, False, True, True, False]
    assert torch.equal(y[[0, 2, 3]], torch.from_numpy(bits[[2, 0, 4]]).float())
    # At the start the logits are the table's bit log-odds whatever the embedding.
    spec = torch.randn(4, 8, requires_grad=True)
    p = torch.from_numpy(bits.mean(0)).float().clamp(1e-4, 1 - 1e-4)
    assert torch.allclose(torch.sigmoid(head.net(spec)), p.expand(4, -1), atol=1e-5)
    # The loss: mean over bits and over counted spectra with bits; uncounted or unknown spectra add nothing.
    h = torch.tensor([3, 11, 99, 40])
    counted = torch.tensor([True, True, True, False])
    loss = head(spec, h, counted)
    yy = torch.from_numpy(bits[[1, 3]]).float()
    want = F.binary_cross_entropy(p.expand(2, -1), yy, reduction="none").mean(1).mean()
    assert torch.allclose(loss, want, atol=1e-5)
    assert head(spec, torch.tensor([99, 98, 97, 96]), counted).item() == 0.0
    head.net[-1].weight.data.normal_()
    head(spec, h, counted).backward()
    assert spec.grad[:2].abs().sum() > 0 and spec.grad[2:].abs().sum() == 0
    with pytest.raises(ValueError):
        BitHead(torch.tensor([3, 1]), torch.from_numpy(packed[:2]), d_embed=8)


def test_with_bit_head_adds_the_weighted_head_loss_on_counted_spectra():
    from casmi.inverse.objectives import BitHead
    from casmi.inverse.train import with_bit_head

    B, C = 3, 4
    out = {"spec": torch.randn(B, 8), "mol": torch.randn(B * C + 1, 8)}
    batch = {"spec_valid": torch.tensor([True, True, False]),
             "mol_valid": torch.ones(B * C + 1, dtype=torch.bool).index_fill(0, torch.tensor([C]), False),
             "target_hash": torch.tensor([1, 2, 3])}
    packed = np.packbits(np.eye(3, 16, dtype=bool), axis=1, bitorder="little")
    head = BitHead(torch.tensor([1, 2, 3]), torch.from_numpy(packed), d_embed=8, hidden=4)
    seen = {}

    def base(o, s, b):
        return torch.tensor(1.5), torch.tensor([1.5, 0.25])

    def fake(spec, h, counted):
        seen["counted"] = counted
        return torch.tensor(0.5)

    head.forward = fake
    loss, stats = with_bit_head(out, torch.tensor(1.0), batch, loss_fn=base, head=head, weight=2.0)
    assert seen["counted"].tolist() == [True, False, False]  # spectrum 1's positive (slot C) is invalid, 2 is invalid
    assert loss.item() == 2.5 and stats.tolist() == [1.5, 0.25, 0.5]
