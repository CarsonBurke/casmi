"""Masked-atom LeJEPA pretraining (casmi.inverse.pretrain)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rdkit import Chem

from casmi.forward.data import N_BOND_CODES
from casmi.inverse.model import InverseConfig
from casmi.inverse.pretrain import (
    BOND_REVEALING,
    PretrainConfig,
    SIGReg,
    TowerJEPA,
    TowerShape,
    context_view,
    effective_rank,
    pretrain_pool,
)
from casmi.molgraph import GraphStore, encode
from casmi.molstore import N_ATOM_FEAT

SMILES = ["CCO", "c1ccccc1O", "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "C1CC2CCC1C2", "[Na+].[Cl-]", "CCN.CC(=O)O",
          "not a smiles", "C" * 70 + "O"]
ROWS = np.arange(len(SMILES))
SHAPE = TowerShape(mols=len(SMILES) + 1, graph_rows=4, graph_row_len=136, atoms=64)


@pytest.fixture(scope="module")
def graphs() -> GraphStore:
    parts = [encode(s) for s in SMILES]
    return GraphStore(np.concatenate(parts), np.r_[0, np.cumsum([len(p) for p in parts])].astype(np.int64))


def test_masks_are_connected_subgraphs_of_each_molecule(graphs):
    buf, dropped = SHAPE.collate(graphs, ROWS, 0.25, seed=3)
    v = SHAPE.views(buf.numpy())
    masked, kind = v["g_masked"], v["g_kind"]
    assert dropped == 0 and not masked[kind != 2].any()  # only atom tokens, never global tokens or padding
    for i, s in enumerate(SMILES):
        mol = Chem.MolFromSmiles(s)
        n = 0 if mol is None else mol.GetNumAtoms()
        atoms = v["g_tok"][i, 1 : 1 + n]
        hit = np.nonzero(masked[atoms])[0]
        assert len(hit) == (max(1, round(0.25 * n)) if n else 0)
        if n and len(Chem.GetMolFrags(mol)) == 1:
            sub = Chem.RWMol(mol)
            for a in sorted(set(range(n)) - set(hit.tolist()), reverse=True):
                sub.RemoveAtom(a)
            assert len(Chem.GetMolFrags(sub)) == 1, s
    assert v["mol_valid"][: len(SMILES)].all() and not v["mol_valid"][-1]


def test_sigreg_samples_cover_the_valid_tokens_and_masks_follow_the_seed(graphs):
    a, b, c = (SHAPE.views(SHAPE.collate(graphs, ROWS, 0.25, seed=s)[0].numpy()) for s in (3, 3, 4))
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.array_equal(a["g_masked"], c["g_masked"])
    atoms = np.nonzero(a["g_kind"] == 2)[0]
    assert len(atoms) > SHAPE.atoms and len(set(a["sig_atoms"].tolist()) - set(atoms.tolist())) == 0
    assert len(np.unique(a["sig_atoms"])) == SHAPE.atoms  # without replacement
    assert sorted(a["sig_mols"].tolist()) == sorted(a["g_mol_tok"][a["mol_valid"]].tolist())  # each molecule once


def test_graph_rows_overflow_is_counted(graphs):
    rows = np.r_[ROWS, ROWS]  # 242 tokens, one row of 136
    shape = TowerShape(mols=len(rows) + 1, graph_rows=1, graph_row_len=136, atoms=64)
    buf, dropped = shape.collate(graphs, rows, 0.25, seed=0)
    v = shape.views(buf.numpy())
    assert dropped == len(rows) - v["mol_valid"].sum() > 0
    assert not v["g_masked"][v["g_kind"] == 0].any()


def test_pool_drops_held_out_keys_and_repeats():
    # Keys: corpus 10, 11, 12 (12 held out); decoys repeat 10 and 12 and add 20; near-mass decoys repeat
    # 20 and 12 and add 30 (one unusable); hard decoys repeat 30 and 12 and add 50.
    mols = SimpleNamespace(
        usable=[np.array([True, True, True]), np.ones(3, bool), np.array([True, True, True, False]), np.ones(3, bool)],
        hashes=[np.array([10, 11, 12]), np.array([10, 12, 20]), np.array([20, 12, 30, 40]), np.array([30, 12, 50])])
    mols.decoy_ok, mols.foreign_ok, mols.hard_ok = (mols.usable[k] & ~np.isin(mols.hashes[k], [12]) for k in (1, 2, 3))
    src, rows = pretrain_pool(mols, np.array([2]))
    keys = [int(mols.hashes[s][r]) for s, r in zip(src, rows, strict=True)]
    assert sorted(keys) == [10, 11, 20, 30, 50]
    assert (src[np.array(keys) == 10] == 0).all()  # a corpus structure from the corpus table


def test_sigreg_prefers_an_isotropic_gaussian():
    torch.manual_seed(0)
    reg = SIGReg(slices=256)
    z = torch.randn(4096, 64)
    gaussian, scaled, collapsed = reg(z).item(), reg(3 * z).item(), reg(z[:, :1].expand(-1, 64).contiguous()).item()
    assert gaussian < 1 < scaled and gaussian < collapsed
    assert reg(torch.zeros(4096, 64)).item() > 100 * gaussian
    assert effective_rank(z) > 60 and effective_rank(z[:, :1].expand(-1, 64)) < 1.01


def test_loss_trains_the_tower_and_the_mask_vector(graphs):
    torch.manual_seed(0)
    cfg = PretrainConfig(model=InverseConfig(mol_tower="graph", graph_d=32, graph_layers=1, graph_heads=2, d_embed=32,
                                             mol_hidden=64), hidden=64, proj_dim=16, sigreg_slices=32)
    model = TowerJEPA(cfg)
    views = SHAPE.views(SHAPE.collate(graphs, ROWS, 0.25, seed=0)[0])
    loss, stats, z_atoms, z_mols = model(views)
    lam, mu = cfg.sigreg_weight, cfg.mol_pred_weight
    pred = (1 - mu) * stats[1] + mu * stats[2]
    assert torch.isfinite(stats).all() and torch.allclose(loss, (1 - lam) * pred + lam * (stats[3] + stats[4]) / 2)
    assert z_atoms.shape == (SHAPE.atoms, 16) and z_mols.shape == (SHAPE.mols - 1, 16)
    loss.backward()
    assert model.unknown.grad.abs().sum() > 0 and model.pred_mol[0].weight.grad.abs().sum() > 0
    # The fingerprint MLP's table and the retrieval projection are fine-tuning's alone.
    assert sorted(n for n, p in model.tower.named_parameters() if p.grad is None) == ["fp.fp_weight", "out.bias", "out.weight"]


def test_context_hides_the_types_of_bonds_touching_masked_atoms(graphs):
    views = SHAPE.views(SHAPE.collate(graphs, ROWS, 0.25, seed=0)[0])
    pair, masked = views["g_pair"].long(), views["g_masked"]
    ctx, hide = context_view(views["g_pair"], masked, hide_bonds=True)
    m = masked.view(pair.shape[:2])
    touch = m[:, :, None] | m[:, None, :]
    spd, bond = pair // N_BOND_CODES, pair % N_BOND_CODES
    changed = ctx != pair
    assert changed.any() and torch.equal(changed, touch & (spd == 1))
    assert (bond[changed] > 0).all() and (ctx[changed] == spd[changed] * N_BOND_CODES).all()  # bonded, type 0
    # Bonded with type 0 occurs in no real pair, so hidden bonds are distinguishable from all others.
    assert not ((spd == 1) & (bond == 0)).any()
    # Masked atoms hide every feature; their unmasked bonded neighbours exactly the bond-revealing ones.
    m_flat, edge = masked, ((spd == 1) & m[:, None, :]).any(-1).view(-1) & ~masked
    assert edge.any() and hide[m_flat].all()
    assert torch.equal(hide[edge], torch.tensor([f in BOND_REVEALING for f in range(N_ATOM_FEAT)]).expand(int(edge.sum()), -1))
    assert not hide[~m_flat & ~edge].any()
    plain_pair, plain_hide = context_view(views["g_pair"], masked, hide_bonds=False)
    assert torch.equal(plain_pair, pair) and torch.equal(plain_hide.any(-1), masked)


def test_hidden_features_take_the_unknown_vectors():
    from casmi.forward.model import embed_sum

    torch.manual_seed(0)
    tables = [torch.nn.Embedding(n, 4) for n in (3, 5)]
    idx = torch.tensor([[1, 4], [2, 0]])
    unknown = torch.randn(2, 4)
    hide = torch.tensor([[False, True], [False, False]])
    out = embed_sum(idx, tables, hide, unknown)
    assert torch.allclose(out[0], tables[0].weight[1] + unknown[1]) and torch.allclose(out[1], embed_sum(idx, tables)[1])


def test_the_stream_runs_epoch_after_epoch():
    from casmi.inverse.pretrain import PretrainBatches

    cfg = PretrainConfig(batch_mols=4, val_batches=2)
    ds, val = PretrainBatches(np.arange(30), cfg, train=True), PretrainBatches(np.arange(30), cfg, train=False)
    n = len(ds)
    assert n == 5 and not set(val.rows) & set(ds.rows)
    epoch0 = np.concatenate([ds.plan(g)[0] for g in range(n)])
    epoch1 = np.concatenate([ds.plan(g)[0] for g in range(n, 2 * n)])
    for e in (epoch0, epoch1):  # each epoch a fresh shuffle without repeats (the last partial batch left out)
        assert len(set(e)) == len(e) == 4 * n and set(e) <= set(ds.rows)
    assert not np.array_equal(epoch0, epoch1)
    assert ds.plan(n)[1] != ds.plan(0)[1]  # new masks
    assert np.array_equal(val.plan(1)[0], val.rows[4:8])
