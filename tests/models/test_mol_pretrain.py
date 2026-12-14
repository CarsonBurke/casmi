from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from casmi.core.molstore import N_ATOM_FEAT, N_BOND_FEAT
from casmi.models.inverse.bag.model import BagModel
from casmi.models.inverse.bag.mol_pretrain import (
    MORGAN_BITS,
    N_FORMULA12,
    MolSSLConfig,
    MolSSLModel,
    MolTrainConfig,
    _alloc_batch,
    _fill_batch_tensors,
    _hash_fp_rows,
    _match_pairs_sorted,
    _ShardData,
    load_mol_pretrain_init,
    train_mol_ssl,
)
from casmi.models.inverse.bag.train import arm_config


def _make_fake_shard(d: Path, n_mols: int, seed: int) -> None:
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    na_list = rng.integers(4, 14, size=n_mols, dtype=np.int64)
    atom_off = np.r_[0, np.cumsum(na_list)].astype(np.int64)
    total_a = int(atom_off[-1])
    atoms = np.zeros((total_a, N_ATOM_FEAT), np.uint8)
    atoms[:, 0] = rng.integers(0, 6, size=total_a, dtype=np.uint8)
    atoms[:, 1] = rng.integers(1, 4, size=total_a, dtype=np.uint8)
    atoms[:, 2] = rng.integers(0, 3, size=total_a, dtype=np.uint8)
    atoms[:, 3] = 2

    bonds_list = []
    bf_list = []
    nb_list = []
    for na in na_list.tolist():
        nb = na - 1
        nb_list.append(nb)
        b = np.stack([np.arange(nb, dtype=np.uint8), np.arange(1, nb + 1, dtype=np.uint8)], axis=1)
        bf = np.zeros((nb, N_BOND_FEAT), np.uint8)
        bf[:, 0] = 1
        bf[:, 1] = rng.integers(0, 2, size=nb, dtype=np.uint8)
        bf[:, 2] = rng.integers(0, 2, size=nb, dtype=np.uint8)
        bonds_list.append(b)
        bf_list.append(bf)
    bond_off = np.r_[0, np.cumsum(nb_list)].astype(np.int64)
    bonds = np.concatenate(bonds_list, axis=0)
    bfeats = np.concatenate(bf_list, axis=0)
    fp = rng.integers(0, 256, size=(n_mols, MORGAN_BITS // 8), dtype=np.uint8)
    f12 = rng.integers(0, 12, size=(n_mols, N_FORMULA12), dtype=np.uint8)
    np_l = rng.normal(0.0, 1.0, size=n_mols).astype(np.float32)
    np_l[::2] = np.nan
    skel = rng.integers(1, 1 << 62, size=n_mols, dtype=np.uint64)

    atoms.tofile(d / "atom.bin")
    atom_off.tofile(d / "atom_off.bin")
    bonds.tofile(d / "bond.bin")
    bfeats.tofile(d / "bond_feat.bin")
    bond_off.tofile(d / "bond_off.bin")
    fp.tofile(d / "fp_morgan2.bin")
    f12.tofile(d / "formula12.bin")
    np_l.tofile(d / "np_likeness.bin")
    skel.tofile(d / "skel.bin")
    (d / "meta.json").write_text(json.dumps({
        "n_mols": n_mols,
        "n_atoms_total": total_a,
        "n_bonds_total": int(bond_off[-1]),
    }))


def test_hash_fp_match():
    rng = np.random.default_rng(7)
    keys = rng.integers(0, 256, size=(20, MORGAN_BITS // 8), dtype=np.uint8)
    queries = rng.integers(0, 256, size=(30, MORGAN_BITS // 8), dtype=np.uint8)
    queries[3] = keys[5]
    queries[17] = keys[19]
    k0, k1 = _hash_fp_rows(keys.view(np.uint64))
    ord_k = np.lexsort((k1, k0))
    q0, q1 = _hash_fp_rows(queries.view(np.uint64))
    hits = _match_pairs_sorted(q0, q1, np.ascontiguousarray(k0[ord_k]), np.ascontiguousarray(k1[ord_k]))
    assert hits[3] and hits[17]
    assert int(hits.sum()) == 2


def test_mol_ssl_export_matches_bag_model_and_trains(tmp_path: Path):
    pack_dir = tmp_path / "pack"
    _make_fake_shard(pack_dir / "shard_00", 48, 0)
    _make_fake_shard(pack_dir / "val", 24, 1)

    mcfg = MolSSLConfig(d_model=256, n_layers=6, n_heads=8, rich_bonds=True)
    ssl_model = MolSSLModel(mcfg)
    exported = ssl_model.export_bag_state()
    bag_cfg = arm_config("v7_1", 0).model
    bag_model = BagModel(bag_cfg)
    bag_sd = bag_model.state_dict()
    for k, v in exported.items():
        assert k in bag_sd, f"missing key {k}"
        assert bag_sd[k].shape == v.shape, f"shape mismatch on {k}: {bag_sd[k].shape} vs {v.shape}"
    want_keys = {k for k in bag_sd if k.startswith(("mol.graph.", "mol.bond_extra."))}
    assert set(exported) == want_keys

    small_cfg = MolSSLConfig(d_model=32, n_layers=2, n_heads=4, rich_bonds=True)
    small = MolSSLModel(small_cfg)
    sd = _ShardData(pack_dir / "shard_00")
    buf = _alloc_batch(6, 16, pin=False)
    n_pk = _fill_batch_tensors(sd, np.arange(16, dtype=np.int64), buf, 6)
    assert n_pk == 16
    loss, stats = small(buf)
    assert torch.isfinite(loss)
    loss.backward()
    unused = [n for n, p in small.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == [], f"unused params: {unused}"

    tcfg = MolTrainConfig(
        held=-1,
        steps=2,
        rows=6,
        batch_mols=16,
        warmup_steps=1,
        val_every=2,
        val_batches=1,
        model=replace(small_cfg),
    )
    run_dir = tmp_path / "run"
    summary = train_mol_ssl(tcfg, run_dir, pack_dir=pack_dir, device="cpu")
    assert summary["steps"] == 2
    loaded = load_mol_pretrain_init(run_dir / "best.pt", held=-1)
    assert len(loaded) == len(small.export_bag_state())
    with pytest.raises(AssertionError):
        load_mol_pretrain_init(run_dir / "best.pt", held=0)
