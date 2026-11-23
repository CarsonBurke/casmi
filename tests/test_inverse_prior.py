"""Source priors (`InverseConfig.source_prior`) and their use as a fixed, cross-fitted logit offset of another run's
training (`casmi.inverse.train.FoldedPrior`)."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pytest
import torch

from casmi.data.domains import DOMAINS
from casmi.inverse.data import key_hash
from casmi.inverse.model import FP_DIM, InverseConfig, InverseModel
from casmi.inverse.train import (
    FoldedPrior,
    InverseTrainConfig,
    contrastive_loss,
    load_priors,
    structure_fold,
    validate_objective_config,
)

PRIOR = dict(source_prior=8, prior_hidden=16, lib_dropout=0.0, mol_tower="graph", cross_layers=1, n_adducts=3)


def _batch(rng: np.random.Generator, S: int, C: int) -> dict[str, torch.Tensor]:
    """The fields a source prior may read, and no others: libraries, domains, fingerprints, slot validity."""
    M = S * C + 1
    n = int(rng.integers(5, 12))
    rows = np.repeat(np.arange(M - 1), n)
    idx = np.concatenate([rng.choice(FP_DIM, n, replace=False) for _ in range(M - 1)])
    return {"lib_id": torch.from_numpy(rng.integers(0, 4, S).astype(np.int32)),
            "domain_id": torch.from_numpy(rng.integers(0, len(DOMAINS), S).astype(np.int32)),
            "fp_idx": torch.from_numpy(idx.astype(np.int16)), "fp_val": torch.from_numpy(rng.integers(1, 9, len(idx)).astype(np.uint8)),
            "fp_row": torch.from_numpy(rows.astype(np.int32)), "mol_valid": torch.ones(M, dtype=torch.bool),
            "target_hash": torch.from_numpy(np.array([key_hash(f"key{i}") for i in range(S)], np.int64)),
            "mol_hash": torch.from_numpy(np.array([key_hash(f"mol{j}") for j in range(M)], np.int64))}


def test_source_prior_reads_the_source_and_fingerprint_alone():
    """b(lib, domain, m) = <e(lib, domain), h(m)>: a batch of only those fields runs, spectra of one source get one
    embedding, the cross logits are b at each spectrum's own slots, and the scale is fixed at 1."""
    torch.manual_seed(0)
    model = InverseModel(InverseConfig(**PRIOR)).eval()
    assert not model.log_scale.requires_grad and model.scale().item() == 1.0
    assert not model.spec.redirectable
    S, C = 5, 3
    batch = _batch(np.random.default_rng(1), S, C)
    batch["lib_id"][1], batch["domain_id"][1] = batch["lib_id"][0], batch["domain_id"][0]
    with torch.no_grad():
        out = model(batch)
    assert out["spec"].shape == (S, 8) and out["mol"].shape == (S * C + 1, 8)
    assert torch.equal(out["spec"][0], out["spec"][1])
    b = out["spec"] @ out["mol"].T
    own = torch.arange(S * C).view(S, C)
    torch.testing.assert_close(out["cross"], b.gather(1, own))


def test_source_prior_takes_the_inverse_optimizers_and_fingerprint_recipe():
    from casmi.inverse.regularization import make_inverse_optimizers

    cfg = InverseTrainConfig(fp_weight_decay=0.1, fp_bit_dropout=0.2)
    cfg.model = InverseConfig(**(PRIOR | dict(prior_hidden=32, source_prior=16)))
    model = InverseModel(cfg.model)
    opts = make_inverse_optimizers(model, cfg)
    assert model.mol.fp_bit_dropout == 0.2
    decayed = [g for g in opts[1].param_groups if any(p is model.mol.fp_weight for p in g["params"])]
    assert len(decayed) == 1 and decayed[0]["weight_decay"] == 0.1
    trained = {id(p) for o in opts for g in o.param_groups for p in g["params"]}
    assert all(id(p) in trained for p in model.parameters() if p.requires_grad)


def test_folded_prior_offsets_each_logit_by_the_prior_of_its_molecules_fold():
    """The logit of spectrum i and molecule j by the prior that never trained on j; at i's own structure's slot (its
    hash is the target's) that is the prior of i's fold."""
    torch.manual_seed(0)
    priors = [InverseModel(InverseConfig(**PRIOR)) for _ in range(2)]
    folded = FoldedPrior(priors)
    folded.train()
    assert not folded.training and not any(p.requires_grad for p in folded.parameters())
    S, C = 6, 2
    batch = _batch(np.random.default_rng(2), S, C)
    batch["mol_hash"][torch.arange(S) * C] = batch["target_hash"]  # each spectrum's positive in its first slot
    fold = structure_fold(batch["mol_hash"].numpy(), 2)
    assert set(fold.tolist()) == {0, 1}, "the test needs molecules of both folds"
    with torch.no_grad():
        got = folded(batch)
        each = [p.spec(batch) @ p.molecules(batch)[0].T for p in priors]
    for j, k in enumerate(fold.tolist()):
        torch.testing.assert_close(got[:, j], each[k][:, j])
    own = structure_fold(batch["target_hash"].numpy(), 2)
    for i, k in enumerate(own.tolist()):
        torch.testing.assert_close(got[i, i * C], each[k][i, i * C])


def test_structure_folds_are_the_same_on_the_host_and_the_device_and_balanced():
    hashes = np.array([key_hash(f"INCHIKEY{i:06d}") for i in range(4000)], np.int64)
    host = structure_fold(hashes, 2)
    assert np.array_equal(host, structure_fold(torch.from_numpy(hashes), 2).numpy())
    assert 0.45 < host.mean() < 0.55
    assert set(structure_fold(hashes, 3).tolist()) == {0, 1, 2}


def test_prior_offsets_both_heads_logits():
    """With the prior P, the loss is the loss of logits scale * cos + P (and cross + P at own slots): here a model
    whose spectrum embeddings are P's rows against unit molecule vectors."""
    torch.manual_seed(0)
    B, C = 4, 3
    M = B * C + 1
    P, X = torch.randn(B, M), torch.randn(B, C)
    batch = {"mol_valid": torch.ones(M, dtype=torch.bool), "spec_valid": torch.ones(B, dtype=torch.bool),
             "mol_hash": torch.arange(M), "target_hash": torch.arange(B) * C}
    eye = torch.eye(M)
    want, _ = contrastive_loss({"spec": P, "mol": eye, "cross": X + P.gather(1, torch.arange(B * C).view(B, C))},
                               torch.tensor(1.0), batch, cross_weight=0.7)
    got, _ = contrastive_loss({"spec": torch.zeros(B, M), "mol": eye, "cross": X, "prior": P}, torch.tensor(1.0),
                              batch, cross_weight=0.7)
    torch.testing.assert_close(got, want)


def test_priors_are_checked_against_their_fold_and_the_runs_data(tmp_path):
    torch.manual_seed(0)
    binding = {"splits": "s", "negatives": "n"}
    paths = []
    for k in range(2):
        cfg = InverseTrainConfig(structure_fold=k)
        cfg.model = InverseConfig(**PRIOR)
        path = tmp_path / f"b{k}.pt"
        torch.save({"model": InverseModel(cfg.model).state_dict(), "config": asdict(cfg), "split_binding": binding},
                   path)
        paths.append(str(path))
    run = InverseTrainConfig(priors=paths)
    assert len(load_priors(run, binding, torch.device("cpu")).priors) == 2
    with pytest.raises(ValueError, match="fold 0"):
        load_priors(InverseTrainConfig(priors=paths[::-1]), binding, torch.device("cpu"))
    with pytest.raises(ValueError, match="other data"):
        load_priors(run, {"splits": "other", "negatives": "n"}, torch.device("cpu"))


@pytest.mark.parametrize("change, message", [
    (dict(structure_fold=2), "structure_fold"),
    (dict(structure_folds=1), "structure_fold"),
    (dict(priors=["a"]), "one per structure fold"),
    (dict(priors=["a", "b"], structure_fold=0), "one per structure fold"),
    (dict(priors=["a", "b"], iso_infonce_weight=1.0), "contrastive"),
    (dict(select="fit_mrr"), "training structures"),
    (dict(select="oof_mix_mrr", fit_structures=100), "held-out structure fold"),
    (dict(select="oof_mix_mrr", structure_fold=0), "held-out structure fold"),
    (dict(fit_structures=-1), "fit_structures"),
])
def test_fold_and_prior_options_are_validated(change, message):
    with pytest.raises(ValueError, match=message):
        validate_objective_config(InverseTrainConfig(**change))


@pytest.mark.parametrize("init", ["init_model", "init_common", "init_tower"])
def test_a_source_prior_starts_fresh(init):
    cfg = InverseTrainConfig(structure_fold=0, **{init: "runs/inverse/other/best.pt"})
    cfg.model = InverseConfig(**PRIOR)
    with pytest.raises(ValueError, match="starts fresh"):
        validate_objective_config(cfg)
    validate_objective_config(InverseTrainConfig(structure_fold=0, fit_structures=100, select="oof_mix_mrr"))


def test_no_spectra_group_into_no_structures():
    """A run without a held-out fold has no held-fold spectra: populations groups them into nothing."""
    from casmi.training import group_by_mol

    assert group_by_mol(np.zeros(0, np.int64), np.array([3, 1, 3])) == {}
    assert {k: v.tolist() for k, v in group_by_mol(np.array([0, 1, 2]), np.array([3, 1, 3])).items()} == {1: [1], 3: [0, 2]}
