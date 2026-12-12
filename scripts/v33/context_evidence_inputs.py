"""Read only the immutable repaired training roster. Labels stay out of model inputs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import chem
from casmi.compile_cache import grant
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.posterior import prepare as prep
from scripts.posterior.protocol import GROUP_INPUTS, TENSORS, verify_inputs
from scripts.posterior.repair import ROOT, checked_owners

SOURCE = Path("data/tmp")
PRETRAIN = SOURCE / "pretrain_slates_20261211/owners_selected.parquet"
PRETRAIN_SHA = "8436b1957b4d7c4dae7ef445e1841942d6b594fd4db44867cbb1456281683205"
DISTILL = Path("data/cache/distill_coconut_lotus_fwd5_v4clean/meta.parquet")
DISTILL_SHA = "00a458e6b5dd45370370a02ee004f348113b92c6343782ad0bee2da7ab85ea49"
COHORTS = ("ex_enveda_series", "ex_np500", "ex_np_series", "ex_w1")


@dataclass
class Inputs:
    valid: torch.Tensor
    gen: torch.Tensor
    cell: torch.Tensor
    evidence: torch.Tensor
    prior: torch.Tensor
    proposal: torch.Tensor

    def select(self, idx) -> Inputs:
        return Inputs(**{k: v[idx] for k, v in vars(self).items()})


@dataclass
class Roster:
    cohort: np.ndarray
    masked: np.ndarray
    formula: np.ndarray
    keys: list[set[str]]
    related: list[set[str]]
    rivals: list[set[str]]


def _features(base, group):
    valid = torch.from_numpy(base["valid"])
    gen = torch.from_numpy(base["gen"])
    cell = torch.from_numpy(group["group"]).long()
    x = torch.from_numpy(base["x"])
    # Recover Forward differences before compressing them in the same way as E.
    fwd = x[..., 0].sinh() - x[..., 1].sinh()
    fwd = fwd - fwd.masked_fill(~valid, -torch.inf).amax(1, keepdim=True)
    evidence = torch.stack((x[..., 0], fwd.asinh(), x[..., 2]), -1).masked_fill(~valid[..., None], 0.0)
    prior = x[..., 8:].contiguous()
    proposal = torch.from_numpy(group["extra"])[..., 8:].contiguous()
    require((valid.sum(1) > 0).all() and not (gen & ~valid).any(), "invalid owner support")
    require(not prior[gen].any() and not proposal[~gen].any(), "source feature crossed routes")
    require(evidence.isfinite().all() and evidence.max() <= 1e-5, "relative score mismatch")
    return Inputs(valid, gen, cell, evidence, prior, proposal)


def _training_release():
    _, receipt = verify_inputs(ROOT)
    plan = checked_owners(ROOT, receipt)
    for name in (
        prep.PANEL,
        prep.FILTER,
        prep.EXTRA,
        f"{prep.SPLIT}/{prep.TRAIN}/panel_meta.json",
        f"{prep.SPLIT}/{prep.TRAIN}/assembled_candidates.parquet",
        f"{prep.SCORE}/oof_{prep.TRAIN}.parquet",
    ):
        checked(SOURCE / name, prep.INPUTS[name])
    # The earlier panel enters solely as a forbidden-identity list for reproducing
    # the original 219 training exclusions. Never open any of its score arrays.
    panel = pl.read_parquet(SOURCE / prep.PANEL, columns=["truth_key", "truth_ik14", "family", "smiles"])
    audit = {}
    raw = prep.train_rows(SOURCE, panel, audit)
    require(audit == prep.TRAIN_COUNTS, "training exclusions changed")
    uids = raw["query_id"].unique(maintain_order=True).to_list()
    require(hashlib.sha256(json.dumps(uids).encode()).hexdigest() == plan["uids_sha256"], "different IDs")
    base = prep.tensors(raw)
    with np.load(checked(ROOT / "train.npz", TENSORS["train.npz"]), allow_pickle=False) as z:
        for name, value in base.items():
            require(np.array_equal(value, z[name]), f"different {name} tensor")
    with np.load(
        checked(ROOT / "group_inputs/train.npz", GROUP_INPUTS["train.npz"]), allow_pickle=False
    ) as z:
        data = _features(base, z)
    keep = np.ones(len(uids), dtype=bool)
    keep[plan["dropped"]] = False
    require(keep.sum() == 1802 and (base["target"][keep] < data.valid.shape[1]).sum() == 1575, "bad roster")
    # Include canonical aliases, retained raw keys and alternate precursor candidates.
    key_cols = ["metric_key", "ik14"]
    full = pl.read_parquet(
        SOURCE / prep.SPLIT / prep.TRAIN / "assembled_candidates.parquet", columns=["query_id", *key_cols]
    )
    rivals = {}
    for frame, names in ((full, key_cols), (raw, ["mk"])):
        for col in names:
            keys = frame.select("query_id", col).filter(pl.col(col).is_not_null() & (pl.col(col) != ""))
            for uid, members in keys.group_by("query_id").agg(pl.col(col)).iter_rows():
                rivals.setdefault(uid, set()).update(members)
    uids = [u for i, u in enumerate(uids) if keep[i]]
    return uids, data.select(keep), torch.from_numpy(base["target"][keep]), rivals


def _roster(uids, rivals):
    meta = json.loads((SOURCE / prep.SPLIT / prep.TRAIN / "panel_meta.json").read_bytes())
    extra = pl.read_parquet(SOURCE / prep.EXTRA)
    rows = pl.DataFrame({"uid": uids}).join(
        extra, left_on="uid", right_on="eval_uid", how="left", validate="1:1", maintain_order="left"
    )
    require(rows.height == len(uids) and rows["truth_key"].null_count() == 0, "wrong query coverage")
    require(rows["truth_key"].to_list() == [meta["truth_key_by_uid"][u] for u in uids], "wrong keys")
    distill = pl.read_parquet(checked(DISTILL, DISTILL_SHA), columns=["ik14", "smiles"])
    canon = chem.keys_sharing(distill["smiles"], rows["smiles"].unique(), workers=min(3, grant()))
    synthetic = set(distill["ik14"]) | {k.decode() for k in canon if k}
    direct = rows["truth_key"].is_in(list(synthetic)).to_numpy()
    require(direct.sum() == 37, "unexpected synthetic match census")
    # Pretraining exclusion is by identity alone. Do not open the pretraining
    # slates, acquisition files, score packs or the confirmation split.
    pre = pl.read_parquet(checked(PRETRAIN, PRETRAIN_SHA), columns=["key", "train_ik14s"])
    trained = set(pre["key"]) | set(pre["train_ik14s"].explode(empty_as_null=False))
    records = rows.select("truth_key", "truth_ik14", "formula", "generic_murcko", "spectra")
    identities, related = [], []
    for uid, (mk, ik, formula, scaffold, scans) in zip(uids, records.iter_rows(), strict=True):
        require(mk and ik and formula and scans, "missing identities or scans")
        keys = {mk, ik, meta["truth_ik14_by_uid"][uid]}
        identifiers = keys | {"family:" + meta["uid_to_family"][uid].split(":")[-1]}
        if scaffold:
            identifiers.add(f"scaffold:{formula}:{scaffold}")
        identifiers.update(f"scan:{scan}" for scan in scans)
        identities.append(keys)
        related.append(identifiers)
    roster = Roster(
        np.array([uid.split(":")[0] for uid in uids]),
        np.array([meta["uid_is_c3_query"][u] for u in uids]),
        rows["formula"].to_numpy(),
        identities,
        related,
        [rivals[u] for u in uids],
    )
    require(set(roster.cohort) == set(COHORTS) and roster.masked.sum() == 583, "unexpected cohort")
    syn = np.array([not k.isdisjoint(synthetic) for k in identities])
    pre = np.array([not k.isdisjoint(trained) for k in identities])
    return roster, syn, pre


def closure(groups, initial):
    mask = initial.copy()
    while True:
        forbidden = set().union(*(groups[i] for i in np.flatnonzero(mask)))
        expanded = np.array([not group.isdisjoint(forbidden) for group in groups])
        if np.array_equal(mask, expanded):
            return mask
        mask = expanded


def held_cohort(r: Roster, keep: np.ndarray, name: str):
    """Purge connected owners plus training bags offering a held identity, including misses."""
    test = keep & (r.cohort == name)
    excluded = closure(r.related, test)
    forbidden = set().union(*(r.keys[i] for i in np.flatnonzero(excluded)))
    conflicts = np.array([not rows.isdisjoint(forbidden) for rows in r.rivals])
    train = keep & ~excluded & ~conflicts
    require(test.any() and train.any() and not (train & test).any(), "invalid blocked fold")
    return (
        train,
        test,
        dict(related=int((excluded & keep & ~test).sum()), rival=int((keep & ~excluded & conflicts).sum())),
    )


def load():
    require(grant() >= 3, "canonical identity reconstruction requires the declared three CPUs")
    uids, data, target, rivals = _training_release()
    roster, syn, pre = _roster(uids, rivals)
    keep = ~closure(roster.related, syn | pre)
    audit = dict(
        synthetic=int(syn.sum()),
        pretrain=int(pre.sum()),
        excluded=int((~keep).sum()),
        retained=int(keep.sum()),
        candidates=int(data.valid[keep].sum()),
        supported=int((target[keep] < data.valid.shape[1]).sum()),
    )
    return data, target, roster, keep, audit
