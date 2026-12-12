"""Recover direct spectrum evidence for every accepted writer structure."""

from __future__ import annotations

import hashlib

import numpy as np
import polars as pl

from casmi.chem import morgan_cache, pack_morgan
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import arbitrate as base
from scripts.discovery.choice_inputs import inputs

FP = "22b3c30c7bb16f8bbc58ead1a3e5c461735280a1ed337bffad882edd85538ae8"
ENC = "b7969264d3e8433f834f6d525c844caa2731e53e26282e4b76d20b97510042ec"
TARGET = base.ROOT / "choice_observations.npz"


def fingerprints(tab, writer):
    """Read exact search drawings, using the already resolved V5 drawings for new keys."""
    s = tab.filter(pl.col("score").is_not_null())
    fp = np.zeros((len(tab), 256), np.uint8)
    # This existing archive stores its SMILES as a NumPy object array.
    path = checked(base.DATA / "tmp/v32_full_run_20261211/fp_cache_eval_1012_v13cond.npz", FP)
    with np.load(path, allow_pickle=True) as z:
        names = z["smiles"]
        wanted = set(s["smiles"])
        found = {k: i for i, k in enumerate(names) if k in wanted}
        take = np.array([found.get(k, -1) for k in s["smiles"]])
        ok = take >= 0
        idx = s["slot"].to_numpy()
        fp[idx[ok]] = z["fp_u8"][take[ok]]
    del names
    extra = s.filter(pl.Series(~ok))
    cache = morgan_cache()
    new = extra.join(cache.found(extra["smiles"]), on="smiles", how="anti")["smiles"].unique()
    print("stage1", int(ok.sum()), "stage2", len(extra), "new stage2", len(new), flush=True)
    rows = cache.rows(extra["smiles"], workers=1)
    ind, _, off = cache.arrays()
    fp[idx[~ok]] = pack_morgan(ind, off, rows).view(np.uint8)
    novel = tab.filter(pl.col("score").is_null())
    fp[novel["slot"].to_numpy()] = writer["fp"][novel["wrow"].to_numpy()]
    require(fp.any(axis=1).all(), "empty fingerprint")
    return fp


def inverse(fp, z, enc):
    """Reproduce Spec2FPv4WindowScorer and expose its independent bit terms."""
    a = np.unpackbits(fp, axis=1, bitorder="big").astype(np.float32)
    v = a @ enc["mol_m2_weight_t"] + enc["mol_bias"]
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
    cos = v @ enc["z_spec"][z]
    logits = enc["z_rank"][z]
    nb = a @ logits
    score = cos * float(enc["tau_joint"][0]) + nb * float(enc["nb_coeff"][0])
    probability = 1 / (1 + np.exp(-np.clip(logits, -20, 20)))
    matches = a @ probability
    pop = a.sum(axis=1)
    tani = matches / (pop + probability.sum() - matches)
    return np.column_stack((score, cos, nb, tani, matches / pop, matches / probability.sum(), pop))


def overlap(fp):
    n = len(fp)
    u, v = np.triu_indices(n, 1)
    words = fp.view(np.uint64)
    na = np.bitwise_count(words).sum(axis=1).astype(np.int32)
    common = np.bitwise_count(words[u] & words[v]).sum(axis=1).astype(np.int32)
    return common, na[u] + na[v] - common


def slot_hash(uids, keys):
    return hashlib.sha256(
        "\n".join(a + "/" + b for a, b in zip(uids, keys, strict=True)).encode()
    ).hexdigest()


def project():
    ids, d, keys, tab, writer = inputs()
    fp = fingerprints(tab, writer)
    path = checked(base.DATA / "tmp/v32_full_slates_20261211/spec2fp_query_cache_1012q.npz", ENC)
    with np.load(path, allow_pickle=False) as z:
        enc = dict(z)
    mapping = {int(m): i for i, m in enumerate(enc["mol_ids"])}
    require(len(mapping) == len(enc["mol_ids"]) == 954, "bad encoder mapping")
    inv, inter, union = [], [], []
    owner = d.owner[d.retain]
    for i, ii in enumerate(np.split(np.arange(len(tab)), np.flatnonzero(np.diff(owner)) + 1)):
        require((owner[ii] == i).all(), "split changed")
        z = mapping[int(ids[i].split(":")[1])]
        inv.append(inverse(fp[ii], z, enc))
        a, b = overlap(fp[ii])
        inter.append(a)
        union.append(b)
    direct = np.vstack(inv)
    ref = tab["s_ret"].to_numpy()
    present = np.isfinite(ref)
    diff = np.abs(direct[present, 0] - ref[present])
    print(
        "retrieval absolute errors",
        np.quantile(diff, [0.5, 0.95, 0.99, 0.999, 1]),
        "over .001",
        int((diff > 0.001).sum()),
    )
    print("direct percentiles", np.quantile(direct, [0.05, 0.5, 0.95], axis=0))
    require(np.isfinite(direct).all(), "invalid score")
    with TARGET.open("xb") as f:
        np.savez(
            f,
            direct=direct,
            intersection=np.concatenate(inter).astype(np.uint16),
            union=np.concatenate(union).astype(np.uint16),
            slots=slot_hash(tab["uid"], keys[d.retain]),
        )
    print(file_digest(TARGET), process())


if __name__ == "__main__":
    project()
