"""Materialize every omitted Direct observation before attaching any training answers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import shortlist as sl

DEST = sl.ROOT / "wide_rank_20261211"
ARRAY = DEST / "tail.npy"
RECEIPT = DEST / "projection.json"
SHORTLIST = "aafa460fcd3762d904daa6c65281f39280c46605fdc0126285e4403b2f67628b"


def binding(data):
    d = data.d
    return dict(
        shortlist=SHORTLIST,
        producer=file_digest(Path(__file__)),
        direct=sl.choice.OBSERVED,
        enc=sl.choice_observations.ENC,
        fp=sl.choice_observations.FP,
        keys=sl.choice_observations.slot_hash(data.ids.gather(d.owner), data.keys),
        rows=len(data.tail),
    )


def direct(fp, enc, z):
    """Compute score, cosine, bit sum and Tanimoto using the cached binary arrays."""
    x = csr_matrix(np.unpackbits(fp, axis=1, bitorder="big"), dtype=np.float32)
    latent = x @ enc["mol_m2_weight_t"] + enc["mol_bias"]
    latent /= np.maximum(np.linalg.norm(latent, axis=1, keepdims=True), 1e-6)
    cosine = latent @ enc["z_spec"][z]
    logits = enc["z_rank"][z].astype(float)
    bit = x @ logits
    p = expit(logits.clip(-20, 20))
    hit = x @ p
    score = cosine.astype(float) * enc["tau_joint"][0] + bit * enc["nb_coeff"][0]
    return np.column_stack((score, cosine, bit, hit / (x.getnnz(axis=1) + p.sum() - hit)))


def project(data):
    enc = data.enc
    names = data.tail["smiles"]
    fp, counters = sl.tail_fingerprints(names)
    owners = data.d.owner[~data.d.retain]
    s_ret = data.tail["s_ret"].to_numpy()
    require(len(names) == len(owners) == len(fp), "missing tail rows")
    inv = np.empty((len(names), 4))
    for i, rows in sl.owner_groups(owners):
        inv[rows] = direct(fp[rows], enc, data.indices[i])
    empty = ~fp.any(axis=1)
    residual = np.abs(s_ret - inv[:, 0])
    mismatch = residual > 1e-4
    counters.update(
        max_abs_cosine=float(np.max(abs(inv[:, 1]))),
        empty=int(empty.sum()),
        mismatch=int(mismatch.sum()),
        mismatch_empty=int((mismatch & empty).sum()),
        error=np.quantile(residual, [0.5, 0.95, 0.999, 1]).tolist(),
    )
    print(counters, process(), flush=True)
    if mismatch.any():
        print(data.tail.filter(mismatch).group_by("route").len(), flush=True)
    require(np.isfinite(inv).all(), "incomplete tail evidence")
    require(counters["max_abs_cosine"] <= 1.00001, "invalid cosine")
    require(((inv[:, 3] >= 0) & (inv[:, 3] <= 1)).all(), "invalid Tanimoto")
    return inv, counters


def read(receipt_sha):
    checked(Path(sl.__file__), SHORTLIST)
    receipt = json.loads(checked(RECEIPT, receipt_sha).read_bytes())
    data = sl.inputs()
    require(binding(data) == receipt["source"], "projection binding changed")
    inv = np.load(checked(ARRAY, receipt["output"]["sha256"]), mmap_mode="r", allow_pickle=False)
    require(inv.shape == (len(data.tail), 4) and inv.dtype == np.float64, "invalid projection")
    return data, inv


def run():
    checked(Path(sl.__file__), SHORTLIST)
    require(not ARRAY.exists() and not RECEIPT.exists(), "already projected")
    data = sl.inputs()
    source = binding(data)
    inv, coverage = project(data)
    DEST.mkdir(exist_ok=True)
    with ARRAY.open("xb") as f:
        np.save(f, inv, allow_pickle=False)
    receipt = dict(source=source, output=file_digest(ARRAY), coverage=coverage, usage=process())
    with RECEIPT.open("x") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
    print(file_digest(RECEIPT), receipt)


if __name__ == "__main__":
    run()
