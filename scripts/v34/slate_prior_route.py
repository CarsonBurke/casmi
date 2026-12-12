"""Remove measured seed scores from the archived generated-key prior.

The OOF export includes the numerical sum, without the fold-specific
coefficients. A square subsystem determines their values; require the identity
on *all* rows. Rank deficiency is harmless only if the removed coefficient
is uniquely identified. No truth or grades are inputs to these equations.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.v34 import slate_prior as prior
from scripts.v34.slate_prior import require, sha

PARENT = "e1b477c981dcf444223bc7ff10d2451b9b55b800482afeea90fa260fe2a614d6"
ROOT = prior.ROOT / "route"
SCHEMA = "casmi.v34.slate-route.v1"
SEED = "c3_seed_sim"
ROUTE = (
    "in_isorefine",
    "c3_n_support",
    "c3_op_prior",
    "in_analog_delta_m",
    "in_beam2step",
    "in_brics",
    "in_move_regio",
    "c3_brics_core_retention",
    "in_guided",
    SEED,
)


def solve_coefficients(x, value, remove=None):
    """Fit all coefficients and check that a requested removal is identifiable."""
    from scipy.linalg import qr

    require(
        x.ndim == 2
        and value.shape == (len(x),)
        and len(x) > x.shape[1] > 0
        and np.isfinite(x).all()
        and np.isfinite(value).all(),
        "invalid component system",
    )
    rank = int(np.linalg.matrix_rank(x))
    require(rank > 0, "empty component basis")
    if remove is not None:
        require(
            0 <= remove < x.shape[1] and np.linalg.matrix_rank(np.delete(x, remove, axis=1)) == rank - 1,
            "seed contribution is not identifiable",
        )
    cols = qr(x, mode="economic", pivoting=True)[2][:rank]
    rows = qr(x[:, cols].T, mode="economic", pivoting=True)[2][:rank]
    square = x[rows][:, cols]
    beta = np.zeros(x.shape[1])
    # Quantization eliminates floating noise on inactive features. Enforce the
    # same absolute error bound after this operation on all untouched rows.
    beta[cols] = np.round(np.linalg.solve(square, value[rows]), 12)
    error = float(np.max(np.abs(x @ beta - value)))
    require(error < 1e-10, "prior component identity failed")
    return beta, dict(rank=rank, observations=len(x), max_error=error, removed=0.0)


def separate(x, value, remove=None):
    """Remove the measured term only after checking every overdetermining equation."""
    beta, evidence = solve_coefficients(x, value, remove)
    if remove is None:
        return value, evidence
    evidence["removed"] = float(beta[remove])
    beta[remove] = 0
    # Dot only the non-measured columns so an equal route always gives a tie.
    keep = np.flatnonzero(beta)
    clean = (x[:, keep] * beta[keep]).sum(axis=1)
    return clean, evidence


def inputs(data, meta):
    import polars as pl

    from casmi.eval.transfer import checked
    from scripts.discovery import choice_inputs, choice_observations
    from scripts.posterior import prepare
    from scripts.v34.slate_judge_inputs import panel_folds

    ids, _, _, tab, _ = choice_inputs.inputs()
    require(choice_observations.slot_hash(tab["uid"], tab["mk"]) == meta["slots"], "changed slots")
    folds = panel_folds(ids)
    require(prior.array_sha(folds) == meta["selectors"]["panel"], "changed prior fold")
    path = f"{prepare.SPLIT}/{prepare.TEST}/assembled_candidates.parquet"
    key = ["query_id", "metric_key"]
    raw = pl.read_parquet(
        checked(Path("data/tmp") / path, meta["inputs"][path]),
        columns=[*key, "route", *prepare.PRIOR, *ROUTE],
    )
    frame = (
        tab.select(*key[1:], query_id="uid")
        .filter(pl.Series(data["is_search"]))
        .join(raw, on=key, how="left", validate="1:1", maintain_order="left")
    )
    require(not frame["route"].null_count(), "missing prior features")
    catalogue = frame.select(prepare.PRIOR).to_numpy(order="c").astype(float)
    catalogue[:, 2:] = np.log1p(np.maximum(0, catalogue[:, 2:]))
    route = frame.select(ROUTE).to_numpy(order="c").astype(float)
    route[:, 1] = np.log1p(np.maximum(0, route[:, 1]))
    route[:, 7] = route[:, 7].clip(0, 1)
    route[:, 8] = np.maximum(route[:, 8], (frame["route"] == "guided").to_numpy())
    return folds[data["owner"][data["is_search"]]], catalogue, route


def project():
    meta, data = prior.load_with_receipt(PARENT)
    folds, catalogue, route = inputs(data, meta)
    search = np.flatnonzero(data["is_search"])
    generated = data["generated"][search]
    value = data["log_pi"]
    cleaned = value.copy()
    proof = []
    for fold in range(5):
        db = (folds == fold) & ~generated
        gen = (folds == fold) & generated
        _, db_proof = separate(catalogue[db], value[search[db]])
        cleaned[search[gen]], gen_proof = separate(route[gen], value[search[gen]], ROUTE.index(SEED))
        proof.append(dict(fold=fold, catalogue=db_proof, generated=gen_proof))
    removed = np.abs(cleaned - value)
    return dict(
        route=cleaned,
        balanced_route=prior.balanced(data["start"], data["generated"], cleaned),
    ), dict(
        slots=meta["slots"],
        proof=proof,
        nonzero=int((removed > 1e-10).sum()),
        max_abs=float(removed.max()),
        nonzero_seed=int(np.count_nonzero(route[generated, -1])),
    )


def load_with_receipt(receipt_sha, root=ROOT):
    """Return the verified route metadata and its matched read-only score arrays."""
    raw = (root / "receipt.json").read_bytes()
    require(sha(raw) == receipt_sha, "changed route receipt")
    meta = json.loads(raw)
    require(
        meta["schema"] == SCHEMA and meta["parent"] == PARENT and meta["allow_promotion"] is False,
        "wrong route parent",
    )
    blob = (root / "route.npz").read_bytes()
    require(sha(blob) == meta["predictions"], "changed route observations")
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        require(z.files == ["route", "balanced_route"], "wrong route outputs")
        data = dict(z)
    for x in data.values():
        require(x.dtype == np.float64 and x.shape == (prior.SLOTS,) and np.isfinite(x).all(), "bad route")
        x.setflags(write=False)
    return meta, data


def load(receipt_sha, root=ROOT):
    """Higher scores are preferred. Both outputs retain spectrally selected proposal provenance."""
    return load_with_receipt(receipt_sha, root)[1]


def publish():
    from casmi.usage import Scope, process

    require(not ROOT.exists(), "route control already exists")
    with Scope() as scope:
        data, stats = project()
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "sealed"
        stage.mkdir()
        np.savez(stage / "route.npz", **data)
        receipt = dict(
            schema=SCHEMA,
            projection=prior.PROJECTION,
            parent=PARENT,
            code=sha(Path(__file__).read_bytes()),
            predictions=sha((stage / "route.npz").read_bytes()),
            allow_promotion=False,
            features=ROUTE,
            removed=SEED,
            direction="higher",
            usage=process(),
            scope=scope.report(),
            **stats,
        )
        raw = json.dumps(receipt, indent=2, allow_nan=False).encode() + b"\n"
        (stage / "receipt.json").write_bytes(raw)
        load(sha(raw), root=stage)
        os.rename(stage, ROOT)
    print(json.dumps({**stats, "receipt": sha(raw), "usage": process()}))


if __name__ == "__main__":
    publish()
