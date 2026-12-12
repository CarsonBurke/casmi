"""Shared issuer for candidate-local physical event trials on raw and early-selected evidence."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import (
    event_fit,
    event_issue,
    observed_bridge_channel_issue,
    observed_bridge_channel_release,
    observed_bridge_release,
    observed_cleavage,
    observed_early_release,
    observed_physical_extend,
    refit_model,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

EXTENSION = "bac66d388b309eb4b38b90d79274653ed35d41eec6a176fe992372e0d9b21049"
EARLY = observed_physical_extend.EARLY
ROLES = ("history", "prospective")
POLICIES = ("evidence", "full")


def binding(trial, fit):
    return dict(
        schema="observed.context.physical.v1",
        trial=data.digest(trial.__file__),
        driver=data.digest(__file__),
        fit=fit,
        trainer=trial.TRAIN.contract(),
        arms=list(trial.ARMS),
        policies=list(POLICIES),
        roles=list(ROLES),
        evidence={r: observed_bridge_release.PINS[r] for r in ROLES},
        channels={r: observed_bridge_channel_release.PINS[r] for r in ROLES},
        menus=EARLY,
        extension=EXTENSION,
        deterministic=True,
        workspace=":4096:8",
        code={
            m.__name__: data.digest(m.__file__)
            for m in (
                event_fit,
                event_issue,
                observed_cleavage,
                observed_bridge_channel_issue,
                observed_early_release,
                observed_physical_extend,
                *getattr(trial, "DEPENDENCIES", ()),
            )
        },
        allow_promotion=False,
    )


def validate(x, mask):
    require(
        x.dtype == np.float32
        and x.shape[1:] == mask.shape
        and np.isfinite(x).all()
        and not x[:, ~mask].any(),
        "invalid physical correction",
    )


def merge(old, new, prior, active, index):
    """Copy all shared scores literally, measuring rebatched controls separately."""
    require(
        active.shape == index.shape == prior.shape == new.shape[1:] == old.shape[1:]
        and old.shape == new.shape
        and prior.dtype.kind == "i"
        and active.dtype == bool
        and np.all((prior >= -1) & (prior < prior.shape[1])),
        "invalid extension axes",
    )
    shared = prior >= 0
    measured = index != 0
    check = measured & shared
    require(
        np.array_equal(active, measured | shared) and np.array_equal(check.sum(1), shared.any(1)),
        "missing pair or repeated control",
    )
    validate(new, measured)
    i, j = np.nonzero(shared)
    merged = new.copy()
    merged[:, i, j] = old[:, i, prior[i, j]]
    validate(merged, active)
    difference = (merged[:, check] - new[:, check]).astype(np.float64)
    return merged, dict(
        reuse=int(shared.sum()),
        new=int((active & ~shared).sum()),
        audited=int(check.sum()),
        different=(difference != 0).sum(1).tolist(),
        maximum=np.max(np.abs(difference), axis=1, initial=0).tolist(),
        rms=np.sqrt((difference**2).sum(1) / max(1, difference.shape[1])).tolist(),
    )


@torch.no_grad()
def apply(trial, nets, virtual, parity=None):
    """Only trial-specific interface: TRAIN, ARMS, Table(virtual), corrections(nets,table,ids,cap)."""
    start = perf_counter()
    table = trial.Table(virtual)
    require(
        len(table.cost) == len(virtual.index) and table.store.width == virtual.index.shape[1],
        "physical workload axes differ",
    )
    effect = event_issue.increments(trial, nets, table)
    require(effect.shape == (len(trial.ARMS), *virtual.index.shape), "unexpected physical arms")
    original = virtual.restore(effect)
    x = original.cpu().numpy()
    elapsed = perf_counter() - start
    validate(x, virtual.source.index != 0)
    stats = dict(seconds=elapsed, rows=len(virtual.index), events=len(virtual.hits))
    if parity is not None:
        stats["control"] = parity(nets, table, virtual, original)
    return x, stats


def issue(trial, nets, role, extended, menus, doc, stage, parity):
    bridge = observed_bridge_channel_issue.load(role)
    old, new = menus["late"], menus["full"]
    prior, extra = extended
    raw = bridge.source
    require(
        raw.role == role
        and raw.policy == "evidence"
        and raw.sha256 == observed_bridge_release.PINS[role]
        and data.sha(raw.owners) == doc["owners"]
        and np.array_equal(old.sid, raw.sid[raw.index])
        and np.array_equal(prior, observed_physical_extend.alignment(old, new))
        and np.array_equal(extra.sid[extra.source.index], observed_physical_extend.requested(new, prior)),
        "misaligned physical menus",
    )
    current, timing = apply(trial, nets, bridge, parity)
    fresh, stats = apply(trial, nets, extra)
    corrected, audit = merge(current, fresh, prior, new.sid >= 0, extra.source.index)
    path = stage / f"{role}.npz"
    np.savez(path, evidence=current, full=corrected)
    return dict(
        bytes=path.stat().st_size,
        sha256=data.digest(path),
        owners=doc["owners"],
        sid=dict(evidence=data.sha(old.sid), full=data.sha(new.sid)),
        shape=list(current.shape),
        evidence=timing,
        extension=stats,
        audit=audit,
    )


def publish(trial, fit, root, scope, parity=None):
    root = Path(root)
    require(not root.exists() and not root.is_symlink(), "physical trial already issued")
    proof = binding(trial, fit)
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == proof["workspace"], "wrong CUBLAS workspace")
    refit_model.configure()
    torch.use_deterministic_algorithms(True)
    nets = event_fit.models(trial.TRAIN, fit)
    root.parent.mkdir(parents=True, exist_ok=True)
    extensions, _ = observed_physical_extend.load(EXTENSION)
    menus, doc = observed_early_release.load(EARLY)
    reports = {}
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "physical"
        stage.mkdir()
        for role in ROLES:
            reports[role] = issue(
                trial,
                nets,
                role,
                extensions[role],
                menus[role],
                doc["reports"][role],
                stage,
                parity if role == "history" else None,
            )
            print(role, reports[role], flush=True)
        require(
            proof == binding(trial, fit) and torch.are_deterministic_algorithms_enabled(),
            "physical producer changed",
        )
        receipt = dict(
            binding=proof,
            reports=reports,
            usage=usage.process(),
            scope=scope.report(),
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False))
        stage.rename(root)
    print(
        "issued",
        data.digest(root / "receipt.json"),
        receipt["reserved_gib"],
        receipt["usage"],
        receipt["scope"],
    )


def load(trial, fit, root, pin):
    root = Path(root)
    require(root.resolve() == root.absolute() and not root.is_symlink(), "unsafe physical release")
    path = root / "receipt.json"
    require(data.digest(path) == pin, "wrong physical trial")
    doc = json.loads(path.read_bytes())
    require(
        doc["binding"] == binding(trial, fit) and tuple(doc["reports"]) == ROLES,
        "changed physical provenance",
    )
    result = {}
    for role, rep in doc["reports"].items():
        path = root / f"{role}.npz"
        require(
            not path.is_symlink()
            and path.stat().st_size == rep["bytes"]
            and data.digest(path) == rep["sha256"],
            "modified physical scores",
        )
        with np.load(path, allow_pickle=False) as z:
            require(tuple(z.files) == POLICIES, "missing policy")
            result[role] = {k: z[k] for k in POLICIES}
        for x in result[role].values():
            require(
                x.dtype == np.float32
                and list(x.shape) == rep["shape"]
                and x.shape[0] == len(trial.ARMS)
                and np.isfinite(x).all(),
                "wrong physical dimensions",
            )
            x.flags.writeable = False
    return result, doc


if __name__ == "__main__":
    from scripts.discovery import observed_context as trial

    fit = "65644f27fd499dc862489411233cd9c9cfb95cb963ec3abb30c01df1cc8abaca"
    root = Path("data/tmp/discovery_observed_context_20261212/physical")
    with usage.Scope() as scope:
        publish(trial, fit, root, scope, parity=trial.parity)
