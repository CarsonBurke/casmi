"""Issue the pre-cutoff joint posterior with physical increments before target lookup."""

from __future__ import annotations

import hashlib
import io
import json
import os
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import cleavage_issue
from scripts.discovery import observed_cleavage as core
from scripts.discovery import observed_cleavage_issue as late
from scripts.discovery import observed_early_release as menus
from scripts.discovery import observed_physical_extend as ext
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

INPUTS = "bac66d388b309eb4b38b90d79274653ed35d41eec6a176fe992372e0d9b21049"
ROOT = ext.ROOT / "scores"
PRICES = ("old", "base", "paired", "preserve", "rewired", "single")


def proof():
    return dict(
        schema="casmi.discovery.physical.early.v1",
        source=ext.proof(),
        extension=INPUTS,
        historical=late.proof(),
        driver=data.digest(__file__),
        methods=list(PRICES),
        deterministic=True,
        workspace=":4096:8",
        allow_promotion=False,
    )


def splice(menu, prior, virtual, shared, delta):
    raw = virtual.source
    audit = (raw.index > 0) & (prior >= 0)
    valid = menu.sid >= 0
    require(
        np.array_equal(raw.sid[raw.index], ext.requested(menu, prior)) and np.all((prior < 0) | valid),
        "wrong owner or drawing",
    )
    copied = np.take_along_axis(shared, np.maximum(prior, 0)[None], axis=2)
    diff = (delta - copied)[:, audit].astype(np.float64)
    check = dict(
        audit=int(audit.sum()),
        changed=np.count_nonzero(diff, axis=1).tolist(),
        maximum=np.max(np.abs(diff), axis=1, initial=0).tolist(),
        rms=np.sqrt(np.mean(diff**2, axis=1)).tolist(),
    )
    require(max(check["maximum"]) <= 0.01, "physical effect depends on menu")
    all_pairs = np.where((prior >= 0)[None], copied, delta)
    require(np.isfinite(all_pairs).all() and not all_pairs[:, ~valid].any(), "bad physical padding")
    score = menu.scores + all_pairs[1]
    retry = score.copy()
    retry[audit] = menu.scores[audit] + delta[1, audit]

    def order(x):
        return np.argsort(np.where(valid, -x, np.inf), axis=1, kind="stable")[:, :25]

    check["changed_25"] = int(np.any(order(score) != order(retry), axis=1).sum())
    return all_pairs, check


def issue(nets, role, menu, previous, addition, stage):
    prior, v = addition
    raw = v.source
    require(
        np.array_equal(menu["late"].groups, previous.groups)
        and np.array_equal(prior, ext.alignment(menu["late"], menu["full"])),
        "different physical support",
    )
    started = perf_counter()
    delta = core.increments(nets, raw, v)
    elapsed = perf_counter() - started
    m = menu["full"]
    shared = previous.effects[2]
    result, audit = splice(m, prior, v, shared, delta)
    applied = core.applied(m.scores, m.groups, result)
    columns = dict(
        old=previous.base[1] + shared[1],
        base=m.scores,
        paired=applied.cross[1],
        preserve=applied.preserve[1],
        rewired=applied.cross[2],
        single=applied.cross[0],
    )
    require(
        tuple(columns) == PRICES
        and all(x.dtype == np.float64 and np.isfinite(x).all() for x in columns.values()),
        "invalid composed posterior",
    )
    path = stage / (role + ".npz")
    np.savez(path, **columns, effects=result)
    return dict(
        file=data.digest(path), shape=list(m.sid.shape), support=data.sha(m.sid), audit=audit, seconds=elapsed
    )


def publish(scope):
    require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
    binding = proof()
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == binding["workspace"], "wrong CUDA workspace")
    base.configure()
    torch.use_deterministic_algorithms(True)
    nets = cleavage_issue.models(late.FIT)
    extra, metadata = ext.load(INPUTS)
    previous, archive = late.load(ext.LATE)
    chosen, provenance = menus.load(ext.EARLY)
    reports = {}
    with TemporaryDirectory(dir=ext.ROOT) as tmp:
        from pathlib import Path

        stage = Path(tmp) / "scores"
        stage.mkdir()
        for role in ext.ROLES:
            owners = metadata["reports"][role]["owners"]
            require(
                owners == archive["reports"][role]["owners"] == provenance["reports"][role]["owners"],
                "changed owner axis",
            )
            record = issue(nets, role, chosen[role], previous[role], extra[role], stage)
            reports[role] = dict(owners=owners, **record)
            print(role, record, flush=True)
        require(binding == proof() and torch.are_deterministic_algorithms_enabled(), "changed producer")
        receipt = dict(
            binding=binding,
            reports=reports,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            process=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(receipt, allow_nan=False, indent=2) + "\n")
        stage.rename(ROOT)
    print(data.digest(ROOT / "receipt.json"), receipt["reserved_gib"])


def load(pin):
    require(
        ROOT.resolve() == ROOT.absolute() and data.digest(ROOT / "receipt.json") == pin,
        "changed physical issue",
    )
    doc = json.loads((ROOT / "receipt.json").read_bytes())
    require(proof() == doc["binding"] and tuple(doc["reports"]) == ext.ROLES, "different producer")
    out = {}
    for role, report in doc["reports"].items():
        path = ROOT / (role + ".npz")
        buf = path.read_bytes()
        require(not path.is_symlink() and hashlib.sha256(buf).hexdigest() == report["file"], "physical drift")
        with np.load(io.BytesIO(buf), allow_pickle=False) as z:
            require(tuple(z.files) == (*PRICES, "effects"), "missing prices")
            out[role] = {k: z[k] for k in z.files}
    return out, doc


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
    print(usage.process(), scope.report())
