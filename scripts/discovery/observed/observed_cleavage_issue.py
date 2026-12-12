"""Publish all six raw-physical interventions atomically, before inspecting any answer."""

from __future__ import annotations

import hashlib
import io
import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import (
    cleavage_fit,
    cleavage_issue,
    observed_bridge,
    observed_bridge_channel_issue,
    observed_bridge_channel_release,
    observed_bridge_release,
    observed_issue_release,
    observed_transfer,
    observed_transfer_issue,
)
from scripts.discovery import observed_cleavage as core
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.observed_cleavage import require

ROOT = Path("data/tmp/discovery_observed_cleavage_20261212")
FIT = "815a2128e5d787efc0eaddb77fa69a28de1bcc8aa671d46c7fc2596bd7639dfe"
BASE = "834d4d63f0b76ab0f2da8f3ef2705b71235da2032e0a43c87a45de34962f8891"
ROLES = ("history", "prospective")
POLICY = "evidence"
FIELDS = {"effects": np.float32, "base": np.float64, "groups": np.int32}


def proof():
    return dict(
        schema="casmi.observed.cleavage.v1",
        fit=FIT,
        base=BASE,
        policy=POLICY,
        raw={r: observed_bridge_release.PINS[r] for r in ROLES},
        virtual={r: observed_bridge_channel_release.PINS[r] for r in ROLES},
        menus={r: observed_issue_release.PINS[r][2] for r in ROLES},
        methods=dict(
            base=list(core.BASES),
            readers=list(core.READERS),
            variants=list(core.VARIANTS),
            modes=list(core.MODES),
        ),
        modules={
            m.__name__: data.digest(m.__file__)
            for m in (
                cleavage_fit,
                cleavage_issue,
                core,
                observed_transfer,
                observed_transfer_issue,
                observed_bridge,
                observed_bridge_channel_issue,
            )
        },
        trainer=cleavage_fit.contract(),
        driver=data.digest(__file__),
        deterministic=True,
        workspace=":4096:8",
        allow_promotion=False,
    )


def carrier_only(virtual):
    """Use the already computed alternative carriers, ignoring product isotope changes."""
    off, hits = observed_bridge.incidence(virtual.index, virtual.values, virtual.source)
    return replace(virtual, hit_off=off, hits=hits, isotope=np.zeros(len(hits), np.uint8))


def digest_prices(result):
    return {k: data.sha(v) for k, v in result.prices()}


def issue(role, nets, signed, source, stage):
    t = perf_counter()
    virtual = observed_bridge_channel_issue.load(role)
    raw = virtual.source
    require(
        raw.role == role
        and raw.menu == observed_issue_release.PINS[role][2]
        and raw.sha256 == observed_bridge_release.PINS[role]
        and raw.policy == POLICY
        and data.sha(raw.owners) == source["owners"],
        "foreign axis",
    )
    offsets = core.bases(raw, signed)
    opened = perf_counter() - t
    carrier = carrier_only(virtual)
    manifest = observed_bridge_channel_issue.ROOT / role / "receipt.json"
    require(data.digest(manifest) == observed_bridge_channel_release.PINS[role], "changed overlays")
    count = json.loads(manifest.read_text())["stats"]["carrier"]["all"]["events"]
    require(len(carrier.hits) == count, "different carrier assignment")
    steps = {}
    corrections = []
    for mode, bridge in zip(core.VARIANTS, (raw, carrier, virtual), strict=True):
        begin = perf_counter()
        z = core.increments(nets, raw, bridge)
        steps[mode] = dict(
            rows=len(bridge.index),
            events=len(bridge.hits),
            slots=int(np.count_nonzero(bridge.index)),
            seconds=perf_counter() - begin,
            max_effect=float(np.max(np.abs(z))),
            changed_from_declared=int(np.count_nonzero(z[1] != corrections[0][1])) if corrections else 0,
        )
        corrections.append(z)
    result = core.Result(raw.groups, offsets, np.stack(corrections))
    target = stage / f"{role}.npz"
    np.savez(target, **{k: getattr(result, k) for k in FIELDS})
    prices = digest_prices(result)
    require(all(getattr(result, k).dtype == v for k, v in FIELDS.items()), "wrong dtype")
    print(role, steps, flush=True)
    return dict(
        file=data.digest(target),
        bytes=target.stat().st_size,
        owners=data.sha(raw.owners),
        menu=data.sha(raw.sid[raw.index]),
        groups=data.sha(raw.groups),
        shape=list(raw.index.shape),
        prices=prices,
        steps=steps,
        opened_s=opened,
        elapsed_s=perf_counter() - t,
    )


def publish(scope):
    root = ROOT / "scores"
    require(not root.exists() and not root.is_symlink(), "release already present")
    binding = proof()
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == binding["workspace"], "wrong CUDA workspace")
    base.configure()
    torch.use_deterministic_algorithms(True)
    nets = cleavage_issue.models(FIT)
    scores, doc = observed_transfer_issue.load(BASE)
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "scores"
        stage.mkdir()
        reports = {r: issue(r, nets, scores[r][POLICY], doc["reports"][r], stage) for r in ROLES}
        require(binding == proof() and torch.are_deterministic_algorithms_enabled(), "changed run")
        report = dict(
            binding=binding,
            reports=reports,
            process=usage.process(),
            scope=scope.report(),
            reserved=torch.cuda.max_memory_reserved() / 2**30,
        )
        (stage / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        stage.rename(root)
    print("issued", data.digest(root / "receipt.json"), report["reserved"], flush=True)


def load(pin):
    """Authenticate the complete locked comparison on both roles, before any opening."""
    root = ROOT / "scores"
    require(
        root.resolve() == root.absolute()
        and {p.name for p in root.iterdir()} == {"receipt.json", *(r + ".npz" for r in ROLES)}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
        "foreign price release",
    )
    raw = (root / "receipt.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "different score receipt")
    doc = json.loads(raw)
    require(doc["binding"] == proof() and tuple(doc["reports"]) == ROLES, "different physical receipt")
    out = {}
    for role, report in doc["reports"].items():
        path = root / (role + ".npz")
        require(path.stat().st_size == report["bytes"], "changed size")
        payload = path.read_bytes()
        require(hashlib.sha256(payload).hexdigest() == report["file"], "changed increment")
        with np.load(io.BytesIO(payload), allow_pickle=False) as z:
            require(set(z.files) == set(FIELDS), "unexpected score fields")
            result = core.Result(**{k: z[k] for k in FIELDS})
        require(
            all(getattr(result, k).dtype == v for k, v in FIELDS.items())
            and list(result.groups.shape) == report["shape"]
            and digest_prices(result) == report["prices"],
            "price replay drift",
        )
        out[role] = result
    return out, doc


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
    print(scope.report(), usage.process())
