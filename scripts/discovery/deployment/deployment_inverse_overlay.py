"""Stage exactly one signed 40125 inverse for the frozen 38755 Structure reader."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch

from casmi import disk, usage
from scripts.discovery import (
    adaptive_fit,
    deployment_menu_input,
    deployment_menu_score,
    fit_projection,
    observed_issue,
    observed_runtime,
    panel_ancestry,
    rel_issue,
    round_grade_issue,
)
from scripts.discovery import deployment_inverse_restore as release
from scripts.discovery import observed_geometry_isolated as shipped
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_deployment_inverse_overlay_20261212")
MANIFEST = "afe4a4a11ac7071f52fa35215337495873e71b3fe87c4690d9a93a6a42e1276b"
STRUCTURE = "71aa5d0b6d69c69ee4b1efefb25813a5166b845a0b3df560ff078743cc6e58f6"
RUNTIME = "f069c662e3f5712ff08c0c4aaa1e25f0f768ac41fe98d02d0fe2b25cc0ffa530"


def _parent():
    """Tie the portable executable to the original standalone fit and the actual residual."""
    control = observed_runtime.read_receipt(
        observed_runtime.ROOT / "receipt.json", deployment_menu_score.RUNTIME
    )
    manifest = json.loads(rel_issue._read(shipped.CATALOGUE / "manifest.json", MANIFEST, 16384))
    structure = (shipped.CATALOGUE / "structure.pt").relative_to(Path.cwd())
    before = panel_ancestry._identity(structure)
    archive = rel_issue._read(shipped.ROOT / "geometry.zip", shipped.ARCHIVE, 2**20)
    with ZipFile(io.BytesIO(archive)) as package:
        reader = package.read("scripts/discovery/runtime.py")
    require(
        control["fit"] == rel_issue.STRUCTURE
        and control["issuer"] == data.digest(observed_runtime.__file__)
        and control["weights"] == manifest["pins"]["structure"] == STRUCTURE
        and control["weight_bytes"] == manifest["sizes"]["structure.pt"] == before[2]
        and control["runtime"] == RUNTIME == hashlib.sha256(reader).hexdigest()
        and data.digest(structure) == STRUCTURE
        and before == panel_ancestry._identity(structure),
        "different original Structure reader or residual",
    )
    return dict(
        manifest=MANIFEST,
        structure=STRUCTURE,
        archive=shipped.ARCHIVE,
        runtime=RUNTIME,
        control=deployment_menu_score.RUNTIME,
    )


def _publish(path, dest, digest, size):
    """Reflink, authenticate, then atomically admit without replacing an existing file."""
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "inverse.pt"
        disk.clone(path, stage, keep_times=True)
        require(
            not stage.is_symlink()
            and not stage.stat().st_mode & 0o222
            and stage.stat().st_size == size
            and data.digest(stage) == digest,
            "changed staged inverse",
        )
        os.link(stage, dest)


def install(stage, arm):
    """Install one deployment-only state. Return its checksum and portable ancestry."""
    require(type(arm) is str and arm in release.ARMS, "expected one production inverse")
    stage = Path(stage).absolute()
    require(
        stage.is_dir()
        and stage.resolve() == stage
        and all(
            not stage.is_relative_to(x.absolute())
            for x in (release.ROOT, shipped.CATALOGUE, shipped.ROOT, observed_runtime.ROOT)
        ),
        "invalid inverse stage",
    )
    target = stage / "inverse.pt"
    require(not target.exists() and not target.is_symlink(), "occupied inverse stage")
    parent = _parent()
    doc = release.verify(release.PIN)
    selected = doc["models"][arm]
    signature, size = selected["weights"], selected["bytes"]
    ancestry = dict(
        **deployment_menu_input.POLICY,
        schema="casmi.deployment.inverse-overlay.v1",
        arm=arm,
        fit=release.PIN,
        donor=doc["contract"]["donor"],
        sources=doc["sources"],
        reader=data.digest(release.__file__),
        installer=data.digest(__file__),
        parent=parent,
        weights=signature,
        bytes=size,
    )
    _publish(release.ROOT / f"{arm}.pt", target, signature, size)
    return signature, ancestry


def _fixture():
    """Only the signed FIT release. Release the dense role storage before restoring weights."""
    inputs = fit_projection.load()
    x = inputs.spectra
    observations = np.linspace(0, len(x) - 1, 32, dtype=int)
    positions = np.linspace(0, len(x) - 1, 257, dtype=int)
    left, right = x.indptr[observations], x.indptr[observations + 1]
    entries = np.concatenate([np.arange(lo, hi) for lo, hi in zip(left, right, strict=True)])
    sparse = (np.r_[0, np.cumsum(right - left)], x.indices[entries], x.values[entries])
    return sparse, torch.from_numpy(inputs.bits[positions])


@torch.inference_mode()
def _check(stage, arm, runtime, sparse, packed):
    signature, ancestry = install(stage, arm)
    supplied = runtime.restore(stage / "inverse.pt", signature, "cpu")
    path = release.ROOT / f"{arm}.pt"
    state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    original = round_grade_issue.restore({"structure": state}, ("structure",), adaptive_fit.make, "cpu")[
        "structure"
    ]
    tensors = supplied.state_dict()
    require(
        tensors.keys() == state.keys() and all(torch.equal(tensors[k], v) for k, v in state.items()),
        "portable parameters changed",
    )
    shifts = torch.arange(7, -1, -1, dtype=torch.uint8)
    layout = SimpleNamespace(offsets=np.arange(len(sparse[0])))
    q = observed_issue.encode(original, sparse, layout)
    query = runtime.encode(supplied, sparse, layout)
    require(torch.equal(q, query), "changed query projection")
    c = original.candidate(observed_issue.refit.unpack(packed, shifts).float())
    candidate = supplied.candidate(runtime.refit.unpack(packed, shifts).float())
    require(torch.equal(c, candidate), "changed candidate projection")
    reference = observed_issue._projection(q, original, packed, shifts, True)
    scores = runtime._projection(query, supplied, packed, shifts, True)
    require(torch.equal(reference, scores) and scores.isfinite().all().item(), "changed or invalid scores")
    return dict(
        ancestry=ancestry,
        shape=list(scores.shape),
        tensors=len(tensors),
        query=data.sha(query.numpy()),
        candidate=data.sha(candidate.numpy()),
        scores=data.sha(scores.numpy()),
    )


def main():
    from scripts.discovery import observed_geometry_replay

    ROOT.mkdir(exist_ok=True)
    proof = ROOT / "proof.json"
    require(not proof.exists() and not proof.is_symlink(), "existing proof")
    with usage.Scope() as scope:
        sparse, packed = _fixture()
        reports = {}
        with observed_geometry_replay.isolated() as local:
            runtime = local("scripts.discovery.runtime")
            for arm in release.ARMS:
                with TemporaryDirectory(dir=ROOT) as tmp:
                    reports[arm] = _check(Path(tmp), arm, runtime, sparse, packed)
    report = dict(
        fixture=fit_projection.RECEIPT_SHA, arms=reports, usage=usage.process(), scope=scope.report()
    )
    with proof.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
    print(data.digest(proof), report["usage"], report["scope"])


if __name__ == "__main__":
    main()
