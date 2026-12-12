"""Authenticated development and separate visible-only queries for the balanced writer.

A fresh deployment reuses the live Structure state and measured vectors directly.
"""

from __future__ import annotations

import argparse
import io
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from casmi import usage
from scripts.discovery import (
    observed_bank,
    observed_bank_release,
    observed_issue_release,
    observed_product_mount,
    observed_runtime,
    observed_search,
    observed_writer_score,
)
from scripts.discovery.observed_bundle import require, verified
from scripts.discovery.refit_model_data import digest, sha

ROOT = Path("data/tmp/discovery_observed_writer_20261212")
RUNTIME = "f069c662e3f5712ff08c0c4aaa1e25f0f768ac41fe98d02d0fe2b25cc0ffa530"
WEIGHTS = "3042efd67cb1d82390052a6ccae8b0542886bc05a7cccc67287238c87c41aad0"
GATE = "538dddb66a30f4e7e39c9ad9b9ccea5582139f1c3a6cc67a5fda7fc6a9e13a97"
VISIBLE = "e90ace4ee23de8af3e2ab4c442289348566f95903ef85609d219e3faf8b56878"
DEV = ("history", "prospective")
TEST = ("test",)


def binding(roles):
    require(roles in (DEV, TEST), "mixed exposure")
    return dict(
        source=digest(__file__),
        scores=digest(observed_writer_score.__file__),
        runtime=RUNTIME,
        weights=WEIGHTS,
        gate=GATE if roles == DEV else VISIBLE,
        search={k: observed_issue_release.PINS[k][0] for k in roles},
        roles=list(roles),
        inventory=observed_bank_release.SHA,
        deployment_only=True,
        promotion=False,
    )


def network():
    path = observed_runtime.ROOT / "runtime.py"
    require(digest(path) == RUNTIME, "different inference code")
    runtime = observed_runtime.module(path)
    model = runtime.restore(observed_product_mount.RELEASE / "inverse/inverse.pt", WEIGHTS)
    return runtime, model


def orders(role, owners):
    if role in DEV:
        root = Path("data/tmp/discovery_deployment_regate_20261212/issue")
        d = json.loads(verified(root / "receipt.json", GATE))
        report = d["reports"][role]
        require(report["owners"] == sha(owners), "different exposed owner axis")
        record = report["models"]["balanced"]
        raw = verified(root / (role + "_balanced.npz"), record["sha256"])
        i = d["binding"]["orders"].index("products")
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            return tuple(f[k][i] for k in ("sid", "groups", "native"))
    require(role == "test", "unsupported roster")
    root = observed_product_mount.ROOT / "visible"
    d = json.loads(verified(root / "receipt.json", VISIBLE))
    require(d["visible_only"] and d["release"] == observed_product_mount.LOCK, "different visible deployment")
    raw = verified(root / "prices.npz", d["files"]["prices.npz"]["sha256"])
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        require(np.array_equal(owners, f["ids"]), "different visible owner axis")
        return tuple(f[k] for k in ("sid", "groups", "native"))


def parity(projector, role, projection, grid, logical, archive):
    sid, groups, raw = orders(role, projection.ids)
    live = np.nonzero(sid >= 0)
    group = groups[live]
    addr = sid[live]
    local = addr - grid.off[group]
    require(np.all((local >= 0) & (local < grid.reps[group])), "invalid signed nomination")
    row = logical[group] + local
    # Choose by volume alone. Each witness is an admitted row and reads one compressed tile.
    block = np.bincount(row // observed_bank.TILE).argmax()
    pos = np.flatnonzero(row // observed_bank.TILE == block)
    offset = int(block) * observed_bank.TILE
    unique, index = np.unique(row[pos], return_inverse=True)
    bits = observed_bank.Packed(archive, unique.astype(np.int32), False)[:]
    owner = live[0][pos]
    target = raw[live][pos]
    require(
        offset <= unique.min()
        and unique.max() < offset + observed_bank.TILE
        and not np.isin(addr[pos], projection.banned).any(),
        "unexpected released address",
    )
    perm = np.r_[np.arange(len(pos))[::-1], 0, len(pos) - 1]
    result = projector(bits, owner[perm], index.ravel()[perm])
    delta = np.abs(result - target[perm])
    require(
        delta.max() <= 2e-5 and result[0] == result[-1] and result[len(pos) - 1] == result[-2],
        f"changed raw proposal energy {delta.max():.3g}",
    )
    return dict(compared=len(pos), maximum=float(delta.max()), unique=len(bits), block=int(block))


def load(pin, roles=DEV):
    roles = tuple(roles)
    check = binding(roles)
    root = ROOT / ("diagnostic" if roles == DEV else "visible")
    receipt = json.loads(verified(root / "query.json", pin))
    require(check == receipt["binding"], "changed signed native reader")
    reports = receipt["reports"]
    n = sum(reports[k]["n"] for k in roles)
    path = root / "query.npy"
    require(digest(path) == receipt["query"], "changed measured vectors")
    query = np.load(path, allow_pickle=False)
    require(
        query.shape == (n, observed_writer_score.WIDTH)
        and query.dtype == np.float32
        and np.isfinite(query).all(),
        "invalid native vectors",
    )
    return query, receipt


@contextmanager
def reader(roles=DEV, *, pin=None):
    roles = tuple(roles)
    if pin is None:
        from scripts.discovery.observed_writer_release import PINS

        pin = PINS[roles]
    raw, proof = load(pin, roles)
    runtime, model = network()
    projector = observed_writer_score.Structure(model, torch.from_numpy(raw).cuda(), runtime.unpack)
    projector.proof = proof
    yield projector


@torch.inference_mode()
def issue(roles, scope):
    cfg = binding(roles)
    root = ROOT / ("diagnostic" if roles == DEV else "visible")
    require(not root.exists(), "already released")
    ROOT.mkdir(exist_ok=True)
    grid = observed_search.catalogue()
    logical = np.r_[0, np.cumsum(grid.reps, dtype=np.int64)]
    archive = observed_bank.index(observed_bank.ROOT, observed_bank_release.SHA)
    runtime, model = network()
    parts = []
    reports = {}
    for role in roles:
        p = observed_search.load(role, cfg["search"][role])
        scorer = observed_writer_score.Structure.encode(runtime, model, p)
        positions = parity(scorer, role, p, grid, logical, archive)
        q = scorer.query.cpu().numpy()
        require(np.array_equal(np.diff(p.sparse[0]) > 0, np.any(q != 0, axis=1)), "lost measured vector")
        reports[role] = dict(
            n=len(p.ids), owners=sha(p.ids), active=int(np.any(q != 0, axis=1).sum()), **positions
        )
        print(role, reports[role], flush=True)
        parts.append(q)
        del scorer, p
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        np.save(stage / "query.npy", np.concatenate(parts), allow_pickle=False)
        doc = dict(
            binding=cfg,
            reports=reports,
            query=digest(stage / "query.npy"),
            reserved=torch.cuda.max_memory_reserved() / 2**30,
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "query.json").write_text(json.dumps(doc, indent=2))
        stage.rename(root)
    print(digest(root / "query.json"), doc["reserved"], doc["usage"], doc["scope"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("authority", choices=("diagnostic", "visible"))
    cli = parser.parse_args()
    with usage.Scope() as account:
        issue(DEV if cli.authority == "diagnostic" else TEST, account)
