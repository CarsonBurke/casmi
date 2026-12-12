"""Issue reference-free power allocation controls on the complete fitted and held menus."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.inverse import analog_memory_anchors as kernel
from scripts.discovery import analog_memory, ion_bridge, ion_bridge_release, rel_issue, rel_issue_release
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_analog_anchors_20261212")


def header(role):
    require(role in ("fit", "receiver"), "wrong role")
    return dict(
        schema="casmi.discovery.ion-anchor.v1",
        role=role,
        menu=getattr(rel_issue_release, role.upper()),
        bridge=getattr(ion_bridge_release, role.upper()),
        names=list(kernel.NAMES),
        producer=data.digest(__file__),
        support=data.digest(kernel.__file__),
        promotion=False,
    )


def issue(role, profile, scope):
    proof = header(role)
    begin = perf_counter()
    graph = ion_bridge.load(role)
    menu = getattr(rel_issue, "load_" + role)()
    require(
        graph.menu == menu.sha256 == proof["menu"]
        and graph.sha256 == proof["bridge"]
        and np.array_equal(graph.sid[graph.index], menu.sid),
        "observation or drawing mismatch",
    )
    n = len(menu.owners)
    ids = np.linspace(0, n - 1, 1024).round().astype(np.int64) if profile else np.arange(n)
    opened = perf_counter()
    channels = kernel.measure(ids, graph)
    measured = perf_counter()
    stats = dict(load_s=opened - begin, compute_s=measured - opened, owners=len(ids))
    if profile:
        replay = kernel.measure(ids, graph)
        stats["warm_s"] = perf_counter() - measured
        require(np.array_equal(channels, replay), "variable anchor controls")
    require(
        channels.shape == (len(ids), menu.sid.shape[1], kernel.WIDTH)
        and channels.dtype == np.float32
        and np.isfinite(channels).all()
        and channels.min() >= 0
        and channels.max() <= 1.00001
        and not channels[~menu.valid[ids]].any()
        and (channels[:, :, 4] <= channels[:, :, 3]).all(),
        "invalid power attribution",
    )
    stats["nonzero"] = np.count_nonzero(channels, axis=(0, 1)).tolist()
    print(role, "anchors", stats)
    if profile:
        return
    target = ROOT / role
    require(not target.exists() and not target.is_symlink() and proof == header(role), "stale anchor issue")
    ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        channels.tofile(stage / "values")
        menu.owners.tofile(stage / "owners")
        doc = dict(
            header=proof,
            values=data.sha(channels),
            owners=data.sha(menu.owners),
            stats=stats,
            process=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(target)
    print("Sealed", role, data.digest(target / "receipt.json"))


def load(role):
    from scripts.discovery import analog_memory_anchors_release

    proof = header(role)
    pin = getattr(analog_memory_anchors_release, role.upper())
    root = ROOT / role
    require(
        root.resolve() == Path.cwd() / root
        and {p.name for p in root.iterdir()} == {"owners", "values", "receipt.json"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
        "aliased anchor projection",
    )
    raw = (root / "receipt.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "changed anchor release")
    doc = json.loads(raw)
    require(doc["header"] == proof, "different anchor support")
    owners = np.frombuffer((root / "owners").read_bytes(), "<u4")
    require(
        len(owners) == rel_issue.POPULATION[role][0] and data.sha(owners) == doc["owners"],
        "wrong anchor owners",
    )
    with (root / "values").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == doc["values"], "changed anchor allocation")
        shape = (len(owners), rel_issue.DEPTH, kernel.WIDTH)
        values = np.memmap(f, dtype="<f4", mode="r", shape=shape)
    return analog_memory.Channels(role, proof["menu"], owners, values, kernel.NAMES, pin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("fit", "receiver"))
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    with usage.Scope() as scope:
        issue(args.role, args.profile, scope)
    print(usage.process(), scope.report())
