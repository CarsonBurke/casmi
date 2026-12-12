"""Project anonymous B4 measurements onto production-only K1 axes.

Only approved observations and K1 chemistry enter. The active training mask
is applied later by the authorized deployment plan. The prefix profile is
retained on the data filesystem and reused by reflink on publication.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import disk, usage
from casmi.compile_cache import grant
from scripts.discovery import (
    deployment_coordinates,
    deployment_menu,
    deployment_menu_projection,
    deployment_offsets,
    deployment_release,
    deployment_repeat,
    path_archive,
    path_ladder_virtual,
    path_primary_issue,
    path_scan_issue,
    path_scan_release,
    rel_issue,
    rel_site_inputs,
    trajectory_ladder_marks,
    trajectory_site_deploy_inputs,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_path_context_deploy_20261212")
PREFIX = 2048
N = 70_662
BLOCK = 512
POLICY = deployment_menu_projection.source.POLICY
SOURCES = (
    deployment_release,
    deployment_release.deployment_inputs,
    deployment_menu_projection,
    deployment_menu,
    deployment_offsets,
    deployment_coordinates,
    deployment_repeat,
    path_archive,
    path_ladder_virtual,
    path_primary_issue,
    path_scan_issue,
    path_scan_issue.context,
    path_scan_issue.tail,
    path_scan_release,
    trajectory_ladder_marks,
    trajectory_ladder_marks.operator,
    trajectory_site_deploy_inputs,
)


def binding():
    coordinates = deployment_offsets.receipt(deployment_repeat.PATH)["binding"]["coordinates"]
    return dict(
        **POLICY,
        schema="casmi.deployment.k1.context.v1",
        measured=deployment_release.SHA,
        path=deployment_repeat.PATH,
        coordinates=coordinates,
        ladder=path_ladder_virtual.PIN,
        primary=path_ladder_virtual.PRIMARY,
        scan=path_scan_release.FIT,
        issuer=data.digest(__file__),
        sources={m.__name__: data.digest(m.__file__) for m in SOURCES},
    )


def fit():
    root = path_ladder_virtual.issue.ROOT / "issue"
    return path_archive._receipt(root, path_ladder_virtual.PIN, path_ladder_virtual.issue.binding())


def _open(proof):
    """No offsets, menu energies, assignments, gradients, or training decisions."""
    read = trajectory_site_deploy_inputs._doc
    doc = read(deployment_coordinates.ROOT, proof["coordinates"])
    menu = doc["binding"]["menu"]
    require(doc["binding"] == deployment_coordinates.binding(menu), "crossed K1 axis")
    order = read(deployment_menu.ROOT, menu)
    observed = order["binding"]["observations"]
    projection = read(deployment_menu_projection.ROOT, observed)
    require(
        projection["binding"] == deployment_menu_projection.binding(proof["measured"])
        and projection["owners"] == N,
        "different acquisition policy",
    )
    measured = deployment_release.load()
    require(
        len(measured.owners) == N
        and data.sha(measured.owners) == projection["files"]["owners"]
        and order["binding"] == deployment_menu.binding(observed, order["binding"]["tape"], measured.owners),
        "different B4 owners",
    )
    peaks = deployment_menu_projection.load(observed, scores=False).peaks
    raw = rel_issue._read(deployment_menu.ROOT / "menu.npz", order["sha256"], 90 << 20)
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        sid, index = rel_site_inputs._partition(f["sid"])
    require(
        index.shape == (N, POLICY_WIDTH) and data.sha(sid) == doc["sid"] and data.sha(index) == doc["index"],
        "different B4 ordering",
    )
    spec = deployment_coordinates.layout(len(sid), index.size, doc["stats"])
    arrays = trajectory_site_deploy_inputs._columns(
        deployment_coordinates.ROOT, doc["files"], spec, ("whole", "cut_off", "cuts")
    )
    b = SimpleNamespace(sid=sid, index=index, values=peaks, **arrays)
    require(
        b.cut_off[0] == b.cut_off[1] == 0
        and b.cut_off[-1] == len(b.cuts)
        and np.all(np.diff(b.cut_off).astype(np.uint32) <= 127),
        "unsupported primary intervals",
    )
    axes = dict(
        menu=menu,
        measured=observed,
        owners=projection["files"]["owners"],
        peaks=projection["files"]["peaks"],
        sid=doc["sid"],
        index=doc["index"],
        off=doc["files"]["cut_off"],
    )
    return measured.batch, b, axes


POLICY_WIDTH = deployment_menu_projection.source.DEPTH


def _observations(batch, start, stop):
    """Two nested contiguous intervals, preserving exact signed occurrence order."""
    a, b = batch.owner_offsets[[start, stop]]
    lo, hi = batch.peak_off[[a, b]]
    view = SimpleNamespace(
        peak_off=batch.peak_off[a : b + 1] - lo,
        mz=batch.mz[lo:hi],
        intensity=batch.intensity[lo:hi],
        precursor_mz=batch.precursor_mz[a:b],
        ce=batch.ce[a:b],
        adduct_id=batch.adduct_id[a:b],
        _vocab=batch._vocab,
    )
    return view, batch.owner_offsets[start : stop + 1] - a, int(lo)


def _compact(code, values):
    """Preserve both directions jointly. Exactly all-zero words share one level."""
    present = np.any(values.view(np.uint64).reshape(-1, 8), axis=1)
    rows = values[present]
    level = np.cumsum(present, dtype=np.int32)
    level[~present] = 0
    return level[code], rows


def _neutral(b, a, z):
    alias, levels = [], []
    pairs = count = 0
    for i in range(a, z):
        idx, sig = trajectory_ladder_marks.fit_groups(b, i)
        if len(sig):
            observations, m = trajectory_ladder_marks.moments(sig, b.values[i])
            alias.append(idx + np.int32(count))
            levels.append(observations)
            count += len(sig)
            pairs += m
    if not levels:
        return np.empty(0, np.int32), np.empty((0, 2, 32), np.uint8), count, pairs
    code, rows = _compact(np.concatenate(alias), np.concatenate(levels))
    return code, rows, count, pairs


def _write(stage, batch, b, start, stop, prior, pool):
    old = {} if prior is None else prior
    audit = np.array(old.get("audit", np.zeros(len(path_scan_issue.context.AUDIT))), dtype=np.float64)
    totals = np.array(old.get("totals", np.zeros(4)), dtype=np.int64)
    raw = fit()
    first = int(raw["levels"] + raw["new"])
    clocks = np.zeros(2)
    with (
        (stage / "moments").open("ab") as fm,
        (stage / "alias").open("ab") as fa,
        (stage / "features").open("ab") as fx,
        (stage / "retained").open("ab") as fr,
    ):
        if prior is None:
            fm.write(bytes(64))
        for a in range(start, stop, BLOCK):
            lo = perf_counter()
            z = min(a + BLOCK, stop)
            view, scans, offset = _observations(batch, a, z)
            x, report, selected = path_scan_issue._project(view, scans, b.values[a:z], None, pool)
            x.tofile(fx)
            np.where(selected < 0, -1, selected + offset).astype("<i4").tofile(fr)
            audit += report.sum(0)
            middle = perf_counter()
            jobs = [pool.submit(_neutral, b, t, min(t + 32, z)) for t in range(a, z, 32)]
            for task in jobs:
                code, rows, count, pairs = task.result()
                require(first + totals[2] + len(rows) + 1 < 2**28, "moment addresses overflow")
                code[code > 0] += np.int32(totals[2])
                code += np.int32(first)
                code.tofile(fa)
                rows.tofile(fm)
                totals += (len(code), count, len(rows), pairs)
            clocks += middle - lo, perf_counter() - middle
            if a % 16384 == 0:
                print("progress", z, totals.tolist(), clocks.tolist(), usage.process(), flush=True)
    off = b.cut_off
    slots = b.index[:stop]
    require(
        int(audit[0]) == batch.peak_off[batch.owner_offsets[stop]]
        and totals[0] == (off[slots + 1] - off[slots]).sum(dtype=np.int64),
        "unprojected active evidence",
    )
    return dict(
        owners=stop, prefix=first, audit=audit.tolist(), totals=totals.tolist(), seconds=clocks.tolist()
    )


def _geometry(b):
    return path_primary_issue.Geometry(b.sid, b.whole.view(np.uint64), b.cut_off, b.cuts.view(np.uint64))


def _primary(stage, b, pool):
    """Use released chemistry columns only, independent of any paired acquisitions."""
    primary = path_primary_issue
    doc = path_archive._receipt(primary.ROOT, path_ladder_virtual.PRIMARY, primary.binding())
    spec = {k: ("u1", (v["cuts"],)) for k, v in doc["roles"].items()}
    columns = path_archive._columns("primary", primary.ROOT, spec, doc["files"])
    current = _geometry(b)
    out = np.zeros(len(b.cuts), np.uint8)
    known = np.zeros(len(b.sid), bool)
    reused = {}
    for name in primary.CATALOGUE:
        if name in primary.observed_counts_issue.ROLES:
            old = _geometry(trajectory_site_deploy_inputs.prior_raw(name))
        else:
            old = primary._geometry(name)
        previous = next(c for c in columns if c.path.name == name).read()[0]
        require(len(old.cut) == len(previous), "different prior chemistry")
        reused[name] = primary._reuse(old, current, previous, out, known)
        del old, previous
    n = len(b.sid)
    span = 65536
    jobs = [pool.submit(primary._counts, current, known, t, min(t + span, n), out) for t in range(0, n, span)]
    for job in jobs:
        job.result()
    require(out.min() > 0 and int(known.sum()) == sum(reused.values()), "missing primary row")
    checked = primary.verify(
        current, out, np.unique(np.r_[np.linspace(0, n - 1, 256, dtype=int), np.diff(b.cut_off).argmax()])
    )
    out.tofile(stage / "count")
    return dict(
        cuts=len(out),
        drawings=n,
        reused=reused,
        verified=checked,
        multiple=int(np.count_nonzero(out > 1)),
        maximum=int(out.max()),
    )


def layout(doc):
    n = doc["owners"]
    cuts, _, nonzero, _ = doc["totals"]
    result = dict(
        alias=("<i4", (cuts,)),
        moments=("u1", (nonzero + 1, 2, 32)),
        features=("<u2", (n, 96, 48)),
        retained=("<i4", (n, 96)),
    )
    if "primary" in doc:
        result["count"] = ("u1", (doc["primary"]["cuts"],))
    return result


def run(pin, stage, scope):
    start = perf_counter()
    proof = binding()
    batch, b, axes = _open(proof)
    print("open", perf_counter() - start, usage.process(), flush=True)
    profile = ROOT / "prefix"
    prior = None
    if pin is not None:
        prior = path_archive._receipt(profile, pin, proof)
        require(prior["axes"] == axes and prior["owners"] == PREFIX, "different profile")
        for column in path_archive._columns("prefix", profile, layout(prior), prior["files"]):
            column.read()
            dest = stage / column.path.name
            disk.clone(column.path, dest)
            dest.chmod(0o644)
    with ThreadPoolExecutor(grant()) as pool:
        start, stop = (0, PREFIX) if prior is None else (PREFIX, N)
        stats = _write(stage, batch, b, start, stop, prior, pool)
        del batch
        print("project", stats, usage.process(), flush=True)
        if prior is not None:
            stats["primary"] = _primary(stage, b, pool)
            print("counts", stats["primary"], usage.process(), flush=True)
    require(proof == binding(), "changed deployment recipe")
    spec = layout(stats)
    files = {}
    for name, (dtype, shape) in spec.items():
        path = stage / name
        require(path.stat().st_size == np.prod(shape) * np.dtype(dtype).itemsize, "short issue")
        files[name] = data.digest(path)
    require(set(files) == {p.name for p in stage.iterdir()}, "unregistered payload")
    doc = dict(binding=proof, axes=axes, **stats, files=files, process=usage.process(), scope=scope.report())
    receipt = stage / "receipt.json"
    receipt.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
    digest = data.digest(receipt)
    for item in stage.iterdir():
        item.chmod(0o444)
    stage.rename(ROOT / ("prefix" if prior is None else "issue"))
    if prior is not None:
        shutil.rmtree(profile)
    print("pin", digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--profile", action="store_true")
    mode.add_argument("--prefix")
    options = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    target = ROOT / ("prefix" if options.profile else "issue")
    require(
        ROOT.resolve() == ROOT.absolute()
        and not target.exists()
        and not target.is_symlink()
        and not (ROOT / "issue").exists(),
        "existing or aliased deployment output",
    )
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as directory:
        stage = Path(directory) / "stage"
        stage.mkdir()
        run(options.prefix, stage, scope)
    print(usage.process(), scope.report(), flush=True)
