"""Candidate-independent metadata shifts from exposed observed scans only."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import yield_reader
from scripts.discovery import event_fit, observed_issue_release, observed_search, path_scan_table
from scripts.discovery import physical_centers_fit as trial
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_carrier_consensus_20261212")
TARGET = ROOT / "centers"
FIT = "718a9594a618c05fa3a1760dd8712f82ce8c6507c1fec29048285209bd56a1bc"
ROLES = ("history", "prospective")
PINS = {role: observed_issue_release.PINS[role][0] for role in ROLES}


def binding():
    return dict(
        schema="casmi.discovery.precursor.centers.v1",
        teacher=FIT,
        model=trial.contract(),
        module=digest(__file__),
        marks={role: getattr(path_scan_table.release, role.upper()) for role in ROLES},
        exposed=PINS,
        inputs={m.__name__: digest(m.__file__) for m in (yield_reader, observed_search, path_scan_table)},
        unit="measured minus theoretical in 1e-5 Da",
        allow_promotion=False,
    )


def by_scan(peaks, count, ticks):
    """Recover the independent observed scan ordinal without relying on ion order."""
    positive = peaks[..., 0] > 0
    row = np.nonzero(positive)[0]
    key = peaks[:, :, 5][positive]
    valid = ticks[positive]
    require(
        peaks.shape[:2] == ticks.shape
        and len(count) == len(peaks)
        and np.isfinite(valid).all()
        and (count >= 0).all()
        and (key == np.floor(key)).all()
        and (key >= 0).all()
        and (key < count[row]).all(),
        "invalid scan identity",
    )
    index = key.astype(np.int64) + np.r_[0, count.cumsum()][row]
    result = np.full(int(count.sum()), np.nan, np.float32)
    result[index] = valid
    require(np.array_equal(result[index], valid), "physical shift changed within scan")
    return result


def project(role, model):
    panel = observed_search.load(role, PINS[role])
    peaks = panel.ions.values
    doc, fields = path_scan_table.columns(role)
    require(
        doc["owners"] == len(panel.ids)
        and doc["values"] == sha(peaks)
        and doc["roster"] == sha(panel.ids)
        and doc["binding"]["ions"] == panel.sha256
        and doc["scans"] == int(panel.observed.sum()),
        "misaligned observation context",
    )
    x = torch.from_numpy(peaks).cuda()
    context = path_scan_table._mount(fields["features"], x.device, None)
    left, right = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    left.record()
    neighbors = yield_reader.cache(x)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        measured = model.observe(x, neighbors, context)
    right.record()
    ticks = measured.metadata.cpu().numpy()
    scan = by_scan(peaks, panel.observed, ticks)
    live = np.isfinite(scan)
    require(live.any(), "no observed centers")
    out = dict(
        axis=doc["roster"],
        peaks=doc["values"],
        owners=len(panel.ids),
        scans=len(scan),
        uncovered=int((~live).sum()),
        missing=int(panel.unsupported.sum()),
        median_mda=float(np.median(scan[live]) / 100),
        gpu_s=left.elapsed_time(right) / 1e3,
    )
    return scan, out


def issue(scope):
    before = binding()
    start = perf_counter()
    event_fit.base.configure()
    model = event_fit.models(trial, FIT)["physical"].measurement
    ready = perf_counter()
    reports = {}
    ROOT.mkdir(exist_ok=True)
    require(not TARGET.exists(), "published center shift already exists")
    with TemporaryDirectory(dir=ROOT) as temp:
        stage = Path(temp)
        for role in ROLES:
            scan, result = project(role, model)
            path = stage / (role + ".npy")
            np.save(path, scan)
            reports[role] = dict(result, sha=digest(path))
            print(role, result, flush=True)
        require(before == binding(), "basis changed")
        doc = dict(
            binding=before,
            reports=reports,
            setup_s=ready - start,
            elapsed_s=perf_counter() - start,
            peak_gib=torch.cuda.max_memory_reserved() / 2**30,
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
        stage.rename(TARGET)
    print(digest(TARGET / "receipt.json"), doc["elapsed_s"], doc["peak_gib"], doc["usage"], doc["scope"])


def load(pin, role, panel):
    root = TARGET / "receipt.json"
    require(role in ROLES and digest(root) == pin, "unrecognized centroid release")
    doc = json.loads(root.read_bytes())
    r = doc["reports"][role]
    path = TARGET / (role + ".npy")
    require(
        doc["binding"] == binding()
        and r["sha"] == digest(path)
        and panel.sha256 == PINS[role]
        and r["axis"] == sha(panel.ids)
        and r["peaks"] == sha(panel.ions.values)
        and r["missing"] == int(panel.unsupported.sum()),
        "changed centroid source",
    )
    v = np.load(path, allow_pickle=False)
    require(
        v.shape == (panel.observed.sum(),)
        and v.dtype == np.float32
        and not np.isinf(v).any()
        and np.isnan(v).sum() == r["uncovered"],
        "misaligned precursor shifts",
    )
    return v


if __name__ == "__main__":
    with torch.inference_mode(), usage.Scope() as scope:
        issue(scope)
