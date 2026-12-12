"""Lock omitted-evidence contrasts for both already exposed raw menus before grading."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import numpy as np

from casmi import usage
from scripts.discovery import observed_tail_components as components
from scripts.discovery import prospective_contrast as selector
from scripts.discovery import prospective_precision as precision
from scripts.discovery import prospective_probes as price
from scripts.discovery import prospective_probes_density as density
from scripts.discovery.prospective_frame import require, sha

ROOT = density.ROOT / "verified"
HISTORY = "2d8af58e8d2d0cc618b33ba554cff4d241382a454ebfb2b44ecf708103964497"
source = density.source
sha_array = density.sha_array
ARMS = price.ARMS
OPPORTUNITIES = {
    "history": "901019ba1ced7731236cc0630612589e9c6ef4fe2a28d4f00348798b9e0cc0a4",
    "prospective": "cfcdd92e47b8aec916c9078e0a496567ecc1b908cf3784e5860fc73a2256434e",
}


def provenance():
    return dict(
        **density.BOUND,
        role="paired held-score intervention on two development projections",
        issuer=sha(__file__),
        previous_history=HISTORY,
        baseline=source.BASELINE,
        fit=source.FIT,
        density=density.provenance(),
        opportunities=OPPORTUNITIES,
        code={
            m.__name__: sha(m.__file__)
            for m in (
                price,
                selector,
                components,
                components.raw,
                components.raw.prior,
                precision,
                precision.windows,
                precision.ledger.audit,
            )
        },
        arms=ARMS,
        budget=price.WIDTH,
        movement=float(price.SCALE),
    )


def anchor(role, raw):
    run = source.event.trial(source.RUN)
    refs, doc = source.direct.load(run, source.FIT, source.BASELINE)
    report = doc["reports"][role]
    require(
        sha_array(raw.owners) == report["owners"]
        and sha_array(raw.sid[raw.index]) == report["rows"]["products"],
        "changed source menu",
    )
    k = source.event.arms(run).index("independent")
    correction = refs[role]["products"][k]
    result = raw.scores + correction
    require(np.isfinite(result).all() and np.all(result[raw.index == 0] == 0), "bad anchor")
    return result


def head_events(v, two):
    head = np.zeros((*v.source.index.shape, 2, 12), np.uint8)
    valid = np.zeros(head.shape[:2], np.uint8)
    for k, (off, hits) in enumerate(((v.hit_off, v.hits), (two.off, two.hits))):
        density.incidence._pack(
            head, valid, v.index, np.arange(len(v.index)), v.position, v.owner, off, hits, k
        )
    require(np.array_equal(valid > 0, v.source.index > 0), "crossed prefix")
    return precision.ledger.audit.marks(head).reshape(128, len(head), 96).transpose(1, 0, 2)


def measure(inc, v, axis, owner):
    bridge = inc.bridge
    n = len(owner)
    support = np.zeros((n, 128, 2, 12), np.uint8)
    fine = np.zeros((2, 3, *support.shape), np.uint8)
    valid = np.zeros((n, 128), np.uint8)
    counts = []
    for k, (off, hits) in enumerate(((bridge.hit_off, bridge.hits), (inc.two.off, inc.two.hits))):
        density.incidence._pack(support, valid, axis.index, axis.origin, v.position, axis.page, off, hits, k)
        counts.append(
            precision.record(
                fine, k, axis.index, axis.page, axis.origin, v.position, axis.measured, off, hits
            ).tolist()
        )
    require(
        np.array_equal(valid != 0, v.source.index[owner] > 0)
        and not np.any(fine[1] & ~fine[0])
        and not np.any(fine[0] & ~support),
        "invalid projection",
    )
    return fine, density.counts(support), dict(claims=counts)


def assess(role, v, two, inc, t, batch, baseline):
    start = process_time()
    components_ = components.build(role, v, two, inc, x=t, batch=batch, owners=v.source.owners)
    ids = v.source.index
    heads = head_events(v, two)
    require(np.array_equal((components_.core & 1) > 0, heads != 0), "different broad component inventory")
    print("Repeat controls", len(components_.mark), usage.process(), flush=True)
    axis, edge, owner = density.projection(v, inc, t, batch)
    eligible, positive, negative = density.load(role, OPPORTUNITIES[role], v, axis)
    fine, broad, report = measure(inc, v, axis, owner)
    pmz = axis.measured[:, :, 2].astype(np.float64)
    mz = axis.measured[:, :, 0].astype(np.float64)
    margin = np.maximum(precision.bridge.MIN_DA, precision.bridge.RELATIVE * pmz) - (
        5e-6 * mz + precision.bridge.UNIT * 0.5 + precision.windows.SHIFT
    )
    eligible_only = axis.measured[eligible]
    ids_all = axis.occurrences
    scans = np.searchsorted(t.peaks[1:], ids_all, side="right")
    declared = (ids_all >= 0) & density.shadow.eligible(
        batch.mz[ids_all], batch.precursor_mz[scans], precision.windows.SHIFT
    )
    require(
        (margin[eligible] > 0).all() and np.array_equal(declared, eligible), "out-of-coverage active mark"
    )
    report.update(limit=precision.complete(eligible_only[None]), excluded_violations=int((margin <= 0).sum()))
    hi = np.maximum(np.maximum(positive, negative), broad)
    lo = np.minimum(np.minimum(positive, negative), broad)
    balanced = (lo > 0) & (hi - lo <= np.maximum(1, hi // 10))
    report.update(
        eligible=int(eligible.sum()),
        matched=int(np.sum(balanced & eligible)),
        components=int(components_.eligible.sum()),
        setup_cpu_s=process_time() - start,
    )
    print("Support", report, usage.process(), flush=True)
    result = np.zeros((len(ARMS), *ids.shape), np.float64)
    classes = np.full(ids.shape, -1, np.int32)
    for q, rows in enumerate(ids > 0):
        if not rows.any():
            continue
        s = slice(edge[q], edge[q + 1])
        valid = eligible[s].ravel()
        slot = axis.occurrences[s].ravel()[valid]
        balance = balanced[s].ravel()[valid]
        repeat = (t.flags[slot] & density.tail.REPEAT) > 0
        support = np.stack(
            [
                np.stack([precision.ledger.audit.marks(side[s])[rows][:, valid] for side in marks])
                for marks in fine
            ]
        )
        c = slice(components_.axis[q], components_.axis[q + 1])
        valid = components_.eligible[c]
        probes = components_.mark[c][valid]
        active = components_.active[c][valid][:, rows]
        anchored = components_.anchored[c][valid][:, rows]
        z, labels = price.contrasts(
            v.source.groups[q, rows],
            baseline[q, rows],
            heads[q, rows],
            slot,
            support,
            balance,
            repeat,
            probes,
            active,
            anchored,
        )
        result[:, q, rows] = z
        classes[q, rows] = labels
        if q in (0, 63):
            print("Scored", q + 1, process_time() - start, usage.process(), flush=True)
    require(
        np.array_equal(classes >= 0, ids > 0)
        and not np.any(result[:, ids == 0])
        and np.isfinite(result).all(),
        "incomplete price controls",
    )
    report.update(
        elapsed_cpu_s=process_time() - start,
        changed=np.count_nonzero(result, axis=(1, 2)).tolist(),
        max_movement=np.max(np.abs(result), axis=(1, 2)).tolist(),
    )
    return result, classes, report


def run(scope, role):
    ROOT.mkdir(exist_ok=True)
    out = ROOT / role
    require(role in OPPORTUNITIES and not out.exists(), "unauthorized or repeated read")
    proof = provenance()
    v, two, inc, t, batch = density.roots(role)
    baseline = anchor(role, v.source)
    result, labels, report = assess(role, v, two, inc, t, batch, baseline)
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp) / role
        folder.mkdir()
        path = folder / "contrasts.npz"
        if role == "history":
            old = density.ROOT / role
            path = old / "contrasts.npz"
            require(sha(old / "receipt.json") == HISTORY, "wrong original issuer")
            prior = json.loads((old / "receipt.json").read_bytes())
            require(
                sha(old / "writer.txt") == prior["binding"]["issuer"] and sha(path) == prior["data"],
                "changed historical lock",
            )
            with np.load(path, allow_pickle=False) as bank:
                require(
                    all(
                        sha_array(bank[key]) == sha_array(val)
                        for key, val in (("baseline", baseline), ("classes", labels), ("correction", result))
                    ),
                    "change in a precommitted intervention",
                )
        else:
            np.savez(path, correction=result, classes=labels, baseline=baseline)
        doc = dict(
            binding=proof,
            role=role,
            data=sha(path),
            report=report,
            owners=sha_array(v.source.owners),
            sid=sha_array(v.source.sid[v.source.index]),
            groups=sha_array(v.source.groups),
            process=usage.process(),
            scope=scope.report(),
        )
        (folder / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        require(proof == provenance() and not out.exists() and not out.is_symlink(), "changed projection")
        folder.rename(out)
    print(role, sha(out / "receipt.json"), doc["process"], doc["scope"])


def read(pins, role):
    require(set(pins) == set(OPPORTUNITIES) and role in pins, "both authorized releases required")
    proof = json.loads(json.dumps(provenance()))
    release = None
    for label, pin in pins.items():
        root = ROOT / label
        path = root / "receipt.json"
        require(sha(path) == pin and not path.is_symlink(), "unsigned raw control")
        doc = json.loads(path.read_bytes())
        source = (density.ROOT / label if label == "history" else root) / "contrasts.npz"
        require(
            doc["binding"] == proof
            and doc["role"] == label
            and not source.is_symlink()
            and sha(source) == doc["data"],
            "different intervention",
        )
        if role == label:
            with np.load(source, allow_pickle=False) as a:
                release = (a["baseline"], a["correction"], a["classes"], doc)
    return release


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=OPPORTUNITIES)
    args = parser.parse_args()
    with usage.Scope() as scope:
        run(scope, args.role)
