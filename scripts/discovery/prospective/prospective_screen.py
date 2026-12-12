"""Post-draw sensitivity masks for physical-copy exposure. No internal score or response reads."""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from casmi import usage
from scripts.discovery import panel_inner_folds, panel_spectra, prospective
from scripts.discovery import prospective_audit as audit
from scripts.discovery import prospective_custody as custody
from scripts.discovery import prospective_frame as frame
from scripts.discovery import prospective_judge as judge
from scripts.discovery.prospective_frame import require, sha

AUDIT = "0b7e12e5b36d558a63663fbd50b9a87af4f95de302174c5d330bf9c2ff973152"
OUTPUT = frame.ROOT / "screen.json"


def _trace(query, active, ref, role, names):
    for i in np.flatnonzero(active.any(axis=0)):
        mz = query.mz[query.off[i] : query.off[i + 1]]
        for j in np.flatnonzero(np.abs(ref.pmz - query.pmz[i]) <= audit.SUBSET_PREC_TOL):
            if ref.mode[j] * query.mode[i] < 0:
                continue
            other = ref.mz[ref.off[j] : ref.off[j + 1]]
            if min(len(mz), len(other)) < audit.PROCESSED_MIN_PEAKS:
                continue
            if audit.subset_copy(mz, other) or audit.subset_copy(other, mz):
                yield dict(
                    role=int(role[j]),
                    query=int(query.group[i]),
                    source=names[query.group[i]],
                    query_peaks=len(mz),
                    ref_peaks=len(other),
                    precursor_change_da=abs(float(ref.pmz[j] - query.pmz[i])),
                )


def traces(query, names):
    a = panel_inner_folds.Allocation()
    order = np.argsort(query.pmz)
    for block in panel_spectra.TrainingSpectra():
        pos = a.pairs[:, 0].searchsorted(block.scan)
        require(np.array_equal(a.pairs[pos, 0], block.scan), "missing training scan")
        role = (a.scan_fold[pos] == 0).astype(np.int8)
        mode = np.array([1 if k.endswith("+") else -1 for k in block._vocab], np.int8)[block.adduct_id]
        ref = audit.Peaks(
            np.full(len(block), -1, np.int64),
            block.precursor_mz.astype(np.float64),
            mode,
            block.peak_off,
            block.mz,
            block.intensity,
        )
        active = np.zeros((2, len(query.pmz), 3), bool)
        audit.contacts(query, ref, role, active, order)
        require(not (active[:, :, 0].any() or active[:, :, 2].any()), "unexpected exact or short contact")
        if active.any():
            yield from _trace(query, active[:, :, 1], ref, role, names)


def assemble(rows, n, published):
    flags = np.zeros((n, 2), bool)
    for hit in rows:
        require(0 <= hit["query"] < n and hit["role"] in (0, 1), "bad trace")
        flags[hit["query"], hit["role"]] = True
    require(flags.sum(axis=0).tolist() == published, "coverage mismatch")
    return flags


def run(scope):
    require(not OUTPUT.exists(), "existing screen")
    doc = json.loads(custody.bound(audit.OUTPUT, AUDIT))
    require(doc["producer"] == sha(audit.__file__), "stale contact algorithm")
    raw = pl.read_parquet(prospective.load(judge.PIN))
    ids = raw["molecule_id"].unique(maintain_order=True).to_numpy()
    owners = judge.attach(ids, judge.PIN)
    _, scans = judge.private(judge.PIN)
    query = audit.query_peaks(audit.metadata(scans, owners), raw)
    rows = list(traces(query, owners["source"].to_list()))
    published = doc["summary"]["all"]["owners"]
    flags = assemble(rows, len(ids), [published["fit_processed"], published["development_processed"]])
    historic = audit.historical(owners)["v13_any_in_family"]
    require(int(historic.sum()) == published["v13_any_in_family"], "changed historical roster")
    report = dict(
        schema="casmi.raw.screen.v1",
        producer=sha(__file__),
        receipt=judge.PIN,
        audit=AUDIT,
        owners=ids.tolist(),
        contacts=rows,
        fit=flags[:, 0].tolist(),
        development=flags[:, 1].tolist(),
        historical_v13_family=historic.tolist(),
        process=usage.process(),
        scope=scope.report(),
        allow_promotion=False,
    )
    with OUTPUT.open("x") as file:
        file.write(json.dumps(report, allow_nan=False, sort_keys=True) + "\n")
    print(
        "Mask",
        sha(OUTPUT),
        "train",
        int(flags.any(axis=1).sum()),
        "historical union",
        int((flags.any(axis=1) | historic).sum()),
        "pairs",
        len(rows),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
    print(usage.process(), scope.report())
