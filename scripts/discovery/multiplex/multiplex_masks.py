"""Close the transfer-only roster under all physical acquisition contacts."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import numba as nb
import numpy as np
import polars as pl

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import external_prior as base
from scripts.discovery import external_prior_copy as guard
from scripts.discovery import multiplex_measurements as source
from scripts.discovery import multiplex_screen as bitmap
from scripts.discovery.prospective_frame import require, sha

ROOT = source.custody.ROOT / "eligible"
PIN = "ef1c88322402cfef06b8ff9da6d33aa1083c335186ef9666c05a56a6348771ea"


def policy():
    return dict(
        role="isolated_multiplex_diagnostic",
        eligible_source=PIN,
        upstream=source.manifest(),
        producer=sha(__file__),
        bitmap=sha(bitmap.__file__),
        contact=guard.manifest(),
        allow_protected_comparison=False,
        allow_promotion=False,
        allow_inference=False,
    )


def physical():
    root = source.ROOT
    doc = json.loads(source.file(root / "receipt.json", PIN).read_text())
    require(doc["scope"] == source.manifest(), "changed source conditions")
    rows = pl.read_parquet(source.file(root / "positions.parquet", doc["rows"]))
    meta = pl.read_parquet(
        source.file(base.LIB / "meta.parquet", base.PINS[base.LIB / "meta.parquet"]),
        columns=["mol_id", "precursor_mz", "mode", "n_peaks"],
    )
    pmz = meta["precursor_mz"].to_numpy()
    mode = guard.match.modes(meta["mode"])
    scans = rows["scan"].to_numpy()
    ordered = rows["event"].to_numpy()
    event = np.zeros(base.N, np.uint32)
    event[scans] = ordered
    chosen, index = np.unique(ordered, return_index=True)
    component = rows["group"].to_numpy()[index]
    require(
        np.array_equal(event[chosen], chosen)
        and len(np.unique(scans)) == len(scans)
        and np.array_equal(meta["mol_id"].to_numpy()[scans], rows["mol_id"].to_numpy())
        and np.array_equal(component[np.searchsorted(chosen, ordered)], rows["group"].to_numpy())
        and chosen.min() >= base.ROW
        and chosen.max() < base.N
        and len(chosen) == doc["inventory"]["screen"],
        "inconsistent role or event",
    )
    data = guard.physical._arrays(base.LIB, guard.physical.PHYSICAL)
    peaks = data.peak_off, data.mz, data.intensity
    require(
        len(pmz) == base.N
        and len(data.peak_off) == base.N + 1
        and data.peak_off[0] == 0
        and data.peak_off[-1] == len(data.mz) == len(data.intensity)
        and np.array_equal(np.diff(data.peak_off), meta["n_peaks"].to_numpy())
        and np.isfinite(pmz).all()
        and (pmz > 0).all()
        and guard._checked(*peaks),
        "unsupported public measurements",
    )
    return rows, chosen, component, pmz, mode, event, peaks


def clean(rows, group, hits):
    denied = np.unique(group[hits != 0])
    chosen = rows.filter(pl.col("verified"), ~pl.col("group").is_in(pl.Series(denied).implode()))
    require(
        chosen.height > 0 and not np.isin(chosen["group"].to_numpy(), denied).any(), "copy-emitting component"
    )
    return chosen


def publish(scope):
    require(not ROOT.exists(), "physical roster already issued")
    proof = policy()
    rows, chosen, group, pmz, mode, event, peaks = physical()
    hits, work = bitmap.screen(chosen, pmz, mode, event, peaks)
    start = process_time()
    test = np.arange(0, len(chosen), 64)
    sample = np.zeros(len(pmz), bool)
    sample[chosen[test]] = True
    reference, _ = guard.screen(sample, pmz, mode, event, peaks)
    require(np.array_equal(reference[chosen[test]], hits[test]), "bitmap changed copy veto")
    parity = dict(rows=len(test), cpu_s=process_time() - start)
    keep = clean(rows, group, hits)
    report = keep.group_by("event").agg(n=pl.len(), component=pl.col("group").first())
    stats = dict(
        candidates=len(chosen),
        contacts=int((hits != 0).sum()),
        contact_groups=len(np.unique(group[hits != 0])),
        first=np.bincount(hits[hits != 0], minlength=9).tolist(),
        assignments=len(keep),
        events=len(report),
        multiple=int((report["n"] > 1).sum()),
        owners=keep["mol_id"].n_unique(),
        components=keep["group"].n_unique(),
        median=float(report.group_by("component").len()["len"].median()),
    )
    with TemporaryDirectory(dir=ROOT.parent) as d:
        p = Path(d) / "output"
        p.mkdir()
        keep.write_parquet(p / "positions.parquet")
        require(policy() == proof, "screen changed")
        doc = dict(
            scope=proof,
            rows=sha(p / "positions.parquet"),
            counts=stats,
            profile=work,
            exact=parity,
            process=usage.process(),
            cost=scope.report(),
        )
        (p / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        p.rename(ROOT)
    print(sha(ROOT / "receipt.json"), stats, usage.process(), flush=True)


if __name__ == "__main__":
    nb.set_num_threads(min(grant(), nb.config.NUMBA_NUM_THREADS))
    with usage.Scope() as scope:
        publish(scope)
    print(scope.report())
