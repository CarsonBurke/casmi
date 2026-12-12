"""Protect the complete pre-draw frame from new suffix-family training contacts.

For an already embargoed supplemental pool only, include all source scans
missing from the open physical prefix, independent of the actual assignment.
"""

import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numba as nb
import numpy as np
import polars as pl

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import external_prior_copy as ext
from scripts.discovery import prospective_audit as audit
from scripts.discovery import prospective_capacity as capacity
from scripts.discovery import prospective_custody as custody
from scripts.discovery import prospective_export as issuer
from scripts.discovery import prospective_families as families
from scripts.discovery.prospective_frame import require, sha

SOURCE = "b8075d1e65ceb66ee84b2a4d67e18b20be583c6dfb07fb472f860bf02d73efe8"
OUTPUT = capacity.ROOT / "supplemental"


def suffix():
    source = json.loads(custody.bound(ext.ROOT / "receipt.json", SOURCE))
    require(source["inputs"] == ext.manifest(), "changed copy rules")
    group, fit, _ = ext.load_family()
    deny = np.load(BytesIO(custody.bound(ext.ROOT / "veto.npy", source["veto"])), allow_pickle=False)
    require(deny.shape == fit.shape and deny.dtype == bool, "wrong suffix veto")
    eligible = ~deny & ~fit
    require(
        (group[eligible] >= 0).all() and not np.isin(group[eligible], group[~eligible]).any(),
        "unclosed cohort",
    )
    clean = ext.family.clean(ext.base.roster())["mol_id"].to_numpy().astype(np.int64) - custody.N
    require(metrics(group, clean, eligible) == source["counts"]["strict"], "inconsistent cohort")
    return group, clean, eligible


def metrics(group, clean, eligible):
    ids = clean[eligible[clean]]
    return dict(owners=len(np.unique(ids)), scans=len(ids), families=len(np.unique(group[ids])))


def contacts(q, scan, pmz, mode):
    library = ext.physical._arrays(ext.base.LIB, ext.physical.PHYSICAL)
    starts = library.peak_off[scan]
    sizes = library.peak_off[scan + 1] - starts
    off = np.r_[0, sizes.cumsum(dtype=np.int64)]
    take = audit._indices(starts, sizes)
    k = len(scan)
    nmz = np.concatenate([library.mz[take], q.mz])
    weight = np.concatenate([library.intensity[take], q.intensity])
    bounds = np.r_[off[:-1], off[-1] + q.off]
    all_pmz = np.r_[pmz, q.pmz]
    owners = np.arange(len(all_pmz)) >= k
    require(ext._checked(bounds, nmz, weight), "invalid peak list")
    hits = np.zeros(k, np.uint8)
    work = 0
    for sign, deltas in [(1, ext.ref.COPY_ADDUCT_DELTAS_POS), (-1, ext.ref.COPY_ADDUCT_DELTAS_NEG)]:
        members = np.flatnonzero(mode == sign)
        possible = np.flatnonzero((q.mode == sign) | (q.mode == 0)) + k
        ids = possible[np.argsort(all_pmz[possible])]
        shifts = np.r_[0.0, deltas, -deltas]
        hits[members], checked = ext._screen(
            members, ids, all_pmz[ids], shifts, all_pmz, owners, bounds, nmz, weight
        )
        work += int(checked.sum())
    return hits, work


def frame():
    raw, _ = custody.frame()
    status = issuer.roles()
    ids = raw[status["acquisition_index"]]
    old = pl.read_parquet(custody.META, columns=["spec_id"])["spec_id"].to_numpy()
    missing = ids[~np.isin(ids, old)]
    require(len(missing) > 0 and len(ids) == 223681, "wrong frame")
    raw = pl.from_arrow(issuer.acquire(missing))
    meta = pl.DataFrame(
        {
            "group": np.arange(len(raw)),
            "scan": pl.Series([None] * len(missing), dtype=pl.UInt32),
            "n_peaks": pl.Series([None] * len(missing), dtype=pl.UInt32),
        }
    )
    return audit.query_peaks(meta, raw), np.unique(status["owner"])


def formula_conflict(formula, original, split):
    neutral = formula.str.replace(r"[+-]\d*$", "")
    require(not neutral.null_count() and (original < split).all(), "incomplete formula table")
    code = neutral.cast(pl.Categorical).to_physical().to_numpy()
    return np.isin(code[split:], code[original])


def publish(scope):
    require(not OUTPUT.exists(), "supplemental veto exists")
    group, clean, eligible = suffix()
    q, original = frame()
    library = pl.read_parquet(families.LIB, columns=["mol_id", "formula"]).sort("mol_id")
    require(np.array_equal(library["mol_id"].to_numpy(), np.arange(len(library))), "changed formula table")
    same = formula_conflict(library["formula"], original, custody.N)
    extra = (
        pl.scan_parquet(ext.base.LIB / "meta.parquet")
        .with_row_index("scan")
        .filter(pl.col("mol_id").is_in(pl.Series(np.flatnonzero(eligible) + custody.N).implode()))
        .select("scan", "mol_id", "precursor_mz", "mode")
        .collect()
    )
    target = extra["mol_id"].to_numpy().astype(np.int64) - custody.N
    scan = extra["scan"].to_numpy()
    require((scan >= ext.base.ROW).all() and eligible[target].all(), "non-suffix query")
    print("Support", len(q.pmz), len(scan), metrics(group, clean, eligible), usage.process(), flush=True)
    hits, pairs = contacts(q, scan, extra["precursor_mz"].to_numpy(), ext.match.modes(extra["mode"]))
    hit = np.zeros_like(eligible)
    hit[target[hits != 0]] = True
    collision = families.touches(group, hit)
    overlapping = families.touches(group, same)
    combined = eligible & ~(overlapping | collision)
    counts = {
        k: metrics(group, clean, v)
        for k, v in dict(
            before=eligible, copy=eligible & ~collision, formula=eligible & ~overlapping, after=combined
        ).items()
    }
    require(not combined[hit | same].any(), "unclosed contact")
    with TemporaryDirectory(dir=capacity.ROOT) as d:
        stage = Path(d) / "out"
        stage.mkdir()
        np.save(stage / "veto.npy", ~combined, allow_pickle=False)
        receipt = dict(
            schema="casmi.supplemental.scope.v1",
            producer=sha(__file__),
            upstream=SOURCE,
            frame=issuer.ROLES,
            raw_groups=len(original),
            unstored_scans=len(q.pmz),
            checked_rows=len(scan),
            pairs=pairs,
            counts=counts,
            veto=sha(stage / "veto.npy"),
            allow_promotion=False,
            allow_evaluation=False,
            process=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        stage.rename(OUTPUT)
    print(counts, pairs, sha(OUTPUT / "receipt.json"), receipt["veto"])


if __name__ == "__main__":
    nb.set_num_threads(min(grant(), nb.config.NUMBA_NUM_THREADS))
    with usage.Scope() as scope:
        publish(scope)
    print(usage.process(), scope.report())
