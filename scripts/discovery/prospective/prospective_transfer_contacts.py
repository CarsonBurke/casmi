"""Guard a separate transfer experiment against rare excluded raw inputs and alternate Murcko cores."""

from __future__ import annotations

import hashlib
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import numba as nb
import numpy as np
import polars as pl

from casmi import usage
from casmi.cache import CACHE, cached_values
from casmi.compile_cache import grant
from scripts.discovery import external_prior_scaffolds as scaffolds
from scripts.discovery import prospective_supplemental as supplement
from scripts.discovery import prospective_transfer_guard as direct
from scripts.discovery.prospective_frame import require, sha

SOURCE = "77a1160ae058092444d8c8da3537ba0cf941326951ec0b901b3f2dcd3f0556d1"
OUT = direct.OUTPUT / "combined"
RAW = direct.OUTPUT / "private"
EXT = supplement.ext
N = supplement.custody.N


def physical_names(owners, target):
    catalogue = direct.inventory.catalogue
    frame, skeleton, _ = direct.inventory.identity(dict(parent=owners))
    grid = catalogue._read("skel")
    rows = direct.masked_policy.skeleton_candidates(grid, np.unique(skeleton))
    keys, _, _ = catalogue._keys(rows)
    rows = rows[np.isin(keys, frame["key"].to_numpy().astype("S14")) | (keys == b"")]
    bits = np.load(catalogue.ISO / "fp.npy", mmap_mode="r", allow_pickle=False)
    require(
        hashlib.sha256(rows.tobytes() + bits[rows].tobytes()).hexdigest() == target,
        "changed alternative drawing addresses",
    )
    starts, heap = catalogue._read("smiles_off"), catalogue._read("smiles_heap")
    return pl.Series("smiles", [heap[starts[i] : starts[i + 1]].tobytes().decode() for i in rows]).unique()


def cores(names, alternate):
    base = EXT.base
    known = base.scaffolds(names)
    actual = known.filter(names.is_in(alternate.implode()))
    missing = alternate.filter(~alternate.is_in(names.implode()))
    covered = base.scaffolds(pl.concat([names.head(N), missing])).slice(N)
    unresolved = missing.filter(covered.is_null())
    valid = covered.drop_nulls()
    start = process_time()
    print(
        "Alternate core profile", len(alternate), len(missing), len(unresolved), usage.process(), flush=True
    )
    new = []
    for batch in (unresolved[::32], unresolved.gather(np.flatnonzero(np.arange(len(unresolved)) % 32))):
        if not len(batch):
            continue
        extra = cached_values(
            CACHE / "murcko_scaffolds_stereo_free",
            batch.to_list(),
            scaffolds.murcko,
            {"scaffold": pl.String},
            workers=grant(),
            chunk=128,
        )
        new.append(extra["scaffold"])
        print("Core band", len(batch), process_time() - start, flush=True)
    all_views = pl.concat([actual, valid, *new])
    require(not all_views.null_count() and not known.null_count(), "unresolved alternate core")
    nonempty = all_views.filter(all_views != "").unique()
    return known.slice(N).is_in(nonempty.implode()).to_numpy(), dict(
        alternatives=len(alternate),
        outside_library=len(missing),
        new_cores=len(unresolved),
        distinct_cores=len(nonempty),
    )


def ingredients():
    return dict(
        frame=supplement.custody.FRAME_SHA,
        roles=supplement.issuer.ROLES,
        metadata=supplement.custody.PINS[supplement.custody.META],
        code={
            m.__name__: sha(m.__file__)
            for m in (
                supplement,
                supplement.audit,
                supplement.audit.corpus,
                supplement.custody,
                supplement.issuer,
            )
        },
    )


def omitted():
    source = ingredients()
    if not RAW.exists():
        q, _ = supplement.frame()
        require(len(q.pmz) == 55033, "changed unstored source count")
        with TemporaryDirectory(dir=direct.OUTPUT) as d:
            p = Path(d) / "private"
            p.mkdir(mode=0o700)
            np.savez(p / "missing.npz", pmz=q.pmz, mode=q.mode, off=q.off, mz=q.mz, intensity=q.intensity)
            doc = dict(inputs=source, checksum=sha(p / "missing.npz"), release=False)
            (p / "custody.json").write_text(json.dumps(doc, indent=2) + "\n")
            p.rename(RAW)
        return q
    doc = json.loads((RAW / "custody.json").read_text())
    require(doc["inputs"] == source and doc["release"] is False, "different omitted sources")
    with np.load(
        BytesIO(supplement.custody.bound(RAW / "missing.npz", doc["checksum"])), allow_pickle=False
    ) as raw:
        return supplement.audit.Peaks(group=np.arange(55033), **dict(raw))


def overlap(q, scans, pmz, mode):
    library = EXT.physical._arrays(EXT.base.LIB, EXT.physical.PHYSICAL)
    starts = library.peak_off[scans]
    sizes = library.peak_off[scans + 1] - starts
    offsets = np.r_[0, sizes.cumsum(dtype=np.int64)]
    take = supplement.audit._indices(starts, sizes)
    mz = np.r_[library.mz[take], q.mz]
    weights = np.r_[library.intensity[take], q.intensity]
    off = np.r_[offsets[:-1], offsets[-1] + q.off]
    mass = np.r_[pmz, q.pmz]
    side = np.arange(len(mass)) >= len(scans)
    require(
        EXT._checked(off, mz, weights) and np.isfinite(mass).all() and np.isin(mode, [-1, 1]).all(),
        "bad physical spectrum",
    )
    veto = np.zeros(len(scans), np.uint8)
    bands = []
    for sign, shifts in ((1, EXT.ref.COPY_ADDUCT_DELTAS_POS), (-1, EXT.ref.COPY_ADDUCT_DELTAS_NEG)):
        candidates = np.flatnonzero(mode == sign)
        neighbors = np.flatnonzero((q.mode == sign) | (q.mode == 0)) + len(scans)
        ids = neighbors[np.argsort(mass[neighbors])]
        args = (ids, mass[ids], np.r_[0.0, shifts, -shifts], mass, side, off, mz, weights)
        EXT._screen(candidates[:0], *args)
        profile = np.arange(len(candidates)) % 32 == 0
        for band in (profile, ~profile):
            rows = candidates[band]
            t = process_time()
            veto[rows], counts = EXT._screen(rows, *args)
            bands.append(dict(scans=len(rows), checked=int(counts.sum()), cpu_s=process_time() - t))
            print("Raw band", bands[-1], flush=True)
    return veto != 0, bands


def prepare():
    group = direct.incoming()
    doc = json.loads(supplement.custody.bound(direct.ROOT / "receipt.json", SOURCE))
    require(doc["inputs"] == direct.provenance(), "changed direct veto")
    prior = np.load(
        BytesIO(supplement.custody.bound(direct.ROOT / "veto.npy", doc["veto"])), allow_pickle=False
    )
    require(prior.dtype == bool and prior.shape == group.shape and prior[group < 0].all(), "bad direct axis")
    source = supplement.issuer.roles()
    views = physical_names(np.unique(source["owner"]), doc["alternates"]["pin"])
    known, summary = cores(EXT.base.owners()["smiles"], views)
    deny = direct.close_direct(group, prior | known, np.empty(0, np.int64))
    print("Suppressed by alternate cores", int((deny & ~prior).sum()), usage.process(), flush=True)
    return group, deny, summary


def sources():
    return dict(
        upstream=SOURCE,
        producer=sha(__file__),
        early=direct.provenance(),
        guard=EXT.manifest(),
        inputs=ingredients(),
        scaffolds=sha(scaffolds.__file__),
        role="transfer_custody_only",
        needs_physical_veto=True,
        allow_evaluation=False,
        allow_promotion=False,
        allow_training=False,
    )


def publish(scope):
    require(not OUT.exists(), "combined guard already exists")
    proof = sources()
    group, base, stats = prepare()
    q = omitted()
    rows = (
        pl.scan_parquet(EXT.base.LIB / "meta.parquet")
        .with_row_index("scan")
        .filter(pl.col("mol_id").is_in(pl.Series(np.flatnonzero(~base) + N).implode()))
        .select("scan", "mol_id", "precursor_mz", "mode")
        .collect()
    )
    owner = rows["mol_id"].to_numpy().astype(np.int64) - N
    scans = rows["scan"].to_numpy()
    require((scans >= EXT.base.ROW).all() and not base[owner].any(), "crossed suffix boundary")
    print("Raw projection", len(scans), len(q.pmz), usage.process(), flush=True)
    contact, work = overlap(q, scans, rows["precursor_mz"].to_numpy(), EXT.match.modes(rows["mode"]))
    deny = direct.close_direct(group, base, owner[contact])
    allowed = EXT.base.roster()["mol_id"].to_numpy().astype(np.int64) - N
    keep = allowed[~deny[allowed]]
    require(deny[base].all() and deny[owner[contact]].all() and proof == sources(), "defective closure")
    counts = dict(
        owners=len(np.unique(keep)),
        scans=len(keep),
        suffix_denied=int(deny.sum()),
        contacted_groups=len(np.unique(group[owner[contact]])),
        direct_hits=int(contact.sum()),
    )
    with TemporaryDirectory(dir=direct.OUTPUT) as d:
        p = Path(d) / "combined"
        p.mkdir()
        np.save(p / "veto.npy", deny, allow_pickle=False)
        doc = dict(
            schema="casmi.transfer.combined.v1",
            inputs=proof,
            counts=counts,
            veto=sha(p / "veto.npy"),
            raw=sha(RAW / "custody.json"),
            cores=stats,
            work=work,
            process=usage.process(),
            scope=scope.report(),
        )
        (p / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        p.rename(OUT)
    print(counts, stats, sha(OUT / "receipt.json"), doc["veto"])


if __name__ == "__main__":
    nb.set_num_threads(min(grant(), nb.config.NUMBA_NUM_THREADS))
    with usage.Scope() as scope:
        publish(scope)
    print(usage.process(), scope.report())
