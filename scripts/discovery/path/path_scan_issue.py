"""Attach measurements to 96 path events, never touching offers or answers.

Keep every occurrence on the original acquisition axis. FIT lacks an issued
occurrence map, so publish its three offsets with the new measurements. All
other maps are already authenticated in the observation archive. A single
traversal of approved measured blocks serves both disjoint TRAIN roles.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import scan_context as context
from scripts.discovery import (
    observed_ion_tail as tail,
)
from scripts.discovery import (
    observed_ion_tail_issue as archive,
)
from scripts.discovery import (
    observed_ion_tail_release,
    observed_issue_release,
    panel_spectra,
    rel_ions,
    rel_ions_encode,
    scan_rows,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_path_scan_20261212")
TRAIN = ("fit", "receiver")
RAW = ("history", "prospective")
SUPPLIED = (*TRAIN, "historical")
LIVE = "094fc5bb85e2c5982a03e7362e9c5334aaf78f43c5f3cf55dce86e406c746eac"


def binding(role):
    require(role in (*TRAIN, *RAW), "unknown development role")
    ions = getattr(rel_ions, role.upper()) if role in TRAIN else observed_issue_release.PINS[role][0]
    return dict(
        schema="casmi.discovery.path-scan.v1",
        role=role,
        ions=ions,
        measured=panel_spectra.RECEIPT_SHA if role in TRAIN else ions,
        historical=LIVE if role == "history" else None,
        occurrences=observed_ion_tail_release.PIN if role != "fit" else None,
        fields=list(context.FIELDS),
        storage="little-endian bfloat16",
        issuer=data.digest(__file__),
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (context, tail, rel_ions, rel_ions_encode, panel_spectra, scan_rows, archive)
        },
        allow_promotion=False,
    )


def _project(batch, scans, source, existing, pool):
    """Verify a full physical-to-retained round trip before projection."""
    scans = np.asarray(scans, np.int32)
    peaks = np.asarray(batch.peak_off, np.int32)
    if existing is None:
        retained, total, _, _ = tail._locate(
            scans,
            peaks,
            batch.precursor_mz.astype(np.float64, copy=False),
            batch.mz.astype(np.float64, copy=False),
            batch.intensity,
            source,
        )
    else:
        retained, total = existing
    view = SimpleNamespace(scans=scans, peaks=peaks, total=total, retained=retained)
    require(
        np.array_equal((retained >= 0).sum(1), np.minimum(rel_ions.PEAKS, np.diff(peaks[scans])))
        and np.array_equal(tail.decode(batch, view, retained, np.arange(len(source))), source),
        "changed acquisition or omitted slot",
    )
    polarity = rel_ions_encode._adducts(batch._vocab)[batch.adduct_id, 1]
    x, audit = context.project(
        scans, peaks, batch.precursor_mz, polarity, batch.ce, batch.mz, batch.intensity, retained, pool=pool
    )
    require(
        np.array_equal(audit[:, 0], np.diff(peaks[scans]))
        and np.array_equal(audit[:, 1], (retained >= 0).sum(1))
        and not x[retained < 0].any(),
        "incomplete acquisition context",
    )
    return context.bf16(x), audit, retained


def live(batch, scans, source, *, pool=None):
    """New physical inputs in rel_ions order. No candidate hypothesis required."""
    return _project(batch, scans, source, None, pool)[0]


def _historical(ids, values):
    # Same physical acquisitions in the historical supplied order. Read only
    # owner addresses and measurements, independent of the optional offerings.
    from scripts.discovery import observed_search, rel_live_inputs
    from scripts.v33.masked_policy import opaque

    receipt = rel_live_inputs.checked(rel_live_inputs.INPUTS / "receipt.json", LIVE)
    doc = json.loads(receipt.read_bytes())
    require(doc["binding"]["raw"] == observed_search.DATA["history"][1], "mismatched historical source")
    mapping = {k: i for i, k in enumerate(ids)}
    zpath = rel_live_inputs.checked(rel_live_inputs.INPUTS / "overlay.npz", doc["sha256"])
    with np.load(zpath, allow_pickle=False) as z:
        key = np.array([mapping[opaque(q)] for q in z["ids"]], dtype="<i4")
        target = z["ions"]
    require(
        np.array_equal(np.sort(key), np.arange(len(ids))) and np.array_equal(values[key], target),
        "supplied observation axis changed",
    )
    return key, data.sha(target)


def _spec(role, n, scans):
    columns = {"features": ("<u2", (n, rel_ions.PEAKS, context.WIDTH))}
    if role == "fit":
        columns.update(
            retained=("<i4", (n, rel_ions.PEAKS)), scans=("<i4", (n + 1,)), peaks=("<i4", (scans + 1,))
        )
    if role == "history":
        columns["historical"] = ("<i4", (n,))
    return columns


def _write(path, array):
    with path.open("ab") as f:
        np.ascontiguousarray(array).tofile(f)


class _Writer:
    def __init__(self, stage, role, owners, values, order=None):
        self.role = role
        self.root = stage / role
        self.root.mkdir()
        self.n = self.ns = self.np = 0
        self.owners, self.values, self.order = owners, values, order
        self.audit = np.zeros(len(context.AUDIT))
        self.hits = np.zeros(context.WIDTH, np.int64)
        self.multi = self.distant = self.unknown = 0
        self.prior = archive.load(role) if role != "fit" else None
        self.proof = binding(role)
        self.extra = {}
        if role == "fit":
            for key in ("scans", "peaks"):
                _write(self.root / key, np.zeros(1, "<i4"))
        if role == "history":
            key, self.extra["historical"] = _historical(owners, values)
            _write(self.root / "historical", key)

    def append(self, batch, scans, pool):
        n = self.n + len(scans) - 1
        ns = self.ns + len(batch.precursor_mz)
        existing = None
        if self.prior is not None:
            p = self.prior
            require(
                np.array_equal(p.scans[self.n : n + 1], scans + self.ns)
                and np.array_equal(p.peaks[self.ns : ns + 1], batch.peak_off + self.np),
                "different scan or occurrence order",
            )
            ids = p.retained[self.n : n]
            existing = np.where(ids < 0, -1, ids - self.np), p.total[self.ns : ns]
        features, audit, selected = _project(batch, scans, self.values[self.n : n], existing, pool)
        self.audit += audit.sum(0)
        self.hits += np.count_nonzero(features & 0x7FFF, axis=(0, 1))
        self.multi += int((np.diff(scans) > 1).sum())
        self.distant += int((audit[:, 4] > 0).sum())
        _write(self.root / "features", features)
        if self.role == "fit":
            _write(self.root / "retained", np.where(selected < 0, -1, selected + self.np).astype("<i4"))
            _write(self.root / "scans", (scans[1:] + self.ns).astype("<i4"))
            _write(self.root / "peaks", (batch.peak_off[1:] + self.np).astype("<i4"))
        self.n, self.ns, self.np = n, ns, self.np + len(batch.mz)

    def finish(self):
        require(
            self.n == len(self.owners) == len(self.values)
            and self.np == self.audit[0]
            and self.proof == binding(self.role)
            and (self.order is None or len(self.order) == self.ns),
            "missing physical coverage or changed producer",
        )
        files = {}
        for name, (dtype, shape) in _spec(self.role, self.n, self.ns).items():
            p = self.root / name
            require(p.stat().st_size == np.dtype(dtype).itemsize * np.prod(shape), "wrong scan width")
            files[name] = data.digest(p)
            p.chmod(0o444)
        doc = dict(
            binding=self.proof,
            owners=self.n,
            scans=self.ns,
            peaks=self.np,
            unsupported=self.unknown,
            roster=data.sha(self.owners),
            values=data.sha(self.values),
            multi=self.multi,
            distant=self.distant,
            audit=dict(zip(context.AUDIT, self.audit.tolist(), strict=True)),
            active=dict(zip(context.FIELDS, self.hits.tolist(), strict=True)),
            files=files,
            **self.extra,
        )
        receipt = self.root / "receipt.json"
        receipt.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        receipt.chmod(0o444)
        print(
            self.role,
            data.digest(receipt),
            {k: doc[k] for k in ("owners", "scans", "peaks", "unsupported", "multi", "distant", "audit")},
            "omitted_support",
            int(self.hits[16]),
            usage.process(),
            flush=True,
        )


def _subaxis(batch, owners):
    # The two ragged levels remain in signed TRAIN physical order.
    take = np.searchsorted(batch.owners, owners)
    require(np.array_equal(batch.owners[take], owners), "crossed owner roster")

    def sub(offset, rows):
        count = offset[rows + 1] - offset[rows]
        off = np.r_[np.int32(0), np.cumsum(count, dtype=np.int32)]
        ix = np.repeat(offset[rows] - off[:-1], count) + np.arange(off[-1])
        return off, ix

    s, idx = sub(batch.owner_offsets, take)
    off, addr = sub(batch.peak_off, idx)
    z = SimpleNamespace(
        peak_off=off,
        mz=batch.mz[addr],
        intensity=batch.intensity[addr],
        precursor_mz=batch.precursor_mz[idx],
        ce=batch.ce[idx],
        adduct_id=batch.adduct_id[idx],
        _vocab=batch._vocab,
    )
    return z, s, idx


def _train(stage, pool):
    writers = []
    for role, reader in zip(TRAIN, (rel_ions.load_fit, rel_ions.load_receiver), strict=True):
        z = reader()
        pairs = (rel_ions.ROOT / role / "pairs").read_bytes()
        require(data.sha(pairs) == rel_ions.EXPOSURE[role], "changed assignment")
        order = scan_rows.physical(np.frombuffer(pairs, dtype="<u4").reshape(-1, 2))
        writers.append(_Writer(stage, role, z.owners, z.values, order))
    require(not np.intersect1d(writers[0].owners, writers[1].owners).size, "overlapping exposures")
    t = perf_counter()
    for i, batch in enumerate(panel_spectra.TrainingSpectra()):
        total = 0
        for w in writers:
            stop = np.searchsorted(w.owners, batch.owners[-1], side="right")
            if w.n == stop:
                continue
            rows = w.owners[w.n : stop]
            z, s, idx = _subaxis(batch, rows)
            physical = w.order[w.ns : w.ns + len(idx)]
            require(
                np.array_equal(batch.scan[idx], physical[:, 0])
                and np.array_equal(batch.mol_id[idx], physical[:, 1]),
                "crossed physical exposures",
            )
            w.append(z, s, pool)
            total += len(rows)
        require(total == len(batch.owners), "unassigned measurement owner")
        if i == 1 or (i + 1) % 64 == 0:
            print(
                i + 1,
                "blocks",
                sum(w.np for w in writers),
                "peaks",
                perf_counter() - t,
                usage.process(),
                flush=True,
            )
    for w in writers:
        w.finish()


def _observed(stage, pool):
    for role in RAW:
        b, s, source, ids, unknown = archive.raw(role)
        w = _Writer(stage, role, ids, source)
        w.unknown = unknown
        t = perf_counter()
        w.append(b, s, pool)
        print("compute", role, perf_counter() - t, usage.process(), flush=True)
        w.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "raw"))
    run, roles = (_train, TRAIN) if parser.parse_args().mode == "train" else (_observed, RAW)
    ROOT.mkdir(exist_ok=True, parents=True)
    require(
        ROOT.resolve() == ROOT.absolute() and all(not (ROOT / r).exists() for r in roles),
        "unexpected release",
    )
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as tmp, ThreadPoolExecutor(grant()) as pool:
        stage = Path(tmp)
        run(stage, pool)
        for role in roles:
            (stage / role).rename(ROOT / role)
    print(scope.report())


if __name__ == "__main__":
    main()
