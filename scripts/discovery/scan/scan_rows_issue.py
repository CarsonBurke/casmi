"""Project approved measurements to two disjoint per-acquisition TRAIN releases."""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import energy_moments_issue, panel_spectra, refit_spectra_features
from scripts.discovery import scan_rows as m
from scripts.discovery.energy_moments import _require, _sha

BINS = m.WIDTH // 2


@njit(cache=True)
def _project(off, pmz, charge, mz, power):
    """Forward mass and reverse loss are monotone. Coalesce adjacent equal bins."""
    cols = np.empty(2 * len(mz), np.int32)
    values = np.empty(len(cols), np.float32)
    ptr = np.zeros(len(off), np.int64)
    tail = np.zeros((len(pmz), 2), np.int32)
    weights = np.empty(2 * BINS, np.float64)
    start = 0
    for s in range(len(pmz)):
        lo, hi = off[s], off[s + 1]
        z = abs(charge[s])
        n = 0
        total = 0.0
        for channel in range(2):
            previous = -1
            for k in range(hi - lo):
                i = lo + k if channel == 0 else hi - 1 - k
                x = mz[i]
                v = np.float64(power[i])
                if channel == 0:
                    if i > lo and x < mz[i - 1]:
                        raise ValueError("unordered fragment masses")
                    if z == 1 and x > pmz[s] - 0.55:
                        v *= 0.04
                else:
                    x = z * (pmz[s] - x)
                    if x <= 0.55:
                        continue
                if x >= BINS - 0.5:
                    tail[s, channel] += 1
                col = int(min(x + 0.5, BINS - 1)) + channel * BINS
                if col != previous:
                    cols[start + n] = col
                    weights[n] = v
                    previous = col
                    n += 1
                else:
                    weights[n - 1] += v
                total += v
        for j in range(n):
            values[start + j] = np.sqrt(weights[j] / total)
        start += n
        ptr[s + 1] = start
    return ptr, cols[:start], values[:start], tail


def encode(batch):
    n = len(batch)
    _require(
        n > 0
        and batch.owner_offsets.ndim == batch.peak_off.ndim == 1
        and batch.peak_off.dtype.kind in "iu"
        and batch.owner_offsets.dtype.kind in "iu"
        and batch.peak_off.shape == (n + 1,)
        and batch.owner_offsets[0] == batch.peak_off[0] == 0
        and batch.owner_offsets[-1] == n
        and (batch.owner_offsets[1:] > batch.owner_offsets[:-1]).all()
        and (batch.peak_off[1:] > batch.peak_off[:-1]).all()
        and batch.peak_off[-1] == len(batch.mz) == len(batch.intensity)
        and all(v.shape == (n,) for v in (batch.mol_id, batch.adduct_id, batch.precursor_mz))
        and np.all(batch.mol_id[1:] >= batch.mol_id[:-1])
        and np.array_equal(batch.owner_offsets[1:-1], np.flatnonzero(np.diff(batch.mol_id)) + 1)
        and batch.adduct_id.min() >= 0
        and batch.adduct_id.max() < len(batch._vocab)
        and all(
            v.ndim == 1 and (v > 0).all() and np.isfinite(v).all()
            for v in (batch.intensity, batch.mz, batch.precursor_mz)
        ),
        "invalid measured geometry",
    )
    z = refit_spectra_features._adducts(batch._vocab)[:, 0].astype(np.int32)
    return _project(
        batch.peak_off.astype(np.int64, copy=False),
        batch.precursor_mz,
        z[batch.adduct_id],
        batch.mz,
        batch.intensity,
    )


class _Writer:
    def __init__(self, stack, stage, role, pairs):
        self.root = stage / role
        self.root.mkdir()
        self.files = {name: stack.enter_context((self.root / name).open("xb")) for name in m.TYPES}
        self.states = {name: hashlib.sha256() for name in m.TYPES}
        self.pairs = pairs
        self.ordered = m.physical(pairs)
        self.role = role
        self.owners, counts = np.unique(self.ordered[:, 1], return_counts=True)
        self.put("owners", self.owners)
        self.put("owner_offsets", np.r_[0, np.cumsum(counts)])
        self.put("indptr", [0])
        self.scans = 0
        self.size = 0
        self.tail = np.zeros(2, np.int64)

    def put(self, name, x):
        data = np.ascontiguousarray(x, dtype=m.TYPES[name]).view(np.uint8)
        self.files[name].write(data)
        self.states[name].update(data)

    def push(self, batch, encoded, owners):
        ptr, cols, values, tail = encoded
        take = np.repeat(owners, np.diff(batch.owner_offsets))
        end = self.scans + int(np.count_nonzero(take))
        expected = self.ordered[self.scans : end]
        _require(
            np.array_equal(batch.scan[take], expected[:, 0])
            and np.array_equal(batch.mol_id[take], expected[:, 1]),
            "physical scan substitution",
        )
        lengths = np.diff(ptr)
        cells = np.repeat(take, lengths)
        counts = lengths[take]
        self.put("indptr", self.size + np.cumsum(counts))
        self.put("indices", cols[cells])
        self.put("values", values[cells])
        self.size += int(counts.sum())
        self.scans = end
        self.tail += tail[take].sum(axis=0)

    def finish(self, code):
        _require(self.scans == len(self.pairs), "incomplete scan role")
        files = {k: dict(bytes=v.tell(), sha256=self.states[k].hexdigest()) for k, v in self.files.items()}
        meta = dict(
            schema="casmi.train.scan-rows.v1",
            role=self.role,
            plan=m.PLAN,
            pairs=_sha(self.pairs),
            physical=_sha(self.ordered),
            measurements=panel_spectra.RECEIPT_SHA,
            issuer=code,
            width=m.WIDTH,
            files=files,
            overflow=self.tail.tolist(),
            allow_evaluation=False,
            allow_promotion=False,
        )
        raw = (json.dumps(meta, sort_keys=True, indent=2) + "\n").encode()
        (self.root / "receipt.json").write_bytes(raw)
        return dict(sha256=hashlib.sha256(raw).hexdigest(), overflow=self.tail.tolist())


def build(stage, groups, stream):
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with ExitStack() as stack:
        fit, receiver = (_Writer(stack, stage, role, groups[role]) for role in ("fit", "receiver"))
        _require(
            not np.intersect1d(fit.owners, receiver.owners).size
            and not np.intersect1d(fit.pairs[:, 0], receiver.pairs[:, 0]).size,
            "overlapping scan roles",
        )
        started = process_time()
        scanned = tokens = 0
        for i, batch in enumerate(stream):
            encoded = encode(batch)
            take = np.isin(batch.owners, fit.owners, assume_unique=True, kind="sort")
            fit.push(batch, encoded, take)
            receiver.push(batch, encoded, ~take)
            scanned += len(batch)
            tokens += len(encoded[1])
            if i == 7:
                print(
                    "Profile",
                    dict(cpu=process_time() - started, scans=scanned, tokens=tokens, process=usage.process()),
                    flush=True,
                )
        _require(
            scanned == fit.scans + receiver.scans
            and tokens == fit.size + receiver.size
            and code == hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "changed projection",
        )
        report = {w.role: w.finish(code) for w in (fit, receiver)}
    for path in stage.glob("*/*"):
        path.chmod(0o444)
    return report


@njit(cache=True)
def _duplicates(off, p, i, v):
    """Multi-scan owners whose physical rows are all identical after encoding."""
    identical = 0
    for owner in range(len(off) - 1):
        a, b = off[owner], off[owner + 1]
        if b - a < 2:
            continue
        n = p[a + 1] - p[a]
        same = True
        for s in range(a + 1, b):
            if p[s + 1] - p[s] != n:
                same = False
                break
            for j in range(n):
                if i[p[a] + j] != i[p[s] + j] or v[p[a] + j] != v[p[s] + j]:
                    same = False
                    break
            if not same:
                break
        identical += same
    return identical


def summarize(x):
    q = [0, 0.5, 0.9, 0.95, 0.99, 1]
    n = np.diff(x.owner_offsets)
    cells = np.diff(x.indptr)
    per = np.diff(x.indptr[x.owner_offsets])
    starts = np.arange(0, len(n), 1024)
    p = x.indptr
    error = 0.0
    for a in range(0, len(cells), 4096):
        ptr = p[a : a + 4097]
        block = np.asarray(x.values[ptr[0] : ptr[-1]], dtype=np.float64)
        norm = np.add.reduceat(block * block, ptr[:-1] - ptr[0])
        error = max(error, float(abs(norm - 1).max()))
    return dict(
        owners=len(n),
        scans=int(n.sum()),
        nnz=len(x.indices),
        bytes=sum(getattr(x, k).nbytes for k in m.TYPES),
        multi=int((n >= 2).sum()),
        flat_multi=int(_duplicates(x.owner_offsets, p, x.indices, x.values)),
        scans_per_owner=np.quantile(n, q).tolist(),
        cells_per_scan=np.quantile(cells, q).tolist(),
        batch_scans=np.quantile(np.add.reduceat(n, starts), q).tolist(),
        batch_cells=np.quantile(np.add.reduceat(per, starts), q).tolist(),
        worst_scans=int(np.sort(n)[-1024:].sum()),
        worst_cells=int(np.sort(per)[-1024:].sum()),
        max_norm_error=error,
    )


def issue():
    groups = energy_moments_issue.roles()
    _require(
        not m.ROOT.exists() and not m.ROOT.is_symlink() and panel_spectra.RECEIPT_SHA == m.MEASUREMENTS,
        "existing or unknown release",
    )
    with TemporaryDirectory(dir=m.ROOT.parent, prefix=".scan-rows-") as folder:
        stage = Path(folder)
        result = build(stage, groups, panel_spectra.TrainingSpectra())
        for role, pairs in groups.items():
            x = m._read(stage / role, result[role]["sha256"], role, pairs)
            result[role].update(summarize(x))
            del x
        stage.rename(m.ROOT)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("issue", "verify"))
    args = parser.parse_args()
    with usage.Scope() as scope:
        if args.action == "issue":
            result = issue()
        else:
            result = {k: summarize(m.load().for_fit(v)) for k, v in energy_moments_issue.roles().items()}
    print(json.dumps(dict(result=result, process=usage.process(), scope=scope.report())))
