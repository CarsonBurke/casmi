"""Issue separate and independently verifiable FIT and TRAIN ion tuples from approved scans."""

from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import numpy as np

from casmi import usage
from scripts.discovery import energy_moments_issue, panel_spectra, scan_rows
from scripts.discovery import rel_ions as release
from scripts.discovery.continuous_spectra import _require, _sha


class _Writer:
    def __init__(self, stack, stage, role, pairs):
        _require(pairs.dtype == np.dtype("<u4") and _sha(pairs) == release.EXPOSURE[role], "wrong exposure")
        self.role = role
        self.root = stage / role
        self.root.mkdir()
        self.meta = release.header(role)
        self.ordered = scan_rows.physical(pairs)
        self.owners, self.counts = np.unique(self.ordered[:, 1], return_counts=True)
        (self.root / "pairs").write_bytes(pairs)
        self.stream = stack.enter_context((self.root / "values").open("xb"))
        self.digest = hashlib.sha256()
        self.scans = self.rows = self.retained = self.peaks = self.represented = 0
        self.tic = np.empty(len(self.owners), np.float64)

    def push(self, batch, ions, take):
        n = int(take.sum())
        if not n:
            return
        scan_mask = np.repeat(take, np.diff(batch.owner_offsets))
        stop = self.scans + int(scan_mask.sum())
        end = self.rows + n
        physical = self.ordered[self.scans : stop]
        _require(
            np.array_equal(batch.scan[scan_mask], physical[:, 0])
            and np.array_equal(batch.mol_id[scan_mask], physical[:, 1])
            and np.array_equal(ions.owners[take], self.owners[self.rows : end]),
            "changed physical assignment",
        )
        values = ions.values[take]
        valid = ions.valid[take]
        counts = self.counts[self.rows : end]
        # The leading min(scan count, budget) rows must be individual base peaks.
        scans = values[:, :, 5]
        base = np.arange(release.PEAKS)[None] < counts[:, None]
        distinct = np.sort(np.where(base, scans, -1), axis=1)
        _require(
            np.all(valid[base])
            and np.all((scans >= 0) & (scans < counts[:, None]))
            and np.all((distinct[:, :-1] < 0) | (np.diff(distinct) > 0))
            and np.all(values[:, :, 9] == counts[:, None] * valid),
            "lost scan support",
        )
        self.tic[self.rows : end] = values[:, :, 3].sum(axis=1, dtype=np.float64) / counts
        self.retained += int(valid.sum())
        self.represented += int(base.sum())
        self.peaks += int(np.diff(batch.peak_off)[scan_mask].sum())
        self.stream.write(values)
        self.digest.update(values)
        self.scans, self.rows = stop, end

    def seal(self):
        _require(
            self.scans == len(self.ordered)
            and self.rows == len(self.owners)
            and np.all((self.tic > 0) & (self.tic <= 1.000001))
            and self.meta == release.header(self.role),
            "incomplete issue or changed sources",
        )
        payload = (
            json.dumps(dict(**self.meta, values=self.digest.hexdigest()), sort_keys=True, indent=2).encode()
            + b"\n"
        )
        (self.root / "receipt.json").write_bytes(payload)
        return dict(
            sha256=_sha(payload),
            owners=self.rows,
            scans=self.scans,
            peaks=self.peaks,
            retained=self.retained,
            represented=self.represented,
            overflow_owners=int((self.counts > release.PEAKS).sum()),
            mean_tic=float(self.tic.mean()),
            tic_q10_50_90=np.quantile(self.tic, [0.1, 0.5, 0.9]).tolist(),
            bytes=len(payload) + self.stream.tell() + self.ordered.nbytes,
        )


def build(stage, groups, physical):
    with ExitStack() as stack:
        fit, receiver = (_Writer(stack, stage, r, groups[r]) for r in ("fit", "receiver"))
        _require(
            not np.intersect1d(fit.owners, receiver.owners).size
            and not np.intersect1d(fit.ordered[:, 0], receiver.ordered[:, 0]).size,
            "overlapping roles",
        )
        t = process_time()
        for i, batch in enumerate(physical):
            ions = release.encode(batch)
            take = np.isin(batch.owners, fit.owners, assume_unique=True, kind="sort")
            fit.push(batch, ions, take)
            receiver.push(batch, ions, ~take)
            if i in (0, 8):
                print(
                    "profile",
                    dict(cpu_s=process_time() - t, owners=fit.rows + receiver.rows, process=usage.process()),
                    flush=True,
                )
        return {w.role: w.seal() for w in (fit, receiver)}


def issue():
    root = release.ROOT
    _require(not root.exists() and not root.is_symlink(), "existing ion issue")
    roles = energy_moments_issue.roles()
    with TemporaryDirectory(dir=root.parent, prefix=".rel-ions-") as d:
        stage = Path(d)
        result = build(stage, roles, panel_spectra.TrainingSpectra())
        for role, pairs in roles.items():
            ions = release._open(stage / role, result[role]["sha256"], role)
            _require(np.array_equal(ions.owners, np.unique(pairs[:, 1])), "wrong released owners")
            del ions
        for path in stage.glob("*/*"):
            path.chmod(0o444)
        stage.rename(root)
    return result


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = issue()
    print(json.dumps(dict(result=result, process=usage.process(), scope=scope.report())))
