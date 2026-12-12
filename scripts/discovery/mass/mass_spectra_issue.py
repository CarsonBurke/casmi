"""Project authenticated TRAIN spectra, replacing only the m/z channel."""

from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import numpy as np

from casmi import usage
from scripts.discovery import (
    continuous_spectra_issue,
    energy_moments_issue,
    mass_grid,
    panel_spectra,
    refit_spectra,
)
from scripts.discovery import mass_spectra as release
from scripts.discovery.continuous_spectra import _require, _sha
from scripts.discovery.refit_spectra_features import BASE, BUDGET


def compare(old, new):
    """Check per-owner byte equivalence outside m/z, and conservation inside."""
    p, i, v = old
    q, j, w = new
    _require(
        q.dtype == p.dtype and j.dtype == i.dtype and w.dtype == v.dtype,
        "changed projection dtype",
    )
    refit_spectra._validate_csr(q, j, w, len(p) - 1)
    tails = []
    counts, power = [], []
    for ptr, idx, val in (old, new):
        fine = idx < BASE[1]
        n = np.add.reduceat(fine, ptr[:-1])
        _require(((n > 0) & (n <= BUDGET[0])).all(), "invalid m/z channel occupancy")
        counts.append(n)
        power.append(np.add.reduceat(np.square(val, dtype=np.float64) * fine, ptr[:-1]))
        tails.append((np.diff(ptr) - n, idx[~fine], val[~fine].view(np.uint32)))
    _require(all(np.array_equal(a, b) for a, b in zip(*tails, strict=True)), "changed non-mass entries")
    _require(np.max(np.abs(power[0] - power[1])) <= 2e-6, "changed m/z power")
    return np.column_stack(counts), np.column_stack(power)


def encode(batch, original, start, grid):
    """Pass a local CSR to the grid encoder. Bounds remain relative to this block."""
    owners = batch.owners
    stop = start + len(owners)
    offset = original.owner_offsets[start : stop + 1]
    _require(
        len(owners) > 0
        and len(offset) == len(owners) + 1
        and np.array_equal(original.owners[start:stop], owners)
        and np.array_equal(offset - offset[0], batch.owner_offsets)
        and np.array_equal(original.scan[offset[0] : offset[-1]], batch.scan)
        and np.array_equal(batch.mol_id, np.repeat(owners, np.diff(batch.owner_offsets))),
        "changed physical scan binding",
    )
    ptr = original.indptr[start : stop + 1]
    section = slice(ptr[0], ptr[-1])
    old = ptr - ptr[0], original.indices[section], original.values[section]
    new = mass_grid.replace(batch, grid, *old)
    return (*new, *compare(old, new))


class Writer(continuous_spectra_issue.Writer):
    """Reuse the immutable role-axis writer, recording original and adaptive support."""

    def seal(self, meta):
        _require(self.start == len(self.owners), "incomplete role projection")
        files = {}
        for name, stream in self.files.items():
            stream.flush()
            files[name] = dict(
                bytes=stream.tell(), sha256=_sha(np.memmap(self.root / name, dtype=np.uint8, mode="r"))
            )
        payload = (json.dumps(dict(**meta, files=files), indent=2, sort_keys=True) + "\n").encode()
        (self.root / "receipt.json").write_bytes(payload)
        change = self.occupied[:, 1] - self.occupied[:, 0]
        return dict(
            sha256=_sha(payload),
            n=self.start,
            scans=len(self.pairs),
            nnz=self.size,
            total_bytes=len(payload) + sum(x["bytes"] for x in files.values()),
            fine=self.occupied.sum(axis=0).tolist(),
            count=self.occupied.mean(axis=0).tolist(),
            full=(self.occupied == BUDGET[0]).mean(axis=0).tolist(),
            grew=int((change > 0).sum()),
            shrank=int((change < 0).sum()),
            fixed_entries=int(self.size - self.occupied[:, 1].sum()),
            max_power_error=float(np.abs(self.power[:, 1] - self.power[:, 0]).max()),
        )


def build(stage, groups, physical, old, grid):
    _require(
        groups.keys() == release.EXPOSURE.keys()
        and all(_sha(groups[k]) == digest for k, digest in release.EXPOSURE.items()),
        "changed role exposure",
    )
    meta = {role: release.header(role) for role in groups}
    with ExitStack() as stack:
        fit, receiver = (Writer(stack, stage, r, groups[r]) for r in ("fit", "receiver"))
        _require(
            not np.intersect1d(fit.owners, receiver.owners).size
            and len(old) == len(fit.owners) + len(receiver.owners),
            "overlapping projections",
        )
        start = 0
        t = process_time()
        for k, batch in enumerate(physical):
            encoded = encode(batch, old, start, grid)
            take = np.isin(batch.owners, fit.owners, assume_unique=True, kind="sort")
            fit.push(batch.owners, take, encoded)
            receiver.push(batch.owners, ~take, encoded)
            start += len(batch.owners)
            if k in (0, 8):
                print(
                    "profile",
                    dict(owners=start, cpu_s=process_time() - t, process=usage.process()),
                    flush=True,
                )
        _require(
            start == len(old) and all(release.header(r) == m for r, m in meta.items()),
            "incomplete projection or changed code",
        )
        return {w.role: w.seal(meta[w.role]) for w in (fit, receiver)}


def issue():
    root = release.ROOT
    _require(not root.exists() and not root.is_symlink(), "existing release")
    roles = energy_moments_issue.roles()
    grid = mass_grid.load()
    with TemporaryDirectory(dir=root.parent, prefix=".mass-spectra-") as d:
        stage = Path(d)
        result = build(stage, roles, panel_spectra.TrainingSpectra(), refit_spectra.load(), grid)
        for role, pairs in roles.items():
            x = release._open(stage / role, result[role]["sha256"], role)
            _require(len(x.row_ids(pairs)) == len(x), "invalid owner assignment")
            del x
        for path in stage.glob("*/*"):
            path.chmod(0o444)
        stage.rename(root)
    return result


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = issue()
    print(json.dumps(dict(result=result, process=usage.process(), scope=scope.report())))
