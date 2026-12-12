"""Make separate, immutable sparse CE trend views from approved TRAIN measurements."""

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
from scripts.discovery import energy_moments as m
from scripts.discovery import panel_nested, panel_spectra, refit_spectra, refit_spectra_features
from scripts.discovery.energy_moments import WIDTH, _require

BINS = WIDTH // 2


def coefficients(batch):
    """Center within comparable strata. Exclude NaN-only, nonpositive and stepped scans."""
    ce = batch.ce
    lo = np.min(np.where(np.isnan(ce), np.inf, ce), axis=1)
    hi = np.max(np.where(np.isnan(ce), -np.inf, ce), axis=1)
    parsed = (lo > 0) & np.isfinite(hi)
    scalar = parsed & (lo == hi)
    kind = scalar.astype(np.int8) + 2 * (parsed & ~scalar)
    c = np.zeros(len(batch), np.float64)
    if scalar.any():
        ids = np.flatnonzero(scalar)
        fields = (batch.adduct_id, batch.high_res, batch.domain_id, batch.mol_id)
        ids = ids[np.lexsort(tuple(a[ids] for a in fields))]
        start = np.flatnonzero(np.r_[True, np.logical_or.reduce([a[ids[1:]] != a[ids[:-1]] for a in fields])])
        size = np.diff(np.r_[start, len(ids)])
        energy = lo[ids].astype(np.float64)
        total = np.add.reduceat(energy, start)
        c[ids] = (energy * np.repeat(size, size) - np.repeat(total, size)) / np.repeat(total, size)
    counts = np.diff(batch.owner_offsets)
    norm = np.add.reduceat(abs(c), batch.owner_offsets[:-1])
    c /= np.repeat(np.where(norm == 0, 1, norm), counts)
    return c, kind, norm > 0


@njit(cache=True)
def _moments(groups, peak_off, pmz, charge, mz, power, c):
    ids = np.empty((len(groups) - 1) * WIDTH, np.int32)
    values = np.empty(len(ids), np.float32)
    ptr = np.zeros(len(groups), np.int64)
    accum = np.zeros(WIDTH, np.float64)
    bins = np.zeros(WIDTH, np.float64)
    touched = np.empty(WIDTH, np.int32)
    size = 0
    for owner in range(len(groups) - 1):
        active = False
        for s in range(groups[owner], groups[owner + 1]):
            if c[s] == 0:
                continue
            active = True
            n = 0
            tic = 0.0
            z = abs(charge[s])
            for p in range(peak_off[s], peak_off[s + 1]):
                mass = mz[p]
                intensity = np.float64(power[p])
                tic += intensity
                j = min(BINS - 1, int(mass + 0.5))
                if bins[j] == 0:
                    touched[n] = j
                    n += 1
                bins[j] += intensity * (0.04 if z == 1 and mass > pmz[s] - 0.55 else 1.0)
                loss = z * (pmz[s] - mass)
                if loss > 0.55:
                    j = BINS + min(BINS - 1, int(loss + 0.5))
                    if bins[j] == 0:
                        touched[n] = j
                        n += 1
                    bins[j] += intensity
            for i in range(n):
                j = touched[i]
                accum[j] += c[s] * np.sqrt(bins[j] / tic)
                bins[j] = 0.0
        if active:
            for j in range(WIDTH):
                if abs(accum[j]) > 1e-14:
                    ids[size] = j
                    values[size] = 0.5 * accum[j]
                    size += 1
                accum[j] = 0.0
        ptr[owner + 1] = size
    return ptr, ids[:size], values[:size]


def encode(batch):
    n = len(batch)
    _require(
        n > 0
        and batch.ce.shape == (n, 6)
        and batch.owner_offsets[0] == batch.peak_off[0] == 0
        and batch.owner_offsets[-1] == n
        and (np.diff(batch.owner_offsets) > 0).all()
        and batch.peak_off.shape == (n + 1,)
        and (np.diff(batch.peak_off) > 0).all()
        and batch.peak_off[-1] == len(batch.mz) == len(batch.intensity)
        and all(
            k.shape == (n,)
            for k in (batch.mol_id, batch.domain_id, batch.high_res, batch.adduct_id, batch.precursor_mz)
        )
        and np.all(batch.mol_id[1:] >= batch.mol_id[:-1])
        and np.array_equal(batch.owner_offsets[1:-1], np.flatnonzero(np.diff(batch.mol_id)) + 1)
        and batch.adduct_id.min() >= 0
        and batch.adduct_id.max() < len(batch._vocab)
        and all(
            (a > 0).all() and np.isfinite(a).all() for a in (batch.intensity, batch.mz, batch.precursor_mz)
        )
        and not np.isinf(batch.ce).any(),
        "invalid measured geometry",
    )
    charge = refit_spectra_features._adducts(batch._vocab)[:, 0].astype(np.int32)
    c, kind, eligible = coefficients(batch)
    arrays = _moments(
        batch.owner_offsets,
        batch.peak_off,
        batch.precursor_mz,
        charge[batch.adduct_id],
        batch.mz,
        batch.intensity,
        c,
    )
    return arrays, kind, eligible


class _Writer:
    def __init__(self, stack, stage, role, rows):
        self.root = stage / role
        self.root.mkdir()
        self.files = {name: stack.enter_context((self.root / name).open("xb")) for name in m.TYPES}
        self.digest = {name: hashlib.sha256() for name in m.TYPES}
        self.rows = rows
        self.role = role
        self.owners = np.unique(rows[:, 1])
        self.put("indptr", [0])
        self.n = 0
        self.size = 0
        self.stats = np.zeros(5, dtype=np.int64)

    def put(self, name, value):
        x = np.ascontiguousarray(value, dtype=m.TYPES[name]).view(np.uint8)
        self.digest[name].update(x)
        self.files[name].write(x)

    def push(self, batch, arrays, kind, eligible):
        ptr, indices, values = arrays
        take = np.isin(batch.owners, self.owners, assume_unique=True, kind="sort")
        ids = batch.owners[take]
        _require(np.array_equal(ids, self.owners[self.n : self.n + len(ids)]), "wrong owner order")
        scans = np.repeat(take, np.diff(batch.owner_offsets))
        self.stats[:3] += np.bincount(kind[scans], minlength=3)
        self.stats[3] += eligible[take].sum()
        lengths = np.diff(ptr)
        self.stats[4] += np.count_nonzero(lengths[take])
        selected = np.repeat(take, lengths)
        self.put("owners", ids)
        self.put("sign", m._sign(ids))
        self.put("indptr", self.size + np.cumsum(lengths[take]))
        self.put("indices", indices[selected])
        self.put("values", values[selected])
        self.n += len(ids)
        self.size += lengths[take].sum()

    def finish(self, code):
        _require(
            self.n == len(self.owners) and self.stats[:3].sum() == len(self.rows), "incomplete projection"
        )
        counts = dict(
            zip(
                ("unknown", "scalar", "stepped", "contrast_owners", "nonempty"),
                self.stats.tolist(),
                strict=True,
            )
        )
        files = {k: dict(bytes=v.tell(), sha256=self.digest[k].hexdigest()) for k, v in self.files.items()}
        meta = dict(
            schema="casmi.train.energy-moments.v1",
            role=self.role,
            plan=m.PLAN,
            pairs=m._sha(self.rows),
            base=m.BASE,
            measurement=panel_spectra.RECEIPT_SHA,
            issuer=code,
            width=WIDTH,
            files=files,
            counts=counts,
            allow_evaluation=False,
            allow_promotion=False,
        )
        raw = (json.dumps(meta, sort_keys=True, indent=2) + "\n").encode()
        (self.root / "receipt.json").write_bytes(raw)
        return dict(sha256=hashlib.sha256(raw).hexdigest(), counts=counts, tokens=int(self.size))


def roles():
    plan = panel_nested.Plan()
    fit = plan.fit_rows((0,))
    receiver = plan.rows(0)
    _require(
        plan.sha256 == m.PLAN
        and m._sha(fit) == m.FIT_PAIRS
        and m._sha(receiver) == m.RECEIVER_PAIRS
        and refit_spectra.RECEIPT_SHA == m.BASE,
        "unexpected approved assignment",
    )
    return dict(fit=fit, receiver=receiver)


def summarize(x):
    n = np.diff(x.indptr)
    keep = n > 0
    p = x.indptr[:-1][keep]
    power = np.add.reduceat(x.values.astype(np.float64) ** 2, p) if keep.any() else np.array([])
    q = [0, 0.25, 0.5, 0.75, 0.9, 0.99, 1]
    return dict(
        owners=len(x),
        nonempty=int(keep.sum()),
        nnz=len(x.values),
        max=int(n.max()),
        bytes=sum(getattr(x, k).nbytes for k in m.TYPES),
        occupancy=np.quantile(n, q).tolist(),
        norm=np.quantile(np.sqrt(power), q).tolist() if len(power) else [],
        positive_sign=int((x.sign > 0).sum()),
        positive_sign_active=int((x.sign[keep] > 0).sum()),
    )


def build(stage, groups, stream):
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with ExitStack() as stack:
        writers = [_Writer(stack, stage, k, v) for k, v in groups.items()]
        started = process_time()
        owners = tokens = 0
        for i, batch in enumerate(stream):
            arrays, kind, eligible = encode(batch)
            for out in writers:
                out.push(batch, arrays, kind, eligible)
            owners += len(eligible)
            tokens += len(arrays[1])
            if i == 7:
                print(
                    "Profile",
                    dict(cpu=process_time() - started, owners=owners, tokens=tokens, process=usage.process()),
                    flush=True,
                )
        _require(
            owners == sum(w.n for w in writers)
            and tokens == sum(w.size for w in writers)
            and code == hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "incomplete stream",
        )
        return {w.role: w.finish(code) for w in writers}


def issue():
    groups = roles()
    _require(not m.ROOT.exists() and not m.ROOT.is_symlink(), "already issued")
    with TemporaryDirectory(dir=m.ROOT.parent, prefix=".energy-moments-") as folder:
        stage = Path(folder)
        result = build(stage, groups, panel_spectra.TrainingSpectra())
        for role, rows in groups.items():
            x = m._read(stage / role, result[role]["sha256"], role, rows)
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
            result = {k: summarize(m.load().for_fit(v)) for k, v in roles().items()}
    print(json.dumps(dict(result=result, process=usage.process(), scope=scope.report())))
