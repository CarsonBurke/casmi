"""Stream one inverse projection over all inventories selected from raw measurements.

Each owner receives one contiguous score sequence, grouped by physical formula
and then by representative. No path multiplicity, formula label or candidate
rank enters the encoder. The same scorer accepts an already verified checkpoint
and a packed stream on a production host.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import (
    adaptive_fit,
    adaptive_issue,
    fit_projection,
    panel_ancestry,
    panel_nested,
    panel_spectra,
    refit_model,
    rel_issue,
    round_grade_issue,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_observed_issue_20261212")
ROLES = ("history", "test", "prospective")
CHANNELS = ("native", "fingerprint", "learned")
TILE = round_grade_issue.stream.TILE


class Retiring:
    """Release only the completed local compressed ranges. A mounted reader is left alone."""

    def __init__(self, reader, bits):
        self.reader = reader
        self.bits = bits

    @property
    def read_seconds(self):
        return self.reader.read_seconds

    def read(self, lo, hi):
        if self.bits.sequential:
            yield from self.reader.read(lo, hi)
            return
        ids = self.bits.row[lo:hi]
        off = self.bits.index.off
        first = int(ids[0]) // TILE
        last = int(ids[-1]) // TILE
        cuts = lo + np.searchsorted(ids, np.arange(first, last + 2, dtype=np.int32) * TILE)
        used = np.flatnonzero(np.diff(cuts))
        begin = end = cursor = 0
        with self.bits.index.file.open("rb", buffering=0) as f:
            for part in self.reader.read(lo, hi):
                yield part
                right = part[1]
                while cursor < len(used) and cuts[used[cursor] + 1] <= right:
                    i = first + used[cursor]
                    a, b = map(int, off[i : i + 2])
                    if a != end or end - begin >= 128 * 2**20:
                        if end > begin:
                            os.posix_fadvise(f.fileno(), begin, end - begin, os.POSIX_FADV_DONTNEED)
                        begin = a
                    end = b
                    cursor += 1
            require(cursor == len(used), "physical stream incomplete")
            if end > begin:
                os.posix_fadvise(f.fileno(), begin, end - begin, os.POSIX_FADV_DONTNEED)


@dataclass(frozen=True, slots=True)
class Span:
    """Each copy specifies row in the dense score block, local column, output and width."""

    owners: np.ndarray
    copies: tuple


class Layout:
    """Map a deduplicated physical bank into sparse owner x formula output."""

    def __init__(self, bank):
        routes = bank.search.routes
        n = len(bank.ids)
        mask = bank.selected
        require(
            mask.dtype == np.bool_
            and mask.shape == routes.owner.shape
            and np.array_equal(mask, routes.active & (routes.visible > 0))
            and np.array_equal(routes.owner.shape, routes.group.shape)
            and np.array_equal(bank.ids, bank.search.ids)
            and len(np.unique(bank.ids)) == n
            and n > 0,
            "wrong search roster or active set",
        )
        self.routes = np.flatnonzero(mask)
        owner = routes.owner[mask].astype(np.int64)
        groups = routes.group[mask]
        require(
            (owner >= 0).all()
            and (owner < n).all()
            and np.all((owner[1:] > owner[:-1]) | ((owner[1:] == owner[:-1]) & (groups[1:] > groups[:-1])))
            and np.array_equal(np.unique(groups), bank.group)
            and bank.off.shape == (len(bank.group) + 1,)
            and bank.off[0] == 0
            and bank.off[-1] == len(bank.sid)
            and (np.diff(bank.off) > 0).all()
            and len(bank.bits) == len(bank.sid)
            and (bank.sid[1:] > bank.sid[:-1]).all(),
            "unordered, repeated or unserved group",
        )
        ix = np.searchsorted(bank.group, groups)
        self.starts = bank.off[ix].astype(np.int64)
        self.ends = bank.off[ix + 1].astype(np.int64)
        size = self.ends - self.starts
        require(np.array_equal(size, routes.visible[mask]), "wrong visible counts")
        self.owner = owner
        self.slot = np.r_[np.int64(0), size.cumsum()]
        self.route_off = np.r_[np.int64(0), np.bincount(owner, minlength=n).cumsum()]
        self.offsets = self.slot[self.route_off]
        self.rows = len(bank.sid)
        # Adjacent physical groups from one query need a single score copy.
        if len(owner):
            start = np.flatnonzero(
                np.r_[True, (owner[1:] != owner[:-1]) | (self.starts[1:] != self.ends[:-1])]
            )
            stop = np.r_[start[1:], len(owner)] - 1
        else:
            start = stop = np.empty(0, np.int64)
        self._left = self.starts[start]
        self._right = self.ends[stop]
        self._out = self.slot[start]
        self._owner = owner[start]
        self._plans = {}

    def positions(self, i):
        """All owner-local slots, in stable physical inventory order, even for an empty menu."""
        begin, end = self.route_off[i : i + 2]
        rows = self.routes[begin:end]
        width = self.ends[begin:end] - self.starts[begin:end]
        repeats = np.repeat(np.arange(len(rows)), width)
        shifts = self.starts[begin:end] - self.slot[begin:end] + self.slot[begin]
        return rows[repeats], np.arange(len(repeats)) + shifts[repeats]

    def tiles(self, lo, hi, *, block=TILE):
        key = (lo, hi, block)
        if key in self._plans:
            return self._plans[key]
        require(0 <= lo < hi <= self.rows and block > 0, "invalid tile range")
        pieces = [[] for _ in range((hi - lo + block - 1) // block)]
        for j in np.flatnonzero((self._left < hi) & (self._right > lo)):
            first = max(lo, self._left[j])
            last = min(hi, self._right[j])
            for t in range((first - lo) // block, (last - lo - 1) // block + 1):
                origin = lo + t * block
                left = max(origin, first)
                length = min(last, origin + block) - left
                pieces[t].append(
                    (
                        int(self._owner[j]),
                        int(left - origin),
                        int(self._out[j] + left - self._left[j]),
                        int(length),
                    )
                )
        plan = []
        for t, tasks in enumerate(pieces):
            require(tasks, "unrequested bank tile")
            # Tasks were visited in owner order, so insertion order is stable.
            lookup = {}
            copies = tuple((lookup.setdefault(i, len(lookup)), a, b, n) for i, a, b, n in tasks)
            a = lo + t * block
            plan.append((a, min(a + block, hi), Span(np.array(list(lookup), np.int64), copies)))
        self._plans[key] = plan
        return plan


def restore():
    """Authenticate the original multi-treatment file, materialize just the single Structure arm."""
    root = adaptive_fit.ROOT / "fit"
    decl = adaptive_fit.declaration(root)
    doc = read_receipt(root / "fit.json", rel_issue.STRUCTURE)
    plan = panel_nested.Plan()
    round_grade_issue.check_recipe(doc, fit_projection._binding(), adaptive_issue.arms())
    parent = panel_ancestry.Parent(**doc["parent"])
    path = Path(parent.artifact)
    require(
        doc["contract"] == adaptive_fit.contract()
        and doc["trainer"] == data.digest(adaptive_fit.DRIVER)
        and tuple(doc["teacher"]) == data.TEACHER
        and plan.sha256 == data.PLAN
        and doc["pin"] == plan.plan_sha256(data.TEACHER, **decl)
        and doc["binding"]["pairs"] == data.sha(plan.fit_rows(data.TEACHER))
        and doc["binding"]["n"] == 70902
        and doc["binding"]["scans"] == 424020
        and doc["allow_promotion"] is False
        and path == decl["output"] == root / "weights.pt"
        and Path(parent.receipt) == decl["receipt"]
        and not decl["parents"]
        and decl["schedule"] == ("fit",),
        "different training population or checkpoint",
    )
    identity = panel_ancestry._identity(path)
    digest = panel_ancestry.verify({"inverse": parent}, **panel_spectra.observed_sources())["inverse"]
    require(doc["weights"] == digest and doc["weight_bytes"] == identity[2], "unverified artifact")
    states = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    require(tuple(states) == adaptive_issue.arms(), "different treatments")
    state = states["structure"]
    model = round_grade_issue.restore({"structure": state}, ("structure",), adaptive_fit.make, "cuda")[
        "structure"
    ]
    require(panel_ancestry._identity(path) == identity and model.query.out_features == 1024, "invalid model")
    return model


def encode(model, sparse, layout):
    """Apply the live projection independently to every owner with visible support."""
    ptr, ids, values = sparse
    n = len(layout.offsets) - 1
    require(
        not model.training
        and model.mass.shape[0] == refit.WIDTH
        and model.log_odds.out_features == refit.BITS
        and ptr.dtype.kind == "i"
        and ptr.shape == (n + 1,)
        and ptr[0] == 0
        and ptr[-1] == len(ids) == len(values)
        and np.all(np.diff(ptr) >= 0)
        and ids.dtype.kind == "i"
        and ((ids >= 0) & (ids < refit.WIDTH)).all()
        and np.isfinite(values).all()
        and values.dtype == np.float32,
        "bad observations or model",
    )
    active = np.flatnonzero(np.diff(layout.offsets))
    require(np.all(np.diff(ptr)[active] > 0), "a selected query has no observations")
    device = model.mass.device
    q = torch.zeros((n, model.log_odds.out_features + model.query.out_features), device=device)
    if len(active):
        x = SimpleNamespace(owners=np.arange(n), indptr=ptr, indices=ids, values=values, width=refit.WIDTH)
        table = data.Device(
            data.Inputs(x, np.empty((0, 0), np.uint8), np.empty(0, np.int64), {}), device=device
        )
        for rows in torch.as_tensor(active, device=device).split(data.BATCH):
            index, weight = table.observations(rows)
            q[rows] = model.spectrum(index, weight.float(), kernel=refit_model.KERNEL)[0]
    require(q.isfinite().all().item(), "nonfinite query coefficients")
    return q


def _projection(q, model, packed, shifts, verify):
    bits = refit.unpack(packed, shifts).float()
    code = model.candidate(bits)
    width = bits.size(1)
    native = q @ code.T
    explicit = q[:, :width] @ code[:, :width].T
    learned = q[:, width:] @ code[:, width:].T
    if verify:
        # The live single-drawing scorer uses pointwise reduction instead of a matrix product.
        positions = torch.arange(len(q), device=q.device).remainder(len(code))
        product = q * code[positions]
        rows = torch.arange(len(q), device=q.device)
        for price, part in ((native, product), (explicit, product[:, :width]), (learned, product[:, width:])):
            require(
                torch.allclose(price[rows, positions], part.sum(1), atol=2e-5, rtol=1e-6),
                "live score mismatch",
            )
    return torch.stack([native, explicit, learned], dim=1)


@torch.inference_mode()
def sweep(query, model, reader, layout, windows, *, block=TILE, progress=False):
    device = query.device
    shifts = torch.arange(7, -1, -1, device=device).byte()
    result = torch.full((len(CHANNELS), int(layout.offsets[-1])), torch.nan, device=device)
    stats = []
    expected = previous = 0
    for start, stop in windows:
        require(previous <= start < stop <= layout.rows, "overlapping sweep windows")
        plan = layout.tiles(start, stop, block=block)
        ordinal = torch.as_tensor(np.concatenate([s.owners for _, _, s in plan]), device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = perf_counter()
        read = reader.read_seconds
        cursor = start
        used = iterations = rectangles = 0
        events = []
        verified = 0
        for a, b, span, packed in reader.read(start, stop):
            require(
                a == cursor and b - a == len(packed) and span is plan[iterations][2], "stream out of order"
            )
            cursor = b
            ids = ordinal[used : used + len(span.owners)]
            used += len(ids)
            measure = device.type == "cuda" and iterations % 64 == 1
            if measure:
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record()
            verify = iterations % 1024 == 0
            z = _projection(query.index_select(0, ids), model, packed, shifts, verify)
            verified += len(ids) if verify else 0
            for row, src, dst, count in span.copies:
                result[:, dst : dst + count].copy_(z[row, :, src : src + count])
            if measure:
                end.record()
                events.append((begin, end))
            iterations += 1
            rectangles += z.shape[0] * z.shape[-1]
            if progress and iterations % 1024 == 0:
                print(
                    "Processed",
                    b - start,
                    "/",
                    stop - start,
                    "elapsed",
                    round(perf_counter() - t, 3),
                    "host read and wait",
                    round(reader.read_seconds - read, 3),
                    flush=True,
                )
        if device.type == "cuda":
            torch.cuda.synchronize()
        require(cursor == stop and used == len(ordinal), "incomplete comparison blocks")
        stats.append(
            dict(
                rows=stop - start,
                tiles=iterations,
                rectangle=rectangles,
                checked_pairs=verified,
                sampled_device_ms=[e.elapsed_time(f) for e, f in events],
                seconds=perf_counter() - t,
                reads=reader.read_seconds - read,
            )
        )
        expected += np.maximum(0, np.minimum(layout.ends, stop) - np.maximum(layout.starts, start)).sum()
        previous = stop
    valid = torch.zeros(len(CHANNELS), device=device, dtype=torch.int64)
    agrees = torch.ones((), device=device, dtype=torch.bool)
    for part in result.split(2**23, dim=1):
        valid += torch.isfinite(part).sum(dim=1, dtype=torch.int32)
        agrees &= torch.isclose(part[0], part[1] + part[2], rtol=1e-6, atol=2e-5, equal_nan=True).all()
    require((valid == int(expected)).all().item(), "wrong price coverage")
    require(agrees.item(), "native energy decomposition failed")
    return result, stats


def binding(role, bank, layout):
    from scripts.discovery import observed_bank, observed_bank_io, observed_search

    require(
        role in ROLES
        and bank.search.binding["role"] == role
        and len(bank.sha256) == len(bank.search.sha256) == 64,
        "unknown release",
    )
    return dict(
        schema="casmi.discovery.observed-scores.v1",
        role=role,
        search=bank.search.sha256,
        bank=bank.sha256,
        model="structure",
        fit=rel_issue.STRUCTURE,
        channels=list(CHANNELS),
        kernel=refit_model.KERNEL,
        issuer=data.digest(__file__),
        tile=TILE,
        rows=layout.rows,
        owners=len(bank.ids),
        offsets=data.sha(layout.offsets),
        slot=data.sha(layout.slot),
        selected=data.sha(layout.routes),
        shape=[len(CHANNELS), int(layout.offsets[-1])],
        allow_promotion=False,
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (
                observed_search,
                observed_bank,
                observed_bank_io,
                refit,
                refit_model,
                data,
                round_grade_issue,
                adaptive_fit,
                adaptive_issue,
            )
        },
    )


def publish(root, prices, report, scope):
    require(
        list(prices.shape) == report["binding"]["shape"] and prices.dtype == torch.float32,
        "unexpected score tensor",
    )
    require(not root.exists() and not root.is_symlink(), "existing tape")
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "issue"
        stage.mkdir()
        h = hashlib.sha256()
        with (stage / "scores.f32").open("xb") as out:
            for row in prices:
                for part in row.split(2**24):
                    host = part.cpu().numpy()
                    require(out.write(host) == host.nbytes, "short score write")
                    h.update(host)
        report.update(sha256=h.hexdigest(), usage=usage.process(), scope=scope.report())
        (stage / "scores.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        stage.rename(root)
    return data.digest(root / "scores.json")


def tape(role, search, pin):
    from scripts.discovery import observed_bank

    bank = observed_bank.open_bank(role, search)
    layout = Layout(bank)
    proof = binding(role, bank, layout)
    root = ROOT / role / "issue"
    if layout.rows:
        z = round_grade_issue.open_prices(root, pin, proof)
    else:
        # NumPy cannot memory-map an empty file. All unsupported owners stay in the roster.
        doc = read_receipt(root / "scores.json", pin)
        path = root / "scores.f32"
        require(
            doc["binding"] == proof
            and path.is_file()
            and not path.is_symlink()
            and path.stat().st_size == 0
            and doc["sha256"] == hashlib.sha256().hexdigest(),
            "changed empty issue",
        )
        z = np.empty(proof["shape"], np.float32)
    return bank, layout, z


@torch.inference_mode()
def main():
    from scripts.discovery import observed_bank, observed_bank_io

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("profile", "issue"))
    p.add_argument("role", choices=ROLES)
    p.add_argument("--search", required=True)
    args = p.parse_args()
    root = ROOT / args.role / "issue"
    require(not root.exists() and not root.is_symlink(), "existing issue")
    refit_model.configure()
    with usage.Scope() as scope:
        bank = observed_bank.open_bank(args.role, args.search)
        layout = Layout(bank)
        proof = binding(args.role, bank, layout)
        model = restore()
        q = encode(model, bank.search.sparse, layout)
        n = layout.rows
        windows = (
            [(i, i + 32 * TILE) for i in (n // 16, n // 2, 7 * n // 8)]
            if args.command == "profile" and n >= 256 * TILE
            else [(0, n)]
            if n
            else []
        )
        reader = Retiring(observed_bank_io.Stream(bank, layout), bank.bits)
        z, timings = sweep(q, model, reader, layout, windows, progress=True)
        require(
            proof == binding(args.role, observed_bank.open_bank(args.role, args.search), layout),
            "changed issue source",
        )
        report = dict(
            binding=proof,
            windows=timings,
            allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        if args.command == "issue":
            print("Tape", publish(root, z, report, scope), flush=True)
    print("Sweep", proof["shape"], n, timings, report["allocated_gib"], report["reserved_gib"])
    print(usage.process(), scope.report())


if __name__ == "__main__":
    main()
