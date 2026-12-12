"""Freeze inverse scores for the entire released cross-donor grammar without answers."""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse.refit import unpack
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_bits as bits
from scripts.discovery import isomer_grade_issue as issuer
from scripts.discovery import panel_nested, refit_model, refit_spectra
from scripts.discovery.frontier_real import require

RELEASE = "554b1a8548f67c52ef71623e35340b149e63543af98b3387d6423a072a11053d"
ISSUER = "de6eaeca99887f6a339707e21e56b5221ce086879760a6ea6fc5ae60c7db8019"
FIT = "562a17e0bb62d6205f2d82cabbc74d66d275b031cde732ae318f74182cf40b9b"
ROOT = grammar.ROOT
TILE = 4096


def support(*, judge=False):
    raw = (ROOT / "release.json").read_bytes()
    require(grammar.sha(raw) == RELEASE, "unknown support")
    release = json.loads(raw)
    arr = ROOT / "released.npz"
    require(
        release["allow_promotion"] is False
        and release["oracle_inventory"] is True
        and release["issuer"] == ISSUER
        and release["released"] == grammar.digest(arr),
        "wrong release",
    )
    with np.load(arr, allow_pickle=False) as f:
        data = dict(f) if judge else {k: f[k] for k in ("owners", "off", "group")}
    off, group = data["off"], data["group"]
    require(
        grammar.sha(data["owners"]) == grammar.DRAFT
        and group.shape == (79,)
        and off.shape == (62,)
        and off[0] == 0
        and off[-1] == release["unique"]
        and (np.diff(off) >= 0).all()
        and np.array_equal(np.unique(group), np.arange(61))
        and np.diff(off)[group].sum() == release["comparisons"],
        "inconsistent support",
    )
    return data, release


def windows(group, off, tile):
    """Project each distinct candidate once. Include all formula rows it can serve."""
    start, end = off[group], off[group + 1]
    offsets = np.r_[0, np.cumsum(end - start)]
    for lo in range(0, off[-1], tile):
        hi = min(lo + tile, off[-1])
        queries = np.flatnonzero((end > lo) & (start < hi) & (end > start))
        slices = []
        for i in queries:
            a, b = max(start[i], lo), min(end[i], hi)
            offset = offsets[i] + a - start[i]
            slices.append((slice(a - lo, b - lo), slice(offset, offset + b - a)))
        yield slice(lo, hi), queries, slices


def observed(plan, owners):
    release = refit_spectra.load()
    require(release.sha256 == grammar.protocol.SPECTRA, "wrong measurement source")
    ix = np.searchsorted(release.owners, owners)
    require(
        np.array_equal(release.owners[ix], owners) and np.isin(owners, plan.rows(0)[:, 1]).all(),
        "wrong measurement axis",
    )
    ptr = release.indptr
    lengths = np.diff(ptr)[ix]
    local = np.arange(lengths.max())[None]
    valid = local < lengths[:, None]
    addr = np.where(valid, ptr[ix, None] + local, 0)
    idx = torch.tensor(np.where(valid, release.indices[addr], release.width), device="cuda", dtype=torch.long)
    val = torch.tensor(np.where(valid, release.values[addr], 0), device="cuda", dtype=torch.bfloat16)
    return idx, val.float()


@torch.inference_mode()
def run():
    start = perf_counter()
    data, release = support()
    group, off = data["group"], data["off"]
    plan = panel_nested.Plan()
    network = issuer.load(plan, FIT)["catalogue"]
    indices, weights = observed(plan, data["owners"])
    q = network.spectrum(indices, weights)[0]
    q = torch.cat((q, q.mean(0, keepdim=True)), 0)
    read = ROOT / "bits.u8"
    require(
        read.stat().st_size == off[-1] * bits.WIDTH
        and not read.is_symlink()
        and grammar.digest(read) == release["bits"],
        "changed fingerprints",
    )
    packed = np.memmap(read, mode="c", dtype=np.uint8, shape=(off[-1], bits.WIDTH))
    tensor = torch.from_numpy(packed).cuda()
    shifts = torch.arange(7, -1, -1, device="cuda").byte()
    scores = torch.full((2, release["comparisons"]), torch.nan, device="cuda")
    tiles = list(windows(group, off, TILE))
    gather = torch.tensor(np.concatenate([np.r_[ids, len(group)] for _, ids, _ in tiles]), device="cuda")
    qt = q[gather]
    torch.cuda.synchronize()
    uploaded = perf_counter()
    index = 0
    rectangular = 0
    for sl, ids, slices in tiles:
        rows = network.candidate(unpack(tensor[sl], shifts).float())
        count = len(ids) + 1
        values = qt[index : index + count] @ rows.T
        rectangular += values.numel()
        index += count
        for j, (inside, out) in enumerate(slices):
            scores[0, out] = values[j, inside]
            scores[1, out] = values[-1, inside]
    tensor_scores = scores.cpu().numpy()
    projected = perf_counter()
    require(np.isfinite(tensor_scores).all() and index == len(gather), "missing candidate scores")
    path = ROOT / "scores.f32"
    with path.open("xb") as output:
        output.write(tensor_scores)
    return dict(
        support=RELEASE,
        fit=FIT,
        trainer=grammar.digest(issuer.__file__),
        code=grammar.digest(__file__),
        measurements=grammar.protocol.SPECTRA,
        sha256=grammar.digest(path),
        tile=TILE,
        rectangular=rectangular,
        queries=grammar.sha(q.cpu().numpy()),
        count=release["comparisons"],
        load_s=uploaded - start,
        score_s=projected - uploaded,
        allow_promotion=False,
    )


if __name__ == "__main__":
    refit_model.configure()
    with usage.Scope() as scope:
        report = run()
    report.update(
        scope=scope.report(),
        process=usage.process(),
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    print(json.dumps(report))
    grammar.stamp(ROOT / "scores.json", report)
