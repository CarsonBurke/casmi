"""Ordered matching alone, at real development masses. Run under cpujob or mlq.

The dense table is already resident, so its construction is excluded. Queries
are either the original precursor fraction sweep or observed scan coordinates,
not fitted model selections. Both arms receive the same rows and windows.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from casmi.e2s import gpumatch  # noqa: E402
from casmi.v33.async_pack import pack_mol_scan_host  # noqa: E402
from casmi.v33.ion_index import IonIndex  # noqa: E402
from scripts.v33 import profile_live as profile  # noqa: E402

# Host reconstruction of 36028. Order is shard position, mass rows, valid
# ion lanes, matched edges at 64 evenly spaced precursor fractions.
ROSTER = (
    (0, 80000, 2829443, 9140),
    (2, 32768, 531885, 1500),
    (3, 32768, 774257, 4144),
    (4, 32768, 606827, 1368),
)
SHARD_SHA = "a98561123eaf2a95e84e9563084df6257ea8a1d19234b1c480f058ec28145268"
# Each digest binds ordered input tensors AND the CPU reference edges.
EXPECTED = {
    (0, "fractions"): "25e69ed9d2e475f9d89864edbeac22605951102841a065fe94bbd20f8e4f64c7",
    (0, "observed"): "dccd7ff3ac97ec5626f24f1ab1feafe1c047db6e71779d86d880d5da6a5eda82",
    (2, "fractions"): "4f2b3596876a57a64d59923f029c522e2cd73bf9afe45ae80a3f04cb53cfdaff",
    (2, "observed"): "674ac8e74e234343d7dfaf3e917b0174f20e7e39e9ba5e4f8eb9bb840984d4e3",
    (3, "fractions"): "c846635f49ef86c743a0669d37935c8b1800056e8e5fe5def8ab2d3d4f02f65d",
    (3, "observed"): "88ee90d21df989019886b367e1c76065f7554ebaeb2f1e41839c4cdcb84d577c",
    (4, "fractions"): "3bad570b42c628b2801930057dea9b4cf4cc7b9560f7b7e7f6f2ecb52f783e34",
    (4, "observed"): "6d42a4d181afed422939018e03c0a4261242602d1a015750894faa926daf77a1",
}
MIB = 1024**2
VRAM_MIB = 2400


def _smi(query: str) -> str:
    return subprocess.check_output(
        ["nvidia-smi", "--format=csv,noheader,nounits", query],
        text=True,
        timeout=5,
    ).strip()


def _process_mib() -> int:
    for row in _smi("--query-compute-apps=pid,used_memory").splitlines():
        pid, mib = row.split(",")
        if int(pid) == os.getpid():
            return int(mib)
    raise RuntimeError("CUDA process memory unavailable")


def _limit_device() -> None:
    free = int(_smi("--query-gpu=memory.free"))
    if free < 4352:
        raise RuntimeError(f"Insufficient desktop headroom ({free} MiB free)")
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    context = _process_mib()
    cap = min(800, VRAM_MIB - context - 384)
    if cap < 512:
        raise RuntimeError(f"CUDA context used {context} MiB, insufficient allocator headroom")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(cap * MIB / total)
    profile._emit("device", free_mib=free, initial_mib=context, allocator_limit_mib=cap)


def _digest(*tensors: torch.Tensor) -> str:
    h = hashlib.sha256()
    for t in tensors:
        data = t.cpu().contiguous().numpy()
        h.update(f"{data.dtype}:{data.shape}".encode())
        h.update(memoryview(data).cast("B"))
    return h.hexdigest()


def _inputs(ms, spectra, bag, rows, valid_count):
    """Use the same formula and instance expansion as the full scorer."""
    scan = int(bag.scan_ids[0])
    mols = bag.cand_mc_rows[:128]
    if len(mols) != 128 or len(bag.scan_ids) < 2:
        raise ValueError("Changed K128 multi-scan roster")
    host = pack_mol_scan_host(ms, spectra, mols, np.repeat(scan, len(mols)))
    raw = gpumatch.count_rows(host.shape.views(host.buf_t), host.shape)
    rs = raw["row_spec"][:80000].long()
    mass = raw["row_mass"][:80000]
    charge = raw["spec_charge"]
    carrier = raw["spec_carrier_mass"]
    dense, valid = gpumatch.item_table(
        mass,
        raw["row_h"][:rows],
        raw["row_o"][:rows],
        charge[rs],
        carrier[rs],
        raw["spec_carrier_h"][rs],
        raw["spec_pmz"][rs],
        n_items=64,
        c=raw["row_c"][:rows],
        n=raw["row_n"][:rows],
    )
    if len(rs) != rows or int(valid.sum()) != valid_count:
        raise ValueError("Mass sample differs from 36028")
    lo, hi = spectra.off[scan : scan + 2]
    selected = np.argsort(-spectra.w[lo:hi], kind="stable")[:64]
    queries = {
        "fractions": torch.linspace(0.01, 0.99, 64, dtype=torch.float64) * raw["spec_pmz"][0],
        "observed": torch.from_numpy(spectra.mz[lo:hi][selected]).double(),
    }
    return (mass, charge, carrier, dense, valid, rs), queries


def _measure(old, inputs, query, *, cuda, blocks):
    mass, charge, carrier, dense, valid, rs = inputs
    table = IonIndex(mass, charge, carrier, 64)
    inst = torch.arange(128, device=mass.device).repeat_interleave(len(query))
    mz = query.repeat(128)
    methods = {
        "A": (old._match_absent_queries, dense),
        "B": (profile.live._match_absent_queries, table),
    }
    timings = {a: [] for a in methods}
    events = {a: [] for a in methods}
    reference = None
    if cuda:
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
    for j, arm in enumerate(("AB" if cuda else "") + "ABBA" * blocks):
        method, ions = methods[arm]
        if cuda:
            start.record()
        t = time.perf_counter()
        result = method(ions, valid, rs, inst, mz, tol_da=0.015, ppm_tol=20.0)
        if cuda:
            stop.record()
            stop.synchronize()
        ms = (time.perf_counter() - t) * 1000
        if j >= 2 or not cuda:
            timings[arm].append(ms)
            if cuda:
                events[arm].append(start.elapsed_time(stop))
        if reference is None:
            reference = result
        elif not all(torch.equal(x, y) for x, y in zip(reference, result, strict=True)):
            raise ValueError(f"{arm} changed matched edges or their order")
        del result
    return reference, timings, events


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=["cpu", "cuda"])
    args = parser.parse_args()
    cuda = args.device == "cuda"
    torch.set_num_threads(1)
    shard = profile._shard(False)
    if profile._sha256(shard) != SHARD_SHA:
        raise ValueError("Registered development shard changed")
    old = profile._original()
    files = (ROOT / profile.MODULE, ROOT / "src/casmi/models/v33/ion_index.py", Path(__file__).resolve())
    profile._emit(
        "setup",
        baseline=profile.BASE,
        shard=SHARD_SHA,
        device=args.device,
        sha256={p.name: profile._sha256(p) for p in files},
    )
    spectra = profile.load_packed_spectra(shard.parent / "spectra")
    bags = profile.load_joint_bags(shard)
    ms = profile.Heavy3CutMolStore(profile.mol_cache(profile.SHARED / "data/cache"), persistent=True)
    blocks = 4 if cuda else 1
    totals = {}
    if cuda:
        _limit_device()
    for index, rows, count, expected_edges in ROSTER:
        host, queries = _inputs(ms, spectra, bags[index], rows, count)
        inputs = tuple(x.to(args.device) for x in host)
        for label, q in queries.items():
            ref, wall, events = _measure(old, inputs, q.to(args.device), cuda=cuda, blocks=blocks)
            digest = _digest(*host, q, *ref)
            if label == "fractions" and len(ref[0]) != expected_edges:
                raise ValueError("Changed precursor sweep match count")
            if digest != EXPECTED[index, label]:
                raise ValueError(f"{index} {label}: input or edge mismatch against CPU digest {digest}")
            ratio = sum(wall["A"]) / sum(wall["B"])
            totals.setdefault(label, np.zeros(2))
            totals[label] += [sum(wall[x]) for x in "AB"]
            profile._emit(
                "case",
                position=index,
                condition=label,
                rows=rows,
                valid=count,
                queries=128 * len(q),
                edges=len(ref[0]),
                sha256=digest,
                wall_ms=wall,
                event_ms=events if cuda else None,
                speedup=ratio,
            )
            del ref
        del inputs, host
        if cuda:
            used = _process_mib()
            profile._emit(
                "memory",
                process_mib=used,
                max_allocated_mib=torch.cuda.max_memory_allocated() / MIB,
                max_reserved_mib=torch.cuda.max_memory_reserved() / MIB,
            )
            if used > VRAM_MIB:
                raise RuntimeError("VRAM budget exceeded")
    for label, (a, b) in totals.items():
        profile._emit("aggregate", condition=label, wall_ms=dict(A=a, B=b), speedup=a / b)


if __name__ == "__main__":
    main()
