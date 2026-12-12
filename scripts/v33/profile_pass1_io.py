"""Counterbalanced CPU-only Pass-1 packing on the registered fold-1 shard."""

from __future__ import annotations

import gc
import hashlib
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from casmi.e2s.kpack import GROUP_OF  # noqa: E402
from casmi.usage import process  # noqa: E402
from casmi.v33.async_pack import pack_mol_scan_host  # noqa: E402
from casmi.v33.pass1_io import visit_pass1_chunks  # noqa: E402
from scripts.v33 import profile_live as p  # noqa: E402


def instances(bags):
    rows, scans = [], []
    for b in bags:
        mc = np.asarray(b.cand_mc_rows, np.int64)
        mc = mc[mc >= 0]
        sids = np.asarray(b.scan_ids[:4], np.int64)
        rows.append(np.repeat(mc, len(sids)))
        scans.append(np.tile(sids, len(mc)))
    return np.concatenate(rows), np.concatenate(scans)


def fingerprint(hosts, spectra, mc, sid):
    """Hash actual payloads only. Unused storage in ragged capacities is uninitialized."""
    h = hashlib.sha256()
    h.update(mc)
    h.update(sid)
    off = np.asarray(spectra.off)
    for lo, hi, host in hosts:
        h.update(repr((lo, hi, host.shape)).encode())
        us = host.meta["unique_sids"]
        peaks = int((off[us + 1] - off[us]).sum())
        buf = host.buf_t.numpy()
        for name, (dt, shape, offset) in host.shape.layout()[0].items():
            if name in GROUP_OF:
                n = int(host.group_offs[GROUP_OF[name]][-1])
            elif name.startswith("s_"):
                n = len(us)
            elif name.startswith("p_"):
                n = peaks
            elif name.startswith(("i_", "m_")) or name in ("n", "chunk_row"):
                n = shape[0]
            else:
                raise ValueError(name)
            width = int(np.prod(shape[1:], dtype=np.int64)) * dt.itemsize
            h.update(buf[offset : offset + n * width])
    return h.hexdigest()


def run(spectra, mc, sid, *, sparse):
    gc.collect()
    ms = p.Heavy3CutMolStore(p.mol_cache(p.SHARED / "data/cache"), persistent=True)
    hosts = []
    gather_s = 0.0

    def pack(lo, hi):
        nonlocal gather_s
        start = perf_counter()
        hosts.append((lo, hi, pack_mol_scan_host(ms, spectra, mc[lo:hi], sid[lo:hi])))
        gather_s += perf_counter() - start

    before = process()
    faults = resource.getrusage(resource.RUSAGE_SELF).ru_majflt
    start = perf_counter()
    visit_pass1_chunks(
        ms, mc, pack, max_slots=160_000, max_pairs=320_000, max_instances=1024, sparse_reads=sparse
    )
    elapsed = perf_counter() - start
    faults = resource.getrusage(resource.RUSAGE_SELF).ru_majflt - faults
    del ms._v33_group_size_cache
    return dict(
        chunks=len(hosts),
        major=faults,
        pack_s=gather_s,
        host_s=elapsed,
        cpu_s=process()["cpu_s"] - before["cpu_s"],
        allocated_mib=sum(host.nbytes for _, _, host in hosts) / (1 << 20),
        sha256=fingerprint(hosts, spectra, mc, sid),
    )


def main():
    shard = p._shard(True)
    if p._sha256(shard) != "2fd4528a5e63691895f5f9a9a0f03da2942d3059ed5187892a24f68ab734d02d":
        raise ValueError("Unexpected fold-1 training shard")
    bags = p.load_joint_bags(shard)
    spectra = p.load_packed_spectra(p.DATA / "pretrain_25k/spectra")
    # Initialize the compiled CPU gather on an owner outside the measurement.
    rows, scans = instances([bags[1]])
    run(spectra, rows[:1], scans[:1], sparse=False)
    subsets = [instances(bags[offset::16]) for offset in (0, 8)]
    baseline = {}
    for iteration, arms in enumerate(zip("ABBA", "BAAB", strict=True)):
        for subset, arm in enumerate(arms):
            rows, scans = subsets[subset]
            result = run(spectra, rows, scans, sparse=arm == "B")
            p._emit("packing", iteration=iteration, subset=subset, arm=arm, instances=len(rows), **result)
            if result["sha256"] != baseline.setdefault(subset, result["sha256"]):
                raise ValueError("CPU pack changed")
    p._emit("complete", **process())


if __name__ == "__main__":
    main()
