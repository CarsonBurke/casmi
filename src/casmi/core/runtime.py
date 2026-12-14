from __future__ import annotations

import multiprocessing as mp
import os
import resource
import sys
import time

DEADLINE_ENV = "CASMI_DEADLINE_EPOCH"
SHARD_WORKERS_ENV = "CASMI_SHARD_WORKERS"
_CLEAN_FORKSERVER_CTX = None


def mp_context_clean():
    global _CLEAN_FORKSERVER_CTX
    if _CLEAN_FORKSERVER_CTX is not None:
        return _CLEAN_FORKSERVER_CTX
    methods = mp.get_all_start_methods()
    if "forkserver" in methods:
        ctx = mp.get_context("forkserver")
        ctx.set_forkserver_preload([])
        _CLEAN_FORKSERVER_CTX = ctx
        return ctx
    ctx = mp.get_context("spawn")
    _CLEAN_FORKSERVER_CTX = ctx
    return ctx


def deadline_epoch() -> float | None:
    raw = os.environ.get(DEADLINE_ENV, "").strip()
    if not raw:
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    return val if val > 0.0 else None


def deadline_remaining_s(margin_s: float = 0.0) -> float | None:
    epoch = deadline_epoch()
    if epoch is None:
        return None
    return epoch - time.time() - margin_s


def deadline_exceeded(margin_s: float = 0.0) -> bool:
    rem = deadline_remaining_s(margin_s=margin_s)
    return rem is not None and rem <= 0.0


def shard_workers(default: int = 2) -> int:
    raw = os.environ.get(SHARD_WORKERS_ENV, "").strip()
    if not raw:
        return max(1, int(default))
    try:
        val = int(raw)
    except ValueError:
        return max(1, int(default))
    return max(1, val)


def rss_stats_mb() -> dict[str, float]:
    scale = 1.0 / (1024.0 * 1024.0) if sys.platform == "darwin" else 1.0 / 1024.0
    self_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * scale
    child_mb = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) * scale
    return {"self_mb": round(self_mb, 1), "children_max_mb": round(child_mb, 1)}
