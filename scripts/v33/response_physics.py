"""Export one FoldA Forward evaluation per measured scan and candidate graph.

The columns always follow x,y, even on the second acquisition. Two calls may
share a sorted molecule gather, never the measured spectrum or its scores.
"""

from __future__ import annotations

import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from casmi.compile_cache import grant
from casmi.eval.replay import require
from casmi.usage import Scope, process
from casmi.v33 import async_pack, instance_packing
from casmi.v33 import joint_forward_pairformer as joint
from scripts.v33 import response_physics_inputs as source
from scripts.v33.blind_split import FORWARD, _sha
from scripts.v33.response_inputs import publish
from scripts.v33.train_joint_v33 import load_forward_checkpoint

ROOT = Path("data/tmp/v34_physics_20261211")
OBS_CHANNELS = (
    "matched",
    "posterior",
    "llr",
    "peak_ll",
    "p_pred",
    "log_p_pred",
    "missing",
    "w_safe",
    "ll_norm",
    "intensity_residual",
    "water",
    "nl64",
    "cut_depth",
    "edge_entropy",
    "ll_obs",
    "ll_fwd",
)
GLOBAL_CHANNELS = ("ll_fwd", "ll_obs", "unmatched_mass", "smooth_log_m")


def selection(off, slots, queries, expected_ids, meta):
    """Map source ion slots into two independent instance rows per acquisition."""
    actual = meta["unique_sids"][meta["inst_to_uspec"]]
    require(np.array_equal(actual, np.repeat(expected_ids, 2)), "instance scan order changed")
    lengths = off[queries + 1] - off[queries]
    local = np.repeat(np.arange(len(queries)), lengths)
    dest = off[queries[local]] + np.arange(len(local)) - (np.cumsum(lengths) - lengths)[local]
    pick = slots[dest, None]
    counts = meta["inst_peak_counts"].reshape(-1, 2)[local]
    require((pick >= 0).all() and (pick < counts).all(), "peak outside acquisition")
    index = meta["inst_peak_starts"].reshape(-1, 2)[local] + pick
    return dest, index, local


def extract(result, n_queries, index, local):
    """Select measured ions without matching floating point masses a second time."""
    g = torch.stack([result[key][: 2 * n_queries].float() for key in GLOBAL_CHANNELS], -1).reshape(-1, 2, 4)
    idx = torch.as_tensor(index, device=g.device)
    owner = torch.as_tensor(local, device=g.device)
    p = result["obs_p_pred"][idx].float()
    missing = p == 0
    logp = torch.where(missing, 0.0, torch.log(p.clamp_min(1e-18)))
    attrib = result["obs_attrib_6"][idx].float()
    raw = torch.stack(
        (
            result["obs_peak_matched"][idx],
            result["obs_peak_explained"][idx],
            result["obs_peak_llr"][idx],
            result["obs_peak_ll"][idx],
            p,
            logp,
            missing.float(),
            result["obs_w_safe"][idx],
        ),
        -1,
    )
    obs = torch.cat((raw, attrib, g[owner, :, 1:2], g[owner, :, :1]), -1)
    # One device-to-host synchronization per inference. Never transfer padded rows.
    values = torch.cat((obs.reshape(-1), g.reshape(-1))).float().cpu().numpy()
    require(np.isfinite(values).all(), "nonfinite observed or global evidence")
    return values[: obs.numel()].reshape(len(index), 2, len(OBS_CHANNELS)), values[obs.numel() :].reshape(
        n_queries, 2, -1
    )


def prefetch(ms, sp, ids, rows, batches):
    """Read and sort each graph once. Keep at most two future gathers."""

    def prepare(job):
        sl, first, _ = job
        mols = rows[sl]
        ms.read_ahead(mols, threads=1, compute=False)
        return async_pack.pack_mol_scan_host(ms, sp, mols, np.repeat(ids[first], 2))

    workers = min(2, grant() - 1)
    if workers < 1:
        for job in batches:
            yield job, prepare(job)
        return
    jobs = iter(batches)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        work = deque()
        for j in jobs:
            work.append((j, pool.submit(prepare, j)))
            if len(work) == workers + 1:
                job, future = work.popleft()
                yield job, future.result()
        for job, future in work:
            yield job, future.result()


def schedule(ms, rows, paired):
    """Each call contains at most one spectrum of each pair. Mix directions across batches."""
    source._offsets(ms, rows)
    cache = joint.get_mol_group_size_cache(ms)
    nf = cache.lookup(rows)[3]
    for sl in source.blocks(nf):
        which = np.arange(sl.start // 2, sl.stop // 2)
        if paired:
            a = 2 * which + (which & 1)
            yield sl, a, a ^ 1
        else:
            yield sl, which, None


def _forward(model, pack, ids, queries, off, slots, device):
    batch, matching, meta = pack
    dest, index, local = selection(off, slots, queries, ids[queries], meta)
    with torch.amp.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
        result = joint.score_bag_candidates_differentiable(
            model,
            batch,
            matching,
            edges=meta["edges_cap"],
            hits=4,
            identical_numerics=False,
            return_pred_ions=False,
            return_absent_state=False,
        )
    obs, global_values = extract(result, len(queries), index, local)
    return dest, obs, global_values


@torch.no_grad()
def _score(model, ms, sp, ids, rows, off, slots, device, *, paired):
    require(not model.training and len(ids) > 0, "expected a frozen model and at least one acquisition")
    require(rows.shape == (len(ids) * (1 if paired else 2),) and not len(rows) % 2, "wrong graph axis")
    require(
        off.shape == (len(ids) + 1,) and off[0] == 0 and off[-1] == len(slots) and (np.diff(off) >= 0).all(),
        "wrong ion axis",
    )
    obs = np.empty((len(slots), 2, len(OBS_CHANNELS)), np.float32)
    g = np.empty((len(ids), 2, len(GLOBAL_CHANNELS)), np.float32)
    seen = np.zeros(len(ids), bool)
    batches = list(schedule(ms, rows, paired))
    start = time.monotonic()
    for i, ((sl, first, second), host) in enumerate(prefetch(ms, sp, ids, rows, batches)):
        for queries in (first, second):
            if queries is None:
                continue
            require(not seen[queries].any(), "query repeated in physical export")
            if queries is first:
                pack = async_pack.materialize_host_batch_to_device(host, device)
            else:
                # Only molecule columns are copied. The new scan header and all
                # peaks are filled from the requested sids, independently.
                pack = async_pack.pack_subset_from_host_batch(
                    host, rows[sl], np.repeat(ids[queries], 2), sp, device
                )
            dest, values, globals_ = _forward(model, pack, ids, queries, off, slots, device)
            obs[dest] = values
            g[queries] = globals_
            seen[queries] = True
            del pack
        if (i + 1) % 32 == 0:
            print("physics", i + 1, len(batches), round(time.monotonic() - start, 3), process(), flush=True)
    require(seen.all(), "missing acquisition")
    return obs, g


def score_queries(model, ms, spectra, ids, rows, peaks, device):
    """Independent transfer API. Supply [query,2] rows and one selected observation list."""
    ids = np.asarray(ids, dtype=np.int64)
    rows = np.asarray(rows, dtype=np.int64)
    require(ids.ndim == 1 and rows.shape == (len(ids), 2), "expected two candidates per observation")
    spectra.check(ids)
    slots = source.peak_slots(spectra, ids, peaks)
    return _score(model, ms, spectra, ids, rows.ravel(), peaks.off, slots, torch.device(device), paired=False)


def main():
    require(not ROOT.exists() or not any(ROOT.iterdir()), "physical export exists")
    torch.set_num_threads(1)
    device = torch.device("cuda")
    start = time.monotonic()
    with Scope() as scope:
        data = source.inputs()
        report = source.geometry(data)
        require(report["empty"] == 5 and report["fragments"] == 16_508_115, "changed geometry")
        model = load_forward_checkpoint(FORWARD, device).eval().requires_grad_(False)
        loaded = time.monotonic()
        print("ready", report, process(), flush=True)
        obs, g = _score(
            model, data.ms, data.spectra, data.ids, data.rows, data.off, data.slots, device, paired=True
        )
        end = time.monotonic()
    metadata = dict(
        schema="casmi.v34.physics.v1",
        pairs=data.bindings["pairs"],
        response=source.RECEIPT,
        obs_channels=OBS_CHANNELS,
        global_channels=GLOBAL_CHANNELS,
        candidate_order=["x", "y"],
        scan_order="s,t interleaved in pairs.parquet, obs follows off.npy",
        dtype="float32",
        forward="FoldA stage1 EMA BF16",
        n_forward_instances=2 * len(data.ids),
        run=dict(
            load_s=loaded - start,
            score_s=end - loaded,
            peak_cuda_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            usage=process(),
            scope=scope.report(),
        ),
        sources={
            p.name: _sha(p)
            for p in map(
                Path,
                [__file__, source.__file__, async_pack.__file__, joint.__file__, instance_packing.__file__],
            )
        },
        **report,
    )
    receipt = publish(ROOT, {"obs": obs, "global": g}, metadata)
    print(json.dumps(dict(receipt=receipt, run=metadata["run"], path=str(ROOT))), flush=True)


if __name__ == "__main__":
    main()
