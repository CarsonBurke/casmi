"""One Forward pass per eligible new graph and measurement, with grouped chemistry."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.eval.replay import require
from casmi.usage import Scope, process
from scripts.v33 import response_energies_inputs as data
from scripts.v33 import response_physics as physics

src = physics.source
pack = physics.async_pack


def blocks(pair, nf, *, distinct=125_000, expanded=255_900, instances=750):
    """Bound both graph and graph-times-condition work. Keep all energies together if possible."""
    require(
        len(pair) > 0 and len(nf) == 2 * len(pair) and (np.diff(pair.astype(np.int64)) >= 0).all(),
        "wrong graph or condition axis",
    )
    fragments = nf.reshape(-1, 2).sum(1)
    require(
        (fragments > 0).all() and fragments.max() <= min(distinct, expanded) and instances >= 2,
        "single graph pair out of budget",
    )
    require((np.diff(fragments)[pair[1:] == pair[:-1]] == 0).all(), "inconsistent size in series")
    boundaries = np.r_[0, np.flatnonzero(pair[1:] != pair[:-1]) + 1, len(pair)]
    start = work = unique = 0
    for a, b in zip(boundaries[:-1], boundaries[1:], strict=True):
        cost = int(fragments[a])
        # Exceptional long series cannot enlarge a buffer beyond its grant.
        limit = min(instances // 2, expanded // cost)
        for left in range(a, b, limit):
            stop = min(left + limit, b)
            add = (stop - left) * cost
            if work + add > expanded or unique + cost > distinct or 2 * (stop - start) > instances:
                yield slice(2 * start, 2 * left)
                start = left
                work = unique = 0
            work += add
            unique += cost
    yield slice(2 * start, 2 * len(pair))


def schedule(pair, nf):
    """Each call sees only one owner's conditions per pair. The second call reuses the gather."""
    for sl in blocks(pair, nf):
        ix = np.arange(sl.start // 2, sl.stop // 2)
        first = 2 * ix + (pair[ix].astype(np.int64) & 1)
        yield sl, first, first ^ 1


def bind():
    receipt = json.loads(data.checked(data.ORIGINAL / "receipt.json", data.TRAINING).read_bytes())
    require(receipt["response"] == src.RECEIPT == data.PARENT, "wrong physics parent")
    for code in (physics, src, pack, physics.joint, physics.instance_packing):
        p = Path(code.__file__)
        data.checked(p, receipt["sources"][p.name])
    data.checked(physics.FORWARD, receipt["inputs"]["checkpoint"])
    data.checked(physics.FORWARD.with_name("config.json"), receipt["inputs"]["config"])
    ms = src.MolStore(src.mol_cache())
    require(ms.root.name == receipt["inputs"]["store"] and not ms.computed, "unknown graph store")
    return ms


def prepare(args):
    table = data.cohort(args)
    ms = bind()
    extra = table.filter(~pl.col("selected"))
    pair = extra["pair"].to_numpy()
    ids, rows = data.arrays(extra)
    sp = src.PackedSpectra.load(src.SPECTRA)
    peaks = src.observations(sp, ids)
    slots = src.peak_slots(sp, ids, peaks)
    src._offsets(ms, rows)
    nf = physics.joint.get_mol_group_size_cache(ms).lookup(rows)[3]
    jobs = list(schedule(pair, nf))
    same = extra.filter("same_channel")
    near = same.filter(pl.col("similarity") >= 0.5)
    nd = [np.sum(nf[sl][np.unique(rows[sl], return_index=True)[1]]) for sl, _, _ in jobs]
    report = dict(
        eligible=len(table),
        anchors=len(table) - len(extra),
        extras=len(extra),
        pairs=extra["pair"].n_unique(),
        same_channel=len(same),
        same_near=len(near),
        same_near_pairs=near["pair"].n_unique(),
        near_plus_anchor=near.join(table.filter("selected").select("pair"), on="pair")["pair"].n_unique(),
        acquisitions=len(ids),
        likelihoods=2 * len(ids),
        peaks=len(peaks.mz),
        packed=int((sp.off[ids + 1] - sp.off[ids]).sum()),
        fragments_expanded=int(nf.sum()),
        fragments_gathered=int(sum(nd)),
        max_fragments=int(max(nd)),
        max_expanded=int(max(nf[sl].sum() for sl, _, _ in jobs)),
        max_instances=max(int(sl.stop - sl.start) for sl, _, _ in jobs),
        blocks=len(jobs),
        baseline_blocks=len(list(src.blocks(nf))),
        ids=src.digest(ids),
        rows=src.digest(rows),
        slots=src.digest(slots),
    )
    return src.Inputs(ms, sp, ids, rows, peaks.off, slots, report), jobs, peaks.mz


@torch.no_grad()
def project(model, d, jobs, device):
    require(not model.training, "unfrozen scorer")
    obs = np.empty((len(d.slots), 2, len(physics.OBS_CHANNELS)), np.float32)
    g = np.empty((len(d.ids), 2, len(physics.GLOBAL_CHANNELS)), np.float32)
    seen = np.zeros(len(d.ids), bool)
    start = time.monotonic()
    for i, ((sl, first, second), host) in enumerate(physics.prefetch(d.ms, d.spectra, d.ids, d.rows, jobs)):
        for q in (first, second):
            require(not seen[q].any(), "duplicate acquisition")
            if q is first:
                batch = pack.materialize_host_batch_to_device(host, device)
            else:
                batch = pack.pack_subset_from_host_batch(
                    host, d.rows[sl], np.repeat(d.ids[q], 2), d.spectra, device
                )
            dest, values, glob = physics._forward(model, batch, d.ids, q, d.off, d.slots, device)
            del batch
            obs[dest] = values
            g[q] = glob
            seen[q] = True
        if (i + 1) % 32 == 0:
            print("energy", i + 1, len(jobs), round(time.monotonic() - start, 3), process(), flush=True)
    require(seen.all(), "missing acquisition")
    return obs, g


def main():
    parser = data.arguments()
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    target = data.TARGET / args.role
    require(not args.export or not target.exists() or not any(target.iterdir()), "already exported")
    start = time.monotonic()
    with Scope() as scope:
        d, jobs, mz = prepare(args)
        print(json.dumps(dict(geometry=d.bindings, usage=process(), scope=scope.report())), flush=True)
        if not args.export:
            return
        device = torch.device("cuda")
        model = physics.load_forward_checkpoint(physics.FORWARD, device).eval().requires_grad_(False)
        loaded = time.monotonic()
        obs, g = project(model, d, jobs, device)
        end = time.monotonic()
    metadata = dict(
        schema=data.SCHEMA,
        role=args.role,
        cohort=args.cohort,
        seal=args.seal,
        training=data.TRAINING,
        obs_channels=physics.OBS_CHANNELS,
        global_channels=physics.GLOBAL_CHANNELS,
        candidate_order=["x", "y"],
        scan_order="eligible new rows in cohort order, s,t interleaved",
        adapter=data.sha(Path(__file__)),
        reader=data.sha(data.__file__),
        inputs=d.bindings,
        run=dict(
            load_s=loaded - start,
            score_s=end - loaded,
            peak_cuda_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            usage=process(),
            scope=scope.report(),
        ),
    )
    receipt = physics.publish(target, {"obs": obs, "global": g, "off": d.off, "mz": mz}, metadata)
    print(json.dumps(dict(receipt=receipt, run=metadata["run"], path=str(target))), flush=True)


if __name__ == "__main__":
    main()
