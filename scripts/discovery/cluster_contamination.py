"""Readionization and contaminant controls from signed molecular connectivity laws."""

import numpy as np
import torch

from casmi import usage
from scripts.discovery import cluster_issue as src
from scripts.discovery import cluster_validate as held
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = src.ROOT
PREV = "81265144c73907ac79350072b1d5136ae0860046b8d7b9f9fb065a1015ba739c"
NAMES = ("pool10", "pool50", "pool90", "bounded", "both", "agreement", "rare", "joint")


def binding():
    return dict(parent=src.binding(held.FIT), pin=PREV, code=digest(__file__), names=list(NAMES))


def reduce(ll, valid):
    # scan x candidates x two detectors x empirical ion quadrature
    active = valid[:, :, None, None]
    pool = (ll.exp() * active).sum(1, keepdim=True) / active.sum(1, keepdim=True).clamp_min(1)
    z = ll - pool.clamp_min(1e-12).log()
    nominal, fine = z.unbind(2)
    geo = z.mean(2)

    def mixed(a):
        return ((1 - a) * geo.exp() + a).log()

    agreement = nominal.tanh() * fine.tanh()
    arms = (
        mixed(0.1),
        mixed(0.5),
        mixed(0.9),
        2 * (geo * 0.5).tanh(),
        z.amin(2),
        geo * (agreement + 1) * 0.5,
        geo.clamp_min(0),
        ll.mean(2),
    )
    return 8 * torch.stack(arms).mean(-1) * valid


def predict(net, role, scans, graph, positions, head=None):
    tape = src.recipe.cluster_table.Table(role, graph)
    skip = np.isin(positions, tape.skip).any(1)
    pos = torch.as_tensor(positions, device="cuda")
    ns = scans.offset.diff()
    valid = (pos >= 0) & ~torch.tensor(skip, device="cuda")[:, None]
    n, k = pos.shape
    live = torch.where(valid.flatten())[0]
    widths = src.recipe.Fit.widths
    bucket = torch.bucketize(tape.lengths(pos.flatten()[live]), torch.tensor(widths, device="cuda"))
    groups = live[bucket.argsort()].split(bucket.bincount(minlength=len(widths)).tolist())
    axis = torch.arange(int(ns.max()), device="cuda")
    scan_owner = torch.arange(n, device="cuda").repeat_interleave(ns)
    law = torch.zeros((len(scan_owner), k, 2, 128), device="cuda")
    for width, ids in zip(widths, groups, strict=True):
        for group in ids.split(49152 // width):
            if not len(group):
                continue
            slots = pos.flatten()[group]
            keys = group // k
            edges = tape.gather(slots, width)
            graph = net.encode(edges)
            row, off = torch.nonzero(axis[None] < ns[keys, None], as_tuple=True)
            idx = scans.offset[keys[row]] + off
            chunk = min(256, 8192 // width)
            for r, j in zip(row.split(chunk), idx.split(chunk), strict=True):
                obs = scans.observation(j)
                local = src.select(graph, r)
                params = net.parameters_for(local, obs, src.select(edges, r))
                p = net.spectrum(local, obs, tape.schedule(slots[r], width), params)
                law[j, group[r] % k] = p.gather(2, src.recipe.poly.emitter.bins(obs.mz)).log()
    parts = []
    for block in torch.arange(len(law), device="cuda").split(512):
        v = valid[scan_owner[block]]
        ll = law[block]
        parts.append(reduce(ll, v) if head is None else head(ll, v))
    z = torch.cat(parts, 1)
    # Segment reduction avoids subtracting distant FP32 prefix sums.
    scores = (
        torch.segment_reduce(z.transpose(0, 1).contiguous(), "sum", lengths=ns).transpose(0, 1)
        / ns.clamp_min(1)[None, :, None]
    )
    require(torch.isfinite(scores).all().item(), "invalid scores")
    return scores.cpu().numpy(), np.flatnonzero(skip).tolist()


@torch.inference_mode()
def run():
    src.recipe.base.refit_model.configure()
    prior = read_receipt(ROOT / "issue.json", PREV)
    require(prior["binding"] == src.binding(held.FIT), "changed detector")
    old = vars(src.io.load(ROOT / "prices.npz", prior["sha256"]))
    arrays = {}
    with usage.Scope() as scope, torch.autocast("cuda", dtype=torch.bfloat16):
        net = src.models(held.FIT)[0]
        for role, scans, graph, pos, anchor in src.emit.panels():
            require(prior["panels"][role] == src.source.panel_identity(pos, anchor), "changed exposure")
            val, omitted = predict(net, role, scans, graph, pos)
            drift = np.abs(val[-1] - old[role][2])
            print(role, drift.max(), drift.mean(), flush=True)
            require(omitted == prior["excluded"][role] and drift.max() < 0.0001, "lost 42217")
            val[-1] = old[role][2]
            arrays[role] = val
            del graph, scans
    src.io.publish(
        ROOT / "contaminant.json",
        scope,
        binding=binding(),
        panels=prior["panels"],
        excluded=prior["excluded"],
        sha256=src.io.save(ROOT / "contaminant.npz", **arrays),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    run()
