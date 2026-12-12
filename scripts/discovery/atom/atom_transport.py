"""Score full mixed menus by moving candidate-specific messages along measured reactions."""

import json
import math
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn

from casmi import metric, usage
from casmi.inverse import ion_transport as flow
from scripts.discovery import atom_council_train as council
from scripts.discovery import atom_events as events
from scripts.discovery import atom_intervene as mixed
from scripts.discovery import atom_joint_geometry as geo
from scripts.discovery import guided_joint_store as bank
from scripts.discovery.refit_model_data import digest, require, sha

NAME = "transport"
MODULES = (flow, events, *events.MODULES, council, mixed, geo, bank, geo.guided, geo.local, geo.geo)
ROOT = geo.ROOT.with_name("discovery_atom_transport_20261212")
BATCH = council.BATCH
ACCUM = council.ACCUM
EPOCHS = 24
WIDTH = bank.WIDTH
PIN = "1b564d250f2e36e83c4d0b8d2eca37ab50488a30f065b4c784c49bd9a5e8e5d8"
VERIFIED = "c369108a0c046326c480a1cb6df5a2975e209e8fcb09aa370a524864b5c5503f"


class Deposition(nn.Module):
    """Intercept the K2 physical field before the original final comparison."""

    def forward(self, field, probe, influence, score, live, controls=False):
        return field, score, live


class Reader(events.Reader):
    def __init__(self):
        super().__init__(events.reader.base.AtomIon(d=256, graph_layers=7, scan_layers=6))
        self.competition = Deposition()
        self.transport = flow.Transport()
        self.outside = nn.Sequential(nn.Linear(256, 96), nn.SiLU(), nn.Linear(96, 1))

    def molecules(self, g):
        # The independent reader is also evaluated conditionally on the incumbent.
        if len(g) == 2:
            return super().molecules(g)
        return events.reader.Reader.molecules(self, g)

    def scores(self, z, s, controls=False):
        atom, ion, field, initial, live = super().scores(z, s)
        return atom, ion, *self.transport(field, s.probe, s.query, s.influence, initial, live, controls)

    def training_scores(self, z, s, valid):
        graph, global_, joint = self.scores(z, s)
        outside = self.outside(16 * s.vector).squeeze(-1).float()
        return (
            graph.masked_fill(~valid, -1e6),
            global_.masked_fill(~valid, -1e6),
            flow.decision(joint, valid, outside),
        )


def model():
    return Reader()


def examples(x):
    """A complete primary population plus explicit intervention roles."""
    ids = np.arange(len(x.owners))
    h = (ids.astype(np.uint64) + 1) * np.uint64(0x9E3779B97F4A7C15)
    # Separate samples by role. No random control removes a known leading truth.
    live = (x.original >= 0) & (x.original < 15)
    drop = np.where(live, x.original + 1, 0)
    random = 1 + ((h >> 20) % 15).astype(np.int64)
    masked = x.target(drop)
    recovered = live & (masked < WIDTH)
    require((masked[recovered] >= 128).all(), "duplicate recovered identity")
    chunks = []
    for role, k, keep in [
        (0, 0, ids >= 0),
        (1, drop, recovered),
        (2, drop, live & ~recovered & ((h & 7) == 0)),
        (3, random, ((h & 7) == 1) & (random != drop)),
    ]:
        view = x.view(k)
        q = ids[keep]
        chunks.append((np.full(len(q), role, np.int8), q, view.target[q], view.position[q]))
        del view
    return tuple(np.concatenate(a) for a in zip(*chunks, strict=True))


def binding():
    return dict(
        sources={m.__name__: digest(m.__file__) for m in MODULES},
        code=digest(__file__),
        shared=council.binding(),
        geometry=VERIFIED,
        bank=PIN,
        width=WIDTH,
        epochs=EPOCHS,
        batch=BATCH,
        accum=ACCUM,
        patience=4,
    )


def auxiliary(scores, y, keep):
    return ((scores.logsumexp(1) - scores.gather(1, y[:, None]).squeeze(1)) * keep).mean()


class Fit(council.Fit):
    def __init__(self):
        super().__init__()
        from scripts.discovery.rotation_grade_issue import read_receipt

        cert = read_receipt(geo.ROOT / "verify.json", VERIFIED)
        require(
            cert["program"] == digest(geo.__file__)
            and bank.H == cert["local"] == geo.H
            and bank.G == cert["guided"] == geo.G
            and bank.STRIDE == geo.STRIDE,
            "invalid geometry",
        )
        x = bank.load(PIN)
        require(sha(x.owners) == self.axis["owners"] and len(x.owners) == bank.N, "changed owners")
        role, owner, target, position = examples(x)
        held = x.held[owner]
        self.axis.update(
            bank=PIN,
            owners_expanded=sha(owner),
            role=sha(role),
            target=sha(target),
            position=sha(position),
            train=np.bincount(role[~held]).tolist(),
            validation=np.bincount(role[held]).tolist(),
        )
        self.role = role

        def gpu(v):
            return torch.as_tensor(v, device="cuda")

        self.unpadded = gpu(np.flatnonzero(~held))
        self.val = gpu(np.flatnonzero(held))
        self.target = gpu(target)
        self.width = WIDTH
        self.valid = gpu(position >= 0)
        self.all_pos = gpu(position)
        self.slots = torch.empty((BATCH, WIDTH), device="cuda", dtype=torch.long)
        self.measurements = mixed.Mapped(self.measurements, gpu(owner))
        self.fine = tuple(mixed.Mapped(a, self.measurements.owners) for a in self.fine)
        del position
        self.graph = geo.join(geo.sources(self.graph))
        n = len(self.all_pos)
        self.all_lengths = torch.empty(n, device="cuda", dtype=torch.long)
        for q in torch.arange(n, device="cuda").split(4096):
            length = self.graph.lengths(self.all_pos[q].flatten()).view(len(q), WIDTH)
            require(torch.equal(length > 0, self.valid[q]), "missing physical graph")
            self.all_lengths[q] = length.amax(1).long()
        require(self.all_lengths.max() <= max(council.base.BUCKETS), "unsupported molecule")
        net = model().cuda()
        net.background.copy_(self.net.background)
        self.net = net
        self.optimizer = torch.optim.AdamW(
            net.parameters(), lr=self.rate, betas=(0.9, 0.95), weight_decay=0.025, fused=True, capturable=True
        )
        count = EPOCHS * math.ceil(len(self.unpadded) / (BATCH * ACCUM))
        t = torch.arange(1, count + 1, device="cuda") / count
        self.rates = 0.0004 * torch.where(
            t < 0.04, t / 0.04, 0.55 + 0.45 * torch.cos((t - 0.04) * math.pi / 0.96)
        )
        self.axis.update(parameters=sum(p.numel() for p in net.parameters()))

    def epoch(self, limit=None):
        extra = (-len(self.unpadded)) % (BATCH * ACCUM)
        added = torch.randperm(len(self.unpadded), device="cuda")[:extra]
        self.rows = torch.cat((self.unpadded, self.unpadded[added]))
        self.positions = self.all_pos[self.rows]
        self.lengths = self.all_lengths[self.rows]
        return super().epoch(limit)

    def backward(self, length):
        ids = self.ids
        draw = torch.randint(8, (BATCH,), device="cuda")
        x = self.measurements.get(ids, draw)
        g = self.graph.gather(self.slots.flatten(), length)
        target = self.target[ids]
        live = target < WIDTH
        address = target.clamp_max(WIDTH - 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.net.molecules(g)
            s = self.net.measurements(x)
            a, b, c = self.net.training_scores(z, s, self.valid[ids])
            primary = nn.functional.cross_entropy(c, target)
            # Null examples have no positive graph in this slate. Exclude their
            # placeholder vectors from both directions of contrastive alignment.
            true = z.vector[torch.arange(BATCH, device="cuda") * WIDTH + address]
            sim = (s.vector @ true.T).float() * 32
            sim = sim.masked_fill(~(live[:, None] & live[None]), -1e6)
            pair = (((sim.logsumexp(0) + sim.logsumexp(1)) * 0.5 - sim.diagonal()) * live).mean()
            index = self.fine[0][ids].long()
            weight = self.fine[1][ids].float().masked_fill(index >= 49152, 0.0)
            weight = weight / weight.sum(1, keepdim=True).clamp_min(1e-12)
            logp = (self.net.decode(50 * true).float() + self.net.background).log_softmax(1)
            fine = (-(logp.gather(1, index.clamp_max(49151)) * weight).sum(1) * live).mean()
            losses = torch.stack(
                (auxiliary(a, address, live), auxiliary(b, address, live), primary, pair, fine)
            )
        ((losses * self.weights).sum() / ACCUM).backward()
        self.totals[:5].add_(losses.detach())
        self.totals[6].add_((c.detach().argmax(1) == target).float().mean())

    @torch.no_grad()
    def validate(self, limit=None):
        start = perf_counter()
        idx = self.val
        bins = torch.bucketize(self.all_lengths[idx], torch.tensor(council.base.BUCKETS, device="cuda"))
        chunks = []
        for length, group in zip(
            council.base.BUCKETS,
            idx[bins.argsort()].split(bins.bincount(minlength=len(council.base.BUCKETS)).tolist()),
            strict=True,
        ):
            for q in group.split(BATCH):
                if not len(q):
                    continue
                g = self.graph.gather(self.all_pos[q].flatten(), length)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = self.net.molecules(g)
                    s = self.net.measurements(self.measurements.get(q, 0))
                    score = self.net.training_scores(z, s, self.valid[q])[-1]
                chunks.append((q, score))
                if limit and len(chunks) * BATCH >= limit:
                    break
        rows, score = (torch.cat(t) for t in zip(*chunks, strict=True))
        y = self.target[rows]
        loss = nn.functional.cross_entropy(score, y, reduction="none")
        hit = y < WIDTH
        z = score[:, :WIDTH]
        value = z.gather(1, y.clamp_max(WIDTH - 1)[:, None])
        tol = metric.TIE_RTOL * value.abs().clamp_min(1.0)
        delta = z - value
        a, b, live, ce = (
            t.cpu().numpy() for t in ((delta > tol).sum(1), (delta.abs() <= tol).sum(1) - 1, hit, loss)
        )
        rr = metric.expected_rr(a, b) * live
        modes = self.role[rows.cpu().numpy()]
        require(np.isfinite(ce).all() and np.isfinite(rr).all(), "bad validation")
        return dict(
            owners=len(rr),
            values=[float(rr.mean()), float(ce.mean())],
            seconds=perf_counter() - start,
            roles={
                int(k): [int((modes == k).sum()), float(rr[modes == k].mean()), int(live[modes == k].sum())]
                for k in np.unique(modes)
            },
        )


def run(profile):
    spec = binding()
    council.base.refit_model.configure()
    torch.manual_seed(37883)
    if not profile:
        ROOT.mkdir(exist_ok=False)
    with usage.Scope() as scope:
        start = perf_counter()
        fit = Fit()
        best = math.inf
        stats = dict(binding=spec, axis=fit.axis, epochs=[])
        for epoch in range(1, (1 if profile else EPOCHS) + 1):
            result = fit.epoch(96 if profile else None)
            result["val"] = fit.validate(64 if profile else None)
            print(json.dumps(result), flush=True)
            stats["epochs"].append(result)
            loss = result["val"]["values"][-1]
            if loss < best:
                best = loss
                stats["selected"] = epoch
                if not profile:
                    torch.save(fit.net.state_dict(), ROOT / "candidate.pt")
                    (ROOT / "candidate.pt").replace(ROOT / "model.pt")
            if epoch - stats["selected"] >= 4:
                break
        require(spec == binding(), "training drift")
        stats.update(elapsed=perf_counter() - start, reserved=torch.cuda.max_memory_reserved() / 2**30)
    if profile:
        print(
            json.dumps(
                dict(
                    axis=fit.axis,
                    elapsed=stats["elapsed"],
                    reserved=stats["reserved"],
                    scope=scope.report(),
                    process=usage.process(),
                )
            )
        )
    else:
        geo.guided.io.publish(ROOT / "fit.json", scope, model=digest(ROOT / "model.pt"), **stats)


if __name__ == "__main__":
    require(sys.argv[1:] in (["profile"], ["train"]), "specify profile or train")
    run(sys.argv[1] == "profile")
