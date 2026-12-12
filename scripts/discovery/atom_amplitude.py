"""Conditional assignment of a within-acquisition pair of measured amplitudes."""

import json
import math
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from casmi import usage
from casmi.inverse import atom_events, atom_ion, atom_partition
from scripts.discovery import atom_challenge_issue as issue
from scripts.discovery import atom_endpoint as endpoint
from scripts.discovery import atom_events as events
from scripts.discovery import atom_ion_train as base
from scripts.discovery import atom_segment as segment
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

NAME = "amplitude"
MODULES = (events, *events.MODULES)
BATCH = 256
PAIRS = 64
EPOCHS = 24
CHECKS = tuple(range(1, EPOCHS + 1))


def sample(x, ids, draw):
    """Draw two distinct ions without replacement from one uniformly chosen scan."""
    a, u, v = draw.unbind(0)
    start = x.owner_offsets[ids, None]
    count = x.owner_offsets[ids + 1, None] - start
    scan = (start + (a * count).int()).long()
    lo = x.peak_off[scan]
    size = x.peak_off[scan + 1] - lo
    i = (u * size).int()
    j = (v * (size - 1)).int()
    j = j + ((j >= i) & (size > 1))
    return torch.stack((torch.cat((lo + i, lo + j), 1), scan.repeat(1, 2)), 2)


def fixed(device):
    """Shifted irrational lattice, deterministic across candidate sets."""
    t = torch.arange(8 * PAIRS, device=device, dtype=torch.float64) + 0.5
    scale = torch.tensor([2.0, 3.0, 5.0], device=device, dtype=torch.float64).sqrt()
    return (t[None] * scale[:, None]).remainder(1).float().reshape(3, 8, 1, PAIRS)


def difference(x):
    a, b = x.chunk(2, dim=-2)
    return a - b


def odds(coefficients, basis):
    return (difference(coefficients) * difference(basis)[:, None]).sum(-1)


def features(a):
    return torch.stack(
        (a / 4, torch.sigmoid(a + 11), torch.sigmoid(a + 8), torch.sigmoid(a + 5), torch.sigmoid(a + 2)), -1
    )


class Reader(endpoint.Reader):
    def __init__(self):
        net = atom_ion.AtomIon(scan_layers=0)
        super().__init__(net)
        net.spectral = nn.Sequential(*(atom_ion.Residual(net.d) for _ in range(3)), atom_ion.Norm(net.d))
        del net.decode, net.response
        net.read_scan = nn.Identity()
        net.read_graph = nn.Identity()
        net.activity = nn.Identity()
        net.graph_score = nn.Identity()
        self.cues = nn.Linear(128, 16, bias=False)
        self.yield_head = nn.Sequential(
            nn.Linear(32, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 5, bias=False)
        )

    def molecules(self, g):
        (graph, ids, table), prior = g
        x = self.core
        v = x.start(atom_ion.atom_fields.lookup(graph.atom, x.atom.weight))
        adj = atom_ion.atom_links.adjacency(graph, x.link.weight, v.dtype)
        for layer in x.graph_layers:
            v = layer(v, adj)
        sites = x.keys(x.graph_norm(v)).unflatten(-1, (x.heads, 32))
        return endpoint.Molecule(prior[:, None], prior, sites, graph.valid, ids, table)

    def measurements(self, p):
        context = p.context.clone()
        context[..., :2] = 0
        net = self.core
        frag = atom_ion.fine(p.mz, 500, 1200, 32768)
        loss = (32768 + atom_ion.fine(p.loss, 250, 600, 16384)).masked_fill(p.loss <= 0.55, 49152)
        phase = torch.stack((p.mz, p.loss), -1)[..., None] * net.frequency
        wave = torch.cat((phase.sin(), phase.cos()), -1).flatten(2)
        inputs = torch.cat((net.ion(frag), net.ion(loss), wave, net.adduct(p.adduct), context), -1)
        probe = net.probes(net.spectral(net.start_ion(inputs))).unflatten(-1, (net.heads, 32))
        q = torch.stack((p.mz, p.loss, self.carrier[p.adduct], context[..., 5] * 2), -1)
        return endpoint.Spectrum(p.mz, probe, features(p.context[..., 1] * 10), q)

    def coefficients(self, z, s):
        b, p, h, d = s.probe.shape
        k = len(z.ids) // b
        n = z.valid.size(1)
        one, two, tri = z.table
        mask = endpoint.physics.marks(one, z.ids, s.query, n)
        segment.paired.extend(mask, one, two, tri, z.ids, s.query)
        keys = z.sites.reshape(b, k * n, h, d).permute(0, 2, 3, 1)
        dots = (s.probe.transpose(1, 2) @ keys).view(b, h, p, k, n)
        local = atom_partition.Partition.apply(
            segment.paired.Bias.apply(dots, mask, d**0.5), z.valid, d**-0.5
        )
        pot = 2 * torch.sigmoid(dots * d**-0.5)
        paths = events.features(atom_events.Events.apply(pot, z.ids, s.query, z.table), "joint")
        cues = self.cues(s.probe.flatten(2))
        return self.yield_head(torch.cat((local, paths, cues[:, None].expand(-1, k, -1, -1)), dim=-1)).float()

    def scores(self, z, s, controls=False):
        prior = z.prior.view(len(s.vector), -1)
        ll = odds(self.coefficients(z, s), s.influence)
        mask = difference(s.influence)[..., 0] != 0

        def reduce(x, select):
            value = (F.logsigmoid(x) + math.log(2.0)).masked_fill(~select[:, None], 0.0)
            return 32 * value.sum(-1) / mask.sum(1, keepdim=True).clamp_min(1)

        vote = reduce(ll, mask)
        if not controls:
            return prior, prior, prior + vote
        q = s.query.clone()
        q[..., 3] = 0.0
        blank = odds(self.coefficients(z, s._replace(query=q)), s.influence)
        null = reduce(blank, mask)
        a, b = s.influence[..., 0].chunk(2, dim=1)
        faint = torch.minimum(a, b) < math.log(0.01) / 4
        return (
            prior + null,
            prior + reduce(-ll, mask),
            prior + vote,
            prior + vote - null,
            prior + reduce(ll, mask & ~faint),
            prior + reduce(ll, mask & faint),
        )


def model():
    return Reader()


class Fit:
    widths = (*base.BUCKETS, 128)
    epochs = EPOCHS
    network = staticmethod(model)

    def load(self):
        menu, y = base.menus.fit()
        data = base.scans.load("fit")
        require(np.array_equal(menu.owners, data.owners), "owner drift")
        self.rows = torch.tensor(np.flatnonzero(y.train), device="cuda")
        self.val = torch.tensor(np.flatnonzero(y.validation), device="cuda")
        self.x = data.device()
        self.draw = fixed("cuda")
        self.axis = dict(
            menu=menu.identity(),
            training=len(self.rows),
            validation=len(self.val),
            scans=base.scans.PINS["fit"],
        )
        self.graph = segment.inputs(base.graphs.load("fit", base.graphs.PINS["fit"], menu), "fit")
        self.address = (
            torch.tensor(y.target, device="cuda")
            + torch.arange(len(y.target), device="cuda") * menu.valid.shape[1]
        )

    def __init__(self):
        self.load()
        self.lengths = self.graph.lengths(self.address[self.rows])
        require(
            self.lengths.min() > 0 and self.lengths.max() <= self.widths[-1], "unsupported training graph"
        )
        self.net = self.network().cuda()
        self.rate = torch.zeros((), device="cuda")
        self.optimizer = torch.optim.AdamW(
            self.net.parameters(),
            lr=self.rate,
            betas=(0.9, 0.95),
            weight_decay=0.025,
            fused=True,
            capturable=True,
        )
        self.ids = torch.empty(BATCH, dtype=torch.long, device="cuda")
        self.totals = torch.zeros(3, device="cuda")
        self.steps = 0
        self.graphs = {}
        self.pool = torch.cuda.graph_pool_handle()
        self.stream = torch.cuda.Stream()
        count = self.epochs * math.ceil(len(self.rows) / BATCH)
        t = torch.arange(1, count + 1, device="cuda") / count
        self.rates = 0.0006 * torch.where(
            t < 0.05, t / 0.05, 0.55 + 0.45 * torch.cos((t - 0.05) * math.pi / 0.95)
        )

    def compute(self, ids, width, draw):
        loc = sample(self.x, ids, draw)
        p = base.quadrature.select(self.x, loc)
        g = self.graph.gather(self.address[ids], width)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.net.molecules((g, torch.zeros(len(ids), device="cuda")))
            s = self.net.measurements(p)
            ll = odds(self.net.coefficients(z, s), s.influence).squeeze(1)
        valid = difference(s.influence)[..., 0] != 0
        n = valid.float().sum()
        loss = (-F.logsigmoid(ll)).masked_fill(~valid, 0.0).sum()
        correct = (((ll > 0).float() + 0.5 * (ll == 0)) * valid).sum()
        return torch.stack((n, correct, loss))

    def step(self, width):
        self.optimizer.zero_grad(set_to_none=True)
        stats = self.compute(self.ids, width, torch.rand((3, BATCH, PAIRS), device="cuda"))
        (stats[2] / stats[0].clamp_min(1)).backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0, foreach=True)
        self.optimizer.step()
        self.totals.add_(stats.detach())

    def epoch(self, limit=None):
        start = perf_counter()
        add = (-len(self.rows)) % BATCH
        idx = torch.cat(
            (torch.arange(len(self.rows), device="cuda"), torch.randperm(len(self.rows), device="cuda")[:add])
        )
        bucket = torch.bucketize(self.lengths[idx], torch.tensor(self.widths, device="cuda"))
        random = torch.randperm(len(idx), device="cuda")
        order = random[bucket[random].argsort(stable=True)].view(-1, BATCH)
        order = order[torch.randperm(len(order), device="cuda")]
        rows = self.rows[idx[order]]
        widths = [self.widths[i] for i in bucket[order[:, -1]].tolist()]
        self.totals.zero_()
        stream = self.stream
        stream.wait_stream(torch.cuda.current_stream())
        seq = (
            range(len(rows))
            if not limit
            else sorted(set(range(limit)) | {widths.index(bucket) for bucket in set(widths)})
        )
        timing = []
        with torch.cuda.stream(stream):
            for i in seq:
                width = widths[i]
                self.ids.copy_(rows[i])
                self.rate.copy_(self.rates[self.steps])
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                if self.steps < 4:
                    self.step(width)
                else:
                    if width not in self.graphs:
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, pool=self.pool, stream=stream):
                            self.step(width)
                        self.graphs[width] = g
                    self.graphs[width].replay()
                b.record()
                timing.append((width, a, b))
                self.steps += 1
        torch.cuda.current_stream().wait_stream(stream)
        n, right, loss = self.totals.tolist()
        require(
            math.isfinite(loss)
            and n > 0
            and int(self.optimizer.state[self.net.start.weight]["step"]) == self.steps,
            "invalid step",
        )
        ms = {
            bucket: [
                widths.count(bucket),
                float(np.median([a.elapsed_time(b) for w, a, b in timing if bucket == w])),
            ]
            for bucket in set(widths)
        }
        return dict(steps=self.steps, seconds=perf_counter() - start, values=[n, right / n, loss / n], ms=ms)

    @torch.no_grad()
    def validate(self):
        totals = torch.zeros_like(self.totals)
        length = self.graph.lengths(self.address[self.val])
        bins = torch.bucketize(length, torch.tensor(self.widths, device="cuda"))
        for width, group in zip(
            self.widths,
            self.val[bins.argsort()].split(bins.bincount(minlength=len(self.widths)).tolist()),
            strict=True,
        ):
            for ids in group.split(BATCH):
                if len(ids):
                    totals += self.compute(ids, width, self.draw[:, 0])
        n, right, loss = totals.tolist()
        require(n > 0 and math.isfinite(loss), "invalid validation")
        return dict(owners=len(self.val), values=[n, right / n, loss / n])


def make(pin):
    require(pin is None, "no warm start")
    return Fit()


def encode(net, physical):
    has = np.diff(physical.owner_offsets) > 0
    require(has.any(), "no scans")
    ids = torch.as_tensor(np.where(has, np.arange(len(has)), has.argmax()), device="cuda")
    x = physical.device()
    draws = fixed("cuda")
    return [net.measurements(base.quadrature.select(x, sample(x, ids, draw))) for draw in draws.unbind(1)]


def panels(net):
    menus = issue.axes()
    for source, roles in (("history", ("history", "w1")), ("prospective", ("prospective",))):
        raw = base.scans.load(source)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            views = encode(net, raw)
        for role in roles:
            menu = menus[role]
            require(
                np.array_equal(menu.owners, raw.owners)
                and (np.diff(raw.owner_offsets)[menu.valid.any(1)] > 0).all(),
                "wrong owners",
            )
            pos, scores = issue.layout.data.axes(menu)
            table = segment.inputs(base.graphs.load(role, base.graphs.PINS[role], menu), role)
            yield role, menu, views, table, pos, np.where(pos >= 0, scores.ravel()[pos], 0.0)
            del table
        del views
    for role, (x, menu, table, loc, _) in issue.literal.issued.inputs.axes(
        issue.literal.issued.PAIRS
    ).items():
        a = issue.literal.incumbent(role)
        require(
            np.array_equal(x.owners, a.qid)
            and np.array_equal(loc[0], a.owner)
            and np.array_equal(np.ravel_multi_index(loc, menu.valid.shape)[a.top], a.positions),
            "literal mismatch",
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            views = encode(net, x)
        yield role, menu, views, table, a.positions, a.score[a.top]


@torch.inference_mode()
def emit(pin, scope, name=NAME):
    recipe = issue.recipe(name)
    root = issue.directory(recipe)
    spec = issue.binding(recipe, pin)
    fit = read_receipt(root / "fit.json", pin)
    path = root / "model.pt"
    require(fit["binding"] == spec["spec"] and digest(path) == fit["model"], "wrong fit")
    net = recipe.model()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.eval().requires_grad_(False).cuda()
    records, arrays = {}, {}
    for role, menu, views, table, pos, anchor in panels(net):
        records[role] = issue.panel_identity(pos, anchor)
        arrays[role] = issue.predict(recipe, net, menu, views, table, pos, anchor)
        print(role, records[role], flush=True)
        del table, views
    require(set(records) == set(issue.PANELS) and issue.binding(recipe, pin) == spec, "issue drift")
    payload = issue.archive.save(root / "prices.npz", **arrays)
    issue.archive.publish(
        root / "issue.json",
        scope,
        binding=spec,
        panels=records,
        sha256=payload,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allow_promotion=False,
        allow_evaluation=False,
    )


if __name__ == "__main__":
    base.refit_model.configure()
    if len(sys.argv) == 2:
        with usage.Scope() as scope:
            emit(sys.argv[1], scope)
    else:
        torch.manual_seed(37883)
        with usage.Scope() as scope:
            start = perf_counter()
            fit = make(None)
            result = fit.epoch(96)
            result["val"] = fit.validate()
        print(
            json.dumps(
                result
                | dict(
                    elapsed=perf_counter() - start,
                    scope=scope.report(),
                    process=usage.process(),
                    reserved=torch.cuda.max_memory_reserved() / 2**30,
                )
            )
        )
