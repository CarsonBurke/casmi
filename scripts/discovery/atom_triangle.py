"""Ion yields from complete oriented reaction paths."""

import json
import sys
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import atom_assignment, atom_events, atom_links, atom_partition, atom_triad, atom_triangle
from scripts.discovery import atom_challenge_issue as issue
from scripts.discovery import atom_contest as contest
from scripts.discovery import atom_endpoint as reader
from scripts.discovery import atom_events as events
from scripts.discovery import atom_segment as segment
from scripts.discovery import atom_three_store as store
from scripts.discovery import atom_triad as triad
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

NAME = "triangle"
CHALLENGE_CONTROLS = ("marginal", "remove")
MODULES = (atom_triangle, triad, *triad.MODULES)
EPOCHS = contest.EPOCHS
CHECKS = contest.CHECKS


class Reader(triad.Reader):
    def __init__(self, net):
        super().__init__(net)
        self.routes = atom_triangle.Routes().to(net.background.device)

    def molecules(self, g):
        z = super().molecules(g)
        graph = g[0][0]
        edges = atom_links.adjacency(graph, self.core.link.weight, z.sites.dtype)
        return z._replace(table=(*z.table, edges))

    def scores(self, z, s, controls=False, control="joint"):
        b, p, h, d = s.probe.shape
        k = len(z.vector) // b
        n = z.valid.shape[1]
        probes = s.probe.transpose(1, 2)
        sites = z.sites.reshape(b * k, n, h * d)
        pair, triple, edges = z.table
        one, extra, tri = pair
        support = reader.physics.marks(one, z.ids, s.query, n)
        segment.paired.extend(support, one, extra, tri, z.ids, s.query)

        def dots_for(keys):
            x = keys.view(b, k * n, h, d).permute(0, 2, 3, 1)
            dots = (probes @ x).view(b, h, p, k, n)
            return dots

        atom = z.prior.view(b, k)
        ion = atom + 32 * (s.vector[:, None] * z.vector.view(b, k, -1)).sum(-1)

        original = segment.paired.Bias.apply(dots_for(sites), support, d**0.5)
        assignment = atom_assignment.Assignment.apply(original, z.valid, d**-0.5)
        values = self.update.project(s.probe.flatten(2)).view(b, p, h, d)
        values = (values * (s.influence[..., None] * 32).to(values.dtype)).transpose(1, 2)
        delivered = assignment.flatten(3).transpose(2, 3) @ values
        messages = delivered.transpose(1, 2).reshape(b * k, n, h * d)

        dots = dots_for(sites + self.update(sites, messages))
        if control != "remove":
            dots = dots + d**0.5 * self.routes(sites, edges, z.valid, assignment, s.influence, control)
        updated = segment.paired.Bias.apply(dots, support, d**0.5)
        part = atom_partition.Partition.apply
        value = part(updated, z.valid, d**-0.5)
        pot = 2 * torch.sigmoid(dots * d**-0.5)
        stats = atom_events.Events.apply(pot, z.ids, s.query, pair)
        high = events.features(atom_triad.Triad.apply(pot, z.ids, s.query, triple), "joint")
        count = self.events(torch.cat((events.features(stats, "joint"), high), -1))
        pooled = (value * s.influence[:, None]).sum(2)
        initial = ion + self.core.response(pooled).squeeze(-1).float() * 8
        field = torch.cat((value, count), -1).to(sites.dtype)
        live = z.valid.view(b, k, n).any(-1)
        return atom, ion, *self.competition(field, s.probe, s.influence, initial, live, controls)


def model():
    return Reader(reader.base.AtomIon())


def make(pin):
    require(pin is None, "train from scratch")
    fit = contest.Fit()
    net = Reader(fit.net.core)
    net.update = fit.net.update
    net.competition = fit.net.competition
    fit.net = net
    fit.optimizer.add_param_group(dict(params=net.events.parameters()))

    class Axis:
        role = "fit"
        owners = fit.target
        valid = fit.valid.cpu().numpy()

    pos = store.prefix("fit", Axis)
    triad.attach(fit.graph.raw, "fit", pos)
    fit.optimizer.add_param_group(dict(params=net.routes.parameters()))
    return fit


@torch.inference_mode()
def run(pin, scope):
    recipe = issue.recipe(NAME)
    contest.base.refit_model.configure()
    root = issue.directory(recipe)
    spec = issue.binding(recipe, pin)
    fit = read_receipt(root / "fit.json", pin)
    path = root / "model.pt"
    require(fit["binding"] == spec["spec"] and fit["model"] == digest(path), "wrong fit")
    net = recipe.model()
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    net.eval().requires_grad_(False).cuda()
    records, arrays = {}, {}
    for role, menu, views, table, pos, anchor in issue.panels(net):
        require(role in issue.PANELS and role not in records, "unknown or repeated panel")
        records[role] = issue.panel_identity(pos, anchor)
        require(np.array_equal(pos, store.prefix(role, menu)), "K3 positions")
        key = "literal" if role in ("h1", "np500") else role
        triad.attach(table, key, pos)
        arrays[role] = issue.predict(recipe, net, menu, views, table, pos, anchor)
        print(role, records[role], flush=True)
        del table, views
    require(
        set(records) == set(issue.PANELS) and issue.binding(recipe, pin) == spec,
        "incomplete panels or code drift",
    )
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
    if len(sys.argv) == 2:
        with usage.Scope() as scope:
            run(sys.argv[1], scope)
        sys.exit(0)
    contest.base.refit_model.configure()
    torch.manual_seed(37883)
    with usage.Scope() as scope:
        start = perf_counter()
        fit = make(None)
        result = fit.epoch(96)
        result["val"] = fit.validate(64)
    print(
        json.dumps(
            result
            | dict(
                axis=fit.axis,
                elapsed=perf_counter() - start,
                scope=scope.report(),
                process=usage.process(),
                reserved=torch.cuda.max_memory_reserved() / 2**30,
            )
        )
    )
