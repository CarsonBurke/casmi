"""Conditional contributions of matched peaks at six frozen abundance thresholds."""

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_challenge_issue as issue
from scripts.discovery import atom_three_store as store
from scripts.discovery import atom_triad as triad
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

NAME = "trace"
PARENT = triad
PIN = "c4609626793ae9c0aa648d5350e2cf0b9e8c3d6a4fc5facb140e3b0b2edcc8f9"
WEAK = "cf3d954bf6c70e0b2edb98868b8754ae11ac655dd591d5c9fd09fb93e6692a0e"
MODULES = (triad, *triad.MODULES)
LEVELS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)


class Trace:
    def __init__(self, net):
        self.net = net

    def measurements(self, p):
        s = self.net.measurements(p)
        abundance = p.context[..., 0].square()
        return s._replace(query=torch.cat((s.query, abundance[..., None]), -1))

    def molecules(self, g):
        z = self.net.molecules(g)
        return z._replace(table=(z.table, z.prior))

    def scores(self, z, s, controls=False):
        physical, original = z.table
        z = z._replace(table=physical)
        offset = (z.prior - original).view(len(s.vector), -1)
        a = s.query[..., 4]
        peak = a.amax(1, keepdim=True)
        s = s._replace(query=s.query[..., :4].contiguous())
        actual = self.net.scores(z, s)[2]

        def contribution(level):
            q = s.query.clone()
            q[..., 3].masked_fill_(a < peak * level, 0.0)
            return actual - self.net.scores(z, s._replace(query=q))[2] + offset

        if not controls:
            return offset, offset, contribution(0.01)
        return tuple(contribution(level) for level in LEVELS)


@torch.inference_mode()
def run(arm, scope):
    recipe = issue.recipe(arm)
    base, pin = recipe.PARENT, recipe.PIN
    issue.layout.base.refit_model.configure()
    spec = issue.binding(recipe, pin)
    source = issue.directory(base)
    fit = read_receipt(source / "fit.json", pin)
    path = source / "model.pt"
    require(
        fit["binding"] == issue.atom_lab.binding(base, None) and digest(path) == fit["model"], "wrong fit"
    )
    raw = base.model()
    raw.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    net = Trace(raw.cuda().requires_grad_(False).eval())
    if arm == NAME:
        old = issue.directory(recipe).with_name("discovery_atom_weak_20261212")
        receipt = read_receipt(old / "issue.json", WEAK)
        check = vars(issue.archive.load(old / "prices.npz", receipt["sha256"]))
    records, arrays = {}, {}
    for role, menu, views, table, pos, anchor in issue.panels(net):
        require(role in issue.PANELS and role not in records, "invalid panel")
        require(np.array_equal(pos, store.prefix(role, menu)), "wrong prefix")
        triad.attach(table, "literal" if role in ("h1", "np500") else role, pos)
        records[role] = issue.panel_identity(pos, anchor)
        arrays[role] = issue.predict(recipe, net, menu, views, table, pos, anchor)
        if arm == NAME:
            error = float(np.max(np.abs(arrays[role][2] - check[role][2])))
            require(error <= 1e-4, "changed weak effect")
            print(role, error)
        del table, views
    require(
        set(arrays) == set(issue.PANELS) and spec == issue.binding(recipe, pin), "missing panels or drift"
    )
    root = issue.directory(recipe)
    root.mkdir(exist_ok=False)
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
    import sys

    with usage.Scope() as scope:
        run(sys.argv[1], scope)
