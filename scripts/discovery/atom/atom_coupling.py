"""Ion yields from complete oriented reaction paths."""

import json
import sys
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_challenge_issue as issue
from scripts.discovery import atom_contest as contest
from scripts.discovery import atom_endpoint as reader
from scripts.discovery import atom_three_store as store
from scripts.discovery import atom_triad as triad
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

NAME = "coupling"
CHALLENGE_CONTROLS = ("count",)
MODULES = (triad, *triad.MODULES)
EPOCHS = contest.EPOCHS
CHECKS = contest.CHECKS


def shift(query, offset):
    b, p, _ = query.shape
    indices = (torch.arange(p, device=query.device) - offset[:, None]) % p
    return query.gather(1, indices[..., None].expand_as(query))


def difference(true, null, price):
    return price + (true - null)


class Reader(triad.Reader):
    def molecules(self, g):
        graph, price = g
        raw = reader.Reader.molecules(self, graph)
        z = contest.add_prior(raw, price)
        return z._replace(table=(z.table, raw.prior))

    def scores(self, z, s, controls=False, control="joint"):
        b, p, _ = s.query.shape
        table, unpriced = z.table
        price = (z.prior - unpriced).view(b, -1)
        z = z._replace(table=table)
        score = super().scores
        graph, global_score, actual = score(z, s, control=control)
        if torch.is_grad_enabled():
            query = shift(s.query, torch.randint(1, p, (b,), device=s.query.device))
        else:
            query = s.query.roll(47, 1)
        null = score(z, s._replace(query=query), control=control)[2]
        residual = difference(actual, null, price)
        if controls:
            opposite = score(z, s._replace(query=s.query.roll(-47, 1)), control=control)[2]
            return (
                graph,
                global_score,
                residual,
                actual,
                difference(actual, opposite, price),
                difference(actual, 0.5 * (null + opposite), price),
            )
        return graph, global_score, residual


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
