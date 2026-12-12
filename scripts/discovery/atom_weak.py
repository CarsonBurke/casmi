"""Intervene only on physical matches while keeping ions and learned embeddings intact."""

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_challenge_issue as issue
from scripts.discovery import atom_contest as contest
from scripts.discovery import atom_three_store as store
from scripts.discovery import atom_triad as triad
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

NAME = "weak"
MODULES = (triad, *triad.MODULES)
FIT = "c4609626793ae9c0aa648d5350e2cf0b9e8c3d6a4fc5facb140e3b0b2edcc8f9"
TAPE = "44af01e598e56f7427014fba6519c8a8fa28886b6e6e760afc314c83850176f1"


class Reader(triad.Reader):
    def molecules(self, inputs):
        z = super().molecules(inputs)
        return z._replace(table=(z.table, z.prior))

    def measurements(self, p):
        s = super().measurements(p)
        abundance = p.context[..., 0].square()
        strong = abundance >= abundance.amax(1, keepdim=True) * 0.01
        return s._replace(query=torch.cat((s.query, strong[..., None].float()), -1))

    def scores(self, z, s, controls=False, control="joint"):
        physical, unpriced = z.table
        z = z._replace(table=physical)
        score = super().scores
        strong = s.query[..., 4].bool()
        s = s._replace(query=s.query[..., :4].contiguous())
        base = score(z, s)

        def erase(mask):
            q = s.query.clone()
            q[..., 3].masked_fill_(mask, 0.0)
            return score(z, s._replace(query=q))[2]

        ext = (z.prior - unpriced).view(len(s.vector), -1)
        conditional = base[2] - erase(~strong) + ext
        if not controls:
            return base[0], base[1], conditional
        weak = erase(strong)
        empty = erase(torch.ones_like(strong))
        marginal = weak - empty + ext
        return (
            base[2],
            base[2] - empty + ext,
            conditional,
            base[2] - weak + ext,
            marginal,
            0.5 * (conditional + marginal),
        )


def model():
    return Reader(triad.reader.base.AtomIon())


@torch.inference_mode()
def run(pin, scope):
    recipe = issue.recipe(NAME)
    contest.base.refit_model.configure()
    root = issue.directory(recipe)
    spec = issue.binding(recipe, pin)
    original = issue.directory(triad)
    fit = read_receipt(original / "fit.json", pin)
    receipt = read_receipt(original / "issue.json", TAPE)
    require(receipt["binding"] == issue.binding(triad, FIT), "changed issue")
    ref = vars(issue.archive.load(original / "prices.npz", receipt["sha256"]))
    root.mkdir(exist_ok=False)
    path = original / "model.pt"
    require(fit["binding"] == issue.binding(triad, pin)["spec"] and fit["model"] == digest(path), "wrong fit")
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
        error = float(np.max(np.abs(arrays[role][0] - ref[role][2])))
        print(role, records[role], error, flush=True)
        require(error <= 1.0e-4, "intact drift")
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
    with usage.Scope() as scope:
        run(FIT, scope)
