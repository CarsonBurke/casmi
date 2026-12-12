"""Seal independent Exchange predictions for all literal H1/NP500 competitors."""

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_exchange as recipe
from scripts.discovery import atom_local_two as inputs
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = inputs.ROOT
issuer = inputs.local.emitter
archive = inputs.data.archive
PAIRS = "f572fd16ca2e0c922fd83669c820be003229e26014d43e4f5f7963de664bfd51"
FIT = "c8fda730de153628a5e3be122a314224b8eb06263a4a66560eefcb16c2bfc3c3"
ARMS = ("atom", "global", "intact", "removed", "other", "own")


def binding():
    return dict(
        axes=inputs.binding(),
        pairs=PAIRS,
        fit=FIT,
        model=issuer.atom_lab.binding(recipe, None),
        issuer=digest(__file__),
        predict=digest(issuer.__file__),
        arms=list(ARMS),
    )


@torch.inference_mode()
def run(scope):
    issuer.base.refit_model.configure()
    spec = binding()
    net = inputs.local.model(recipe, FIT)
    payload = {}
    check = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for name, (x, menu, table, loc, depth) in inputs.axes(PAIRS).items():
            views = issuer.emit.encode(net, x)
            scores = issuer.predict(net, menu, views, table)
            require(np.isfinite(scores).all() and not scores[:, ~menu.valid].any(), "invalid scores")
            for key, z in zip(ARMS, scores, strict=True):
                payload[name + "_" + key] = z[loc]
            check[name] = dict(
                owner=sha(loc[0]),
                qid=sha(x.owners),
                positions=len(loc[0]),
                width=menu.valid.shape[1],
                owners=len(menu.valid),
                views=len(views),
            )
            print(name, check[name], flush=True)
    require(binding() == spec, "reader drift")
    pin = archive.save(ROOT / "exchange.npz", **payload)
    archive.publish(
        ROOT / "exchange.json",
        scope,
        binding=spec,
        sha256=pin,
        axes=check,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allow_promotion=False,
        allow_evaluation=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
