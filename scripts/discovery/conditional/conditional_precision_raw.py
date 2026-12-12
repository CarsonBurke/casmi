"""Issue physical formula odds only after restoring complete carrier populations."""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.inverse import conditional_precision as cp
from scripts.discovery import conditional_precision_issue as issued
from scripts.discovery import deployment_repeat_inputs as inputs
from scripts.discovery import event_fit, event_issue, refit_model, rel_issue
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = issued.TRAIN.ROOT / "raw"
FIT = "bbf1b7c5ad74af3e26db512b23c42aa88f979bce72979ad88628be7ee44a8fa8"
CONTROL = "f39eea02b8ca309854bc8c8be6bb2941d38b9a980f0936e68266a16e441a55f9"
ARMS = (*issued.MODELS, "structure", "formula", "ordinary")
PAIRS = (
    *issued.PAIRS,
    ("stability", "structure"),
    ("stability", "formula"),
    ("stability", "ordinary"),
    ("structure", "erased"),
    ("formula", "erased"),
    ("erased", "quality"),
)


def proof():
    modules = (
        inputs,
        cp,
        issued,
        issued.TRAIN,
        issued.parent,
        event_issue,
        event_fit,
        direct,
        inputs.resolve,
    )
    return dict(
        fit=FIT,
        parent=issued.PARENT,
        controls=CONTROL,
        trial=issued.TRAIN.contract(),
        support=inputs.resolve.products.PRODUCTS,
        products=inputs.gate.binding(),
        k1=inputs.resolve.PIN,
        k2=direct.observed_two_channel_release.PIN,
        code={m.__name__: data.digest(m.__file__) for m in modules},
        orders=list(inputs.POLICIES),
        roles=inputs.ROLES,
        responses=list(ARMS),
        comparisons=[list(x) for x in PAIRS],
        issuer=data.digest(__file__),
        allow_promotion=False,
    )


def emit(nets, table, ids, cap):
    signals, control, bad = issued.measurements(nets, table, ids, cap)
    return torch.cat((*signals, control[None])), bad


def doses(nets, physical, groups):
    """Keep raw evidence and two scale factors in candidate order for exact FP64 replay."""
    n, k = groups.shape
    layout = cp.layout(groups)
    if physical.shape != (4 * len(cp.ARMS) + 1, n, k):
        raise ValueError("incomplete physical projection")
    x = physical[:-1].view(len(cp.ARMS), 4, n, k)
    packs = []
    for name, raw in zip(cp.ARMS, x, strict=True):
        power = nets[name].powers(layout, raw)
        packs.append(torch.stack((raw[0], layout.gather(power.within), power.formula.expand(n, k))))
    return torch.where(layout.valid, torch.cat((*packs, physical[-1:])), 0)


def prices(menu, pack):
    """Replay posterior choices with CPU FP64 group arithmetic on the issued candidate order."""
    require(
        pack.shape == (3 * len(cp.ARMS) + 1, *menu.sid.shape)
        and pack.dtype == np.float32
        and np.isfinite(pack).all()
        and not pack[:, ~menu.valid].any(),
        "wrong physical probabilities",
    )
    g = cp.layout(torch.tensor(menu.groups))
    z = torch.tensor(menu.scores, dtype=torch.float64)
    values = torch.tensor(pack, dtype=torch.float64)
    results = {}
    for name, (x, left, right) in zip(cp.ARMS, values[:-1].unflatten(0, (-1, 3)), strict=True):
        within = g.reduce(left) / g.count.clamp_min(1)
        formula = right.amax(1, keepdim=True)
        require(
            torch.equal(g.gather(within), left)
            and torch.equal(formula * g.valid, right)
            and (left[g.valid] > 0).all()
            and (left <= 2).all()
            and (right[g.valid] > 0).all()
            and (right <= 2).all(),
            "inconsistent precision within owner or formula",
        )
        control = cp.Powers(within, formula)
        if name == "shared":
            require(torch.equal(left, right), "nonshared power")
            results[name] = z + left * x
        else:
            results[name] = cp.posterior(g, z, x, control)
    results.update(
        quality=z + values[-1],
        erased=z + x,
        exchange=cp.posterior(g, z, x, control.exchange(g)),
        structure=cp.posterior(g, z, x, cp.Powers(within, torch.ones_like(formula))),
        formula=cp.posterior(g, z, x, cp.Powers(torch.ones_like(within), formula)),
        ordinary=z + g.mean(within) * x,
    )
    require(tuple(results) == ARMS, "wrong emitted price order")
    return {k: v.numpy() for k, v in results.items()}


def signature(menu, pack):
    return dict(
        sid=data.sha(menu.sid),
        groups=data.sha(menu.groups),
        base=data.sha(menu.scores),
        pack=data.sha(pack),
        prices={k: data.sha(x) for k, x in prices(menu, pack).items()},
    )


@torch.no_grad()
def publish(scope):
    start = perf_counter()
    require(
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
        and not ROOT.exists()
        and ROOT.resolve() == ROOT.absolute(),
        "occupied raw issue or nondeterministic workspace",
    )
    refit_model.configure()
    torch.use_deterministic_algorithms(True)
    cfg = proof()
    nets = event_fit.models(issued.TRAIN, FIT)
    old = direct.event.trial("scan_marks_issue")
    controls, old_doc = direct.load(old, issued.PARENT, CONTROL)
    j = direct.event.arms(old).index("quality")
    driver = SimpleNamespace(TRAIN=issued.TRAIN, ARMS=tuple(range(len(cp.ARMS) * 4 + 1)), corrections=emit)
    reports = {}
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp)
        for role in inputs.ROLES:
            menus, owner = inputs.menu(role)
            ref = old_doc["reports"][role]
            require(owner == ref["owners"], "wrong exposed population")
            both = inputs.virtual(role, menus, owner)
            packs, hashes = {}, {}
            for policy, m in menus.items():
                v = both.pop(policy)
                require(
                    data.sha(m.sid) == ref["rows"][policy]
                    and np.array_equal(v.source.sid[v.source.index], m.sid),
                    "wrong physical order",
                )
                table = issued.EventTable(v, role=role, policy=policy)
                terms = v.restore(event_issue.increments(driver, nets, table))
                pack = doses(nets, terms, torch.tensor(m.groups, device=terms.device)).cpu().numpy()
                require(np.array_equal(controls[role][policy][j], pack[-1]), "changed quality comparator")
                del v, table, terms
                packs[policy] = pack
                hashes[policy] = signature(m, pack)
            dest = stage / (role + ".npz")
            np.savez(dest, **packs)
            reports[role] = dict(
                owners=owner, locked=hashes, bytes=dest.stat().st_size, sha256=data.digest(dest)
            )
            print(role, perf_counter() - start, flush=True)
        require(proof() == cfg and torch.are_deterministic_algorithms_enabled(), "issue closure changed")
        doc = dict(
            binding=cfg,
            reports=reports,
            elapsed_s=perf_counter() - start,
            scope=scope.report(),
            usage=usage.process(),
            reserved=torch.cuda.max_memory_reserved() / 2**30,
        )
        (stage / "receipt.json").write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        stage.rename(ROOT)
    print(
        "Locked",
        data.digest(ROOT / "receipt.json"),
        doc["elapsed_s"],
        doc["reserved"],
        doc["usage"],
        doc["scope"],
    )


def load(pin):
    require(ROOT.resolve() == ROOT.absolute(), "indirect exposure")
    doc = json.loads(rel_issue._read(ROOT / "receipt.json", pin, 1 << 20))
    require(doc["binding"] == proof() and tuple(doc["reports"]) == tuple(inputs.ROLES), "wrong raw authority")
    result = {}
    for role, info in doc["reports"].items():
        menus, owner = inputs.menu(role)
        require(owner == info["owners"], "different exposed population")
        raw = rel_issue._read(ROOT / (role + ".npz"), info["sha256"], info["bytes"])
        views = {}
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            require(tuple(f.files) == inputs.POLICIES, "wrong policy list")
            for k, m in menus.items():
                pack = f[k]
                require(signature(m, pack) == info["locked"][k], "wrong emitted posterior")
                views[k] = m, pack
        result[role] = views
    return result, doc


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    with usage.Scope() as meter:
        publish(meter)
