"""Audit learned shift transport on the frozen 40522 directed chemistry witnesses."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import event_fit
from scripts.discovery import trajectory_shift_issue as issue
from scripts.discovery import trajectory_shift_probe as alias
from scripts.discovery import trajectory_site_memory as original
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_trajectory_contrast_20261212")
FIT = "34fc8a507c9317dee578e6bdc68bd8ea3cd675afca74a7ece51321e906e833fd"


def load(trial, pin, names):
    doc = event_fit.verify(trial, pin)
    path = Path(doc["parent"]["artifact"])
    before = event_fit.panel_ancestry._identity(path)
    require(digest(path) == doc["weights"], "wrong shift weights")
    states = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    nets = {}
    for name in names:
        model = trial.make(name)
        model.load_state_dict(states[name], strict=True)
        nets[name] = model.eval()
    require(event_fit.panel_ancestry._identity(path) == before, "weight migration")
    return nets


def weights(net):
    w = net.delay.weight.double().reshape(16, net.hops, 16)
    # Exact derivative wrt a shell level held independent of its neighbors.
    closed = torch.zeros_like(w[:, :1])
    levels = torch.cat((closed, w), 1) - torch.cat((w, closed), 1)
    layers = {}
    for key, layer in (("K1", net.directed), ("ring", net.arc)):
        h = layer.weight.double()
        direct = torch.einsum("oc,ctd->otd", h, levels)
        layers[key] = dict(
            rms=direct.square().mean((0, 2)).sqrt().tolist(),
            total=float(direct.square().sum()),
            far=float(direct[:, 7:].square().sum()),
        )
    return dict(operator=original.spectrum(net.delay), layers=layers)


def rates(net, panel, signals):
    results = []
    for rounding, x in enumerate(signals):
        state = original.graph_states(net.graph, panel.chemistry, panel.adj, bool(rounding))[-1]
        if hasattr(net, "delay"):
            delta = original.linear(net.delay, x[:, : 16 * net.hops], bool(rounding))
            state = state + delta
            if rounding:
                state = original.round_bf16(state)
        results.append(original.projections(net, panel, [state], bool(rounding)))
    return original.summarize(panel, original.quantify(results[1], results[0], panel.pairs))


def summarize(role, menu, scores, previous, nets):
    require(sha(scores) == previous["scores"], "different leaders")
    panel = original.batch(role, menu, scores)
    adj = torch.from_numpy(panel.adj)
    signals = [alias.op.reference(x, adj, 12).float() for x in (panel.chemistry, panel.chemistry.bfloat16())]
    report = {k: rates(net, panel, signals) for k, net in nets.items()}
    for arm, blocks in report.items():
        for coverage, classes in blocks.items():
            for depth, cell in classes.items():
                require(
                    cell["n"] == previous["like"]["pairs"][coverage][depth]["n"], "different paired exposure"
                )
                if int(depth) > ({"scalar": 6, "six": 6, "twelve": 12}[arm]):
                    require(cell["exact"]["rate"] == cell["n"], "degree-specific visibility failure")
    return report


@torch.inference_mode()
def run():
    torch.set_num_threads(min(grant(), 2))
    src = original.OUT
    require(digest(src) == alias.REFERENCE, "unknown alias panels")
    base = json.loads(src.read_bytes())
    require(base["code"] == digest(original.__file__), "changed prior census")
    nets = load(issue.TRAIN, FIT, issue.TRAIN.ARMS)
    nets.update(load(issue.previous.TRAIN, issue.PARENT, ("scalar",)))
    values, menus, _ = original.raw.prices(
        original.raw.event.trial("cooperative_cleavage_issue"), original.FIT, original.PIN
    )
    roles = {}
    for role, v in values.items():
        roles[role] = summarize(
            role, menus[role]["products"], v["products"]["like"], base["roles"][role], nets
        )
    return dict(
        fit=FIT,
        control=issue.PARENT,
        census=alias.REFERENCE,
        roles=roles,
        projections={k: weights(nets[k]) for k in issue.TRAIN.ARMS},
        program=digest(__file__),
        modules={m.__name__: digest(m.__file__) for m in (original, alias, alias.op, event_fit, issue)},
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(scope=scope.report(), usage=usage.process())
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "response.json"
    with path.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    print(digest(path), doc["usage"], doc["scope"])
