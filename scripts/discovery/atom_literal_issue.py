"""Seal all six frozen score vectors on both literal panels before any outcome access."""

from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_ion_issue as emit
from scripts.discovery import atom_lab, atom_strict, atom_supply
from scripts.discovery import atom_literal_inputs as data
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

INPUT = "a12a1243d2718df763052a1a2df136d12279bb7965727928a2c33852b34d3f5a"
PINS = dict(
    strict="033e04a539dcf6f7ef95a71cad9ff133256730b332a061e5ab487b8f2f8e18b1",
    supply="2c48a1d4c03edc7ef83c11763dfa15398656a6c3f9a3af37276c2ff588c03667",
)


def model(recipe):
    name = recipe.NAME
    root = data.ROOT.parent / f"discovery_atom_{name}_20261212"
    fit = read_receipt(root / "fit.json", PINS[name])
    path = root / "model.pt"
    require(fit["binding"] == atom_lab.binding(recipe, None) and digest(path) == fit["model"], "wrong fit")
    if name == "supply":
        require(
            fit["deployment_only"] and not fit["allow_promotion"] and not fit["allow_evaluation"],
            "wrong scope",
        )
    net = recipe.model()
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return net.eval().requires_grad_(False).cuda()


def panel(name, files, columns):
    x = data.archive.load(data.ROOT / f"{name}.npz", files[name])
    physical = data.store.Measurements(
        x.owners, **{k: getattr(x, k) for k in data.store.TYPES}, sha256=files[name]
    )
    data.store.validate(physical)
    col, shape = emit.menus.addresses(x.owner, len(x.owners))
    loc = (x.owner, col)
    index = np.zeros(shape, np.int32)
    index[loc] = x.index
    menu = SimpleNamespace(role=name, valid=index > 0)
    require(menu.valid.sum() == len(x.owner) and np.array_equal(index[loc], x.index), "dropped literals")
    table = emit.graphs.GraphTable(index=torch.tensor(index.ravel(), device="cuda"), **columns)
    return physical, menu, table, loc, x.depth


@torch.inference_mode()
def issue(scope):
    code = digest(__file__)
    proof = read_receipt(data.ROOT / "inputs.json", INPUT)
    require(
        proof["archive"] == data.PREPARED
        and proof["code"] == digest(data.__file__)
        and not proof["allow_promotion"]
        and not proof["allow_evaluation"],
        "wrong inputs",
    )
    files = proof["files"]
    emit.train.refit_model.configure()
    columns = {
        k: torch.tensor(v, device="cuda")
        for k, v in vars(data.archive.load(data.ROOT / "graphs.npz", files["graphs"])).items()
    }
    axes = {name: panel(name, files, columns) for name in data.PANELS}
    results = {}
    for recipe in (atom_strict, atom_supply):
        net = model(recipe)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for name, (physical, menu, table, loc, depth) in axes.items():
                values = emit.score(net, table, menu, emit.encode(net, physical), False)
                results[name + "_depth"] = depth
                for arm in emit.issue.ARMS:
                    raw = values[arm][loc]
                    require(np.isfinite(raw).all(), "invalid logits")
                    results[f"{name}_{recipe.NAME}_{arm}"] = raw
        del net
    require(code == digest(__file__), "source drift")
    output = data.archive.save(data.ROOT / "scores.npz", **results)
    data.archive.publish(
        data.ROOT / "issue.json",
        scope,
        code=code,
        inputs=INPUT,
        fits=PINS,
        sha256=output,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
