"""Issue the two six-arm endpoint tapes jointly against 41372 native graph and acquisition axes."""

import sys

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_endpoint_issue as emitter
from scripts.discovery import atom_grounded
from scripts.discovery import atom_local_bridges as bridge
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = bridge.ROOT
data = bridge.data
literal = bridge.literal
BRIDGES = "9c144199ceb3071308ce8efb6d30406c4083b0f6011dc22c7253961ab9047664"
ENDPOINT = "8a06567aae6a11095e02ba617a26fabf14133fe80069c832ee3585c8a1497716"
ARMS = ("atom", "global", "intact", "erased", "swapped", "count")


def load(name, pin):
    return {k: torch.tensor(v, device="cuda") for k, v in vars(data.archive.load(name, pin)).items()}


def axes():
    spec = read_receipt(ROOT / "bridges.json", BRIDGES)
    require(
        spec["inputs"] == literal.INPUT
        and spec["builder"] == digest(bridge.build.__file__)
        and spec["code"] == digest(bridge.__file__)
        and not spec["allow_evaluation"]
        and not spec["allow_promotion"],
        "wrong bridge axis",
    )
    proof = read_receipt(data.ROOT / "inputs.json", literal.INPUT)
    require(
        proof["code"] == digest(data.__file__) and proof["archive"] == data.PREPARED, "wrong acquisition code"
    )
    files = proof["files"]
    columns = load(data.ROOT / "graphs.npz", files["graphs"])
    geometry = emitter.reader.bridges.BridgeTable(**load(ROOT / "bridges.npz", spec["sha256"]))
    result = {}
    for panel in data.PANELS:
        x, menu, table, loc, depth = literal.panel(panel, files, columns)
        result[panel] = (x, menu, emitter.reader.Inputs(table, geometry), loc, depth)
    return result


def binding(pin):
    return dict(
        inputs=literal.INPUT,
        geometry=BRIDGES,
        code=digest(__file__),
        adapter=digest(literal.__file__),
        emitter=digest(emitter.__file__),
        fits=dict(endpoint=ENDPOINT, grounded=pin),
        arms=list(ARMS),
        allow_evaluation=False,
        allow_promotion=False,
    )


def model(recipe, pin):
    root = ROOT.parent / f"discovery_atom_{recipe.NAME}_20261212"
    doc = read_receipt(root / "fit.json", pin)
    path = root / "model.pt"
    require(
        doc["binding"] == emitter.atom_lab.binding(recipe, None) and doc["model"] == digest(path), "wrong fit"
    )
    if recipe is atom_grounded:
        require(
            doc["deployment_only"] and not doc["allow_promotion"] and not doc["allow_evaluation"],
            "wrong permissions",
        )
    net = recipe.model()
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return net.eval().requires_grad_(False).cuda()


@torch.inference_mode()
def issue(pin, scope):
    proof = binding(pin)
    emitter.base.refit_model.configure()
    raw = axes()
    tapes = {}
    for recipe in (emitter.reader, atom_grounded):
        net = model(recipe, proof["fits"][recipe.NAME])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for panel, (x, menu, table, loc, depth) in raw.items():
                z = emitter.predict(net, menu, emitter.emit.encode(net, x), table)
                require(
                    np.isfinite(z).all() and not z[:, ~menu.valid].any(),
                    "nonfinite scores or invalid padding",
                )
                tapes[panel + "_depth"] = depth
                for arm, values in zip(ARMS, z, strict=True):
                    tapes[f"{panel}_{recipe.NAME}_{arm}"] = values[loc]
        del net
    require(proof == binding(pin), "changed code")
    sha = data.archive.save(ROOT / "scores.npz", **tapes)
    data.archive.publish(
        ROOT / "issue.json",
        scope,
        binding=proof,
        sha256=sha,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allow_promotion=False,
        allow_evaluation=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(sys.argv[1], scope)
