"""Independent visible reference from signed scalar inventory and private proposal tapes."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import observed_geometry_novel as physical
from scripts.discovery import observed_product_inputs as source
from scripts.discovery import observed_product_mount as mount
from scripts.discovery import observed_scalar_reference as scalar
from scripts.discovery import observed_writer_joint as joint
from scripts.discovery.observed_bundle import Certificates, require, verified
from scripts.discovery.refit_model_data import digest, sha

ROOT = Path("data/tmp/discovery_observed_writer_20261212")
VISIBLE = ROOT / "reference"
PRIOR = "7132e41cd1d945934b8be0f72638b2f8622ea7d509e1ba1e00d5e34add35eb16"
SKEL = "286f135579d97c9acee6f7735cc25bbc9d5138616d467bd4bdb77b7bef0b9c02"
W = ROOT.parent / "discovery_live_donors_20261212/visible"
W_PIN = "d9f3d1ff13e3ad684b4a5a9d9cb8c58b4c9671ea432da49adb7e6a42d3cb0966"
C = ROOT.parent / "discovery_portable_c_20261212/test"


def load(path, expected):
    require(digest(path) == expected, "different " + str(path))
    with np.load(path, allow_pickle=False) as f:
        return SimpleNamespace(**dict(f))


def inputs(pin):
    prior = json.loads(verified(scalar.ROOT / "reference.json", PRIOR))
    require(prior["settings"] == scalar.PARAMETERS, "wrong scalar settings")
    menu = SimpleNamespace(**source.arrays(source.receipt(prior["source"]), "prices.npz"))
    authority = json.loads(verified(W / "acquire.json", W_PIN))
    require([sha(menu.ids)] == authority["owners"], "wrong visible identifiers")
    w = load(W / "test.npz", authority["reports"]["test"]["sha256"])
    c_doc = json.loads(verified(C / "rank.json", pin))
    require(c_doc["owners"] == sha(menu.ids) and c_doc["role"] == "test", "different C owners")
    c = load(C / "proposals.npz", c_doc["proposals"])
    return menu, c, w


def render(pin):
    start = perf_counter()
    menu, c, w = inputs(pin)
    raw, off, index = joint.merge(c, w)
    drawn = joint.drawings.render(raw, off, index, workers=grant())
    t = perf_counter()
    skel = Path("data/e2s/isomers/skel.npy")
    require(digest(skel) == SKEL, "wrong catalogue skeleton")
    shared = np.load(skel, mmap_mode="r")[menu.sid]
    bundle = mount.CATALOGUE
    cert = Certificates(bundle / "identity", digest(bundle / "identity/identity.json"))
    alias, report = joint.aliases(menu.sid, shared, drawn, cert.resolve, grant())
    indexed = sha(menu.ids)
    path = VISIBLE / "drawing.npz"
    with path.open("xb") as f:
        np.savez(
            f, **drawn.columns, index=drawn.index, names=drawn.names.astype("S"), alias=alias, shared=shared
        )
    return dict(
        c=pin,
        w=W_PIN,
        prior=PRIOR,
        owners=indexed,
        sha=digest(path),
        measured=(index > 0).sum(0).sum().item(),
        physical=len(off) - 1,
        kept=len(drawn.selected),
        lost=int(((index > 0) & (drawn.index == 0)).sum()),
        resolved=cert.resolved,
        aliases=report,
        rendering=t - start,
        checks=perf_counter() - t,
    )


def price(pin):
    import torch

    from scripts.discovery import observed_geometry as geometry
    from scripts.discovery import observed_geometry_device as device
    from scripts.discovery import observed_search

    meta = json.loads(verified(VISIBLE / "render.json", pin))
    menu, c, w = inputs(meta["c"])
    require(sha(menu.ids) == meta["owners"], "different owner order")
    prior = json.loads(verified(scalar.ROOT / "reference.json", PRIOR))
    witness = load(scalar.ROOT / "reference.npz", prior["witness"])
    raw = source.arrays(source.receipt(prior["source"]), "geometry.npz")
    drawing = load(VISIBLE / "drawing.npz", meta["sha"])
    cols = {k: v for k, v in vars(drawing).items() if k not in ("index", "names", "shared", "alias")}
    drawn = joint.drawings.Result(cols, drawing.index, drawing.names, np.arange(len(cols["status"])))
    scalar.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    model, settings = scalar.state()
    model.cuda()
    require(model.calibration() == settings, "wrong model")
    all_effects, portable = [], []
    with ThreadPoolExecutor(grant()) as pool:
        for sl in (slice(0, 128), slice(128, 256)):
            branch = joint.drawings.subset(drawn, sl)
            v, second, topology = physical.prepare(branch.columns, branch.index, raw["ions"])
            direct = geometry.transitions(v, pool=pool)
            pack = device.Pack(v, second, raw["scan"], direct, topology)
            all_effects.append(pack.read(model, "combined", native_bf16=True))
            portable.append(pack.read(model, "combined", native_bf16=False))
            del pack, direct, v, second, topology, branch
    effects = np.column_stack(all_effects)
    grid = observed_search.catalogue()

    def joint_price(z):
        return joint.posterior(
            grid, menu, menu.base, witness.absolute, c, w, drawn, drawing.alias, z, settings
        )

    controller = joint_price(effects)
    require(np.array_equal(controller.price("db")[:, :128], witness.prices), "different DB decision")
    cur, alt = controller.price(), joint_price(np.column_stack(portable)).price()

    def select(s):
        return np.argsort(-s, axis=1, kind="stable")[:, :25]

    order = select(cur)
    path = VISIBLE / "joint.npz"
    with path.open("xb") as f:
        np.savez(f, effects=effects, price=cur, order=order, portable=alt)
    return dict(
        render=pin,
        sha=digest(path),
        scalar=PRIOR,
        owners=meta["owners"],
        leaders=np.bincount(order[:, 0] // 128, minlength=3).tolist(),
        selected=np.bincount(order.ravel() // 128, minlength=3).tolist(),
        changed=int((order[:, 0] != select(witness.prices)[:, 0]).sum()),
        turing_changes=int((select(alt) != order).sum()),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("render", "price"))
    p.add_argument("pin")
    args = p.parse_args()
    VISIBLE.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        result = {"render": render, "price": price}[args.phase](args.pin)
    result.update(
        scope=scope.report(), usage=usage.process(), code=digest(__file__), joint=digest(joint.__file__)
    )
    target = VISIBLE / (args.phase + ".json")
    with target.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(digest(target), result)
