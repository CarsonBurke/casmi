"""Rerun independent fragment search and whole-graph pricing with one checkpoint per arm."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import refit
from scripts.discovery import catalogue_replay, panel_nested, refit_model, unified_inputs
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import unified_menus as menus
from scripts.discovery import unified_projection as p
from scripts.discovery import unified_writer as writer
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_join_proposals_20261212")
NAMES = ("structure", "both")
STRUCTURE = "6ed8dcf35b437f6de67bf2b769c0bb437f5b52a4c98c7f8f612595ab7057f4c9"
DATABASE = "56eed0a3dd367018b36f6cd1abf34e33af54471c61ac544373a79791e0211b51"
WIDTH = refit.BITS + 1024


def source(name, fit):
    require(name in NAMES and isinstance(fit, str) and len(fit) == 64, "unknown model")
    if name == "structure":
        require(fit == STRUCTURE, "different Structure control")
        from scripts.discovery import adaptive_issue as module
    else:
        from scripts.discovery import join_issue as module

    require(
        module.PROJECTIONS[name] == "original" and module.LATENT[name] == 1024,
        "incompatible observation or molecular width",
    )
    return module


def binding(name, fit):
    module = source(name, fit)
    return dict(
        arm=name,
        fit=fit,
        loader=grammar.digest(module.__file__),
        sample=p.QUERIES,
        cap=p.fragments.CAP,
        observations=grammar.digest(p.spectra.__file__),
        projection=grammar.digest(p.__file__),
        kernel=grammar.digest(writer.__file__),
        code=grammar.digest(__file__),
        allow_promotion=False,
        oracle_inventory=True,
    )


def network(name, fit, plan):
    model = source(name, fit).load(plan, fit)[name]
    require(
        not model.training
        and model.mass.shape == (refit.WIDTH, 1024)
        and model.query.out_features == 1024
        and model.log_odds.out_features == refit.BITS,
        "unexpected trained architecture",
    )
    return model


def validate_database(name, fit, database, menu, model, query):
    """Verify the same network against the first physical row, independent of rank and target."""
    require(name != "structure" or database == DATABASE, "different control database")
    source_module = source(name, fit)
    prices, proof = source_module.tape(database, fit)
    bank, layout = catalogue_replay.open_bank(catalogue_replay.RECEIPT_SHA)
    idx = np.searchsorted(bank.owners, menu["owners"])
    require(
        proof["fit"] == fit
        and proof["allow_promotion"] is False
        and proof["catalogue"] == catalogue_replay.RECEIPT_SHA
        and proof["arms"] == list(source_module.NAMES)
        and np.array_equal(bank.owners[idx], menu["owners"])
        and np.array_equal(bank.formula[bank.group[idx]], menu["formula"]),
        "different DB support",
    )
    expected = prices[proof["arms"].index(name), layout.scores[idx]]
    unique, ids = np.unique(layout.starts[idx], return_inverse=True)
    bits = torch.as_tensor(bank.bits[unique], device=query.device)
    shifts = torch.arange(7, -1, -1, device=query.device).byte()
    similarities = query @ p.embed(model, bits, shifts).T
    got = (
        similarities[torch.arange(len(query), device=query.device), torch.as_tensor(ids, device=query.device)]
        .cpu()
        .numpy()
    )
    diff = np.abs(got - expected)
    require(np.allclose(got, expected, rtol=1e-5, atol=2e-5), "incorrect catalogue comparison")
    return dict(n=len(got), mean_abs=float(diff.mean()), max_abs=float(diff.max()))


@torch.inference_mode()
def fragments(name, fit):
    before = perf_counter()
    owners, _ = unified_inputs.load(p.QUERIES)
    plan = panel_nested.Plan()
    model = network(name, fit, plan)
    query = model.spectrum(*p.spectra.observed(plan, owners), kernel=refit_model.KERNEL)[0]
    require(
        p.finite(query) and query.shape == (len(owners), WIDTH) and query.dtype == torch.float32,
        "invalid queries",
    )
    packed = torch.from_numpy(p.fragments.verified()).cuda()
    require(len(packed) == p.SIZE, "unknown vocabulary")
    shifts = torch.arange(7, -1, -1, device=query.device).byte()
    scores = query.new_empty((len(query), p.SIZE))
    torch.cuda.synchronize()
    ready = perf_counter()
    for start in range(0, p.SIZE, p.TILE):
        sl = slice(start, start + p.TILE)
        scores[:, sl] = query @ p.embed(model, packed[sl], shifts).T
    require(p.finite(scores), "invalid piece scores")
    projected = perf_counter()
    root = ROOT / name
    root.mkdir(parents=True, exist_ok=False)
    q = query.cpu().numpy()
    with (root / "encoded.f32").open("xb") as f:
        f.write(q)
    digest = hashlib.sha256()
    with (root / "fragments.f32").open("xb") as f:
        for chunk in scores.split(64):
            block = chunk.cpu().numpy()
            digest.update(block)
            f.write(block)
    return dict(
        binding=binding(name, fit),
        query=grammar.sha(q),
        fragments=digest.hexdigest(),
        load_s=ready - before,
        project_s=projected - ready,
        seal_s=perf_counter() - projected,
    )


def fragment_receipt(name, pin):
    doc = read_receipt(ROOT / name / "fragments.json", pin)
    require(doc["binding"] == binding(name, doc["binding"]["fit"]), "changed fragment model")
    return doc


def support(name, pin):
    from scripts.discovery import join_graphs

    root = ROOT / name
    doc = read_receipt(root / "menus.json", pin)
    fragment = fragment_receipt(name, doc["proxy"])
    require(
        doc["builder"] == join_graphs.binding() and doc["fit"] == fragment["binding"]["fit"],
        "changed menu contract",
    )
    with np.load(checked(root / "menu.npz", doc["menu"]), allow_pickle=False) as data:
        menu = dict(data)
    owners, formula = unified_inputs.load(p.QUERIES)
    menus.validate(menu, len(owners))
    n = len(menu["old"])
    require(
        doc["unique"] == n
        and doc["slots"] == len(menu["slots"])
        and menu["reference"].shape == menu["prior"].shape == (n,),
        "incorrect menu shape",
    )
    return dict(menu, owners=owners, formula=formula), doc, fragment


def prices(name, pin, database, assay):
    from scripts.discovery import join_prices

    return join_prices.run(name, pin, database, assay)


def issued(name, pin):
    from scripts.discovery import join_prices

    root = ROOT / name
    doc = read_receipt(root / "prices.json", pin)
    menu, meta, fragment = support(name, doc["menu_pin"])
    require(
        doc["fit"] == meta["fit"]
        and doc["model"] == fragment["binding"]
        and doc["scorer"] == grammar.digest(join_prices.__file__)
        and doc["arm"] == name,
        "changed graph pricing model",
    )
    menu["exact"] = np.memmap(
        checked(root / "exact.i32", meta["exact"]), dtype="<i4", mode="r", shape=(meta["unique"], menus.WIDTH)
    )
    scores = np.fromfile(root / "prices.f32", dtype="<f4")
    require(
        scores.shape == menu["slots"].shape
        and np.isfinite(scores).all()
        and grammar.sha(scores) == doc["costs"],
        "changed graph score rows",
    )
    return menu, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fragments", "menus", "prices"))
    parser.add_argument("name", choices=NAMES)
    parser.add_argument("pin", help="fit, fragment receipt or menu receipt, respectively")
    parser.add_argument("--reference", help="Structure menu receipt for physical row reuse")
    parser.add_argument("--database", help="matching database score receipt")
    parser.add_argument("--assay", help="optional matching checkpoint price receipt on fixed graph rows")
    args = parser.parse_args()
    cpu = args.stage == "menus"
    if not cpu:
        refit_model.configure()
    with usage.Scope() as scope:
        if args.stage == "fragments":
            doc = fragments(args.name, args.pin)
        elif cpu:
            from scripts.discovery import join_graphs

            doc = join_graphs.run(args.name, args.pin, args.reference)
        else:
            require(args.database is not None, "missing database")
            doc = prices(args.name, args.pin, args.database, args.assay)
    doc.update(usage=usage.process(), scope=scope.report())
    if not cpu:
        doc.update(reserved=torch.cuda.max_memory_reserved() / 2**30)
    print(doc)
    grammar.stamp(ROOT / args.name / f"{args.stage}.json", doc)


if __name__ == "__main__":
    main()
