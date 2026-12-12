"""Score each newly requested owner and graph once using the original Structure checkpoint."""

import argparse
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import panel_nested, refit_model, unified_writer
from scripts.discovery import rel_completion_caps as caps
from scripts.discovery import rel_completion_issue as issue
from scripts.discovery.frontier_real import require

ROOT = caps.ROOT


def materialize(choices, prior, extra):
    """Expand the private position handles. Never substitute a different query's graph price."""
    novel = choices < 0
    require((choices[~novel] < len(prior)).all() and (choices[novel] >= -len(extra)).all(), "bad handles")
    orders = np.empty(choices.shape, dtype=prior.dtype)
    orders[~novel] = prior[choices[~novel]]
    orders[novel] = extra[-1 - choices[novel]]
    return orders


def binding(menu_pin):
    return dict(
        menu_pin=menu_pin,
        source=caps.PRICES,
        fit=source.STRUCTURE,
        db=source.DATABASE,
        scorer=grammar.digest(__file__),
        kernel=grammar.digest(unified_writer.__file__),
        allow_promotion=False,
        oracle_inventory=True,
    )


def signed(pins, prices):
    prior, incumbent = source.issued("structure", caps.PRICES)
    require(
        all(np.array_equal(prior[k], pins[k]) for k in ("owners", "formula", "group", "ptr")),
        "changed cohort",
    )
    values = materialize(pins["choices"], incumbent, prices)
    require(len(prices) == len(pins["novel_slots"]) and np.isfinite(values).all(), "invalid prices")
    return prior, incumbent, values


@torch.inference_mode()
def score(pin):
    before = perf_counter()
    menu, meta = issue.load(pin)
    model = source.network("structure", source.STRUCTURE, panel_nested.Plan())
    q = torch.from_numpy(caps.queries()).cuda()
    check = source.validate_database("structure", source.STRUCTURE, source.DATABASE, menu, model, q)
    path = checked(ROOT / "menus" / "bits.u8", meta["bits"])
    pack = torch.from_numpy(np.memmap(path, mode="c", dtype="u1", shape=(meta["added"], 1152))).cuda()
    torch.cuda.synchronize()
    ready = perf_counter()
    values = unified_writer.costs(model, q, pack, menu["novel_ptr"], menu["novel_slots"]).cpu().numpy()
    finish = perf_counter()
    _, _, prices = signed(menu, values)
    with (ROOT / "prices.f32").open("xb") as f:
        f.write(values)
    return dict(
        binding=binding(pin),
        ordered_sha=grammar.sha(prices),
        extra=grammar.sha(values),
        paid=prices.shape[1],
        added=len(values),
        database=check,
        load_s=ready - before,
        price_s=finish - ready,
        check_s=perf_counter() - finish,
    )


def load(pin):
    doc = source.read_receipt(ROOT / "prices.json", pin)
    menu_pin = doc["binding"]["menu_pin"]
    require(doc["binding"] == binding(menu_pin), "different ranker")
    menu, meta = issue.load(menu_pin)
    values = np.fromfile(checked(ROOT / "prices.f32", doc["extra"]), "<f4")
    prior, incumbent, prices = signed(menu, values)
    require(grammar.sha(prices) == doc["ordered_sha"], "position price mismatch")
    menu["exact"] = np.memmap(
        checked(ROOT / "menus" / "exact.i32", meta["exact"]),
        mode="r",
        dtype="<i4",
        shape=(meta["added"], issue.WIDTH),
    )
    return menu, prices, prior, incumbent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    refit_model.configure()
    with usage.Scope() as scope:
        doc = score(parser.parse_args().pin)
    doc.update(
        process=usage.process(), scope=scope.report(), reserved=torch.cuda.max_memory_reserved() / 2**30
    )
    print(doc)
    grammar.stamp(ROOT / "prices.json", doc)
