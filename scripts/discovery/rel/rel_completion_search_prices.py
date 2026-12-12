"""Project new products only. The prior action replay must yield the original slots exactly."""

import argparse
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import panel_nested, refit_model, unified_writer
from scripts.discovery import rel_completion_search as search
from scripts.discovery import rel_completion_search_issue as issue
from scripts.discovery.frontier_real import require

ROOT = search.ROOT


def binding(pin):
    return dict(
        menu_pin=pin,
        fit=source.STRUCTURE,
        database=source.DATABASE,
        scorer=grammar.digest(__file__),
        kernel=grammar.digest(unified_writer.__file__),
        allow_promotion=False,
        oracle_inventory=True,
    )


@torch.inference_mode()
def score(pin):
    start = perf_counter()
    menu, meta = issue.load(pin)
    receipt = source.read_receipt(ROOT / "caps.json", issue.CAPS)
    model = source.network("structure", source.STRUCTURE, panel_nested.Plan())
    data = np.fromfile(checked(ROOT / "query.f32", receipt["query"]), "<f4")
    query = torch.from_numpy(data.reshape(search.N, source.WIDTH)).cuda()
    verify = source.validate_database("structure", source.STRUCTURE, source.DATABASE, menu, model, query)
    packed = np.memmap(
        checked(issue.ROOT / "bits.u8", meta["packed"]),
        mode="c",
        dtype="u1",
        shape=(meta["unique"], issue.graphs.pack.bits.WIDTH),
    )
    bits = torch.from_numpy(packed).cuda()
    torch.cuda.synchronize()
    ready = perf_counter()
    values = unified_writer.costs(model, query, bits, menu["ptr"], menu["slots"]).cpu().numpy()
    require(values.shape == menu["slots"].shape and np.isfinite(values).all(), "missing whole-graph price")
    with (ROOT / "prices.f32").open("xb") as f:
        f.write(values)
    return dict(
        binding=binding(pin),
        database=verify,
        load_s=ready - start,
        price_s=perf_counter() - ready,
        sha=grammar.sha(values),
        n=len(values),
    )


def load(pin):
    doc = source.read_receipt(ROOT / "prices.json", pin)
    menu_pin = doc["binding"]["menu_pin"]
    require(doc["binding"] == binding(menu_pin), "different network")
    menu, meta = issue.load(menu_pin)
    values = np.fromfile(checked(ROOT / "prices.f32", doc["sha"]), "<f4")
    require(values.shape == menu["slots"].shape and np.isfinite(values).all(), "missing price")
    menu["exact"] = np.memmap(
        checked(issue.ROOT / "exact.i32", meta["exact"]),
        mode="r",
        dtype="<i4",
        shape=(meta["unique"], source.menus.WIDTH),
    )
    return menu, values, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    refit_model.configure()
    with usage.Scope() as scope:
        doc = score(parser.parse_args().pin)
    doc.update(usage=usage.process(), scope=scope.report(), reserved=torch.cuda.max_memory_reserved() / 2**30)
    print(doc)
    grammar.stamp(ROOT / "prices.json", doc)
