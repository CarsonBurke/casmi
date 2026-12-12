"""One checkpoint for fragment retrieval, graph scoring and catalogue comparison."""

from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import panel_nested, refit_model, unified_inputs
from scripts.discovery import unified_menus as menus
from scripts.discovery import unified_projection as p
from scripts.discovery.frontier_real import require
from scripts.discovery.unified_inputs import ROOT
from scripts.discovery.unified_projection import DB as DB
from scripts.discovery.unified_projection import FIT as FIT

MENU = "443cc1aa2a7dbc2aa0f08c195a2e6275f38856459c4f761c11be8808f341f2de"


def support():
    meta = p.rotation_grade_issue.read_receipt(ROOT / "menus.json", MENU)
    path = ROOT / "menu.npz"
    require(
        meta["binding"] == menus.binding() and meta["menu"] == grammar.digest(path),
        "changed physical menu",
    )
    with np.load(path, allow_pickle=False) as f:
        menu = dict(f)
    owners, formula = unified_inputs.load(p.QUERIES)
    menus.validate(menu, len(owners))
    require(
        len(menu["old"]) == meta["unique"] and len(menu["slots"]) == meta["slots"], "incorrect proposal count"
    )
    return dict(menu, owners=owners, formula=formula), meta


def costs(model, query, packed, ptr, slots, tile=8192):
    """Encode every graph once, returning one price for each permitted owner and graph pair."""
    require(
        query.shape[0] + 1 == len(ptr)
        and ptr[0] == 0
        and ptr[-1] == len(slots)
        and (np.diff(ptr) >= 0).all()
        and ((slots >= 0) & (slots < len(packed))).all(),
        "invalid pricing axes",
    )
    order = np.argsort(slots, kind="stable")
    owners = np.repeat(np.arange(len(query)), np.diff(ptr))[order]
    indices = slots[order]
    bounds = np.searchsorted(indices, np.arange(0, len(packed) + tile, tile))
    device = query.device
    dest = torch.as_tensor(order, device=device)
    # Assemble row and column addresses on the host once. Avoid a device
    # synchronization per query, including when several owners share a graph.
    batch = []
    rows = np.empty(len(slots), np.int64)
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        unique, rows[a:b] = np.unique(owners[a:b], return_inverse=True)
        batch.append(unique)
    if not batch:
        return query.new_empty(0)
    row = torch.as_tensor(rows, device=device)
    col = torch.as_tensor(indices % tile, device=device)
    lookup = torch.as_tensor(np.concatenate(batch), device=device)
    shifts = torch.arange(7, -1, -1, device=device).byte()
    output = query.new_full((len(slots),), torch.nan)
    start = 0
    for i, part in enumerate(packed.split(tile)):
        take = slice(bounds[i], bounds[i + 1])
        stop = start + len(batch[i])
        score = query[lookup[start:stop]] @ p.embed(model, part, shifts).T
        output[dest[take]] = score[row[take], col[take]]
        start = stop
    require(p.finite(output), "incomplete prices")
    return output


def binding():
    return dict(support=MENU, code=grammar.digest(__file__), model=p.binding(), allow_promotion=False)


@torch.inference_mode()
def issue():
    before = perf_counter()
    data, meta = support()
    model = p.network(panel_nested.Plan())
    path = ROOT / "encoded.f32"
    require(grammar.digest(path) == menus.source()["query"], "changed queries")
    query = torch.from_numpy(
        np.fromfile(path, dtype="<f4").reshape(len(data["owners"]), refit.BITS + refit.HIDDEN)
    ).cuda()
    path = ROOT / "bits.u8"
    require(grammar.digest(path) == meta["bits"], "invalid candidate encodings")
    packed = torch.from_numpy(np.memmap(path, mode="c", dtype="u1", shape=(meta["unique"], 1152))).cuda()
    torch.cuda.synchronize()
    begin = perf_counter()
    prices = costs(model, query, packed, data["ptr"], data["slots"]).cpu().numpy()
    end = perf_counter()
    with (ROOT / "prices.f32").open("xb") as f:
        f.write(prices)
    return dict(binding=binding(), costs=grammar.sha(prices), load_s=begin - before, score_s=end - begin)


def issued(pin):
    doc = p.rotation_grade_issue.read_receipt(ROOT / "prices.json", pin)
    require(doc["binding"] == binding(), "changed scoring source")
    data, meta = support()
    path = ROOT / "exact.i32"
    require(grammar.digest(path) == meta["exact"], "changed graph identities")
    data["exact"] = np.memmap(path, dtype="<i4", mode="r", shape=(meta["unique"], menus.WIDTH))
    scores = np.fromfile(ROOT / "prices.f32", dtype="<f4")
    require(
        scores.shape == data["slots"].shape
        and np.isfinite(scores).all()
        and grammar.sha(scores) == doc["costs"],
        "changed score rows",
    )
    return data, scores


if __name__ == "__main__":
    refit_model.configure()
    with usage.Scope() as scope:
        doc = issue()
    doc.update(usage=usage.process(), scope=scope.report(), reserved=torch.cuda.max_memory_reserved() / 2**30)
    print(doc)
    grammar.stamp(ROOT / "prices.json", doc)
