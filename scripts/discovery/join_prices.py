"""Price each requested owner and physical graph once and restore two separate policies."""

from time import perf_counter

import numpy as np
import torch

from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as issue
from scripts.discovery import unified_writer as writer
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt


def requests(menu, prior):
    """Combine physical lookups without carrying an offer from one policy into the other."""
    require(
        np.array_equal(menu["owners"], prior["owners"])
        and np.array_equal(menu["group"], prior["group"])
        and np.array_equal(menu["formula"], prior["formula"]),
        "different owner or formula axes",
    )
    count = len(menu["old"])
    mapping = menu["prior"]
    n = len(prior["old"])
    shared = np.flatnonzero(mapping >= 0)
    require(
        mapping.shape == (count,)
        and np.all((mapping >= -1) & (mapping < n))
        and len(np.unique(mapping[shared])) == len(shared),
        "invalid physical mapping",
    )
    previous = np.full(n, -1, np.int64)
    previous[mapping[shared]] = shared
    extra = np.flatnonzero(previous < 0)
    previous[extra] = np.arange(len(extra)) + count
    width = count + len(extra)
    assignment = np.concatenate((menu["slots"], previous[prior["slots"]]))
    q = np.arange(len(menu["owners"]))
    owner = np.concatenate([np.repeat(q, np.diff(data["ptr"])) for data in (menu, prior)])
    unique, undo = np.unique(owner * width + assignment, return_inverse=True)
    rows, slots = np.divmod(unique, width)
    ptr = np.r_[0, np.bincount(rows, minlength=len(q)).cumsum()]
    return extra, ptr, slots, undo.ravel()


def upload(root, meta, prior_meta, extra, device):
    width = 1152
    n = meta["unique"]
    result = torch.empty((n + len(extra), width), dtype=torch.uint8, device=device)
    fresh = np.memmap(checked(root / "bits.u8", meta["bits"]), dtype="u1", mode="c", shape=(n, width))
    result[:n].copy_(torch.from_numpy(fresh))
    del fresh
    prior = np.memmap(
        checked(writer.ROOT / "bits.u8", prior_meta["bits"]),
        dtype="u1",
        mode="r",
        shape=(prior_meta["unique"], width),
    )
    for lo in range(0, len(extra), 65536):
        block = torch.from_numpy(prior[extra[lo : lo + 65536]])
        result[n + lo : n + lo + len(block)].copy_(block)
    return result


@torch.inference_mode()
def run(name, pin, database, assay):
    require(assay is None, "external score transfer is forbidden")
    before = perf_counter()
    root = issue.ROOT / name
    menu, meta, fragment = issue.support(name, pin)
    fit = meta["fit"]
    model = issue.network(name, fit, issue.panel_nested.Plan())
    prior, prior_meta = writer.support()
    path = checked(root / "encoded.f32", fragment["query"])
    query = torch.from_numpy(np.fromfile(path, dtype="<f4").reshape(len(menu["owners"]), issue.WIDTH)).cuda()
    check = issue.validate_database(name, fit, database, menu, model, query)
    ready = perf_counter()
    extra, ptr, slots, undo = requests(menu, prior)
    packed = upload(root, meta, prior_meta, extra, query.device)
    torch.cuda.synchronize()
    loaded = perf_counter()
    numbers = writer.costs(model, query, packed, ptr, slots).cpu().numpy()
    finished = perf_counter()
    prices, frozen = np.split(numbers[undo], [len(menu["slots"])])
    require(
        prices.shape == menu["slots"].shape
        and frozen.shape == prior["slots"].shape
        and numbers.dtype == np.float32
        and np.isfinite(numbers).all(),
        "incorrect scatter",
    )
    for key, array in (("prices", prices), ("fixed", frozen)):
        with (root / f"{key}.f32").open("xb") as f:
            f.write(array)
    return dict(
        arm=name,
        fit=fit,
        database=database,
        menu_pin=pin,
        model=fragment["binding"],
        scorer=grammar.digest(__file__),
        costs=grammar.sha(prices),
        fixed=grammar.sha(frozen),
        original=writer.MENU,
        parity=check,
        total_slots=len(undo),
        scored=len(slots),
        distinct=len(packed),
        load_s=ready - before,
        upload_s=loaded - ready,
        score_s=finished - loaded,
        allow_promotion=False,
    )


def fixed(name, pin):
    """This arm's scores on the *unchanged* 38295 menu, in its original order."""
    root = issue.ROOT / name
    doc = read_receipt(root / "prices.json", pin)
    meta = read_receipt(root / "menus.json", doc["menu_pin"])
    require(
        doc["arm"] == name
        and doc["fit"] == meta["fit"]
        and doc["model"] == issue.binding(name, doc["fit"])
        and doc["scorer"] == grammar.digest(__file__)
        and doc["allow_promotion"] is False
        and doc["original"] == writer.MENU,
        "unmatched model or fixed menu",
    )
    reference = read_receipt(writer.ROOT / "menus.json", writer.MENU)
    costs = np.fromfile(root / "fixed.f32", dtype="<f4")
    require(
        len(costs) == reference["slots"] and np.isfinite(costs).all() and grammar.sha(costs) == doc["fixed"],
        "incompatible fixed prices",
    )
    return costs
