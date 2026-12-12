"""Original cooperative-cleavage trainer and physical inputs against installed energies."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.inverse import internal_loss, trajectory_site_pack, yield_reader
from scripts.discovery import (
    cleavage_fit,
    cooperative_cleavage_fit,
    event_issue,
    observed_bridge_channel,
    observed_geometry_combined,
    observed_product_inputs,
    observed_product_mount,
    path_ladder_table,
    path_ladder_virtual,
    path_reader_fit,
    refit_model,
)
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "e90ace4ee23de8af3e2ab4c442289348566f95903ef85609d219e3faf8b56878"


def geometry(raw, orders):
    def view(fields, prefix=""):
        return SimpleNamespace(**{k: raw[prefix + k] for k in fields.split()})

    source = view("sid sites whole cuts cut_off mask")
    source.index = raw["index_raw"]
    source.values = raw["ions"]
    require(np.array_equal(source.sid[source.index], orders["sid"]), "different products axis")
    virtual = observed_bridge_channel.Conditional(
        source=source,
        **vars(view("owner position index values hits hit_off channel heavy isotope")),
    )
    pairs = view("ring ring_off group exposure hits off isotope", "two_")
    return virtual, pairs


def table(raw, orders):
    v, pair = geometry(raw, orders)
    all_rows = path_reader_fit.Physical(v, pair, v.sites)
    all_rows.neighbors = yield_reader.cache(all_rows.peaks)
    all_rows.exposure = internal_loss.cache(all_rows.peaks)
    profiles = torch.from_numpy(v.owner).cuda()
    all_rows.scan_context = torch.from_numpy(raw["scan"].view(np.int16)).cuda().view(torch.bfloat16)[profiles]
    all_rows.primary = path_ladder_virtual.Primary(all_rows.store, torch.from_numpy(raw["count"]).cuda())
    all_rows.ladder = path_ladder_table.Ladder(
        all_rows.store, torch.from_numpy(raw["alias"]).cuda(), torch.from_numpy(raw["moments"]).cuda()
    )
    schedule, _, cap = cleavage_fit.schedule(all_rows.cost, 1, cooperative_cleavage_fit.BATCH)
    require(cap == all_rows.sentinel, "ragged budget changed")
    all_rows.context = trajectory_site_pack.Store(
        torch.from_numpy(raw["graph_index"]).cuda(),
        torch.from_numpy(raw["graph_words"].view(np.int64).ravel()).cuda(),
        torch.from_numpy(raw["graph_span"].view(np.int16)).cuda(),
        int(raw["graph_degree"]),
        all_rows.store.raw_off,
        all_rows.extra.raw,
        all_rows.store.index,
        schedule,
    )
    return v, all_rows


def correction(model, current, ids, cap):
    args = cooperative_cleavage_fit.features(current, ids, current.batch(ids, cap))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        response = model(*args)
    return response[None], cooperative_cleavage_fit.invalid(args)


def run(scope):
    path = observed_product_mount.ROOT / "physical.json"
    require(not path.exists() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "rerun")
    refit_model.configure()
    torch.use_deterministic_algorithms(True)
    doc = observed_product_inputs.receipt(PIN)
    orders = observed_product_inputs.arrays(doc, "prices.npz")
    raw = observed_product_inputs.arrays(doc, "geometry.npz")
    v, current = table(raw, orders)
    _, payload = observed_geometry_combined.state()
    arm = doc["contract"]["arm"]
    net = cooperative_cleavage_fit.make(arm)
    net.load_state_dict(payload[arm], strict=True)
    reader = SimpleNamespace(TRAIN=cooperative_cleavage_fit, ARMS=(arm,), corrections=correction)
    estimated = event_issue.increments(reader, net.eval().cuda(), current)
    received = v.restore(estimated[0]).cpu().numpy()
    require(
        np.array_equal(received, orders["absolute"])
        and np.array_equal(received + orders["base"], orders["prices"]),
        "changed measurement response or restored energy",
    )
    proof = dict(
        producer=digest(__file__),
        exposure=PIN,
        fit=observed_geometry_combined.FIT,
        prices=sha(orders["prices"]),
        absolute=sha(received),
        slots=int(np.count_nonzero(v.index)),
        profiles=len(v.index),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        usage=usage.process(),
        scope=scope.report(),
    )
    with path.open("x") as f:
        json.dump(proof, f, indent=2)
    print(digest(path), proof)


if __name__ == "__main__":
    with usage.Scope() as account:
        run(account)
