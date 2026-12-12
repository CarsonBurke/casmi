"""Learn physical charge assignments by reversing sides and exchanging real isomer contacts."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import carrier_contrast as model
from casmi.inverse import charge_flux, cleavage_features, cleavage_two_features
from scripts.discovery import (
    charge_flux_fit,
    cleavage_fit,
    conditional_innovation_fit,
    event_fit,
    fit_routes_table,
    fit_routes_target,
    peak_graph_inputs,
    peak_graph_marks,
    refit_model,
    route_training,
    trajectory_site_transfer,
)
from scripts.discovery import (
    writer_balanced as io,
)
from scripts.discovery.path_device import _upload as upload
from scripts.discovery.peak_graph_fit import split
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_carrier_contrast_20261212")
EPOCHS = 14
BATCH = 128
ARMS = ("contrast", "ordinary")


def features(table, ids):
    c, h, r, e = table.cap
    one = table.store.batch(ids, c, h)
    two = table.extra.batch(ids, c, r, e)
    idx = table.store.index[ids]
    graph = table.context.batch(idx, c, r, two)
    tree = charge_flux.tape(table.context, table.trees, idx, two.whole, graph, c, r)
    peaks = table.peaks[ids]
    first = cleavage_features.marks(one, peaks, 128)
    second = cleavage_two_features.marks(two, peaks, 128)
    side = one.edge * 2 + one.hit[:, 2].int()
    ratio1 = cleavage_features.sides(one)[:, :, 20].flatten().index_select(0, side)
    ratio2 = cleavage_two_features.sides(one, two)[:, 0, 4]
    return graph, tree, one, two, peaks, first, second, ratio1, ratio2


def invalid(args):
    graph, tree, one, two = args[:4]
    return graph.error | (tree.bad != 0) | one.overflow | two.overflow


def prepare():
    doc = peak_graph_inputs.proof("fit")["upstream"]
    t = fit_routes_table.Table(pin=doc["paths"], arm="joint", epochs=EPOCHS, batch=BATCH)
    trajectory_site_transfer.activate(t, epochs=EPOCHS, batch=BATCH)
    require(t.proof["menu"] == doc["menu"] and t.proof["chemistry"] == doc["chemistry"], "changed FIT")
    charge_flux_fit.attach(t, "fit")
    groups = route_training.extras(doc["menu"], ("groups",))["groups"]
    labels = fit_routes_target.load(doc["target"])
    require(labels.menu == doc["menu"], "changed answer axis")
    fit, check = split(labels)
    path = peak_graph_marks.reader_fit_gap.ROOT / "scores.npz"
    require(digest(path) == peak_graph_marks.FIT_TAPE, "changed FIT prior")
    with np.load(path) as f:
        t.price = upload(f["scalar"].astype(np.float32))
    t.groups = upload(groups)
    t.target = upload(np.where(labels.target < 128, labels.target, 0).astype(np.int64))
    mask = np.zeros((2, len(t)), np.float32)
    mask[0, fit] = mask[1, check] = 1
    t.masks = upload(mask)
    rows, live, cap = cleavage_fit.schedule(t.cost, EPOCHS, BATCH)
    rate = refit_model.learning_rates(rows.size // BATCH).reshape(rows.shape[:2])
    require(cap == t.sentinel and mask[:, rows[0][live[0]]].sum(1).tolist() == [61952, 4008], "changed pass")
    proof = dict(
        upstream=doc,
        tree=charge_flux_fit.PIN,
        price=peak_graph_marks.FIT_TAPE,
        fit=sha(fit),
        check=sha(check),
    )
    return t, (upload(rows), upload(live), upload(rate)), proof


def train(t, schedule, base, arm, profile):
    torch.manual_seed(37883)
    net = model.Reader().cuda()
    net.graph.load_state_dict(base)
    rate = torch.zeros((), device="cuda")
    opt = torch.optim.AdamW(
        net.parameters(), lr=rate, weight_decay=0.03, betas=(0.9, 0.95), fused=True, capturable=True
    )
    order, live, rates = schedule
    epochs, steps = (2, 32) if profile else order.shape[:2]
    ids = torch.empty_like(order[0, 0])
    active = torch.empty_like(live[0, 0])
    totals = torch.zeros((2, 7), device="cuda")
    bad = torch.zeros((), device="cuda", dtype=torch.bool)

    def step():
        opt.zero_grad(set_to_none=True)
        route = t.router(ids)
        args = features(t, route.ids)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            signal, counts = net(*args)
        signal = route.restore(signal.movedim(-1, 0)).movedim(0, -1)
        counts = route.restore(counts.permute(2, 3, 0, 1)).permute(2, 3, 0, 1)
        metrics = model.loss(signal, counts, t.price[ids], t.groups[ids], t.target[ids])
        mask = t.masks[:, ids] * active
        objective = metrics[0]
        if arm == "contrast":
            objective = objective + 0.5 * metrics[2] + 0.25 * metrics[3]
        ((objective * mask[0]).sum() / BATCH).backward()
        opt.step()
        bad.logical_or_(invalid(args) | route.overflow)
        totals[:, :6].add_(mask @ metrics.detach().T)
        totals[:, 6].add_(mask.sum(1))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    history = []
    best, chosen, state = float("inf"), 0, None
    with torch.cuda.stream(stream):
        for ep in range(epochs):
            timers = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            totals.zero_()
            timers[0].record()
            for j in range(steps):
                ids.copy_(order[ep, j])
                active.copy_(live[ep, j])
                rate.copy_(rates[ep, j])
                if ep == 0 and j < 4:
                    step()
                    continue
                if ep == 0 and j == 4:
                    with torch.cuda.graph(graph, stream=stream):
                        step()
                graph.replay()
            timers[1].record()
            value = totals.cpu().numpy()
            require(np.isfinite(value).all() and not bad.item(), "invalid physical training")
            if not profile:
                require(value[:, 6].tolist() == [61952, 4008], "missing owners")
            mean = value[:, :6] / value[:, 6:]
            report = dict(
                epoch=ep + 1,
                fit=mean[0].tolist(),
                validation=mean[1].tolist(),
                seconds=timers[0].elapsed_time(timers[1]) * 0.001,
            )
            print(arm, report, flush=True)
            history.append(report)
            if not profile and mean[1, 0] < best:
                best, chosen = float(mean[1, 0]), ep + 1
                state = {k: v.cpu() for k, v in net.state_dict().items()}
            if not profile and ep + 1 >= chosen + 5 and mean[1, 0] > best + 0.01:
                break
    torch.cuda.current_stream().wait_stream(stream)
    require(
        len(opt.state) == len(tuple(net.parameters()))
        and {int(s["step"]) for s in opt.state.values()} == {len(history) * steps},
        "missing updates",
    )
    report = dict(history=history, chosen=chosen)
    if not profile:
        p = ROOT / (arm + ".pt")
        with p.open("xb") as f:
            torch.save(state, f)
        report.update(weights=digest(p))
    return report


def run(profile):
    start = perf_counter()
    refit_model.configure()
    ROOT.mkdir(exist_ok=True, parents=True)
    t, schedule, proof = prepare()
    base = event_fit.models(conditional_innovation_fit, peak_graph_marks.FIT)["scalar"].graph.state_dict()
    print("ready", perf_counter() - start, t.cap, t.max_virtual, flush=True)
    reports = {arm: train(t, schedule, base, arm, profile) for arm in (ARMS[:1] if profile else ARMS)}
    return dict(
        reports=reports,
        proof=proof,
        program=digest(__file__),
        reader=digest(model.__file__),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "train"))
    mode = parser.parse_args().mode
    with usage.Scope() as scope:
        record = run(mode == "profile")
    io.publish(ROOT / (mode + ".json"), scope, **record)
