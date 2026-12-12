"""Fit shared bond-break rates and observation assignments on real search outcomes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from casmi import usage
from casmi.inverse import cleavage, cleavage_pack
from scripts.discovery import (
    catalogue_fit,
    cleavage_base,
    fit_projection,
    fit_worker,
    ion_bridge,
    ion_bridge_issue,
    ion_bridge_live,
    ion_bridge_live_release,
    ion_bridge_release,
    isomer_fit,
    panel_ancestry,
    panel_nested,
    panel_spectra,
    rel_reader_data,
    rel_site_inputs,
    transfer_fit,
)
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_cleavage_reader_20261212")
MODULE = "scripts.discovery.cleavage_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
EPOCHS = 4
BATCH = 128
ARMS = ("single", "paired")
TARGET = transfer_fit.TARGET
TARGET_SHA = transfer_fit.TARGET_SHA


def declaration(root):
    return {**base.declaration(root), "producer": DRIVER}


def binding(role):
    historical = role == "historical"
    proof = dict(menu=ion_bridge_live.HISTORY, role=role) if historical else rel_reader_data.binding(role)
    return dict(
        **proof,
        bridges=(ion_bridge_live_release.PIN if historical else getattr(ion_bridge_release, role.upper())),
        offsets=cleavage_base.pin(role),
    )


def contract():
    from casmi.inverse import cleavage_features

    require(not TARGET.is_symlink() and data.digest(TARGET) == TARGET_SHA, "changed FIT outcomes")
    return dict(
        schema="casmi.discovery.cleavage.v1",
        trainer=data.digest(DRIVER),
        plan=data.PLAN,
        teacher=[0],
        upstream=binding("fit"),
        code={
            module.__name__: data.digest(module.__file__)
            for module in (
                base,
                catalogue_fit,
                fit_worker,
                cleavage,
                cleavage_features,
                cleavage_pack,
                ion_bridge,
                ion_bridge_issue,
                rel_site_inputs,
                rel_reader_data,
                transfer_fit,
                cleavage_base,
            )
        },
        target=TARGET_SHA,
        epochs=EPOCHS,
        batch=BATCH,
        models=list(ARMS),
        allow_promotion=False,
    )


class Table:
    """Authenticated inputs. The only outcome reader is run(), for FIT."""

    def __init__(self, role):
        source = binding(role)
        offsets = cleavage_base.load(role)
        if role == "historical":
            bridge = ion_bridge_live.load()
            unique = ion_bridge_live.unique_sites()
        else:
            bridge = ion_bridge.load(role)
            sites = rel_site_inputs.load(role)
            require(
                sites.menu == source["menu"]
                and sites.sha256 == source["sites"]
                and np.array_equal(sites.index, bridge.index),
                "changed atom order",
            )
            unique = sites.unique
        require(
            bridge.menu == offsets.menu == source["menu"]
            and bridge.role == role
            and bridge.sha256 == source["bridges"]
            and offsets.sha256 == source["offsets"]
            and np.array_equal(bridge.index != 0, np.isfinite(offsets.transfer))
            and bridge.values.shape == (len(bridge.index), 96, 16)
            and (bridge.values[:, 0, 9] >= 1).all(),
            "changed physical event or position axis",
        )
        self.store = cleavage_pack.Store(bridge, unique, "cuda")
        self.peaks = rel_reader_data.upload(bridge.values)
        self.offsets = offsets
        self.prior = rel_reader_data.upload(offsets.transfer)
        self.proof = dict(**source, n=len(bridge.index), width=self.store.width)

    def __len__(self):
        return self.proof["n"]

    def batch(self, ids, capacity):
        from casmi.inverse import cleavage_features

        packed = self.store.batch(ids, *capacity)
        x = self.peaks[ids]
        sides = cleavage_features.sides(packed)
        marks = cleavage_features.marks(packed, x, self.store.width)
        return packed, sides, marks, x[:, 0, 9], self.store.width, x.size(1)


def schedule(cost, epochs, batch):
    """Balance two ragged dimensions jointly without label or score access.

    Deal costly outliers first. Within each subsequent stripe pick the
    assignment that best cancels the two current load deviations. Random
    tie breaks and stripe perturbations change the partners every epoch.
    """
    n = len(cost)
    groups = (n + batch - 1) // batch
    rng = np.random.default_rng(37883)
    pad = groups * batch - n
    # Repeat a cheap real row only in masked slots. The packer rejects negative IDs.
    cheap = int(np.argmin(cost.sum(1)))
    indices = np.r_[np.arange(n), np.full(pad, cheap, np.int64)]
    size = cost[indices].astype(np.float64)
    size /= np.maximum(size.mean(0), 1)
    distance = np.linalg.norm(size - size.mean(0), axis=1)
    rows = np.empty((epochs, groups, batch), np.int32)
    for ep in range(epochs):
        bands = np.argsort(-distance * rng.uniform(0.85, 1.15, len(size))).reshape(batch, groups)
        load = np.zeros((groups, 2))
        directions = np.array([[1, 0], [0, 1], [0.707, 0.707], [0.707, -0.707]])
        for slot, band in enumerate(bands):
            # Compare sorting by each marginal, total work, or imbalance.
            order = np.argsort(size[band] @ directions.T, axis=0)
            places = np.argsort(-(load @ directions.T), axis=0)
            candidates = np.empty_like(order)
            np.put_along_axis(candidates, places, band[order], axis=0)
            inc = size[candidates] + load[:, None, :]
            choice = np.argmin(np.square(inc - inc.mean(0)).sum(axis=(0, 2)))
            selected = candidates[:, choice]
            rows[ep, :, slot] = selected
            load += size[selected]
        rng.shuffle(rows[ep], axis=0)
    valid = rows < n
    ids = indices[rows].astype(np.int32)
    actual = cost[ids].sum(2)
    capacity = tuple(max(256, (int(x) + 255) // 256 * 256) for x in actual.max((0, 1)))
    return ids, valid, capacity


def objective(logits, targets, active):
    """Order the offered keys only. An unreached key has no ranking gradient."""
    keep = active & (targets < logits.shape[1])
    chosen = torch.where(keep, targets, 0)
    nll = F.cross_entropy(logits, chosen, reduction="none")
    rr = logits.argmax(1) == chosen
    return torch.stack((torch.where(keep, nll, 0).sum(), (rr & keep).sum(), keep.sum()))


def train(table, targets, schedule_device, capacity, arm, *, profile):
    order, live, rates = schedule_device
    torch.manual_seed(37883)
    net = cleavage.Reader(paired=arm == "paired").cuda()
    rate = torch.zeros((), device="cuda")
    optimizer = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0.025, fused=True, capturable=True)
    ids = torch.empty_like(order[0, 0])
    active = torch.empty_like(live[0, 0])
    bad = torch.zeros((), dtype=torch.bool, device="cuda")
    totals = torch.zeros(3, device="cuda")

    def update():
        optimizer.zero_grad(set_to_none=True)
        inputs = table.batch(ids, capacity)
        bad.logical_or_(inputs[0].overflow)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            change = net(*inputs)
        sums = objective(table.prior[ids] + change, targets[ids], active)
        (sums[0] / BATCH).backward()
        optimizer.step()
        totals.add_(sums.detach())

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    times, history = [], []
    start = perf_counter()
    with torch.cuda.stream(stream):
        for epoch in range(len(order)):
            left, right = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            left.record()
            totals.zero_()
            for b in range(order.size(1)):
                ids.copy_(order[epoch, b])
                active.copy_(live[epoch, b])
                rate.copy_(rates[epoch, b])
                if epoch == 0 and b < 4:
                    update()
                    continue
                if epoch == 0 and b == 4:
                    with torch.cuda.graph(graph, stream=stream):
                        update()
                graph.replay()
            history.append(totals.clone())
            right.record()
            times.append((left, right))
    torch.cuda.current_stream().wait_stream(stream)
    summary = torch.stack(history).cpu().numpy()
    steps = order.shape[0] * order.shape[1]
    require(
        np.isfinite(summary).all()
        and not bad.item()
        and int(optimizer.state[net.root.weight]["step"]) == steps
        and (profile or (summary[:, 2] == (targets < table.store.width).sum().item()).all()),
        "overflow or invalid optimized step",
    )
    report = dict(
        steps=steps,
        seconds=[a.elapsed_time(b) / 1e3 for a, b in times],
        elapsed_s=perf_counter() - start,
        columns=["nll", "top1"],
        history=(summary[:, :2] / summary[:, 2:]).tolist(),
        reached=summary[:, 2].tolist(),
        parameters=sum(p.numel() for p in net.parameters()),
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    print(arm, steps, report["seconds"], report["history"][-1], flush=True)
    return {k: t.cpu() for k, t in net.state_dict().items()} if not profile else {}, report


def run(sources, *, profile):
    cfg = contract()
    require(isomer_fit.contract_digest(cfg) == sources, "changed fitting policy")
    base.configure()
    start = perf_counter()
    table = Table("fit")
    targets = rel_reader_data.upload(np.frombuffer(TARGET.read_bytes(), np.uint8).astype(np.int64))
    require(len(table) == len(targets) == 70902 and targets.max().item() <= table.store.width, "FIT size")
    upload = perf_counter() - start
    ids, valid, cap = schedule(table.store.cost, EPOCHS, BATCH)
    rates = base.learning_rates(np.prod(ids.shape[:2])).reshape(ids.shape[:2])
    keep = (slice(0, 2), slice(0, 60)) if profile else slice(None)
    dev = tuple(rel_reader_data.upload(np.ascontiguousarray(x[keep])) for x in (ids, valid, rates))
    fill = (table.store.cost.sum(0) / np.array(cap) / ids.shape[1]).tolist()
    print("Loaded", upload, cap, fill, flush=True)
    states, reports = {}, {}
    for arm in ARMS:
        states[arm], reports[arm] = train(table, targets, dev, cap, arm, profile=profile)
        require(all(torch.isfinite(v).all().item() for v in states[arm].values()), "nonfinite state")
    stats = dict(
        contract=cfg,
        trainer=cfg["trainer"],
        inputs=table.proof,
        binding=dict(pairs=fit_projection.PAIRS_SHA),
        reports=reports,
        capacity=cap,
        useful=fill,
        elapsed_s=perf_counter() - start,
        upload_s=upload,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
    )
    require(contract() == cfg, "changed during fitting")
    return states, stats


def verify(pin):
    root = ROOT / "fit"
    header = root / "fit.json"
    raw = header.read_bytes()
    require(len(pin) == 64 and data.sha(np.frombuffer(raw, np.uint8)) == pin, "changed fit")
    doc = json.loads(raw)
    plan = panel_nested.Plan()
    parent = panel_ancestry.Parent(**doc["parent"])
    decl = declaration(root)
    require(
        doc["contract"] == contract()
        and tuple(doc["teacher"]) == data.TEACHER
        and doc["pin"] == plan.plan_sha256(data.TEACHER, **decl)
        and Path(parent.artifact) == decl["output"]
        and Path(parent.receipt) == decl["receipt"]
        and doc["binding"]["pairs"] == data.sha(plan.fit_rows(data.TEACHER))
        and doc["inputs"]["n"] == 70902
        and all(doc["inputs"][k] == v for k, v in doc["contract"]["upstream"].items())
        and doc["allow_promotion"] is False
        and all(r["steps"] == (70902 + BATCH - 1) // BATCH * EPOCHS for r in doc["reports"].values()),
        "invalid family lineage",
    )
    verified = panel_ancestry.verify({"cleavage": parent}, **panel_spectra.observed_sources())
    require(verified["cleavage"] == doc["weights"], "wrong learned evidence")
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "profile", "fit", "worker"])
    parser.add_argument("--pin")
    parser.add_argument("--sources")
    parser.add_argument("--out-fd", type=int)
    args = parser.parse_args()
    if args.mode == "worker":
        fit_worker.publish(args.out_fd, *run(args.sources, profile=False))
        return
    with usage.Scope() as scope:
        if args.mode == "plan":
            print("Pins", *catalogue_fit.prepare(sys.modules[__name__], panel_nested.Plan(), ROOT / "fit"))
            print(scope.report())
            return
        if args.mode == "profile":
            _, report = run(args.sources, profile=True)
        else:
            report = catalogue_fit.fit(
                sys.modules[__name__], panel_nested.Plan(), ROOT / "fit", args.pin, args.sources
            )
    report.update(allow_promotion=False, scope=scope.report(), process=usage.process())
    if args.mode == "profile":
        print(json.dumps(report, allow_nan=False))
    else:
        path = ROOT / "fit" / "fit.json"
        with path.open("x") as out:
            json.dump(report, out, allow_nan=False, indent=2)
        print("Frozen", data.digest(path), report["scope"], report["elapsed_s"])


if __name__ == "__main__":
    main()
