"""Train conditional key posteriors against actual held-family Structure search results."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import posterior_award, rel_pool, relational
from scripts.discovery import (
    catalogue_fit,
    fit_projection,
    fit_worker,
    isomer_fit,
    panel_ancestry,
    panel_nested,
    panel_spectra,
    rel_issue,
    rel_issue_grade,
    rel_reader_data,
)
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ARMS = ("joint", "ce", "prior")
EPOCHS = 12
BATCH = 256
ROOT = Path("data/tmp/discovery_rel_reader_20261212")
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
MODULE = "scripts.discovery.rel_reader_fit"
TARGET = ROOT / "fit-targets.u8"


def declaration(root):
    return {**base.declaration(root), "producer": DRIVER}


def make(arm):
    require(arm in ARMS, "unknown reader")
    return relational.Reader(prior=arm == "prior")


def contract():
    return dict(
        schema="casmi.discovery.rel-reader.v1",
        arms=list(ARMS),
        epochs=EPOCHS,
        batch=BATCH,
        plan=data.PLAN,
        pairs=fit_projection.PAIRS_SHA,
        trainer=data.digest(DRIVER),
        targets=data.digest(TARGET),
        upstream=rel_reader_data.binding("fit"),
        code={
            m.__name__: data.digest(m.__file__)
            for m in (
                base,
                catalogue_fit,
                fit_worker,
                rel_issue_grade,
                rel_reader_data,
                relational,
                posterior_award,
                rel_pool,
            )
        },
        loss="nll + award(tau=.02) except ce",
        lr="refit x 0.6",
        allow_promotion=False,
    )


def plan_inputs():
    # Only the controller opens the label ledger. No labels in the issued candidate data.
    menu = rel_issue.load_fit()
    labels = rel_issue_grade.attach(menu)
    require(
        data.sha(menu.owners) == fit_projection.OWNERS_SHA
        and len(menu.owners) == 70902
        and (labels.target >= 0).all()
        and (labels.target <= rel_issue.DEPTH).all()
        and (labels.target == rel_issue.DEPTH).sum() >= 1790,
        "wrong decision owners",
    )
    raw = labels.target.astype(np.uint8).tobytes()
    ROOT.mkdir(parents=True, exist_ok=True)
    if not TARGET.exists():
        with TARGET.open("xb") as out:
            out.write(raw)
    require(not TARGET.is_symlink() and TARGET.read_bytes() == raw, "target replacement")
    print("Targets", labels.sha256, int((labels.target == rel_issue.DEPTH).sum()), data.digest(TARGET))


def schedule(n, epochs, batch):
    """All queries exactly once per pass. Only the final, short batch has a masked tail."""
    rng = np.random.default_rng(37883)
    batches = (n + batch - 1) // batch
    order = np.zeros((epochs, batches * batch), np.int32)
    for indices in order:
        indices[:n] = rng.permutation(n)
    alive = np.arange(batches * batch).reshape(batches, batch) < n
    lr = base.learning_rates(epochs * batches).reshape(epochs, batches) * np.float32(0.6)
    return order.reshape(epochs, batches, batch), alive, lr


def per_owner(arm, logits, miss, available, targets):
    scores = torch.cat((logits, miss[:, None]), 1)
    logp = scores.log_softmax(1)
    nll = -logp.gather(1, targets[:, None]).squeeze(1)
    loss = nll
    if arm != "ce":
        loss = nll + posterior_award.award_loss(logp[:, :-1].exp(), targets, available=available)
    with torch.no_grad():
        first = (logits.argmax(1) == targets).float()
        outside = logp[:, -1].exp()
        error = (outside - (targets == logits.size(1)).float()).square()
    return torch.stack((loss, nll.detach(), first, outside.detach(), error))


def input_support(ions, valid):
    """Mask cells never observed in a FIT tuple so initialization cannot rank unknown ions."""
    chem = ions[..., :2].round().long().remainder(2048)
    chem = chem + torch.arange(2, device=ions.device) * 2048
    adduct = ions[..., 6].long()

    def seen(ids, width):
        # Padding maps to a private discarded cell. All writes have the same value.
        present = torch.zeros(width + 1, dtype=torch.bool, device=ids.device)
        present.scatter_(0, ids.flatten(), True)
        return present[:-1]

    return seen(chem.masked_fill(~valid[..., None], 4096), 4096), seen(adduct.masked_fill(~valid, 22), 22)


def train(table, targets, order, alive, rates, arm, support, *, profile):
    torch.manual_seed(37883)
    net = make(arm).cuda()
    with torch.no_grad():
        net.ions.chemical.weight.masked_fill_(~support[0][:, None], 0)
        net.ions.adduct.weight.masked_fill_(~support[1][:, None], 0)
    rate = torch.zeros((), device="cuda")
    optimizer = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0.025, fused=True, capturable=True)
    ids = torch.empty_like(order[0, 0])
    active = torch.empty_like(alive[0])
    totals = torch.zeros(5, device="cuda")

    def update():
        optimizer.zero_grad(set_to_none=True)
        measurements = table.batch(ids)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z, miss = net.read(*measurements)
        metrics = per_owner(arm, z, miss, measurements[-1], targets[ids])
        sums = (metrics * active).sum(1)
        (sums[0] / (len(table) / len(alive))).backward()
        optimizer.step()
        totals.add_(sums.detach())

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    times, history = [], []
    start = perf_counter()
    with torch.cuda.stream(stream):
        for epoch in range(2 if profile else EPOCHS):
            left, right = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            left.record()
            totals.zero_()
            for b in range(len(alive)):
                ids.copy_(order[epoch, b])
                active.copy_(alive[b])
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
    metrics = (torch.stack(history) / len(table)).cpu().numpy()
    steps = len(alive) * len(history)
    require(np.isfinite(metrics).all() and int(optimizer.state[net.word]["step"]) == steps, "invalid updates")
    result = dict(
        steps=steps,
        seconds=[a.elapsed_time(b) / 1e3 for a, b in times],
        elapsed_s=perf_counter() - start,
        columns=["objective", "nll", "first", "outside", "brier_miss"],
        history=metrics.tolist(),
        parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    print(arm, steps, result["seconds"], result["history"][-1], flush=True)
    return {k: t.cpu() for k, t in net.state_dict().items()} if not profile else {}, result


def run(sources, *, profile):
    cfg = contract()
    require(isomer_fit.contract_digest(cfg) == sources, "changed inputs before training")
    base.configure()
    start = perf_counter()
    table = rel_reader_data.Table("fit")
    require(len(table) == 70902 and table.proof["owners"] == fit_projection.OWNERS_SHA, "wrong observations")
    raw = TARGET.read_bytes()
    target = np.frombuffer(raw, np.uint8)
    require(data.sha(target) == cfg["targets"] and target.shape == (len(table),), "target mismatch")
    targets = rel_reader_data.upload(target.astype(np.int64))
    order, alive, rates = (rel_reader_data.upload(a) for a in schedule(len(table), EPOCHS, BATCH))
    require(
        torch.cat((table.live, torch.ones_like(table.live[:, :1])), 1)
        .gather(1, targets[:, None])
        .all()
        .item(),
        "answer on padding",
    )
    support = input_support(table.ions, table.valid)
    stats = dict(
        supported=[int(s.sum()) for s in support],
        contract=cfg,
        trainer=cfg["trainer"],
        inputs=table.proof,
        binding=dict(pairs=fit_projection.PAIRS_SHA),
        upload_s=perf_counter() - start,
    )
    states = {}
    for arm in ARMS:
        torch.cuda.reset_peak_memory_stats()
        states[arm], stats[arm] = train(table, targets, order, alive, rates, arm, support, profile=profile)
    stats.update(elapsed_s=perf_counter() - start)
    require(cfg == contract(), "changed while fitting")
    return states, stats


def verify(pin):
    root = ROOT / "fit"
    path = root / "fit.json"
    require(len(pin) == 64 and data.digest(path) == pin, "wrong reader fit")
    doc = json.loads(path.read_bytes())
    plan = panel_nested.Plan()
    parent = panel_ancestry.Parent(**doc["parent"])
    declaration_ = declaration(root)
    require(
        doc["contract"] == contract()
        and tuple(doc["teacher"]) == data.TEACHER
        and plan.sha256 == data.PLAN
        and doc["pin"] == plan.plan_sha256(data.TEACHER, **declaration_)
        and Path(parent.artifact) == declaration_["output"]
        and Path(parent.receipt) == declaration_["receipt"]
        and doc["binding"]["pairs"] == data.sha(plan.fit_rows(data.TEACHER))
        and doc["inputs"]["owners"] == fit_projection.OWNERS_SHA
        and doc["inputs"]["n"] == 70902
        and all(doc["inputs"][k] == v for k, v in doc["contract"]["upstream"].items())
        and doc["allow_promotion"] is False
        and all(doc[a]["steps"] == EPOCHS * ((70902 + BATCH - 1) // BATCH) for a in ARMS),
        "changed reader lineage or training",
    )
    actual = panel_ancestry.verify({"reader": parent}, **panel_spectra.observed_sources())["reader"]
    require(actual == doc["weights"], "wrong reader weights")
    return doc


def load(pin):
    doc = verify(pin)
    path = Path(doc["parent"]["artifact"])
    identity = panel_ancestry._identity(path)
    states = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    require(tuple(states) == ARMS, "wrong reader arms")
    models = {}
    for name, state in states.items():
        model = make(name)
        model.load_state_dict(state, strict=True)
        models[name] = model.cuda().eval()
    require(
        identity == panel_ancestry._identity(path) and data.digest(path) == doc["weights"], "changed reader"
    )
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "profile", "fit", "worker"])
    parser.add_argument("--sources")
    parser.add_argument("--pin")
    parser.add_argument("--out-fd", type=int)
    args = parser.parse_args()
    trial = sys.modules[__name__]
    root = ROOT / "fit"
    if args.mode == "worker":
        fit_worker.publish(args.out_fd, *run(args.sources, profile=False))
        return
    with usage.Scope() as scope:
        if args.mode == "plan":
            plan_inputs()
            print("Pins", *catalogue_fit.prepare(trial, panel_nested.Plan(), root))
            print(usage.process(), scope.report())
            return
        if args.mode == "profile":
            _, report = run(args.sources, profile=True)
        else:
            report = catalogue_fit.fit(trial, panel_nested.Plan(), root, args.pin, args.sources)
    report.update(scope=scope.report(), process=usage.process(), allow_promotion=False)
    if args.mode == "profile":
        print(json.dumps(report, allow_nan=False))
    else:
        path = root / "fit.json"
        with path.open("x") as out:
            json.dump(report, out, indent=2, allow_nan=False)
        print("Frozen", data.digest(path), report["scope"], report["elapsed_s"])


if __name__ == "__main__":
    main()
