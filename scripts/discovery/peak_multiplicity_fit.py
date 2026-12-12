"""Fit the physical residual with a family-separated internal validation curve."""

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import peak_multiplicity as model
from scripts.discovery import directed_peak_table as signed
from scripts.discovery import fit_routes_target, peak_graph_marks, refit_model, rel_ions, route_training
from scripts.discovery import peak_graph_inputs as anchor
from scripts.discovery.directed_peak_fit import BATCH, EPOCHS, RATE, metrics, schedule
from scripts.discovery.path_device import _upload as upload
from scripts.discovery.peak_graph_fit import split
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_peak_multiplicity_20261212")


@dataclass
class Table:
    inverse: torch.Tensor
    count: torch.Tensor
    ions: torch.Tensor
    marks: torch.Tensor
    groups: torch.Tensor
    price: torch.Tensor

    def batch(self, rows):
        count = self.count.index_select(0, self.inverse[rows])
        return self.ions[rows], None, count.float().mul_(1 / 16), self.marks[rows].float()


def load(role, doc, values, groups, price):
    key = "fit" if role == "fit" else "held"
    path = signed.ROOT / f"{key}.json"
    require(digest(path) == signed.PINS[key], "different signed tape")
    info = json.loads(path.read_bytes())["values"][role]
    n = info["n"]
    require(
        info["binding"] == doc.get("upstream", doc)
        and info["parent"] == anchor.PINS
        and n == len(values)
        and price.shape == groups.shape == (n, 128),
        "changed multiplicity axis",
    )
    root = signed.ROOT / role
    rows = np.fromfile(root / "order", dtype=np.int32)
    require(np.array_equal(np.sort(rows), np.arange(n)) and sha(rows) == info["order"], "row drift")
    code = torch.empty((n, 128, 96, 2), device="cuda", dtype=torch.int8)
    signed.transfer(root / "count", code, info["count"])
    return Table(
        upload(np.argsort(rows).astype(np.int32)),
        code,
        upload(values),
        anchor.marks(role, doc),
        upload(groups),
        upload(price),
    )


def fit_table():
    doc = anchor.proof("fit")
    upstream = doc["upstream"]
    ions = rel_ions.load_fit()
    m = route_training.extras(upstream["menu"], ("sid", "groups"))
    tape = peak_graph_marks.reader_fit_gap.ROOT / "scores.npz"
    require(digest(tape) == peak_graph_marks.FIT_TAPE, "changed scalar FIT tape")
    with np.load(tape) as f:
        require(sha(f["physical"]) == doc["witness"], "physical witness drift")
        price = f["scalar"]
    y = fit_routes_target.load(upstream["target"])
    require(
        y.menu == upstream["menu"]
        and np.array_equal(m["sid"] >= 0, m["groups"] >= 0)
        and ions.valid.any(1).all()
        and np.array_equal(anchor.fit_routes.owners(), ions.owners),
        "changed label or scan axis",
    )
    return load("fit", doc, ions.values, m["groups"], price.astype(np.float32)), y


def train():
    ROOT.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    refit_model.configure()
    policy = dict(
        trainer=digest(__file__),
        model=digest(model.__file__),
        inputs=digest(signed.__file__),
        marks=signed.PINS["fit"],
        width=192,
        depth=4,
        batch=BATCH,
        epochs=EPOCHS,
        rate=RATE,
    )
    table, labels = fit_table()
    fit, check = split(labels)
    order, live, rates = schedule(fit, False)
    check_dev = upload(check.astype(np.int32))
    targets = upload(labels.target.astype(np.int64))
    torch.manual_seed(37883)
    net = model.Reader().cuda()
    rate = torch.zeros((), device="cuda")
    opt = torch.optim.AdamW(
        net.parameters(), lr=rate, weight_decay=0.05, fused=True, capturable=True, betas=(0.9, 0.95)
    )
    idx = torch.empty_like(order[0, 0])
    active = torch.empty_like(live[0])
    totals = torch.zeros(4, device="cuda")

    def step():
        opt.zero_grad(set_to_none=True)
        result = (metrics(net, table, idx, targets) * active).sum(1)
        ((result[0] - 0.5 * result[3]) / BATCH).backward()
        opt.step()
        totals.add_(result.detach())

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    history = []
    best, best_epoch, state = float("inf"), 0, None
    print(
        "Prepared",
        len(fit),
        len(check),
        sum(p.numel() for p in net.parameters()),
        perf_counter() - start,
        flush=True,
    )
    with torch.cuda.stream(stream):
        for ep in range(len(order)):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            totals.zero_()
            a.record()
            for j in range(order.shape[1]):
                idx.copy_(order[ep, j])
                active.copy_(live[j])
                rate.copy_(rates[ep, j])
                if ep == 0 and j < 4:
                    step()
                    continue
                if ep == 0 and j == 4:
                    with torch.cuda.graph(graph, stream=stream):
                        step()
                graph.replay()
            b.record()
            with torch.no_grad():
                val = torch.cat([metrics(net, table, x, targets) for x in check_dev.split(BATCH)], 1)
                row = torch.stack((totals / live.sum(), val.mean(1))).cpu().numpy()
            require(np.isfinite(row).all(), "nonfinite update")
            report = dict(
                epoch=ep + 1,
                fit=row[0].tolist(),
                validation=row[1].tolist(),
                seconds=a.elapsed_time(b) * 0.001,
            )
            print(report, flush=True)
            history.append(report)
            if row[1, 0] < best:
                best, best_epoch = float(row[1, 0]), ep + 1
                state = {k: v.cpu() for k, v in net.state_dict().items()}
            if ep + 1 >= best_epoch + 5 and row[1, 0] > best + 0.01:
                break
    torch.cuda.current_stream().wait_stream(stream)
    require(
        len(opt.state) == len(tuple(net.parameters()))
        and {int(s["step"]) for s in opt.state.values()} == {len(history) * order.size(1)},
        "skipped updates",
    )
    record = dict(
        policy=policy,
        fit=sha(fit),
        check=sha(check),
        nfit=len(fit),
        ncheck=len(check),
        history=history,
        selected=best_epoch,
        elapsed_s=perf_counter() - start,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
    )
    require(
        policy["trainer"] == digest(__file__) and policy["model"] == digest(model.__file__),
        "changed reader during fit",
    )
    if state is not None:
        weights = ROOT / "reader.pt"
        with weights.open("xb") as f:
            torch.save(state, f)
        record["weights"] = digest(weights)
    return record


if __name__ == "__main__":
    with usage.Scope() as scope:
        record = train()
    record.update(scope=scope.report(), process=usage.process())
    path = ROOT / "train.json"
    with path.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
    print(digest(path), record["process"], record["reserved"], record["allocated"], record["elapsed_s"])
