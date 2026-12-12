"""Sealed posterior odds of an intensity interval conditional on a measured mass."""

import sys
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_detector_mark as model
from scripts.discovery import detector_issue as core
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

base, source, prior = core.base, core.source, core.prior
ROOT = source.directory(model)
NAMES = (
    "marked",
    "marginal",
    "amplitude",
    "expected",
    "reverse",
    "nominal",
    "fine",
    "randomized",
    "bottom",
    "top",
    "donor",
)


def binding(pin):
    return dict(
        spec=source.binding(model, pin),
        code=digest(__file__),
        axes=core.binding(None),
        ranks=model.PINS,
        names=list(NAMES),
    )


def evidence(p, weights):
    """Input p[b, rank, detector, observation] after indexing by measured mass."""
    w = weights[:, :, None, :]
    marginal = p.mean(1).log()
    full = (w * p).sum(1).log()
    inc = full - marginal
    relative = p.log() - marginal[:, None]
    by_mark = relative * w
    reversed_ = (w.flip(1) * p).sum(1).log() - marginal
    nominal, fine = inc.mean(-1).unbind(1)

    def aggregate(x):
        return x.mean((1, 2))

    return 8 * torch.stack(
        (
            aggregate(full),
            aggregate(marginal),
            aggregate(inc),
            aggregate(by_mark.sum(1)),
            aggregate(reversed_),
            nominal,
            fine,
            aggregate(relative.mean(1)),
            aggregate(by_mark[:, :2].sum(1)),
            aggregate(by_mark[:, 2:].sum(1)),
        )
    )


def repeated(record):
    return type(record)(*(x.repeat_interleave(4, dim=0) for x in record))


def score(net, table, store, scans, pos, owner, width):
    first = scans.offset[owner]
    n = scans.offset[owner + 1] - first
    levels = torch.arange(4, device=owner.device).repeat(len(first))
    total = 0.0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        graph = repeated(net.encode(table.gather(pos, width)))
    for i in range(4):
        obs, w = scans.observation(first + (n * (2 * i + 1)) // 8)
        tree = repeated(store.gather(pos, width, i))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            law = net.response(graph, repeated(obs), tree, levels)
        idx = model.poly.emitter.bins(obs.mz)[:, None].expand(-1, 4, -1, -1)
        total = total + evidence(law.reshape(len(pos), 4, 2, -1).gather(-1, idx), w)
    return total * 0.25


def predict(net, role, scans, table, store, pos, owners, record):
    start = perf_counter()
    require(sha(pos) == record["pos"] and sha(owners) == record["owner"], "axis drift")
    z = torch.as_tensor(pos.ravel(), device="cuda")
    live = torch.where(z >= 0)[0]
    key = z[live]
    owner = torch.as_tensor(owners, device="cuda")[live // 15]
    length = table.lengths(key)
    require(
        torch.equal(length, store.lengths(key))
        and sha(length.cpu().numpy()) == record["lengths"]
        and bool((scans.offset.diff()[owner] > 0).all()),
        "missing geometry",
    )
    donor = prior.tensor(role + "_global", record["global_"], len(key)).float()
    out = torch.zeros(len(NAMES), len(z), device="cuda")
    out[-1, live] = 4 * donor[:, 22:24].sum(1)
    widths = core.sig.WIDTHS
    b = torch.bucketize(length, torch.tensor(widths, device="cuda"))
    groups = b.argsort().split(b.bincount(minlength=len(widths)).tolist())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for width, group in zip(widths, groups, strict=True):
            if not len(group):
                continue
            chunk = min(128, 4096 // width)
            idx = group[:chunk].clone()

            def work(idx=idx, width=width):
                return score(net, table, store, scans, key[idx], owner[idx], width)

            graph = None
            if len(group) > chunk * 4:
                work()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    result = work()
            for part in group.split(chunk):
                idx[: len(part)].copy_(part)
                if graph is None:
                    result = work()
                else:
                    graph.replay()
                out[:-1, live[part]] = result[:, : len(part)]
            del graph, result
    torch.cuda.current_stream().wait_stream(stream)
    x = out.reshape(len(out), *pos.shape).cpu().numpy()
    require(np.isfinite(x).all() and not x[:, pos < 0].any(), "invalid marks")
    print(role, len(key), perf_counter() - start, torch.cuda.max_memory_reserved() / 2**30, flush=True)
    return x


def validation(net, records):
    menu, y = base.menus.fit()
    owners = np.flatnonzero(y.validation)
    pos = core.rivals.positions(menu, y)[y.validation[y.train | y.validation]]
    raw = base.scans.load("fit")
    require(np.array_equal(menu.owners, raw.owners), "owner drift")
    scans = model.Scans(raw, "fit")
    del raw
    graph = base.graphs.load("fit", base.graphs.PINS["fit"], menu)
    return predict(net, "held", scans, graph, core.rivals.load(), pos, owners, records["held"])


def panels():
    menus = source.axes()
    for label, roles in (("history", ("history", "w1")), ("prospective", ("prospective",))):
        raw = base.scans.load(label)
        scans = model.Scans(raw, label)
        for role in roles:
            menu = menus[role]
            require(np.array_equal(raw.owners, menu.owners), "changed measurements")
            pos, price = source.layout.data.axes(menu)
            table = base.graphs.load(role, base.graphs.PINS[role], menu)
            yield role, scans, table, pos, np.where(pos >= 0, price.ravel()[pos], 0.0)
            del table
    for role, (x, menu, table, loc, _) in source.literal.issued.inputs.local.axes().items():
        a = source.literal.incumbent(role)
        require(
            np.array_equal(x.owners, a.qid)
            and np.array_equal(loc[0], a.owner)
            and np.array_equal(np.ravel_multi_index(loc, menu.valid.shape)[a.top], a.positions),
            "wrong prefix",
        )
        yield role, model.Scans(x, role), table.table, a.positions, a.score[a.top]


@torch.inference_mode()
def run(pin):
    base.refit_model.configure()
    proof = binding(pin)
    fit = read_receipt(ROOT / "fit.json", pin)
    path = ROOT / "model.pt"
    require(
        fit["binding"] == proof["spec"]["spec"]
        and fit["axis"]["rank"] == model.PINS["fit"]
        and fit["model"] == digest(path)
        and all(fit["axis"][k] == proof["axes"][k] for k in ("kernel", "stack", "tree", "transfer")),
        "wrong checkpoint",
    )
    with usage.Scope() as scope:
        net = model.model()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        net.eval().requires_grad_(False).cuda()
        records = prior.inputs()
        arrays = dict(held=validation(net, records))
        proof_axes = {}
        native = core.sig.poly_issue.poly_tree_build
        expected = read_receipt(native.RELEASE, native.ISSUE)["panels"]
        for role, scans, table, pos, anchor in panels():
            proof_axes[role] = source.panel_identity(pos, anchor)
            require(proof_axes[role] == expected[role], "anchor drift")
            arrays[role] = predict(
                net,
                role,
                scans,
                table,
                model.old.poly_tree.load(role),
                pos,
                np.arange(len(pos)),
                records[role],
            )
            del scans, table
        require(proof == binding(pin) and proof_axes == expected, "panel drift")
    source.archive.publish(
        ROOT / "issue.json",
        scope,
        binding=proof,
        panels=proof_axes,
        sha256=source.archive.save(ROOT / "prices.npz", **arrays),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    run(sys.argv[1])
