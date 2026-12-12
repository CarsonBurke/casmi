"""Cross-detector controls on the same four tree and acquisition draws as 42056."""

import sys
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import atom_detector as recipe
from scripts.discovery import poly_pack as prior
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

sig = prior.extract.sig
rivals = prior.extract.poly_rivals
source = sig.poly_issue.source
io = source.archive
base = recipe.base
ROOT = source.directory(recipe)
NAMES = (
    "new_pair",
    "geometric",
    "consensus",
    "distinct",
    "fine",
    "nominal",
    "broad",
    "broad_geo",
    "precision",
    "alias",
    "donor",
)


def binding(pin):
    return dict(
        spec=source.binding(recipe, pin),
        code=digest(__file__),
        tree=recipe.hydrogen.poly_tree.PIN,
        kernel=digest(recipe.hydrogen.poly_cuda.SOURCE),
        stack=digest(recipe.hydrogen.emitter.poly_stack.SOURCE),
        transfer=digest(recipe.hydrogen.poly_transfer.SOURCE),
        rivals=rivals.PIN,
        prior=prior.PIN,
        modules=[digest(m.__file__) for m in (sig, sig.poly_issue, rivals, rivals.inputs, prior)],
        names=list(NAMES),
    )


def broad_kernel(rates):
    k = torch.arange(recipe.detector.base.BINS, device=rates.device, dtype=torch.float32)
    rel = rates[2:] / rates[1]
    return torch.exp(-0.5 * (2 * torch.pi * 1.45 * k / 2048).square() * (rel.square() - 1)[:, None])


def interventions(law, targets, mz, kernel, rates):
    measured = law.gather(-1, targets).log()
    nominal, original = measured[:, :2].unbind(1)
    high = measured[:, 2:]
    low = torch.fft.irfft(torch.fft.rfft(law[:, 2:]) * kernel, n=2048).clamp_min(1e-10)
    low = low.gather(-1, targets[:, 2:]).log() + (rates[2:] / rates[1]).log()[:, None]
    combined = nominal + high.amin(1)
    ordered, idx = mz.sort(-1)
    unique = torch.nn.functional.pad(ordered[:, 1:] != ordered[:, :-1], (1, 0), value=True)
    distinct = (combined.gather(1, idx) * unique).sum(1) / unique.sum(1)
    old = nominal.mean(1)
    consensus = combined.mean(1)
    geometric = old + high.mean((1, 2))
    broad = old + low.amin(1).mean(1)
    return 4 * torch.stack(
        (
            old + original.mean(1),
            geometric,
            consensus,
            distinct,
            2 * (consensus - old),
            2 * old,
            broad,
            old + low.mean((1, 2)),
            consensus - broad,
            consensus - geometric,
        )
    )


def score(net, table, tree, scans, key, owner, width, kernel):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        g = net.encode(table.gather(key, width))
    first = scans.offset[owner]
    count = scans.offset[owner + 1] - first
    total = 0.0
    for i in range(4):
        obs = scans.observation(first + ((2 * i + 1) * count) // 8)
        t = tree.gather(key, width, i)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            params = net.parameters_for(g, obs, t)
            law = net.spectrum(g, obs, t, params)
        total = total + interventions(law, net.bins(obs.mz), obs.mz, kernel, net.detectors)
    return total * 0.25


def predict(net, role, scans, table, tree, positions, owners, reference):
    require(sha(positions) == reference["pos"] and sha(owners) == reference["owner"], "unmatched reference")
    start = perf_counter()
    pos = torch.as_tensor(positions.flatten(), device="cuda")
    live = torch.nonzero(pos >= 0).flatten()
    key = pos[live]
    owner = torch.as_tensor(owners, device="cuda")[live // 15]
    lengths = table.lengths(key)
    require(
        len(key) == reference["live"]
        and torch.equal(lengths, tree.lengths(key))
        and sha(lengths.cpu().numpy()) == reference["lengths"]
        and bool((scans.offset.diff()[owner] > 0).all()),
        "alignment",
    )
    bucket = torch.bucketize(lengths, torch.tensor(sig.WIDTHS, device="cuda"))
    groups = bucket.argsort().split(bucket.bincount(minlength=len(sig.WIDTHS)).tolist())
    out = torch.zeros((len(NAMES), pos.numel()), device="cuda")
    kernel = broad_kernel(net.detectors)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for width, ids in zip(sig.WIDTHS, groups, strict=True):
            if not len(ids):
                continue
            chunk = min(256, 8192 // width)
            idx = ids[:chunk].clone()

            def work(idx=idx, width=width):
                return score(net, table, tree, scans, key[idx], owner[idx], width, kernel)

            graph = None
            if len(ids) > chunk * 4:
                work()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    result = work()
            for group in ids.split(chunk):
                idx[: len(group)].copy_(group)
                if graph is None:
                    result = work()
                else:
                    graph.replay()
                out[:-1, live[group]] = result[:, : len(group)]
            del graph, result
    torch.cuda.current_stream().wait_stream(stream)
    token = checked(prior.ROOT / f"{role}_global.npy", reference["global_"])
    old = np.load(token, mmap_mode="r")
    require(old.shape == (len(key), 32) and old.dtype == np.float16, "wrong reference")
    x = out.reshape(len(out), *positions.shape).cpu().numpy()
    x[-1, positions >= 0] = 4 * old[:, 22:24].astype(np.float32).sum(-1)
    require(np.isfinite(x).all() and not x[:, positions < 0].any(), "invalid scores")
    print(role, len(key), perf_counter() - start, torch.cuda.max_memory_reserved() / 2**30, flush=True)
    return x


def validation(net, records):
    menu, labels = base.menus.fit()
    ids = np.flatnonzero(labels.validation)
    pos = rivals.positions(menu, labels)[labels.validation[labels.train | labels.validation]]
    raw = base.scans.load("fit")
    require(np.array_equal(menu.owners, raw.owners), "wrong owners")
    scans = recipe.poly.Scans(raw)
    del raw
    graph = base.graphs.load("fit", base.graphs.PINS["fit"], menu)
    return predict(net, "held", scans, graph, rivals.load(), pos, ids, records["held"])


@torch.inference_mode()
def run(pin):
    base.refit_model.configure()
    proof = binding(pin)
    fit = read_receipt(ROOT / "fit.json", pin)
    path = ROOT / "model.pt"
    require(
        fit["binding"] == proof["spec"]["spec"]
        and digest(path) == fit["model"]
        and all(fit["axis"][k] == proof[k] for k in ("kernel", "stack", "tree", "transfer")),
        "model drift",
    )
    with usage.Scope() as scope:
        net = recipe.model()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        net.eval().requires_grad_(False).cuda()
        records = prior.inputs()
        native = sig.poly_issue.poly_tree_build
        expected = read_receipt(native.RELEASE, native.ISSUE)["panels"]
        arrays = dict(held=validation(net, records))
        panels = {}
        for role, scans, table, pos, anchor in sig.poly_issue.panels():
            panels[role] = source.panel_identity(pos, anchor)
            require(panels[role] == expected[role], "anchor drift")
            arrays[role] = predict(
                net,
                role,
                scans,
                table,
                recipe.hydrogen.poly_tree.load(role),
                pos,
                np.arange(len(pos)),
                records[role],
            )
            del table, scans
        require(proof == binding(pin) and set(panels) == set(source.PANELS), "drift")
    io.publish(
        ROOT / "issue.json",
        scope,
        binding=proof,
        panels=panels,
        sha256=io.save(ROOT / "prices.npz", **arrays),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    run(sys.argv[1])
