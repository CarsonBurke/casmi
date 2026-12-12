"""Single-use public population contrast. No query label, prior or checkpoint IO."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from casmi import usage
from casmi.inverse import selection_chemistry as chem

ROOT = Path("data/tmp/discovery_selection_chemistry_20261212")
PIN = "c518484469edb492ff62c9a2fe35c50292db511acab4b56fc46041eeedb2666b"
CONFIG = dict(pairs=1024, epochs=28, lr=0.003, decay=0.01, stream=123)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verified(path, sha):
    check(path.absolute() == path.resolve() and digest(path) == sha, "different diagnostic input")
    return path


def bind():
    return dict(
        schema="casmi.public.population.diagnostic.v1",
        inputs=PIN,
        issuer=digest(__file__),
        model=digest(chem.__file__),
        config=CONFIG,
        allow_training=False,
        allow_evaluation=False,
        allow_promotion=False,
    )


def public():
    root = ROOT / "inputs"
    doc = json.loads(verified(root / "receipt.json", PIN).read_bytes())
    check(doc["binding"]["helpers"][chem.__name__] == digest(chem.__file__), "changed structure definition")

    def field(key):
        return np.load(verified(root / (key + ".npy"), doc["files"][key]), allow_pickle=False, mmap_mode="r")

    x, pairs, nominal, groups = (field(k) for k in ("features", "pairs", "nominal", "groups"))
    valid = chem.holdout(nominal)
    check(
        pairs.shape == groups.shape == (6542, 2)
        and valid.sum() == 849
        and x.shape == (doc["stats"]["rows"], chem.WIDTH)
        and x.dtype == np.uint16
        and (pairs >= 0).all()
        and (pairs < len(x)).all()
        and np.unique(pairs).size == pairs.size,
        "wrong selection exposure",
    )
    return x, pairs[~valid], pairs[valid], groups[valid]


def labels(size, device):
    return torch.tensor([1.0, 0.0], device=device).repeat(size).view(-1, 1).expand(-1, 2)


def fit(x, cfg):
    n = len(x) // 2
    batch = cfg["pairs"]
    rng = np.random.default_rng(cfg["stream"])
    indices = np.concatenate([rng.permutation(n) for _ in range(cfg["epochs"])])
    order = np.resize(indices, ((len(indices) + batch - 1) // batch, batch))
    addresses = torch.from_numpy((order[..., None] * 2 + np.arange(2)).reshape(len(order), -1)).to("cuda")
    rows = torch.empty_like(addresses[0])
    y = labels(batch, x.device)
    model = chem.Contrast().to("cuda")
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["decay"], fused=True, capturable=True
    )

    def step():
        opt.zero_grad(set_to_none=True)
        batch_x = torch.index_select(x, 0, rows)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            score = model(batch_x)
        loss = F.binary_cross_entropy_with_logits(score.float(), y)
        loss.backward()
        opt.step()
        return loss.detach()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(stream):
        trace = torch.empty(len(order), device="cuda")
        for j in range(3):
            rows.copy_(addresses[j])
            trace[j].copy_(step())
        with torch.cuda.graph(graph, stream=stream):
            current = step()
        start.record()
        for j in range(3, len(order)):
            rows.copy_(addresses[j])
            graph.replay()
            trace[j].copy_(current)
        end.record()
    torch.cuda.current_stream().wait_stream(stream)
    curve = trace.cpu().numpy()
    check(
        np.isfinite(curve).all() and next(iter(opt.state.values()))["step"].item() == len(order),
        "nonfinite or missing optimizer step",
    )
    info = dict(
        steps=len(order),
        first=float(curve[:6].mean()),
        last=float(curve[-6:].mean()),
        replay_ms=start.elapsed_time(end),
        replay_steps=len(order) - 3,
    )
    return model.eval(), info


@torch.inference_mode()
def project(model, x):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    out = torch.empty((len(x), 2), dtype=torch.float32, device="cuda")
    start.record()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(x), 32768):
            raw = torch.from_numpy(x[i : i + 32768].copy()).to("cuda")
            out[i : i + len(raw)] = model(chem.inputs(raw))
    end.record()
    result = out.cpu().numpy()
    check(np.isfinite(result).all(), "nonfinite chemistry projection")
    return result, start.elapsed_time(end)


def evaluate(z, groups):
    check(z.shape == (len(groups), 2, 2), "changed contrast measurements")
    y = np.array([1.0, -1.0])[None, :, None]
    bce = np.logaddexp(0, -z * y)
    same_a, same_b = np.nonzero(groups[:, 0, None] == groups[None, :, 1])

    def compare(a, b):
        return ((a > b) + 0.5 * (a == b)).mean(0).tolist()

    return dict(
        bce=bce.mean((0, 1)).tolist(),
        pair=compare(z[:, 0], z[:, 1]),
        same_n=len(same_a),
        same_formula=compare(z[same_a, 0], z[same_b, 1]) if len(same_a) else None,
        positive=(z > 0).mean(0).tolist(),
        scale=z.std((0, 1)).tolist(),
    )


def issue(scope):
    path = ROOT / "diagnostic"
    check(not path.exists(), "already issued")
    proof = bind()
    start = perf_counter()
    x, train, valid, groups = public()
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "native BF16 required")
    torch.manual_seed(CONFIG["stream"])
    # Only these directly admitted complete pairs ever enter optimization.
    inp = chem.inputs(torch.from_numpy(x[train.ravel()]).to("cuda"))
    prepared = perf_counter()
    model, trace = fit(inp, CONFIG)
    ready = perf_counter()
    z, projection = project(model, x)
    inference = perf_counter()
    result = evaluate(z[valid], groups)
    metrics = dict(
        prepare_s=prepared - start,
        fit_s=ready - prepared,
        project_s=inference - ready,
        inference_ms=projection,
        max_device=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        **trace,
    )
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "diagnostic"
        stage.mkdir()
        np.save(stage / "z.npy", z, allow_pickle=False)
        doc = dict(
            binding=proof,
            public=result,
            profile=metrics,
            sha=digest(stage / "z.npy"),
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(path)
    print(result, metrics, digest(path / "receipt.json"))


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
    print(usage.process(), scope.report())
