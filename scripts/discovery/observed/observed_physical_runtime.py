"""Raw spectrum to distinct structure proposals, using only a mounted asset and model state."""

from __future__ import annotations

import io
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi.compile_cache import grant
from casmi.inverse import cleavage, cleavage_environment, cleavage_features, cleavage_pack, ion_hazard
from scripts.discovery import (
    inverse_live,
    observed_bank,
    observed_bank_io,
    observed_bridge,
    observed_bridge_channel,
    observed_early,
    observed_early_apply,
    observed_search,
    observed_search_deploy,
    observed_transfer,
)
from scripts.discovery import (
    observed_bundle_runtime as submission,
)
from scripts.discovery.observed_bundle import Certificates, read_smiles, require, verified


def measurements(root, pins, test):
    grid = observed_search.catalogue(root)
    vocab = inverse_live.adducts(root / "adducts.txt")
    panel = observed_search.from_parquet(test, grid=grid, vocab=vocab)
    return grid, observed_bank.from_search(panel, grid, pin=pins["presence"], root=root / "presence")


def weight(root, pins, name):
    blob = verified(root / (name + ".pt"), pins[name])
    return torch.load(io.BytesIO(blob), weights_only=True, map_location="cpu")


def terms(root, pins, bank):
    models = observed_transfer.from_state(weight(root, pins, "transfer"))
    coeff = models[2]["joint"]["coeff"].cpu().numpy()
    return observed_early.scalar_table(models, bank.search.ions.values), coeff


def covariates(root, pins, grid, axis, bank, coeff, workers):
    begin = perf_counter()
    product = observed_search_deploy.prepare(bank.search, grid)
    prepared = perf_counter()
    rows, public, stats = observed_early_apply.project(
        {"all": axis}, coeff[-12:], root, pins, workers=workers
    )
    return (
        product,
        rows["all"],
        public,
        dict(products=prepared - begin, graph=perf_counter() - prepared, **stats),
    )


def native(root, pins, bank, layout, workers):
    from scripts.discovery import runtime

    model = runtime.restore(root / "structure.pt", pins["structure"])
    q = runtime.encode(model, bank.search.sparse, layout)
    reader = observed_bank_io.Stream(bank, layout)
    reader.workers = workers
    z, stats = runtime.sweep(q, model, reader, layout, [(0, layout.rows)] if layout.rows else [])
    return z[:1].cpu().numpy(), stats


def search(root, pins, grid, bank, cert, gate):
    from scripts.discovery import observed_early_rank, runtime

    require(gate in ("full", "products"), "unknown search objective")
    layout = runtime.Layout(bank)
    table, coeff = terms(root, pins, bank)
    axis = observed_early_apply.Axis(bank.sid, layout, table)
    cores = min(4, grant())
    overlap = cores >= 3
    workers = cores - 2 if overlap else cores
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(covariates, root, pins, grid, axis, bank, coeff, workers) if overlap else None
        z, stats = native(root, pins, bank, layout, 1)
        product, graph, public, st = (
            future.result() if overlap else covariates(root, pins, grid, axis, bank, coeff, workers)
        )
    adjust = {}
    if gate == "products":
        require(pins["products"] == observed_search_deploy.SHA256, "wrong likelihood")
        w = observed_search_deploy.weights(root / "products.npy")
        adjust[gate] = observed_search_deploy.apply(bank.search.routes, grid, *product, w)
    orders, audit = observed_early_rank.order(
        bank, layout, z, graph, public, float(coeff[0]), cert, cert.resolve, arms=(gate,), adjustment=adjust
    )
    audit.update(covariates=st, native=[{k: r[k] for k in ("rows", "seconds", "reads")} for r in stats])
    return submission.menu(orders, 0), audit


def physical(root, pins, sid, values):
    """Project only K1 events at the selected carrier, keeping measured ion tuples intact."""
    unique, index = np.unique(np.r_[np.int32(-1), sid.ravel()], return_inverse=True)
    sites, inv = observed_bridge.drawings(root / "graph", unique, pins["graph"])
    raw = SimpleNamespace(
        sid=unique,
        index=index[1:].reshape(sid.shape).astype(np.int32),
        sites=sites,
        values=values,
        whole=inv.whole,
        cut_off=inv.cut_off,
        cuts=inv.cuts,
        mask=inv.mask,
    )
    return observed_bridge_channel.condition(raw)


def reader(state, arm):
    network = ion_hazard.Reader(arm) if arm == "environment" else cleavage.Reader(paired=True)
    network.load_state_dict(state, strict=True)
    return network.eval().cuda()


def features(packed, x, width, bf16):
    if bf16:
        return cleavage_features.sides(packed), cleavage_features.marks(packed, x, width)
    # Torch reference formulas avoid unsupported native BF16 instructions on Turing.
    return (
        cleavage_features.sides_reference(packed).bfloat16(),
        cleavage_features.marks_reference(packed, x, width).bfloat16(),
    )


class _RoundedLinear(torch.nn.Module):
    """Emulate autocast operand and output rounding on cards without BF16 GEMM."""

    def __init__(self, layer):
        super().__init__()
        self.weight = layer.weight.bfloat16().float()
        self.bias = None if layer.bias is None else layer.bias.bfloat16().float()

    def forward(self, x):
        return torch.nn.functional.linear(x.bfloat16().float(), self.weight, self.bias).bfloat16()


def _portable(net):
    from copy import deepcopy

    result = deepcopy(net)
    for module in result.modules():
        for name, child in module.named_children():
            if isinstance(child, torch.nn.Linear):
                setattr(module, name, _RoundedLinear(child))
    return result


def neighborhood(sites, index, batch, bf16):
    cut, slot, live = batch.cut, batch.candidate, batch.cut_live
    if bf16:
        return cleavage_environment.environment(sites, index, cut, slot, live)
    # Bound the materialized two-hop neighborhood on older cards.
    rows = []
    for i in range(0, len(cut), 8192):
        part = slice(i, i + 8192)
        x = cleavage_environment.reference(sites, index, cut[part], slot[part], live[part])
        rows.append(x.bfloat16())
    return torch.cat(rows)


@torch.no_grad()
def read(virtual, network, *, native_bf16=None):
    from scripts.discovery import cleavage_fit

    use_bf16 = torch.cuda.get_device_capability()[0] >= 8 if native_bf16 is None else native_bf16
    store = cleavage_pack.Store(virtual, virtual.sites, "cuda")
    if not use_bf16:
        network = _portable(network)
    sites = torch.as_tensor(virtual.sites, device="cuda") if isinstance(network, ion_hazard.Reader) else None
    peaks = torch.as_tensor(virtual.values, device="cuda")
    rows, valid, cap = cleavage_fit.schedule(store.cost, 1, cleavage_fit.BATCH)
    order = torch.as_tensor(rows[0], device="cuda")
    good = torch.as_tensor(valid[0], device="cuda")
    overflow = torch.zeros((), dtype=torch.bool, device="cuda")
    out = []
    for ids in order:
        batch = store.batch(ids, *cap)
        overflow.logical_or_(batch.overflow)
        x = peaks[ids]
        a, b = features(batch, x, store.width, use_bf16)
        inputs = (batch, a, b, x[:, 0, 9], store.width, x.size(1))
        if sites is not None:
            environment = neighborhood(sites, store.index[ids], batch, use_bf16)
            inputs = (inputs, x, environment)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out.append(network(*inputs))
    z = torch.stack(out)[good][order[good].argsort()].cpu().numpy()
    require(
        not overflow.item() and np.isfinite(z).all() and not z[virtual.index == 0].any(), "invalid event read"
    )
    return virtual.restore(z)


def run(root, pins, test, output, policy, arm, transport, sample=None):
    require(
        policy in ("products", "full") and arm == "environment" and transport == "cross",
        "unknown physical policy",
    )
    torch.set_float32_matmul_precision("highest")
    begin = perf_counter()
    grid, bank = measurements(root, pins, test)
    cert = Certificates(root / "identity", pins["identity"])
    prepared = perf_counter()
    with torch.inference_mode():
        chosen, audit = search(root, pins, grid, bank, cert, policy)
    ranked = perf_counter()
    torch.use_deterministic_algorithms(True)
    exposure = physical(root, pins, chosen.sid, bank.search.ions.values)
    projected = perf_counter()
    score = chosen.scores + read(exposure, reader(weight(root, pins, arm), arm))
    selected = submission.select(chosen, score)
    readout = perf_counter()
    fallback = submission.fill_short(root, test, bank, cert, selected)
    text = read_smiles(root / "identity", selected, pins["identity"])
    submission.submit(output, bank.ids, text, sample)
    seconds = dict(
        measure=prepared - begin,
        search=ranked - prepared,
        exposure=projected - ranked,
        physical=readout - projected,
        emit=perf_counter() - readout,
    )
    summary = dict(
        policy=policy,
        arm=arm,
        owners=len(bank.ids),
        physical=len(bank.sid),
        events=len(exposure.hits),
        fallback=fallback,
        resolved=cert.resolved,
        audit=audit,
        seconds=seconds,
    )
    print(json.dumps(summary, allow_nan=False), flush=True)
    return summary
