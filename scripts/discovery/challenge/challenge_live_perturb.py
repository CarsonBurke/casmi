"""Probe a single frozen peak encoder while preserving every physical offer.

Each intervention is scoped to one forward pass. The peak, loss and
precursor channels can be perturbed independently before sinusoidal mapping.
"""

import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import refit
from scripts.discovery import challenge_live_pack as pack
from scripts.discovery import common_e, refit_model
from scripts.discovery.refit_model_data import require

PACK = "9ea0f228096c94d25acd5c996e5c08f8a501118317dce61ce1a4af8c48fb0b69"
ISSUE = pack.ROOT / "issue"
CONTEXT = ("scan_idx", "ce_norm", "has_ce", "adduct_id", "instrument_id", "polarity")
GRIDS = {
    "mz": ("mz",),
    "loss": ("nl",),
    "precursor": ("pmz",),
    "fine": ("mz", "nl"),
    "all_grid": ("mz", "nl", "pmz"),
}
ARMS = (
    "native",
    "rotate_tuple",
    *GRIDS,
    "hide_ce",
    "hide_instrument",
    "flatten",
    "rotate_context",
    "rotate_loss",
    "swap_query",
)
MEASURED = ARMS[:-1]
DIM = 2048


def binding():
    return dict(
        issuer=common_e.sha(__file__),
        observations=PACK,
        source=pack.binding(),
        arms=list(ARMS),
        allow_promotion=False,
    )


def quantize(x, axis):
    """Match grid widths in refit_spectra_features, evaluating branches independently."""
    if axis == "pmz":
        scale = torch.where(x < 700, 10.0, 2.0)
    else:
        require(axis in ("mz", "nl"), "unknown mass axis")
        a, b = (500, 1200) if axis == "mz" else (250, 600)
        scale = torch.where(x < a, 50.0, torch.where(x < b, 10.0, 1.0))
    return torch.floor(x * scale + 0.5) / scale


def permutation(valid):
    size = valid.sum(1, keepdim=True)
    k = torch.arange(valid.shape[1], device=valid.device)[None, :]
    return torch.where(valid, (k + size // 2) % size.clamp_min(1), k)


def intervene(batch, arm, order):
    require(arm in MEASURED, "unregistered perturbation")
    work = batch.copy()
    if arm in ("rotate_tuple", "rotate_context"):
        names = CONTEXT if arm == "rotate_context" else tuple(k for k in batch if k != "bag_iso_feats")
        for k in names:
            work[k] = batch[k].gather(1, order)
    if arm == "flatten":
        for k in CONTEXT:
            work[k] = batch[k][:, :1].expand_as(batch[k])
    if arm in ("hide_ce", "flatten"):
        for k in ("has_ce", "ce_norm"):
            work[k] = torch.zeros_like(batch[k])
    if arm == "hide_instrument":
        work["instrument_id"] = torch.full_like(
            batch["instrument_id"], pack.window.map_spec2fp_v4_domain_id("unknown")
        )
    return work


def measured(model, batch, arm, order):
    work = intervene(batch, arm, order)
    with ExitStack() as stack:
        for name in GRIDS.get(arm, ()):
            layer = getattr(model, name + "_enc")

            def replace(_layer, args, *, axis=name):
                return (quantize(args[0], axis),)

            stack.enter_context(layer.register_forward_pre_hook(replace))
        if arm == "rotate_loss":
            stack.enter_context(
                model.nl_enc.register_forward_pre_hook(lambda _layer, args: (args[0].gather(1, order),))
            )
        out = model.forward_retrieval(work)
    return out.fp_logits.float().clamp(-9.21, 9.21), out.z_spec.float()


def parity(x, y):
    errors = np.abs(x - y).max(1)
    return dict(
        maximum=float(errors.max()),
        median=float(np.median(errors)),
        p99=float(np.quantile(errors, 0.99)),
        above_1e_minus4=int((errors > 1e-4).sum()),
        above_1e_minus3=int((errors > 1e-3).sum()),
        above_2e_minus3=int((errors >= 2e-3).sum()),
        largest=np.argsort(-errors)[:10].tolist(),
    )


@torch.inference_mode()
def project(model, inputs, target, features, chunk=128):
    device = next(model.parameters()).device
    batch = {k: torch.as_tensor(x, device=device) for k, x in inputs.items()}
    valid = batch["peak_valid"]
    order = permutation(valid)
    require(
        torch.equal(valid, torch.arange(valid.shape[1], device=device) < valid.sum(1, keepdim=True)),
        "noncontiguous peak padding",
    )
    events = [torch.cuda.Event(enable_timing=True) for _ in range(len(MEASURED) + 2)]
    enc = []
    ref = None
    events[0].record()
    for j, name in enumerate(MEASURED):
        values = []
        for a in range(0, len(valid), chunk):
            rows = slice(a, a + chunk)
            values.append(measured(model, {k: v[rows] for k, v in batch.items()}, name, order[rows]))
        odds = torch.cat([v[0] for v in values])
        enc.append(odds)
        if name == "native":
            ref = torch.cat([v[1] for v in values])
        events[j + 1].record()
    enc.append(enc[0].roll(1, dims=0))
    odds = torch.stack(enc)
    table = torch.as_tensor(features.bits[:, : DIM // 8], device=device)
    fp = refit.unpack(table, torch.arange(7, -1, -1, device=device).byte()).float()
    owner = torch.as_tensor(features.owner, device=device)
    slot = fp[torch.as_tensor(features.drawing, device=device)]
    prices = torch.empty((len(ARMS), len(owner)), device=device)
    for a in range(0, len(owner), 1024):
        sl = slice(a, a + 1024)
        prices[:, sl] = (odds[:, owner[sl]] * slot[sl]).sum(2)
    stats = torch.stack((F.softplus(odds).sum(2), odds.mean(2)), dim=2)
    events[-1].record()
    events[-1].synchronize()
    timings = {
        k: a.elapsed_time(b) * 0.001
        for k, a, b in zip((*MEASURED, "project"), events[:-1], events[1:], strict=True)
    }
    prices, stats = prices.cpu().numpy(), stats.cpu().numpy()
    require(np.isfinite(prices).all() and np.isfinite(stats).all(), "invalid projection")
    output = enc[0].cpu().numpy()
    audit = dict(
        logits=parity(output, target[0]),
        learned=parity(ref.cpu().numpy(), target[1]),
        permutation=parity(output, enc[1].cpu().numpy()),
        price_permutation=float(np.max(abs(prices[0] - prices[1]))),
        seconds=timings,
    )
    return prices, stats, audit


def main():
    require(not ISSUE.exists(), "already issued")
    with usage.Scope() as scope:
        t = perf_counter()
        refit_model.configure()
        proof = binding()
        inputs, target = pack.load(PACK)
        physical = pack.inverse_live_issue.load()["pooled"]
        ck = checked(pack.inverse_live_exposure.V4, proof["source"]["fit"])
        model = pack.window.load_spec2fp_v4_checkpoint(ck, torch.device("cuda")).requires_grad_(False)
        require(
            model.cfg["fp_bits"] == DIM and model.cfg["p_max"] == 128 and model.cfg["s_max"] == 8,
            "mismatched predecessor",
        )
        auth = perf_counter() - t
        prices, stats, report = project(model, inputs, target, physical)
        require(proof == binding(), "changed projection")
    with TemporaryDirectory(dir=pack.ROOT, prefix=".issue-") as folder:
        root = Path(folder)
        dst = root / "prices.npz"
        np.savez(dst, prices=prices, stats=stats)
        result = dict(
            binding=proof,
            sha256=common_e.sha(dst),
            audit=report,
            wall=perf_counter() - t,
            auth=auth,
            usage=usage.process(),
            scope=scope.report(),
            allocated=torch.cuda.max_memory_allocated() / 2**30,
            reserved=torch.cuda.max_memory_reserved() / 2**30,
        )
        (root / "receipt.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        root.rename(ISSUE)
    print(common_e.sha(ISSUE / "receipt.json"), result)


if __name__ == "__main__":
    main()
