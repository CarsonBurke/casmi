"""Train the preregistered measured-isomer readers, then freeze predictions without grading."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl
import torch

from casmi.usage import Scope, process
from casmi.v34.response import ResponseReader, paired_loss

ROOT = Path("data/tmp")
BASE = ROOT / "v34_response_20261211"
INTENSITY = ROOT / "v34_intensity_20261211"
PHYSICS = ROOT / "v34_physics_20261211"
EDIT = ROOT / "v34_edit_20261211"
OUTPUT = ROOT / "v34_model_20261211"
PAIRS = ROOT / "v33_ion_pairs_20261211/pairs.parquet"
INPUT_SHA = "cd481f515c62838fc2a66f3a9595e22c702eff4921e944a355501e788f38ddf2"
RATIO_SHA = "983221cf9639eaf9863ef2f41935de1eeb2c096c95ad31522e6de54ee1b0f4a0"
ROSTER_SHA = "465b9378224a6591aa60dd26c9783cc29f75040b177179e513a8be03bd168b5c"
N_IONS = 1_475_125
MAX_PEAKS = 48
BATCH = 256
EPOCHS = 10
ARMS = ("full", "no_intensity", "independent", "paths", "no_edit", "physics")


def digest(path):
    with open(path, "rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def read_projection(root, sha, names):
    path = root / "receipt.json"
    if digest(path) != sha:
        raise ValueError(f"Unexpected projection at {path}")
    meta = json.loads(path.read_bytes())
    values = {}
    for name in names:
        key = name + ".npy"
        if digest(root / key) != meta["files"][key]:
            raise ValueError(f"Unexpected digest for {root / key}")
        values[name] = np.load(root / key, mmap_mode="c", allow_pickle=False)
    return values, meta


def active_rows(off, fit):
    if (
        off.shape != (2 * len(fit) + 1,)
        or off[0]
        or (np.diff(off) < 0).any()
        or np.diff(off).max() > MAX_PEAKS
    ):
        raise ValueError("Invalid paired peak offsets")
    return np.repeat(np.repeat(fit, 2), np.diff(off))


def holdout_roster(pairs):
    return hashlib.sha256(
        np.asarray(pairs.select("s", "t", "row_x", "row_y").to_numpy(), dtype="<i8").tobytes(order="C")
    ).hexdigest()


def fit_scale(x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One fit-only location and scale per channel, shared by both molecular positions."""
    selected = x[mask].flatten(0, 1)
    var, mean = torch.var_mean(selected, dim=0, correction=0)
    return mean, (var + 1e-6).sqrt()


def standardize(x, mean, scale):
    return torch.asinh((torch.asinh(x) - mean) / scale)


def positions(offsets: torch.Tensor, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad with a valid memory address, never a peak from an adjacent query."""
    start = offsets[ids, None]
    index = start + torch.arange(MAX_PEAKS, device=ids.device)
    valid = index < offsets[ids + 1, None]
    return index.masked_fill(~valid, 0), valid


@dataclass
class Evidence:
    off: torch.Tensor
    query: torch.Tensor
    features: torch.Tensor
    sections: dict[str, tuple[int, int]]

    def select(self, arm: str):
        slices = {"paths": ("paths",), "physics": ("physics",), "no_edit": ("paths", "physics")}
        names = slices.get(arm, tuple(self.sections))
        if names == tuple(self.sections):
            return self
        ranges, start = {}, 0
        for k in names:
            lo, hi = self.sections[k]
            ranges[k] = (start, start + hi - lo)
            start += hi - lo
        return Evidence(
            self.off,
            self.query,
            torch.cat([self.features[..., slice(*self.sections[k])] for k in names], dim=-1),
            ranges,
        )

    def inputs(self, ids):
        index, valid = positions(self.off, ids)
        return (self.features[index], self.query[index], valid), index


def load_inputs(device, physics_sha, edit_sha):
    values, meta = read_projection(BASE, INPUT_SHA, ("x", "off", "q", "y", "prior"))
    if digest(PAIRS) != meta["pairs"]:
        raise ValueError("Roster digest changed")
    pairs = pl.read_parquet(PAIRS)
    fit = pairs["fold"].to_numpy() != 0
    roster = holdout_roster(pairs.filter(pl.col("fold") == 0))
    if roster != ROSTER_SHA or len(pairs) != 16850 or fit.sum() != 13646:
        raise ValueError("Unexpected roster")
    if pairs.group_by("component").agg(pl.col("fold").n_unique())["fold"].max() != 1:
        raise ValueError("A chemical component crossed roles")
    off = values["off"]
    active = active_rows(off, fit)
    ratio, _ = read_projection(INTENSITY, RATIO_SHA, ("ratio", "valid"))
    if (
        len(active) != N_IONS
        or ratio["valid"][~active].any()
        or np.any(ratio["ratio"][~active])
        or np.any(values["y"][ratio["valid"]] != 2)
    ):
        raise ValueError("Supervision mask escaped the shared training observations")
    paths = values.pop("x")
    phys, pdesc = read_projection(PHYSICS, physics_sha, ("obs",))
    edit, edesc = read_projection(EDIT, edit_sha, ("obs",))
    if (
        pdesc["pairs"] != meta["pairs"]
        or edesc["pairs"] != meta["pairs"]
        or pdesc["response"] != INPUT_SHA
        or edesc["parent"] != INPUT_SHA
    ):
        raise ValueError("Physical and edit observations must come from the same projection")
    sections, norm = {}, {}
    observed = torch.from_numpy(active).to(device)
    evidence = torch.empty((N_IONS, 2, 126), device=device, dtype=torch.bfloat16)
    offset = 0
    for key, x, width in (("paths", paths, 78), ("physics", phys["obs"], 16), ("edit", edit["obs"], 32)):
        if x.shape != (N_IONS, 2, width) or x.dtype != np.float32:
            raise ValueError(f"Unexpected {key} axes")
        tmp = torch.from_numpy(x).to(device)
        mean, s = fit_scale(torch.asinh(tmp), observed)
        sections[key] = (offset, offset + width)
        evidence[..., offset : offset + width].copy_(standardize(tmp, mean, s))
        norm[key] = (mean.cpu(), s.cpu())
        offset += width
        del tmp
    if not torch.isfinite(evidence).all() or not np.isfinite(values["q"]).all():
        raise ValueError("Invalid numeric features")

    def put(v):
        return torch.from_numpy(v).to(device)

    data = Evidence(put(off), put(values["q"]).bfloat16(), evidence, sections)
    idx = torch.as_tensor(fit, device=device)
    sim = put(pairs["similarity"].to_numpy().copy()).float()
    if not torch.isfinite(sim).all():
        raise ValueError("Missing structural similarity")
    weight = 1 + 4 * sim.square()
    weight = weight / weight[idx].mean()
    targets = (put(np.where(active, values["y"], 2)), put(ratio["ratio"]), put(ratio["valid"]), weight)
    held = np.flatnonzero(~np.repeat(fit, 2))
    baseline = np.add.reduceat(values["prior"].astype(np.float64), off[:-1])[held] / np.diff(off)[held]
    return data, norm, targets, idx, baseline.reshape(-1, 2).astype(np.float32)


def train(data, targets, fit, arm):
    torch.manual_seed(891)
    model = ResponseReader(data.features.shape[-1], layers=0 if arm == "independent" else 2).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.03, fused=True)
    exclusive, ratio, shared, weights = targets
    indices = torch.where(fit)[0]
    gen = torch.Generator(device=fit.device).manual_seed(373)
    losses = []
    halves = torch.arange(2, device=fit.device)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=0.0002)
    for _epoch in range(EPOCHS):
        total = torch.zeros((), device=fit.device)
        for pair in indices[torch.randperm(len(indices), device=fit.device, generator=gen)].split(BATCH):
            ids = (2 * pair[:, None] + halves).flatten()
            inputs, ix = data.inputs(ids)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                response = model(*inputs)
            loss = paired_loss(
                response,
                inputs[-1],
                exclusive[ix],
                ratio[ix],
                shared[ix],
                weights[pair],
                intensity=arm != "no_intensity",
            )
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, foreach=True)
            opt.step()
            total.add_(loss.detach().sum())
        schedule.step()
        losses.append(total / len(indices))
    trace = torch.stack(losses).cpu().tolist()
    if not np.isfinite(trace).all():
        raise ValueError("Training diverged")
    return model.eval(), trace


@torch.no_grad()
def predict(model, data, scans, flip=False):
    result = []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for ids in scans.split(2 * BATCH):
            n = len(ids)
            if n < 2 * BATCH:
                ids = torch.cat((ids, ids[:1].expand(2 * BATCH - n)))
            (x, q, mask), _ = data.inputs(ids)
            result.append(model(x.flip(2) if flip else x, q, mask).margin[:n])
    return torch.cat(result).cpu().numpy()


def run(out, physics_sha, edit_sha):
    start = perf_counter()
    data, norm, targets, fit, baseline = load_inputs("cuda", physics_sha, edit_sha)
    held = torch.where(~fit.repeat_interleave(2))[0]
    report = {
        "roster_sha256": ROSTER_SHA,
        "input_sha256": INPUT_SHA,
        "edit_sha256": edit_sha,
        "physics_sha256": physics_sha,
        "intensity_sha256": RATIO_SHA,
        "files": {},
        "arms": {},
        "epochs": EPOCHS,
        "batch": BATCH,
        "code": {str(path): digest(path) for path in (Path(__file__), Path("src/casmi/models/v34/response.py"))},
    }
    torch.cuda.synchronize()
    report["load_seconds"] = perf_counter() - start
    print("inputs ready", report["load_seconds"], flush=True)
    scores = {"local_query": baseline}
    for arm in ARMS:
        then = perf_counter()
        inputs = data.select(arm)
        model, trace = train(inputs, targets, fit, arm)
        raw = predict(model, inputs, held)
        # Shuffle acquisitions and reverse the graph axis. Inputs to the reader contain no role column.
        order = torch.randperm(len(held), generator=torch.Generator().manual_seed(405))
        restored = -predict(model, inputs, held[order.cuda()], flip=True)[order.argsort().numpy()]
        if not np.isfinite(raw).all() or not np.array_equal(raw, restored):
            raise ValueError(f"Acquisition or graph order changed {arm} by {np.max(abs(raw - restored))}")
        scores[arm] = raw.reshape(-1, 2)
        file = out / f"{arm}.pt"
        torch.save(
            {
                "model": {k: v.cpu() for k, v in model.state_dict().items()},
                "normalization": norm,
                "channels": list(inputs.sections),
                "layers": len(model.exchange),
            },
            file,
        )
        report["files"][file.name] = digest(file)
        report["arms"][arm] = {
            "seconds": perf_counter() - then,
            "fit_loss": trace,
            "parameters": sum(t.numel() for t in model.parameters()),
        }
        print(arm, report["arms"][arm], flush=True)
        del inputs, model
    np.savez(out / "predictions.npz", **scores)
    report["files"]["predictions.npz"] = digest(out / "predictions.npz")
    report.update(
        seconds=perf_counter() - start,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physics-sha", required=True)
    p.add_argument("--edit-sha", required=True)
    args = p.parse_args()
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    with TemporaryDirectory(dir=ROOT) as stage:
        tmp = Path(stage) / "packet"
        tmp.mkdir()
        with Scope() as scope:
            report = run(tmp, args.physics_sha, args.edit_sha)
        report.update(scope=scope.report(), usage=process())
        (tmp / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        os.rename(tmp, OUTPUT)
    print("frozen", report["files"]["predictions.npz"], flush=True)


if __name__ == "__main__":
    main()
