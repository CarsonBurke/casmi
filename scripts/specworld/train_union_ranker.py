"""Fit one admitted nested V4 fold of the served-slate set ranker."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt
from casmi.checkpoint import save_atomic
from casmi.cuda_graph import StaticBatch, prewarm
from casmi.specworld.data import check_unsealed
from casmi.specworld.training import (
    V4_EPOCH_OWNERS,
    BucketStep,
    FitThroughput,
    OwnerRows,
    PackedRows,
    compile_objective,
    training_device,
)
from casmi.specworld.union_admission import selection_fold_for
from casmi.specworld.union_ranker import UnionRanker, union_objective
from scripts.neuralms.fitdata import SEED
from scripts.specworld.pack_union_ranker import FILES, FIT_FOLDS, FORMAT, SELECTION_FOLD, SELECTION_OWNERS

BUCKETS = (16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048)
BATCH_QUERIES = 64
TRANSFORMS = ("raw_features", "rank_features", "membership_ranks")


def admitted_pack(root: Path):
    root = check_unsealed(root)
    manifest = json.loads((root / "manifest.json").read_text())
    crossfit = manifest["held_fold"] is None
    fit_folds = tuple(manifest.get("fit_folds", FIT_FOLDS))
    full_count = V4_EPOCH_OWNERS + (SELECTION_OWNERS if crossfit else 0)
    count = manifest["count_queries"]
    if (manifest["format"] != FORMAT or count <= SELECTION_OWNERS or count > full_count
            or (fit_folds == FIT_FOLDS and count != full_count)
            or (fit_folds != FIT_FOLDS and (not crossfit or manifest["recipe"] != "matched-formula"))
            or (crossfit and manifest["selection_fold"] != SELECTION_FOLD)):
        raise ValueError("fit requires an admitted full V4 union pack")
    names = manifest["feature_names"]
    if not names or len(set(names)) != len(names) or any("sid" in name.lower().split("_") for name in names):
        raise ValueError("invalid or disallowed union feature schema")

    paths = {}
    for name in FILES:
        path = check_unsealed(root / name)
        if receipt.file_digest(path) != manifest["files"][name]:
            raise ValueError(f"union pack integrity failure: {name}")
        paths[name] = path
    features, offsets, target, folds, has_swap = (
        np.load(paths[name], mmap_mode="c", allow_pickle=False)
        for name in ("features.npy", "offsets.npy", "target.npy", "fold.npy", "has_swap.npy")
    )
    n = manifest["count_queries"]
    if (features.shape != (manifest["count_candidates"], 2, len(names)) or features.dtype != np.float16
            or offsets.shape != (n + 1,) or offsets.dtype != np.int64
            or target.shape != (n,) or folds.shape != (n,)
            or target.dtype != np.int32 or folds.dtype != np.int32
            or has_swap.shape != (n,) or has_swap.dtype != np.bool_
            or offsets[0] != 0 or offsets[-1] != len(features)):
        raise ValueError("invalid union pack shapes or dtypes")
    if crossfit and (tuple(np.unique(folds[folds != SELECTION_FOLD])) != fit_folds
                     or np.count_nonzero(folds == SELECTION_FOLD) != SELECTION_OWNERS):
        raise ValueError("packed fit and plateau roles do not match the selected signed folds")
    widths = np.diff(offsets)
    if np.any((widths < 0) | (widths > BUCKETS[-1]) | (target < -1) | (target >= widths)):
        raise ValueError("invalid slate lengths or exact-key targets")
    return manifest, features, offsets, target, folds, has_swap


def plans(widths, fit, selection, oof):
    """Batch similar-width slates and retain every query, including generator misses."""
    assigned = np.searchsorted(BUCKETS, widths)
    plan = {}
    for i, cap in enumerate(BUCKETS):
        in_bucket = assigned == i
        roles = tuple(np.flatnonzero(in_bucket & role) for role in (fit, selection, oof))
        if any(map(len, roles)):
            plan[cap] = roles
    return plan


def visits(rows, batch, device, rng=None):
    order = (rng.permutation(rows) if rng is not None else rows).astype(np.int32)
    return torch.from_numpy(np.pad(order, (0, -len(order) % batch), constant_values=-1)
                            .reshape(-1, batch)).to(device)


def _warm_parent(path: Path, manifest: dict) -> tuple[dict, dict]:
    path = check_unsealed(path)
    plateau = json.loads(check_unsealed(path.parent / "plateau.json").read_text())
    digest = receipt.file_digest(path)
    if plateau["checkpoint"] != digest:
        raise ValueError("warmstart must bind a completed plateau checkpoint")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    old = saved.get("fit_fold_bindings", {})
    new = manifest.get("fit_fold_bindings", {})
    if (saved["format"] != FORMAT or saved["recipe"] != manifest["recipe"] or saved["held_fold"] is not None
            or saved["pack"] != plateau["pack"] or saved["feature_names"] != manifest["feature_names"]
            or saved["transforms"] != {name: manifest[name] for name in TRANSFORMS}
            or saved.get("selection_binding") != manifest.get("selection_binding")
            or not old or not old.keys() < new.keys() or any(new[key] != value for key, value in old.items())):
        raise ValueError("warmstart needs identical prior fold evidence and an independent same plateau roster")
    return saved["model"], digest


def fit(pack: Path, out: Path, *, resident_gib: float, learning_rate: float = .001, patience: int = 5,
        warmstart: Path | None = None):
    manifest, features, offsets, target, folds, has_swap = admitted_pack(pack)
    out = check_unsealed(out)
    outer = manifest["held_fold"]
    selection_fold = SELECTION_FOLD if outer is None else selection_fold_for(np.unique(folds), outer)
    held = np.zeros(len(folds), dtype=bool) if outer is None else folds == outer
    selection = folds == selection_fold
    fit_rows = ~(held | selection)
    fit_count = int(fit_rows.sum())
    plan = plans(np.diff(offsets), fit_rows, selection, held)
    resident_bytes = features.nbytes + offsets.nbytes + target.nbytes + has_swap.nbytes + features[0].nbytes
    if not np.isfinite(resident_gib) or resident_bytes > resident_gib * 2**30:
        raise ValueError(f"resident tape needs {resident_bytes / 2**30:.3f} GiB before model and bucket workspace")
    parent = _warm_parent(warmstart, manifest) if warmstart is not None else None
    device = training_device()
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = UnionRanker(features.shape[-1]).to(device)
    ancestry = {name: manifest[name] for name in ("fit_folds", "fit_fold_bindings", "selection_binding")
                if name in manifest}
    warm_parent = None
    if parent is not None:
        weights, warm_parent = parent
        model.load_state_dict(weights, strict=True)
    resident = PackedRows.upload(offsets, (features,), device)
    targets = torch.from_numpy(target).to(device)
    swap_rows = torch.from_numpy(has_swap).to(device)
    metrics = torch.empty(4, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=torch.tensor(learning_rate, device=device),
                            weight_decay=.02, fused=True, capturable=True)
    pool = torch.cuda.graph_pool_handle()

    def read(rows, axis):
        valid, (views,) = resident.bucket(rows, axis)
        views = views.transpose(1, 2).flatten(0, 1)
        scores = model(views, valid.repeat_interleave(2, dim=0)).reshape(rows.shape[0], 2, -1)
        label = targets[rows.clamp_min(0)].masked_fill(rows < 0, -1).long()
        return scores[:, 0], scores[:, 1], valid, label

    def objective(rows, axis):
        has_partner = swap_rows[rows.clamp_min(0)] & (rows >= 0)
        return union_objective(*read(rows, axis), has_swap=has_partner)

    def held_loss(rows, axis):
        valid, (views,) = resident.bucket(rows, axis)
        right = model(views[:, :, 0], valid)
        label = targets[rows.clamp_min(0)].masked_fill(rows < 0, -1).long()
        active = label >= 0
        true = right.gather(-1, label.clamp_min(0)[:, None]).squeeze(-1)
        mask = valid | ~valid.any(-1, keepdim=True)
        loss = right.masked_fill(~mask, -torch.inf).logsumexp(-1) - true
        return torch.stack((torch.where(active, loss, 0).sum(), active.sum()))

    compiled_fit = compile_objective(objective, buckets=len(plan))
    compiled_held = compile_objective(held_loss, buckets=len(plan))
    axes = {cap: torch.arange(cap, device=device) for cap in plan}

    def bind(axis):
        def run(named):
            return compiled_fit(named["visits"], axis)
        return run

    steps = {
        cap: BucketStep(StaticBatch(OwnerRows(BATCH_QUERIES), device), bind(axes[cap]), opt, metrics,
                        clip=None, pool=lambda: pool)
        for cap, (rows, _, _) in plan.items() if len(rows)
    }
    selection_batches = {cap: visits(dev, BATCH_QUERIES, device)
                         for cap, (_, dev, _) in plan.items() if len(dev)}
    pack_digest = receipt.file_digest(check_unsealed(pack) / "manifest.json")
    best_loss, best_epoch, epoch = float("inf"), 0, 0
    history = []
    with FitThroughput() as throughput:
        while epoch - best_epoch < patience:
            epoch += 1
            start = time.perf_counter()
            batches = {cap: visits(rows, BATCH_QUERIES, device, rng)
                       for cap, (rows, _, _) in plan.items() if len(rows)}
            if epoch == 1:
                # Warm each bucket before putting the largest bucket in the shared capture pool.
                # Restore weights and optimizer moments before the first counted visit.
                state = {name: value.clone() for name, value in model.state_dict().items()}
                for cap, step in steps.items():
                    step.batch.views["visits"].copy_(batches[cap][0])
                prewarm((step, None) for step in steps.values())
                model.load_state_dict(state)
                for values in opt.state.values():
                    for tensor in values.values():
                        tensor.zero_()
            t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            warm_wall = time.perf_counter()
            t0.record()
            for cap, rows in batches.items():
                step = steps[cap]
                for batch in rows:
                    step.batch.views["visits"].copy_(batch)
                    step(None)
            t1.record()
            t1.synchronize()
            epoch_s = time.perf_counter() - start
            step_count = sum(map(len, batches.values()))
            if epoch > 1:
                throughput.record_interval(warm_wall, t0, t1, step_count)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                sums = torch.zeros(2, device=device)
                for cap, rows in selection_batches.items():
                    for batch in rows:
                        sums += compiled_held(batch, axes[cap])
                nll_sum, n_valid = sums.tolist()
            if not n_valid or not np.isfinite(nll_sum):
                raise ValueError("selection fold has no finite exact-key loss")
            loss = nll_sum / n_valid
            record = {"epoch": epoch, "fit_epoch_s": epoch_s, "epoch_and_selection_s": time.perf_counter() - start,
                      "scored_selection": int(n_valid), "selection_nll": loss,
                      "cuda_ms_per_step": t0.elapsed_time(t1) / step_count,
                      "v4_epoch_equivalent_s": epoch_s * V4_EPOCH_OWNERS / fit_count}
            history.append(record)
            print(json.dumps(record), flush=True)
            if loss < best_loss - 1e-4:
                best_loss, best_epoch = loss, epoch
                transforms = {name: manifest[name] for name in TRANSFORMS}
                save_atomic({"format": FORMAT, "feature_names": manifest["feature_names"], "transforms": transforms,
                             "model": model.state_dict(),
                             "pack": pack_digest, "recipe": manifest["recipe"], "held_fold": outer,
                             "selection_fold": selection_fold, "best": record, **ancestry},
                            out / "best.pt")
        report = throughput.report(epoch * fit_count, fit_count)
        report["completed_v4_epoch"] = fit_count == V4_EPOCH_OWNERS
        report["throughput_target_met"] = (
            report["completed_v4_epoch"] and min(epoch["fit_epoch_s"] for epoch in history) <= 720
            if outer is None else None
        )
    summary = {"pack": pack_digest, "best_epoch": best_epoch, "history": history, "throughput": report,
               "checkpoint": receipt.file_digest(out / "best.pt"), "warmstart": warm_parent, **ancestry}
    if outer is None:
        receipt.write(out / "plateau.json", summary)
        return
    model.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=True)["model"])
    held_offsets = np.r_[0, np.diff(offsets)[held].cumsum()]
    held_positions = np.full(len(held), -1, dtype=np.int64)
    held_positions[held] = np.arange(held.sum())
    scores = np.empty((held_offsets[-1], 2), dtype=np.float32)
    compiled_read = compile_objective(read, buckets=len(plan))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for cap, (_, _, dev) in plan.items():
            if not len(dev):
                continue
            cursor = 0
            for batch in visits(dev, BATCH_QUERIES, device):
                right, wrong, _, _ = compiled_read(batch, axes[cap])
                values = torch.stack((right, wrong), dim=-1).cpu().numpy()
                live = held_positions[dev[cursor:cursor + len(values)]]
                for position, row in zip(live, values[:len(live)], strict=True):
                    begin, end = held_offsets[position:position + 2]
                    scores[begin:end] = row[:end - begin]
                cursor += len(values)
    candidates = check_unsealed(pack / "candidates.parquet")
    qids = pl.read_parquet(check_unsealed(pack / "queries.parquet"), columns=["qid"])["qid"]
    prediction = (pl.scan_parquet(candidates)
                  .filter(pl.col("qid").is_in(qids.filter(pl.Series(held)).implode()))
                  .with_columns(right_score=pl.Series(scores[:, 0]), wrong_score=pl.Series(scores[:, 1])))
    prediction.sink_parquet(out / "oof.parquet")
    receipt.write(out / "plateau.json", summary | {"predictions": receipt.file_digest(out / "oof.parquet")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resident-gib", type=float, required=True,
                        help="admitted GPU capacity for the resident tape, excluding model and bucket workspace")
    parser.add_argument("--warmstart", type=Path, help="reuse a plateau fit on a strict subset of the same tapes")
    args = parser.parse_args()
    fit(args.pack, args.out, resident_gib=args.resident_gib, warmstart=args.warmstart)


if __name__ == "__main__":
    main()
