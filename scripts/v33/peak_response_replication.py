"""Replicate the 35964 peak intervention on the predeclared remaining development owners.

Only the separate grader receives labels. Nothing is fit, exported or promoted.
See the peak-replication record for the fixed import paths and hardware limits.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from casmi.usage import Scope, process
from casmi.v33 import async_pack, static_batch
from scripts.v33 import peak_response as original
from scripts.v33 import peak_response_replication_stats as stats
from scripts.v33 import peak_response_report as grade
from scripts.v33.verify_blind_split import ARM_A_SHA256, SPECTRA, _check_hash, _check_shards

OUTPUT = Path("data/tmp/v33_peak_replication_20261211/report.json")
FIRST = "e6c53286378a329141c3c4ba4903e9a348022d3e39e1a00326fad372457ec058"
PRIOR_SHA = "d232bd8f9a917d5688922918550509093f09f0163bbc0572f713bc3f8861f6f7"
REMAINDER = 752


@dataclass(frozen=True, order=True)
class Shape:
    candidates: int
    measurements: int
    templates: bool


def verify():
    _check_hash(Path(original.__file__), "a8688ec6020dd272d2aa387e0ddc7ee3c1d9e4e981a8e52fe2c7b2a077d96749")
    _check_hash(Path(grade.__file__), "33500599c24d98e4b2e2e51ea213b936fb9a6ab9721caa03c1f49fc197e46c23")
    original.verify_code()
    _check_hash(original.OUTPUT, PRIOR_SHA)
    prior = json.loads(original.OUTPUT.read_bytes())
    if (
        prior["support"]["roster_sha256"] != FIRST
        or prior["n"] != original.N
        or prior["support"]["eligible"] != 848
    ):
        raise ValueError("Unexpected prior read")
    return prior


def _shape(bag, sp, cfg):
    ids = np.asarray(bag.scan_ids[: cfg.max_scans_per_bag], int)
    if int((sp.off[ids + 1] - sp.off[ids]).sum()) <= cfg.max_obs_peaks:
        return None
    obs = original.joint._select_bag_obs_peaks(
        bag,
        sp,
        ids,
        max_obs_peaks=cfg.max_obs_peaks + cfg.max_absent_peaks,
        separate_precursor_peak=cfg.separate_precursor_peak,
        precursor_ppm_tol=cfg.precursor_ppm_tol,
        precursor_min_da=cfg.precursor_min_da,
    )
    if obs["n_obs"] <= cfg.max_obs_peaks:
        return None
    return Shape(len(bag.cand_mc_rows), obs["n_obs"], bool(bag.templates))


def plan(items):
    """Greedy packing within identical physical shapes, expensive rows first."""
    groups = defaultdict(list)
    for i, (shape, n_scans) in enumerate(items):
        groups[shape].append((n_scans * shape.candidates, i))
    batches = []
    for _, rows in sorted(groups.items()):
        slots = []
        for size, i in sorted(rows, key=lambda row: -row[0]):
            if not 0 < size <= 1024:
                raise ValueError("Unexpected scan support")
            for j, (taken, batch) in enumerate(slots):
                if len(batch) < 4 and taken + size <= 1024:
                    slots[j] = (taken + size, [*batch, i])
                    break
            else:
                slots.append((size, [i]))
        batches.extend(batch for _, batch in slots)
    # Verify both measured-width regimes early, on actual batched inference.
    return sorted(batches, key=lambda batch: -len(batch))


def prepare(cfg):
    root = Path("data/tmp/v33_blind_20261211")
    manifest = root / "manifest.json"
    _check_hash(manifest, ARM_A_SHA256)
    split = json.loads(manifest.read_bytes())
    shards = sorted((root / "dev").glob("*.pt"))
    _check_shards(shards, split["dev_sha256"], "development")
    arrays = {Path(k).name: s for k, s in split["inputs_sha256"].items() if Path(k).parent == SPECTRA}
    _check_shards(sorted(SPECTRA.glob("*.npy")), arrays, "acquisition")
    bags, meta = original.panel.load_bags_and_meta(shards)
    original.panel.validate_panel_bags(bags, meta, k_cap=128)
    if len(bags) != 2951 or len({b.owner_id for b in bags}) != len(bags):
        raise ValueError("Unexpected development roster")
    sp = original.panel.load_packed_spectra(SPECTRA)
    order = sorted(
        (hashlib.sha256(f"peak-response-v1/{b.owner_id}".encode()).digest(), i, shape)
        for i, b in enumerate(bags)
        if (shape := _shape(b, sp, cfg)) is not None
    )
    previous, current = hashlib.sha256(), hashlib.sha256()
    items, blind, answers = [], [], []
    if len(order) != original.N + REMAINDER:
        raise ValueError("Affected owner count changed")
    for position, (_, i, shape) in enumerate(order):
        b, m = bags[i], meta[i]
        binding = json.dumps([b.owner_id, list(map(int, b.scan_ids)), tuple(m["metric_keys"])]).encode()
        if position < original.N:
            previous.update(binding)
            continue
        if previous.hexdigest() != FIRST or not b.bag_formula or not b.owner_id or b.fold_id != 0:
            raise ValueError("Prior digest mismatch or nondevelopment inputs")
        current.update(binding)
        offer = original.reciprocal_swap.Offers.blind(b, m["metric_keys"], m["formulas"])
        items.append((shape, min(cfg.max_scans_per_bag, len(b.scan_ids))))
        blind.append(offer.bag)
        answers.append((b.bag_formula, offer.keys, np.asarray(m["is_true"], bool)))
    layout = plan(items)
    indices = [i for batch in layout for i in batch]
    if sorted(indices) != list(range(REMAINDER)):
        raise ValueError("Nonunique or incomplete replication")
    support = dict(
        affected=len(order),
        unchanged=len(bags) - len(order),
        excluded=original.N,
        previous=previous.hexdigest(),
        roster_sha256=current.hexdigest(),
        batches=len(layout),
        sizes=dict(Counter(map(len, layout))),
        layout_sha256=hashlib.sha256(json.dumps(layout).encode()).hexdigest(),
        saturated=sum(shape.measurements == 128 for shape, _ in items),
    )
    return sp, [[blind[i] for i in batch] for batch in layout], [answers[i] for i in indices], support


def _issue(model, bags, ms, sp, host, remaining):
    """Read the reduced priority prefix while the discovery tensors are live."""
    rows = []
    discover = model._discover_all_bags_absent

    def capture(*args, **kwargs):
        full = discover(*args, **kwargs)
        if not remaining:
            low = [model._empty_abs_info() for _ in full]
        elif max(a["n_abs"] for a in full) <= remaining:
            low = full
        else:
            with patch.object(model, "joint_cfg", replace(model.joint_cfg, max_absent_peaks=remaining)):
                low = discover(*args, **kwargs)
        if any(y["n_abs"] != min(x["n_abs"], remaining) for x, y in zip(full, low, strict=True)):
            raise ValueError("Mis-sized reduced discovery")
        rows.append((full, low))
        return full

    with patch.object(model, "_discover_all_bags_absent", capture):
        out, kw = original._native(model, bags, ms, sp, host)
    ((full, low),) = rows
    return out, kw, full, low


def _metadata(host, small, absent, reduced, remaining):
    columns = {"fixed": [], "first": [], "drop": []}
    counts = []
    for large, base, full, low, hi_t, lo_t in zip(
        host.obs_infos, small.obs_infos, absent, reduced, host.tmpl_packed, small.tmpl_packed, strict=True
    ):
        n = large["n_obs"]
        old = original._indices(large, base, "obs")
        full_ix = n + np.arange(full["n_abs"])
        kept = n + original._indices(full, low, "abs")
        columns["fixed"].append(np.concatenate((old, full_ix)))
        columns["drop"].append(np.concatenate((old, kept)))
        columns["first"].append(np.concatenate((np.arange(n), kept)))
        extra = np.ones(n, bool)
        extra[old] = False
        edits = 0 if hi_t is None else int(np.count_nonzero(hi_t["tmpl_peak_feat"] != lo_t["tmpl_peak_feat"]))
        counts.append(
            dict(
                added=int(extra.sum()),
                added_weight=float(large["obs_w_safe"][extra].sum()),
                removed=len(full_ix) - len(kept),
                absent=len(full_ix),
                saturated=int(not remaining),
                prefix_wrong=int(not np.array_equal(kept, full_ix[: len(kept)])),
                template_flag_changes=edits,
            )
        )
    return columns, counts


def _slice(kw, inputs, absent, columns, cfg, pc):
    """Gather native physical edges. Match any underfilled row with true zero padding."""
    b, c = kw["cand_valid"].shape
    dev = kw["cand_valid"].device
    width = max(map(len, columns))
    static = static_batch.judge_inputs(inputs, absent, c, width, cfg, pc, dev)
    static.pop("extra_phys", None)
    args = {**kw, **static}
    idx = np.zeros((b, width), dtype=np.int64)
    for i, cols in enumerate(columns):
        idx[i, : len(cols)] = cols
    padded = any(len(row) != width for row in columns)
    positions = torch.from_numpy(idx).to(dev, non_blocking=True)[:, None, :]
    valid = static["peak_valid"][:, None, :]
    for k in original.EDGES:
        x = kw[k]
        if x is None:
            continue
        if k == "cand_sketch" and x is kw["frag_post"]:
            args[k] = args["frag_post"]
            continue
        tail = (None,) * (x.ndim - 3)
        index = positions[(..., *tail)].expand(b, c, width, *x.shape[3:])
        y = x.gather(2, index)
        if padded:
            y.masked_fill_(~valid[(..., *tail)], 0)
        args[k] = y
    return args


def _stacked_outputs(pf, fixed, first):
    """These two conditions have equal width unless an absence pool underfills."""
    if fixed["peak_valid"].shape != first["peak_valid"].shape:
        return pf(**fixed), pf(**first)
    joined = {}
    for key, x in fixed.items():
        y = first[key]
        if torch.is_tensor(x):
            joined[key] = torch.cat((x, y))
        elif x is y:
            joined[key] = x
        else:
            raise ValueError("Incompatible joint batch")
    out = pf(**joined)
    keys = ("ll_phys", "ll_total", "bag_unexp_summary")
    a, b = {}, {}
    for k in keys:
        a[k], b[k] = out[k].chunk(2)
    return a, b


def _scores(pf, outputs, kw):
    """Re-evaluate catalogue clearing once across the independent treatments."""

    def cat(key):
        return torch.cat([out[key] for out in outputs])

    def reps(key):
        return torch.cat([kw[key]] * len(outputs))

    phys = cat("ll_phys")
    clear = pf.forward_stream_b_from_oof(
        phys,
        reps("ctx_feat"),
        reps("cand_valid"),
        reps("same_formula"),
        cat("bag_unexp_summary"),
        reps("precursor_survival"),
        clear_priors=True,
    )
    return (
        torch.stack((cat("ll_total"), phys, clear["ll_total"]), dim=1)
        .float()
        .reshape(len(outputs), len(kw["cand_valid"]), 3, -1)
    )


def _direct(model, bags, ms, sp, kw, cfg):
    pc = replace(model.pairformer.cfg, max_obs_peaks=cfg.max_obs_peaks, max_absent_peaks=cfg.max_absent_peaks)
    with patch.object(model, "joint_cfg", cfg), patch.object(model.pairformer, "cfg", pc):
        out, ref = original._native(model, bags, ms, sp)
        if kw.keys() != ref.keys():
            raise ValueError("Changed input fields")
        for k, x in ref.items():
            y = kw[k]
            if torch.is_tensor(x):
                dynamic = k in (*original.EDGES, "ll_fwd", "cand_phys_feat") and x.is_floating_point()
                torch.testing.assert_close(
                    y,
                    x,
                    atol=5e-5 if dynamic else 0.0,
                    rtol=1e-5 if dynamic else 0.0,
                    msg=lambda text, k=k: f"{k}: {text}",
                )
            elif y != x:
                raise ValueError(f"{k} differs")
        return _scores(model.pairformer, [out], ref)


@torch.no_grad()
def score(model, bags, ms, sp, host, *, check=False):
    pf = model.pairformer
    jc, pc = model.joint_cfg, pf.cfg
    shapes = {
        Shape(len(bag.cand_mc_rows), obs["n_obs"], bool(bag.templates))
        for bag, obs in zip(bags, host.obs_infos, strict=True)
    }
    if len(shapes) != 1:
        raise ValueError("Incompatible physical axes")
    (shape,) = shapes
    if (
        model.training
        or shape.candidates > jc.k_total
        or jc.measured_first
        or jc.cleavage_mode != "off"
        or any(
            b.owner_id or b.target != -1 or b.bag_formula or b.cand_ik14 is not None or b.fold_id != -1
            for b in bags
        )
    ):
        raise ValueError("Require complete blind acquisition batches")
    base = replace(jc, max_obs_peaks=jc.max_obs_peaks - jc.max_absent_peaks)
    remaining = jc.max_obs_peaks - shape.measurements
    if not 0 <= remaining < jc.max_absent_peaks:
        raise ValueError("Unexpected measured width")
    drop = replace(base, max_absent_peaks=remaining)
    first = replace(base, measured_first=True)
    small = async_pack.prepare_joint_inputs(bags, sp, base, pc, training=False)
    expanded, kw, full, low = _issue(model, bags, ms, sp, host, remaining)
    indices, counts = _metadata(host, small, full, low, remaining)
    fixed_kw = _slice(kw, small, full, indices["fixed"], base, pc)
    first_kw = _slice(kw, host, low, indices["first"], first, pc)
    drop_kw = _slice(kw, small, low, indices["drop"], drop, pc)
    a, b = _stacked_outputs(pf, fixed_kw, first_kw)
    values = _scores(pf, [a, expanded, pf(**drop_kw), b], kw)
    checked = {}
    if check:
        for name, inputs, cfg in (
            ("fixed", fixed_kw, base),
            ("first", first_kw, first),
            ("drop", drop_kw, drop),
        ):
            checked[name] = _direct(model, bags, ms, sp, inputs, cfg)
    arr = torch.cat([values, *checked.values()]).cpu().numpy()
    if arr.shape != (4 + len(checked), len(bags), 3, shape.candidates) or not np.isfinite(arr).all():
        raise ValueError("Incomplete or nonfinite response")
    return [
        (
            dict(zip(grade.ARMS, arr[:4, i], strict=True)),
            dict(zip(checked, arr[4:, i], strict=True)),
            counts[i],
        )
        for i in range(len(bags))
    ]


def measure():
    prior = verify()
    src = original.source
    ckpt = src.LIVE / "last.pt"
    _check_hash(src.LIVE / "summary.json", src.SUMMARY_SHA)
    src._validate_summary(json.loads((src.LIVE / "summary.json").read_bytes()))
    _check_hash(ckpt, src.CHECKPOINT_SHA)
    model, info, _ = original.panel.load_joint_checkpoint(ckpt, device=torch.device("cuda"))
    jc, pc = model.joint_cfg, model.pairformer.cfg
    if (
        not info["used_ema"]
        or info["epoch"] != 5
        or info["step"] != 3350
        or (jc.k_total, jc.max_obs_peaks, jc.max_absent_peaks, jc.max_scans_per_bag) != (128, 64, 64, 4)
        or (pc.max_obs_peaks, pc.max_absent_peaks) != (64, 64)
        or not pc.use_absent_peaks
        or jc.measured_first
        or jc.observations
        or jc.cleavage_mode != "off"
        or tuple(pc.prior_clear_col_indices) != tuple(range(1, 12))
        or pc.context_mode != "dual_stream"
    ):
        raise ValueError("Expected registered 35964 EMA")
    sp, batches, grading, support = prepare(jc)
    if (
        support["roster_sha256"] != "f7d2832a61996046bf6d97d4e89f2cec8611bde37de27d49c1b5fa0e26f03b48"
        or support["layout_sha256"] != "08afa2cd81083d537365e17bae9f52f47cfa0759a9fd0773f645bd0529d0f711"
    ):
        raise ValueError("Previously bound development roster changed")
    model.joint_cfg = replace(jc, max_obs_peaks=128)
    model.pairformer.cfg = replace(pc, max_obs_peaks=128)
    ms = original.molstore.Heavy3CutMolStore(original.molstore.mol_cache(), persistent=True)
    results, verified = [], set()
    start = time.monotonic()
    with (
        async_pack.AsyncJointBatchPrefetcher(
            batches,
            ms,
            sp,
            model.joint_cfg,
            model.pairformer.cfg,
            training=False,
            num_workers=2,
            prefetch_depth=2,
        ) as stream,
        torch.no_grad(),
        torch.amp.autocast("cuda", dtype=torch.bfloat16),
    ):
        for (bags, host), expected in zip(stream, batches, strict=True):
            if any(x is not y for x, y in zip(bags, expected, strict=True)):
                raise ValueError("Acquisition order changed")
            group = host.obs_infos[0]["n_obs"] == 128
            results.extend(score(model, bags, ms, sp, host, check=group not in verified))
            verified.add(group)
            del host
    if len(results) != REMAINDER or len(verified) != 2:
        raise ValueError("Incomplete paired roster")
    seconds = time.monotonic() - start
    return dict(
        diagnostic_only=True,
        allow_promotion=False,
        code=original.BASE,
        checkpoint=info,
        split_sha256=ARM_A_SHA256,
        checkpoint_sha256=src.CHECKPOINT_SHA,
        first_report_sha256=PRIOR_SHA,
        support=support,
        pack_inference_s=seconds,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        **stats.summarize(results, grading, prior, support["unchanged"]),
    )


if __name__ == "__main__":
    if not os.environ.get("MLQ_JOB_ID") or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Requires mlq and BF16 CUDA")
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    with Scope() as scope:
        report = measure()
    report.update(scope=scope.report(), usage=process())
    payload = json.dumps(report, indent=2, allow_nan=False)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("x") as f:
        f.write(payload + "\n")
    print(payload)
