"""Warm-adapt Omni-v5-Cascade (kinetics + Q + R + FragmentCascadeBlock + ce_missing=0.35) on the sealed V4 archive.

Warm-starts 100% of `structure.encoder` (`mol.*`, `enc_other.*`, `frag_proj.*`, `frag_set.*`, `cascade_byte_table` =
6,877,772 params) strictly from `Forward-v4-cascade` / `Forward-v4.1-disc`, optionally warm-starts `query.*`,
`emission.*`, and `readout.*` from `Omni v4-joint` while initializing `RowHead(d_frag=d_pair=128)` fresh (zero-init
output), and adapts with differential LR + NorMuon + `ce_missing=0.35` on the exact verified zero-exposure V4 joint
archive (`data/tmp/omni_np_v4_20261125/joint-startup`, 5,176 steps, matching="donor", neutral_domain=True,
library=False, blocker_readout_weight=0.5, gauge_share=0.01).

Publishes `ema_<step>.pt` directly compatible with both `casmi.omni.evaluate.network()` and
`casmi.isoformer.backbone.load_frozen_omni()`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import ExitStack
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from casmi import receipt
from casmi.compile_cache import grant
from casmi.cuda_graph import StaticBatch, compile_static, prewarm, use_blocking_sync, use_expandable_segments
from casmi.forward.model import ForwardConfig
from casmi.forward.train import TrainConfig
from casmi.omni import startup, train
from casmi.omni.contracts import OmniShape
from casmi.omni.model import (
    OmniLoss,
    OmniModel,
    cascade_optimizers,
    load_cascade_warm_start,
    load_physics_warm_start,
)
from casmi.training import EMA, Waited, ema_decay, lr_at

FORMAT = "omni-v5-cascade-v1"
DEFAULT_RECIPE = Path("data/tmp/omni_np_v4_20261125/joint/recipe.json")
DEFAULT_JOINT_DIR = Path(
    "data/tmp/omni_np_v4_20261125/joint-startup/d3059f2411c7be1c589e4e5086aff67bf0a2b4980738c6032a10aea31e5d81e9"
)
DEFAULT_PLAN_PROOF = Path("data/tmp/omni_np_v4_20261125/joint-plan-audit.json")
DEFAULT_OMNI_INIT = Path("runs/omni/omni-np/v4-joint/ema_15528.pt")
DEFAULT_HITS = 17


def load_recipe(path: Path, *, workers: int) -> train.OConfig:
    """Load an `OConfig` JSON recipe directly (works under both `python -m` and script invocation)."""
    raw = json.loads(path.read_text())
    clean = {k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()}
    return train.OConfig(**(clean | {"workers": workers}))


def extract_forward_state(path: Path) -> tuple[dict[str, torch.Tensor], dict]:
    """Read a `Forward-v4-cascade` / `Forward-v4.1-disc` checkpoint (`weights` dict) or `model` dict."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck.get("weights"), dict):
        sd = ck["weights"]
    elif isinstance(ck.get("model"), dict):
        sd = ck["model"]
    else:
        raise ValueError(f"{path}: checkpoint lacks a state_dict under 'weights' or 'model'")
    return sd, {
        "path": str(path),
        "digest": receipt.file_digest(path),
        "step": ck.get("step"),
        "format": ck.get("config", {}).get("format") if isinstance(ck.get("config"), dict) else None,
    }


def load_warm_checkpoints(net: OmniModel, fwd_ckpt: Path, omni_ckpt: Path | None) -> dict:
    """Load `fwd_ckpt` (+ optional `omni_ckpt`) into `net` and return a signed provenance dict."""
    fwd_sd, fwd_meta = extract_forward_state(fwd_ckpt)
    omni_sd = None
    omni_meta = None
    if omni_ckpt is not None:
        ock = torch.load(omni_ckpt, map_location="cpu", weights_only=False)
        if ock.get("weights") != "ema" or not isinstance(ock.get("model"), dict):
            raise ValueError(f"{omni_ckpt}: expected an Omni EMA checkpoint")
        omni_sd = ock["model"]
        omni_meta = {
            "path": str(omni_ckpt),
            "digest": receipt.file_digest(omni_ckpt),
            "step": ock.get("step"),
        }
    use_physics = (
        not net.cfg.neutral_domain
        or net.cfg.no_ce_quadrature
        or net.cfg.learned_stepped_weights
        or net.cfg.domain_blind_r
        or any(k.startswith("obs.") for k in fwd_sd)
    )
    info = (
        load_physics_warm_start(net, fwd_sd, omni_sd)
        if use_physics
        else load_cascade_warm_start(net, fwd_sd, omni_sd)
    )
    return {
        "format": FORMAT,
        "forward_init": fwd_meta | {
            "loaded_encoder_params": info["loaded_encoder_params"],
            "n_encoder_keys": info["n_encoder_keys"],
        },
        "omni_init": (omni_meta | {"loaded_params": info["loaded_qer_params"]}) if omni_meta is not None else None,
        "transplanted_obs": info.get("transplanted_obs", []),
        "fresh_modules": info["fresh_modules"],
    }


def set_schedule_lrs(opts: list[torch.optim.Optimizer], scale: float) -> None:
    """Scale every optimizer group by `scale` relative to its `base_lr` (which encodes differential scales)."""
    for opt in opts:
        for g in opt.param_groups:
            g["lr"].fill_(g["base_lr"] * scale)


def verified_v4_inputs(args: argparse.Namespace):
    """Open the sealed zero-exposure V4 joint-donor startup archive directly (zero intermediate `edges.npz` reload)."""
    audit = json.loads(args.plan_proof.read_text())
    if audit.get("format") != "omni-v4-joint-plan-v1":
        raise ValueError("unexpected joint donor plan audit format")
    if any(audit["overlap"].values()):
        raise ValueError(f"joint donor plan has nonzero holdout overlap: {audit['overlap']}")
    manifest_path = args.joint_dir / "manifest.json"
    archive = receipt.file_digest(manifest_path)
    if archive != audit["archive"]:
        raise ValueError("joint startup manifest digest differs from its zero-exposure audit")
    manifest = json.loads(manifest_path.read_text())
    plan = startup.load_plan(args.joint_dir, manifest)
    shapes = tuple(OmniShape(**s) for s in audit["shapes"])
    if shapes != plan.comb_shapes:
        raise ValueError("audited shapes differ from stored plan comb_shapes")
    with np.load(args.joint_dir / "steps-0/index.npz", allow_pickle=False) as ix:
        held = startup.Steps(args.joint_dir / "steps-0", 0, len(ix["bucket"]), ix["offsets"], ix["bucket"], ix["nbytes"])
    if len(held.bucket) != sum(audit["shape_counts"]):
        raise ValueError("joint startup step count differs from audited shape counts")

    cfg = load_recipe(args.recipe, workers=min(4, grant()))
    fit_path = Path(cfg.sealed_fit)
    fit_digest = receipt.file_digest(fit_path)
    if fit_digest != audit["fit_binding"]:
        raise ValueError("sealed fit manifest digest differs from joint plan audit")
    fit_manifest = json.loads(fit_path.read_text())
    proof_path = fit_path.with_name("copy-closure.json")
    if receipt.file_digest(proof_path) != fit_manifest.get("new_acquisition_components"):
        raise ValueError("copy-closure receipt mismatch")

    cfg = replace(
        cfg,
        unit_pair_budget=cfg.unit_pair_budget or cfg.rank_pairs,
        rank_pairs=args.pack_pairs,
        frag_layers=args.frag_layers,
        frag_cascade=args.frag_cascade,
        ce_missing=args.ce_missing,
        neutral_domain=args.neutral_domain,
        no_ce_quadrature=args.ce_quadrature,
        learned_stepped_weights=args.learned_stepped_weights,
        domain_blind_r=args.domain_blind_r,
        grass_tau=args.grass_tau,
        absence_weight=args.absence_weight,
        schedule="cosine",
    ).sized(plan)
    held.check(plan, cfg)

    fwd_ck = torch.load(args.fwd_ckpt, map_location="cpu", weights_only=False)
    fwd_mcfg_raw = fwd_ck["config"]["model"]
    fc_fields = {f.name for f in fields(ForwardConfig)}
    fwd_mcfg = {k: v for k, v in fwd_mcfg_raw.items() if k in fc_fields}
    adducts = tuple(fwd_ck["config"].get("adducts") or train.kinetics_adducts(cfg, ForwardConfig(**fwd_mcfg)))
    model_cfg = ForwardConfig(
        **{
            **fwd_mcfg,
            "library": False,
            "frag_layers": args.frag_layers,
            "frag_cascade": args.frag_cascade,
            "noise_gate": "peak",
            "noise_dim": cfg.noise_dim,
            "noise_ffn": cfg.noise_ffn,
        }
    )
    omni_cfg = cfg.omni(model_cfg, adducts)
    tcfg = TrainConfig(
        model=model_cfg,
        optimizer="normuon",
        lr=args.lr,
        muon_lr=args.muon_lr,
        weight_decay=args.weight_decay,
        muon_wd=args.muon_wd,
        min_lr_frac=args.min_lr_frac,
    )
    stamp = {
        "format": FORMAT,
        "archive": archive,
        "cycle_steps": cfg.steps,
        "schedule_steps": args.updates,
        "fit_binding": fit_digest,
        "new_acquisition_components": fit_manifest["new_acquisition_components"],
        "joint_plan_proof": receipt.file_digest(args.plan_proof),
        "ce_missing": cfg.ce_missing,
        "frag_layers": cfg.frag_layers,
        "frag_cascade": cfg.frag_cascade,
        "encoder_lr_scale": args.encoder_lr_scale,
        "qer_lr_scale": args.qer_lr_scale,
        "warmup_steps": args.warmup_steps,
    }
    return cfg, tcfg, model_cfg, omni_cfg, plan, held, fit_digest, stamp


def run(args: argparse.Namespace) -> None:
    cfg, tcfg, model_cfg, omni_cfg, plan, held, fit_digest, stamp = verified_v4_inputs(args)

    torch.manual_seed(cfg.seed)
    net = OmniModel(omni_cfg)
    stamp["cascade_init"] = load_warm_checkpoints(net, args.fwd_ckpt, None if args.fresh_qer else args.omni_ckpt)

    psets = net.param_sets()
    hidden_ids = {id(p) for ps in psets.values() for p in ps.hidden}
    enc_named = dict(net.structure.encoder.named_parameters())
    cascade_2d = [
        n for n, p in enc_named.items()
        if n.startswith(("frag_proj.", "frag_set.")) and p.ndim == 2 and min(p.shape) >= 16
    ]
    missing_muon = [n for n in cascade_2d if id(enc_named[n]) not in hidden_ids]
    if missing_muon:
        raise RuntimeError(f"FragmentCascadeBlock matrices missed by NorMuon: {missing_muon}")

    summary = {
        "stamp": stamp,
        "total_params": sum(p.numel() for p in net.parameters()),
        "cascade_muon_matrices": len(cascade_2d),
        "anti_shortcut": {
            "matching": omni_cfg.matching,
            "neutral_domain": omni_cfg.neutral_domain,
            "library": model_cfg.library,
            "prior": omni_cfg.prior,
            "blocker_readout_weight": cfg.blocker_readout_weight,
            "gauge_share": cfg.gauge_share,
            "ce_missing": cfg.ce_missing,
        },
    }
    print(json.dumps(summary, indent=2), flush=True)
    if args.check:
        return

    use_expandable_segments()
    use_blocking_sync()
    train._Bypasses.installed()
    device = torch.device("cuda")
    net.structure.encoder.cascade_checkpoint = args.cascade_checkpoint
    net = net.to(device)

    psets = net.param_sets()
    opt_sets = cascade_optimizers(
        net, tcfg,
        encoder_lr_scale=args.encoder_lr_scale,
        qer_lr_scale=args.qer_lr_scale,
        warm_qer=not args.fresh_qer,
    )
    all_opts = [o for s in psets for o in opt_sets[s]]
    decay = ema_decay(tcfg, plan.steps_per_epoch)
    emas = {s: EMA(ps.params, decay) for s, ps in psets.items()}

    alpha = torch.tensor(cfg.alphas[0], device=device)
    gauge_weight = torch.tensor(cfg.gauge_weight, device=device)
    gauge_sized = cfg.gauge_weight > 0
    norms = train.GradNorms.of(net, psets)
    totals = train.Totals(device, norms, cfg.log_every)
    handle = torch.cuda.graph_pool_handle()
    pool = lambda: handle  # noqa: E731
    graphs: dict[int, train.OmniStep] = {}
    shapes = plan.comb_shapes
    shape_nbytes = [sh.layout()[1] for sh in shapes]

    def get_step(bucket: int) -> train.OmniStep:
        if bucket not in graphs:
            shape = shapes[bucket]
            batch = StaticBatch(shape, device)
            loss_mod = OmniLoss(
                net, shape, args.hits,
                cfg.donor_readout_weight, cfg.blocker_readout_weight,
                ce_missing=cfg.ce_missing,
            )
            fwd = compile_static(loss_mod, cfg.compile_mode)
            sets = train.step_sets(psets, opt_sets, shape)
            step_emas = [emas[s] for s, _, _ in sets]
            graphs[bucket] = train.OmniStep(
                fwd, sets, step_emas, batch,
                plan.nll_per_batch, plan.units_per_batch,
                alpha, qce_weight=cfg.qce_weight, totals=totals, pool=pool,
                gauge_weight=gauge_weight, nll_terms=train.nll_terms(cfg),
            )
        return graphs[bucket]

    def size_gauge(bucket: int, buf: torch.Tensor) -> float:
        nonlocal gauge_sized
        shape = shapes[bucket]
        step = get_step(bucket)
        step.batch.load(buf)
        loss_mod = OmniLoss(
            net, shape, args.hits,
            cfg.donor_readout_weight, cfg.blocker_readout_weight,
            ce_missing=0.0,
        ).eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out = loss_mod(step.batch.views)
        l0 = float((out["ce"] + cfg.qce_weight * out["qce"]) / out["units"].clamp(min=1))
        gauge_weight.fill_(cfg.gauge_share * l0)
        gauge_sized = True
        return float(gauge_weight)

    def make_loader(begin: int, stop: int) -> Waited:
        ds = held.batches(begin, stop, shape_nbytes)
        return Waited(DataLoader(ds, batch_size=None, num_workers=1, pin_memory=True, prefetch_factor=4))

    def prewarm_all_buckets(start_idx: int) -> dict:
        """Warm all shape buckets eagerly largest-first before ANY graph captures (`cuda_graph.prewarm`),
        then restore weights/opts/emas/totals/RNG in place so no eager warmup ever stacks beside a captured pool."""
        calls: list[tuple[train.OmniStep, torch.Tensor]] = []
        # Largest bucket first (2 -> 1 -> 0) so peak allocation happens once and smaller buckets reuse it.
        for b in sorted(range(len(shapes)), reverse=True):
            matches = np.flatnonzero(held.bucket[start_idx:] == b)
            s = int(start_idx + matches[0]) if len(matches) else int(np.flatnonzero(held.bucket == b)[0])
            buf = held.load(s, shape_nbytes[b])
            calls.append((get_step(b), buf))
        if not gauge_sized:
            b0 = int(held.bucket[start_idx])
            gw = size_gauge(b0, held.load(start_idx, shape_nbytes[b0]))
            print(json.dumps({"event": "gauge_sized", "step": start_idx, "gauge_weight": round(gw, 6)}), flush=True)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        saved_net = {k: v.clone() for k, v in net.state_dict().items()}
        saved_opts = [
            {p: {k: v.clone() if torch.is_tensor(v) else v for k, v in st.items()} for p, st in o.state.items()}
            for o in all_opts
        ]
        saved_emas = [([a.clone() for a in e.avg], e.n.clone()) for e in emas.values()]
        saved_rng = torch.cuda.get_rng_state(device)
        t0 = time.perf_counter()
        try:
            set_schedule_lrs(all_opts, lr_at(0, args.updates, args.warmup_steps, tcfg) / tcfg.lr)
            secs = prewarm(calls)
        finally:
            with torch.no_grad():
                for k, v in net.state_dict().items():
                    v.copy_(saved_net[k])
                for o, st_map in zip(all_opts, saved_opts, strict=True):
                    for p, st in o.state.items():
                        old = st_map.get(p)
                        for k, v in st.items():
                            if torch.is_tensor(v):
                                v.copy_(old[k]) if (old is not None and k in old) else v.zero_()
                for e, (avgs, n_t) in zip(emas.values(), saved_emas, strict=True):
                    for a, old_a in zip(e.avg, avgs, strict=True):
                        a.copy_(old_a)
                    e.n.copy_(n_t)
                totals.take_all()
            torch.cuda.set_rng_state(saved_rng, device)
            del saved_net, saved_opts, saved_emas
            torch.cuda.empty_cache()
        return {"buckets_s": [round(x, 1) for x in secs], "total_s": round(time.perf_counter() - t0, 1)}

    def save_ema(step_num: int) -> None:
        with ExitStack() as applied:
            for ema in emas.values():
                applied.enter_context(ema.applied())
            train.save_atomic(
                {
                    "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                    "weights": "ema",
                    "step": step_num,
                    "config": asdict(cfg),
                    "model_config": asdict(model_cfg),
                    "omni": train._omni_record(omni_cfg),
                    "fit_binding": fit_digest,
                    "cascade_init": stamp,
                },
                args.run_dir / f"ema_{step_num}.pt",
            )

    def save_live(step_num: int) -> None:
        train.save_atomic(
            {
                "model": net.state_dict(),
                "opts": [o.state_dict() for o in all_opts],
                "emas": [e.state_dict() for e in emas.values()],
                "state": {"step": step_num, "gauge_weight": float(gauge_weight)},
                "config": asdict(cfg),
                "cascade_init": stamp,
                "fit_binding": fit_digest,
            },
            args.run_dir / "ckpt.pt",
        )

    started = time.monotonic()
    if args.profile_steps > 0:
        start = args.profile_start
        stop = start + args.profile_steps
        if stop > cfg.steps:
            raise ValueError("profile range exceeds archive cycle length")
        pw = prewarm_all_buckets(start)
        print(json.dumps({"prewarm": pw}), flush=True)
        steady_ms: list[float] = []
        seen_bucket: dict[int, int] = {}
        windows: list[dict] = []
        torch.cuda.reset_peak_memory_stats(device)
        for i, (_, bucket, batch) in enumerate(make_loader(start, stop)):
            buf = batch["buf"]
            graph = get_step(bucket)
            scale = lr_at(i, args.updates, args.warmup_steps, tcfg) / tcfg.lr
            set_schedule_lrs(all_opts, scale)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            graph(buf)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            seen = seen_bucket.get(bucket, 0)
            seen_bucket[bucket] = seen + 1
            if seen >= 1:
                steady_ms.append(dt)
            if (i + 1) % cfg.log_every == 0 or i + 1 == args.profile_steps:
                tot, _ = totals.take_all()
                if tot["edge_overflow"] or tot["hit_overflow"] or tot["nonfinite"]:
                    raise RuntimeError(f"profile overflow/nonfinite at step {i + 1}: {tot}")
                n_s = max(tot["steps"], 1.0)
                n_u = max(tot["units"], 1.0)
                rec = {
                    "step": i + 1,
                    "nll": round(tot["nll"] / max(tot["n_nll"], 1.0), 5),
                    "unit_nll": round(tot["unit_nll"] / max(tot["n_unit_nll"], 1.0), 5),
                    "ce": round(tot["ce"] / n_u, 5),
                    "qce": round(tot["qce"] / n_u, 5),
                    "top1": round(tot["top1"] / n_u, 5),
                    "raw_top1": round(tot["raw_top1"] / n_u, 5),
                    "grad_norm": round(tot["grad_norm"] / n_s, 4),
                    "readout_grad_norm": round(tot["readout_grad_norm"] / n_s, 4),
                }
                windows.append(rec)
                print(json.dumps({"profile_window": rec}), flush=True)
        vram = torch.cuda.max_memory_allocated(device) / (1024**3)
        med = float(np.median(steady_ms)) if steady_ms else 0.0
        print(
            json.dumps({
                "profile_steps": args.profile_steps,
                "steady_samples": len(steady_ms),
                "bucket_counts": seen_bucket,
                "median_step_ms": round(med, 2),
                "mean_step_ms": round(float(np.mean(steady_ms)), 2) if steady_ms else 0.0,
                "est_5176_min": round(med * 5176 / 60000.0, 2),
                "peak_vram_gib": round(vram, 3),
                "gauge_weight": round(float(gauge_weight), 6),
                "wall_s": round(time.monotonic() - started, 1),
                "windows": windows,
            }),
            flush=True,
        )
        return

    done = 0
    live = args.run_dir / "ckpt.pt"
    if args.resume:
        saved = torch.load(live, map_location=device, weights_only=False)
        if saved["cascade_init"] != stamp:
            raise ValueError("resume requires identical archive, holdout and schedule")
        net.load_state_dict(saved["model"])
        for o, sd in zip(all_opts, saved["opts"], strict=True):
            o.load_state_dict(sd)
        for e, sd in zip(emas.values(), saved["emas"], strict=True):
            e.load_state_dict(sd)
        done = int(saved["state"]["step"])
        gauge_weight.fill_(saved["state"]["gauge_weight"])
        gauge_sized = True
        train.truncate_jsonl(args.run_dir / "log.jsonl", done)
        del saved
    else:
        args.run_dir.mkdir(parents=True, exist_ok=False)
        receipt.write(args.run_dir / "cascade_init.json", stamp)

    initial = done
    end = min(done + args.slice_updates, args.updates)
    pw = prewarm_all_buckets(done % cfg.steps)
    print(json.dumps({"prewarm": pw}), flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    marks = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(cfg.log_every)]
    with (args.run_dir / "log.jsonl").open("a") as log:
        while done < end:
            begin = done % cfg.steps
            count = min(cfg.steps - begin, end - done, args.every - done % args.every)
            loader = make_loader(begin, begin + count)
            t_log, n_marked = time.monotonic(), 0
            for _step_i, bucket, batch in loader:
                buf = batch["buf"]
                if not gauge_sized:
                    gw = size_gauge(bucket, buf)
                    print(json.dumps({"event": "gauge_sized", "step": done, "gauge_weight": gw}), flush=True)
                graph = get_step(bucket)
                scale = lr_at(done, args.updates, args.warmup_steps, tcfg) / tcfg.lr
                set_schedule_lrs(all_opts, scale)
                if n_marked < len(marks):
                    marks[n_marked][0].record()
                graph(buf)
                if n_marked < len(marks):
                    marks[n_marked][1].record()
                    n_marked += 1
                done += 1
                if done % cfg.log_every == 0 or done == end or done % args.every == 0:
                    tot, _ = totals.take_all()
                    wall, wait = time.monotonic() - t_log, loader.take()
                    t_log = time.monotonic()
                    busy = sum(a.elapsed_time(e) for a, e in marks[:n_marked]) / 1e3
                    n_marked = 0
                    if tot["edge_overflow"] or tot["hit_overflow"] or tot["nonfinite"]:
                        raise RuntimeError(f"failed invariant at step {done}: {tot}")
                    n_nll = max(tot["n_nll"] + tot["n_unit_nll"], 1.0)
                    n_u = max(tot["units"], 1.0)
                    n_s = max(tot["steps"], 1.0)
                    rec = {
                        "step": done,
                        "lr_scale": round(scale, 5),
                        "nll": round((tot["nll"] + tot["unit_nll"]) / n_nll, 5),
                        "ce": round(tot["ce"] / n_u, 5),
                        "qce": round(tot["qce"] / n_u, 5),
                        "top1": round(tot["top1"] / n_u, 5),
                        "raw_top1": round(tot["raw_top1"] / n_u, 5),
                        "grad_norm": round(tot["grad_norm"] / n_s, 4),
                        "ms_per_step": round(1e3 * wall / n_s, 2),
                        "loader_wait": round(wait / max(wall, 1e-9), 4),
                        "gpu_duty": round(min(busy / max(wall, 1e-9), 1.0), 4),
                        "elapsed_s": round(time.monotonic() - started, 1),
                    }
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                    if done % 200 == 0 or done == end:
                        print(json.dumps(rec), flush=True)
            if done % args.every == 0 or done == end:
                save_ema(done)
                save_live(done)

    vram = torch.cuda.max_memory_allocated(device) / (1024**3)
    receipt.write(
        args.run_dir / "result.json",
        {
            "status": "done" if done == args.updates else "paused",
            "slice": [initial, done],
            "step": done,
            "seconds": round(time.monotonic() - started, 2),
            "peak_vram_gib": round(vram, 3),
            **stamp,
        },
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fwd-ckpt", type=Path, required=True)
    ap.add_argument("--omni-ckpt", type=Path, default=DEFAULT_OMNI_INIT)
    ap.add_argument("--fresh-qer", action="store_true", help="initialize Q/E/R fresh instead of warm-starting from v4-joint")
    ap.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    ap.add_argument("--joint-dir", type=Path, default=DEFAULT_JOINT_DIR)
    ap.add_argument("--plan-proof", type=Path, default=DEFAULT_PLAN_PROOF)
    ap.add_argument("--hits", type=int, default=DEFAULT_HITS)
    ap.add_argument("--pack-pairs", type=int, default=1_350_000)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--updates", type=int, default=5176)
    ap.add_argument("--slice-updates", type=int, default=5176)
    ap.add_argument("--every", type=int, default=2588)
    ap.add_argument("--frag-layers", type=int, default=2)
    ap.add_argument("--frag-cascade", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--cascade-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ce-missing", type=float, default=0.35)
    ap.add_argument("--neutral-domain", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ce-quadrature", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--learned-stepped-weights", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--domain-blind-r", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--grass-tau", type=float, default=0.0)
    ap.add_argument("--absence-weight", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--muon-lr", type=float, default=4e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--muon-wd", type=float, default=0.05)
    ap.add_argument("--min-lr-frac", type=float, default=0.05)
    ap.add_argument("--encoder-lr-scale", type=float, default=0.15)
    ap.add_argument("--qer-lr-scale", type=float, default=0.50)
    ap.add_argument("--warmup-steps", type=int, default=250)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--profile-steps", type=int, default=0)
    ap.add_argument("--profile-start", type=int, default=0)
    args = ap.parse_args(argv)
    if not (0.0 <= args.ce_missing <= 1.0) or not math.isfinite(args.ce_missing):
        ap.error("--ce-missing must be in [0, 1]")
    run(args)


if __name__ == "__main__":
    main()
