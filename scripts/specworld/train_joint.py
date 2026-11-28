"""Unified end-to-end joint trainer and profiler for SpecWorld (Modules 1 + 2 + 3 + optional 4).

Usage:
    python -m scripts.specworld.train_joint profile --out data/tmp/specworld_e2e/profile
    python -m scripts.specworld.train_joint train --steps 2000 --out data/tmp/specworld_e2e/fit_v1
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import closing
from dataclasses import asdict, fields, is_dataclass, replace
from itertools import repeat
from pathlib import Path
from types import SimpleNamespace

import torch

from casmi import receipt, usage
from casmi.checkpoint import save_atomic
from casmi.specworld import (
    PadCaps,
    SpecWorld,
    SpecWorldConfig,
    SpecWorldV4Dataset,
    check_unsealed,
    specworld_joint_loss,
)
from casmi.specworld.training import FitThroughput, compile_objective, training_device
from casmi.training import EMA, lr_at, param_groups
from scripts.neuralms.train import batches_with_prefetch, encoder_flops

FORMAT = "casmi-specworld-e2e-v1"
DEFAULT_FIT_DONORS = Path("data/tmp/iso_rag_20261125/wide-donors/fit-input/donors.parquet")


def _build_config(args: argparse.Namespace) -> SpecWorldConfig:
    return SpecWorldConfig(
        d_model=args.d_model,
        n_heads=args.n_heads,
        mol_layers=args.mol_layers,
        spec_layers=args.spec_layers,
        judge_layers=args.judge_layers,
        k_slots=args.k_slots,
        d_slot=args.d_slot,
        max_analogs=args.max_analogs,
        top_k_db=args.top_k_db,
        top_k_gen=args.top_k_gen,
        top_k_diff=args.top_k_diff,
        wl_radii=3,
        dropout=args.dropout,
    )


def _geometry_cost(batch, cfg: SpecWorldConfig, physics_width: int, ion_variants: int) -> dict:
    """Projection and attention FLOPs and the per-scan ion head's matrix FLOPs."""
    mol = batch.mol
    atom_lengths = mol.atom_mask.sum(-1)
    live = encoder_flops(int(atom_lengths.sum()), int(atom_lengths.square().sum()), cfg.d_model, cfg.mol_layers)
    padded = encoder_flops(mol.atom_mask.numel(), mol.bond_type.numel(), cfg.d_model, cfg.mol_layers)
    fragments = mol.frag_valid.sum(-1)
    ion_live = ion_padded = matcher_slots = 0
    for spec, chemistry in ((batch.spec, batch.chemistry), (batch.wrong_spec, batch.wrong_chemistry)):
        if spec is None:
            continue
        peaks = spec.peak_valid
        peak_lengths = peaks.sum(-1)
        live += encoder_flops(int(peak_lengths.sum()), int(peak_lengths.square().sum()), cfg.d_model, cfg.spec_layers)
        padded += encoder_flops(peaks.numel(), peaks.numel() * peaks.size(-1), cfg.d_model, cfg.spec_layers)
        ion_live += int((fragments.sum(-1) * chemistry.scan_charge.ne(0).sum(-1)).sum())
        ion_padded += mol.frag_valid.numel() * chemistry.scan_charge.size(-1)
        representatives = chemistry.formula_representatives
        width = mol.frag_valid.size(-1) if representatives is None else representatives.size(-1)
        matcher_slots += fragments.numel() * width * chemistry.scan_charge.size(-1) * ion_variants
    ion_flops = 6 * physics_width * (ion_variants + 1)
    return {
        "encoder_live_gflops": live / 1e9,
        "encoder_padded_gflops": padded / 1e9,
        "ion_head_live_gflops": ion_live * ion_flops / 1e9,
        "ion_head_padded_gflops": ion_padded * ion_flops / 1e9,
        "matcher_item_slots": matcher_slots,
    }


def _check_resident_batch(actual, expected):
    for name, value, ref in zip(actual._fields, actual, expected, strict=True):
        if is_dataclass(ref):
            for field in fields(ref):
                tensor = getattr(value, field.name)
                cpu_value = None if tensor is None else tensor.cpu()
                torch.testing.assert_close(cpu_value, getattr(ref, field.name), rtol=0, atol=0, equal_nan=True,
                                           msg=f"{name}.{field.name}")
        else:
            cpu_value = None if value is None else value.cpu()
            torch.testing.assert_close(cpu_value, ref, rtol=0, atol=0, equal_nan=True, msg=name)


def _fixed_batch_parity(model, objective, reference, batch, deletion, out_dir, execution, *, resident_input_parity):
    """Compare the selected BF16 path to independently computed right/wrong physics."""
    model.eval()  # Freeze dropout; the caller binds the same truth deletion in both paths.
    independent = batch._replace(
        chemistry=replace(batch.chemistry, formula_groups=None, formula_representatives=None),
        wrong_chemistry=replace(batch.wrong_chemistry, frag_counts=batch.wrong_chemistry.frag_counts.clone(),
                                formula_groups=None, formula_representatives=None),
    )
    params = tuple(param for param in model.parameters() if param.requires_grad)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = reference(independent, deletion)
    gradients = torch.autograd.grad(expected["loss"], params, allow_unused=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual = objective(batch, deletion)
    optimized = torch.autograd.grad(actual["loss"], params, allow_unused=True)

    losses = {}
    for name, value in expected.items():
        torch.testing.assert_close(actual[name], value, rtol=.01, atol=.002)
        losses[name] = {"reference": float(value.detach()), "actual": float(actual[name].detach())}
    gradient_deltas = []
    for gradient, wanted in zip(optimized, gradients, strict=True):
        torch.testing.assert_close(gradient, wanted, rtol=.025, atol=.005)
        if gradient is not None:
            gradient_deltas.append((gradient - wanted).abs().max())
    result = {"owners": len(batch.truth_idx), "execution": execution, "losses": losses,
              "resident_input_parity": resident_input_parity,
              "max_gradient_abs_delta": float(torch.stack(gradient_deltas).amax())}
    (out_dir / "parity.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return result


def run(args: argparse.Namespace) -> dict:
    with FitThroughput() as throughput:
        return _run(args, throughput)


def _run(args: argparse.Namespace, throughput: FitThroughput) -> dict:
    device = training_device()
    out_dir = check_unsealed(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = _build_config(args)
    donors_path = None if args.no_analogs else (args.fit_donors if args.fit_donors.is_file() else None)
    dataset = SpecWorldV4Dataset(
        cfg=cfg,
        max_scans=args.max_scans,
        max_peaks_per_scan=args.max_peaks_per_scan,
        max_cuts=args.max_cuts,
        analog_donors_path=donors_path,
        val_owners=args.val_owners if args.mode == "train" and args.val_every > 0 else 0,
        group_ions=not args.no_formula_grouping,
        read_ahead=not args.no_read_ahead,
        seed=args.seed,
    )
    geometry_binding = None
    if args.resident_geometry is not None:
        start = time.perf_counter()
        dataset.use_resident_molecules(args.resident_geometry, args.rivals, device)
        torch.cuda.synchronize(device)
        geometry_binding = {
            "path": str(args.resident_geometry),
            "receipt": receipt.file_digest(args.resident_geometry / "receipt.json"),
            "load_s": time.perf_counter() - start,
            "device_gib": dataset.resident_molecules.nbytes / 2**30,
        }

    torch.manual_seed(args.seed)
    model = SpecWorld(
        cfg,
        atom_dim=dataset.mol_collator.atom_dim,
        n_adducts=dataset.n_adducts,
        physics_width=args.physics_width,
        use_fidelity_head=False,
        use_judge_confidence=not args.no_judge_confidence,
        use_tanimoto_confidence=False,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(param_groups(params, model, args.weight_decay), lr=args.lr, fused=True)
    ema = EMA(params, args.ema_decay, fused=True) if args.mode == "train" else None

    caps = PadCaps(atoms=args.cap_atoms, fragments=args.cap_frags, peaks=args.cap_peaks, wl_radii=cfg.wl_radii)
    budget = args.steps if args.mode == "train" else (args.warm + args.measure)
    schedule = SimpleNamespace(lr=args.lr, min_lr_frac=0.05)
    loss_gen = torch.Generator(device=device).manual_seed(args.seed + 101)

    header = {
        "format": FORMAT,
        "mode": args.mode,
        "config": asdict(cfg),
        "n_params": n_params,
        "n_adducts": dataset.n_adducts,
        "analog_donors": str(donors_path) if donors_path is not None else None,
        "batch_size": args.batch_size,
        "rivals": args.rivals,
        "tight_fragment_buckets": args.tight_fragment_buckets,
        "formula_grouping": not args.no_formula_grouping,
        "packed_read_ahead": args.resident_geometry is None and not args.no_read_ahead,
        "resident_geometry": geometry_binding,
        "budget": budget,
        "amp_dtype": str(torch.bfloat16),
        "execution": "inductor" if args.compile else "eager",
        "fit_binding": dataset.binding,
        "fit_roster_owners": len(dataset.train_indices),
    }
    print(json.dumps(header, indent=2), flush=True)

    log_path = out_dir / "log.jsonl"
    batches = dataset.batches(args.batch_size, args.rivals, budget, caps=caps, training=True,
                              max_frag_cells=args.max_frag_cells, tight_fragment_buckets=args.tight_fragment_buckets)
    if args.repeat_profile_batch:
        # Isolate the signed batch's warm kernels from recompilation and row selection.
        fixed = next(batches).pin_memory()
        stream = (batch for batch in repeat(fixed, budget))
    else:
        stream = batches_with_prefetch(batch.pin_memory() for batch in batches)

    def decisions(batch, generator):
        if args.no_truth_deletion:
            return None
        return torch.rand((len(batch.truth_idx), 1), device=device, generator=generator) < .30

    def loss_on_batch(batch, delete_db_truth):
        return specworld_joint_loss(
            model, batch.mol, batch.spec, batch.chemistry, batch.correct, batch.from_db, batch.truth_idx,
            wrong_spec=batch.wrong_spec, wrong_chemistry=batch.wrong_chemistry, wrong_valid=batch.wrong_valid,
            apply_truth_deletion=False, delete_db_truth=delete_db_truth, retrieval_weight=args.w_ret,
            physics_weight=args.w_phys, judge_weight=args.w_judge, swap_weight=args.w_swap,
            pair_weight=args.w_pair, isodiff_weight=args.w_isodiff, rank_cov_weight=args.w_rank_cov,
            confidence_weight=args.w_confidence,
        )

    objective = compile_objective(loss_on_batch, buckets=8, dynamic=True) if args.compile else loss_on_batch
    if args.mode == "parity":
        raw = next((batch for batch in batches if len(batch.truth_idx) > 1), None)
        if raw is None:
            raise ValueError("no multi-owner fixed batch emitted for parity")
        batch = raw.to(device)
        resident_input_parity = None
        if args.resident_geometry is not None:
            dataset.resident_molecules = None
            reference_batches = dataset.batches(args.batch_size, args.rivals, budget, caps=caps, training=True,
                                                max_frag_cells=args.max_frag_cells,
                                                tight_fragment_buckets=args.tight_fragment_buckets)
            reference_batch = next(value for value in reference_batches if len(value.truth_idx) > 1)
            _check_resident_batch(batch, reference_batch)
            resident_input_parity = True
        return _fixed_batch_parity(model, objective, loss_on_batch, batch, decisions(batch, loss_gen), out_dir,
                                   header["execution"], resident_input_parity=resident_input_parity)
    owner_visits = 0
    warm_profile_visits = 0

    step_times_ms: list[float] = []
    wait_times_ms: list[float] = []
    last_metrics: dict[str, float] = {}
    val_history: list[dict[str, float]] = []
    best_val_loss = float("inf")
    no_improve = 0
    stopped_early_step: int | None = None

    def _eval_held_val(step_now: int) -> dict[str, float]:
        model.eval()
        totals = {"val_loss": 0.0, "val_ret": 0.0, "val_phys_gen": 0.0, "val_judge": 0.0}
        n_b = 0
        ctx = ema.applied() if ema is not None else torch.no_grad()
        with torch.inference_mode(), ctx:
            for vb in dataset.val_batches(args.batch_size, args.rivals, caps=caps, max_frag_cells=args.max_frag_cells):
                vb_gpu = vb.to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vl = loss_on_batch(vb_gpu, decisions(vb_gpu, None))
                totals["val_loss"] += float(vl["loss"].item())
                totals["val_ret"] += float(vl["l_ret"].item())
                totals["val_phys_gen"] += float(vl["l_phys_gen"].item())
                totals["val_judge"] += float(vl["l_judge"].item())
                n_b += 1
        model.train()
        out = {"step": step_now, **{k: round(v / max(1, n_b), 4) for k, v in totals.items()}}
        return out

    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.monotonic()
    ev_start, ev_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    with closing(stream), usage.Scope() as scope, log_path.open("w") as log_f:
        for step in range(1, budget + 1):
            t_wait0 = time.perf_counter()
            raw_batch = next(stream)
            wait_ms = (time.perf_counter() - t_wait0) * 1e3
            batch = raw_batch.to(device)
            owner_visits += len(raw_batch.truth_idx)

            lr_now = lr_at(step - 1, budget, max(1, int(budget * 0.05)), schedule)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            optimizer.zero_grad(set_to_none=True)

            is_log = args.mode == "profile" or step == 1 or step % args.log_every == 0 or step == budget
            if is_log:
                graph_count = torch._dynamo.utils.counters["stats"]["unique_graphs"]
                ev_start.record()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses = objective(batch, decisions(batch, loss_gen))
            torch._assert_async(losses["loss"].isfinite(), "nonfinite SpecWorld joint training loss")
            losses["loss"].backward()
            grad_norm_t = torch.nn.utils.clip_grad_norm_(params, args.grad_clip, foreach=True)
            optimizer.step()
            if ema is not None:
                ema.update()

            if is_log:
                ev_end.record()
                torch.cuda.synchronize(device)
                gpu_ms = float(ev_start.elapsed_time(ev_end))
                compiled_this_step = torch._dynamo.utils.counters["stats"]["unique_graphs"] != graph_count
                warm_steps = args.warm if args.mode == "profile" else 5
                previous_intervals = len(throughput.samples)
                throughput.record(step, ev_start, ev_end, warmup=warm_steps,
                                  graphs=torch._dynamo.utils.counters["stats"]["unique_graphs"])
                if args.mode == "profile" and len(throughput.samples) > previous_intervals:
                    warm_profile_visits += len(raw_batch.truth_idx)
                if step > warm_steps and not compiled_this_step:
                    step_times_ms.append(gpu_ms)
                    wait_times_ms.append(wait_ms)
                names = ("loss", "l_ret", "l_phys", "l_phys_gen", "l_phys_swap", "l_judge", "p_absent_mean")
                values = torch.stack([losses[name].detach() for name in names] + [grad_norm_t.detach()]).tolist()
                names = (*names[:-1], "p_absent", "grad_norm")
                row = {
                    "step": step, "lr": round(lr_now, 7), "owner_visits": owner_visits,
                    **{name: round(value, 4) for name, value in zip(names, values, strict=True)},
                    "gpu_ms": round(gpu_ms, 2), "wait_ms": round(wait_ms, 2),
                    "compiled_this_step": compiled_this_step,
                }
                if args.mode == "profile":
                    sized_batch = batch if args.resident_geometry is not None else raw_batch
                    row.update(_geometry_cost(sized_batch, cfg, args.physics_width, model.physics.variant.out_features))
                last_metrics = row
                log_f.write(json.dumps(row) + "\n")
                log_f.flush()
                print(json.dumps(row), flush=True)

            if args.mode == "train" and args.save_every > 0 and step % args.save_every == 0 and step < budget:
                _save_ckpt(out_dir / f"step_{step:06d}.pt", model, ema, cfg, dataset, step, header)

            if args.mode == "train" and args.val_every > 0 and len(dataset.val_indices) > 0 and step % args.val_every == 0:
                vrow = _eval_held_val(step)
                val_history.append(vrow)
                log_f.write(json.dumps(vrow) + "\n")
                log_f.flush()
                print(f"[VAL] {json.dumps(vrow)}", flush=True)
                if vrow["val_loss"] < best_val_loss - args.plateau_tol:
                    best_val_loss = vrow["val_loss"]
                    no_improve = 0
                    _save_ckpt(out_dir / "best_ema.pt", model, ema, cfg, dataset, step, header)
                else:
                    no_improve += 1
                    if args.patience > 0 and no_improve >= args.patience:
                        stopped_early_step = step
                        print(f"[VAL] held-loss plateau reached at step {step} (best={best_val_loss:.4f})", flush=True)
                        break

        if args.mode == "train":
            _save_ckpt(out_dir / "last.pt", model, None, cfg, dataset, step, header)
            if ema is not None:
                with ema.applied():
                    _save_ckpt(out_dir / "ema_fixed.pt", model, None, cfg, dataset, step, header)

        roster = len(dataset.train_indices)
        measurements = throughput.report(owner_visits, roster, profile=args.mode == "profile",
                                         completed_v4_epoch=owner_visits >= roster == len(dataset.rows))
        log_f.write(json.dumps({"throughput": measurements}) + "\n")
        summary = {
            "throughput": measurements,
            **header,
            "wall_s": round(time.monotonic() - t_wall0, 2),
            "median_gpu_ms": round(float(torch.tensor(step_times_ms).median().item()), 2) if step_times_ms else None,
            "mean_gpu_ms": round(float(sum(step_times_ms) / max(1, len(step_times_ms))), 2),
            "mean_wait_ms": round(float(sum(wait_times_ms) / max(1, len(wait_times_ms))), 2),
            "peak_vram_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
            "last_metrics": last_metrics,
            "val_history": val_history,
            "stopped_early_step": stopped_early_step,
            "scope": scope.report(),
        }
        if args.mode == "profile" and throughput.samples:
            summary["warm_samples_per_second"] = 1000 * warm_profile_visits / sum(wall for wall, _ in throughput.samples)

    (out_dir / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


def _save_ckpt(path: Path, model: SpecWorld, ema: EMA | None, cfg: SpecWorldConfig, dataset: SpecWorldV4Dataset, step: int, header: dict) -> None:
    def _build_payload() -> dict:
        return {
            "format": FORMAT,
            "step": step,
            "config": asdict(cfg),
            "atom_dim": dataset.mol_collator.atom_dim,
            "n_adducts": dataset.n_adducts,
            "adduct_vocab": dataset.spec_collator.adduct_vocab,
            "physics_width": model.physics.width,
            "max_cuts": getattr(dataset, "max_cuts", 2),
            "use_judge_confidence": getattr(getattr(model, "judge", None), "confidence", None) is not None,
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "fit_binding": header["fit_binding"],
        }

    if ema is not None:
        with ema.applied():
            save_atomic(_build_payload(), path)
    else:
        save_atomic(_build_payload(), path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("profile", "train", "parity"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--compile", action="store_true", help="compile the joint objective for throughput comparison")
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--measure", type=int, default=20)
    ap.add_argument("--repeat-profile-batch", action="store_true", help="profile warm updates on one signed batch")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--rivals", type=int, default=15)
    ap.add_argument("--max-scans", type=int, default=3)
    ap.add_argument("--max-peaks-per-scan", type=int, default=64)
    ap.add_argument("--cap-atoms", type=int, default=0)
    ap.add_argument("--cap-frags", type=int, default=0)
    ap.add_argument("--cap-peaks", type=int, default=0)
    ap.add_argument("--max-frag-cells", type=int, default=65536)
    ap.add_argument("--tight-fragment-buckets", action="store_true",
                    help="group owners by the exact fragment width of their selected slates")
    ap.add_argument("--no-formula-grouping", action="store_true",
                    help="profile the independent-fragment isotope matcher")
    ap.add_argument("--no-read-ahead", action="store_true", help="disable packed molecule read-ahead for profiling")
    ap.add_argument("--resident-geometry", type=Path, help="assemble the signed molecular batch on the device")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--mol-layers", type=int, default=4)
    ap.add_argument("--spec-layers", type=int, default=4)
    ap.add_argument("--judge-layers", type=int, default=3)
    ap.add_argument("--k-slots", type=int, default=8)
    ap.add_argument("--d-slot", type=int, default=64)
    ap.add_argument("--max-analogs", type=int, default=8)
    ap.add_argument("--top-k-db", type=int, default=48)
    ap.add_argument("--top-k-gen", type=int, default=24)
    ap.add_argument("--top-k-diff", type=int, default=16)
    ap.add_argument("--physics-width", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--w-ret", type=float, default=0.5)
    ap.add_argument("--w-phys", type=float, default=1.0)
    ap.add_argument("--w-judge", type=float, default=1.0)
    ap.add_argument("--w-swap", type=float, default=0.20)
    ap.add_argument("--w-pair", type=float, default=1.5)
    ap.add_argument("--w-isodiff", type=float, default=1.0)
    ap.add_argument("--w-rank-cov", type=float, default=1.0)
    ap.add_argument("--w-confidence", type=float, default=1.0)
    ap.add_argument("--max-cuts", type=int, default=3)
    ap.add_argument("--no-truth-deletion", action="store_true")
    ap.add_argument("--no-analogs", action="store_true")
    ap.add_argument("--no-judge-confidence", action="store_true")
    ap.add_argument("--val-owners", type=int, default=256)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--plateau-tol", type=float, default=1e-3)
    ap.add_argument("--fit-donors", type=Path, default=DEFAULT_FIT_DONORS)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2603)
    args = ap.parse_args(argv)
    if min(args.steps, args.batch_size, args.warm, args.measure, args.log_every) < 1:
        ap.error("fit and profile step counts, batch size, and log interval must be positive")
    if args.repeat_profile_batch and args.mode != "profile":
        ap.error("--repeat-profile-batch requires profile mode")
    return args


def main(argv: list[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
