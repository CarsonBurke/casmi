"""CPU-only audit of the diagnostic 35964 weights, using the training commit.

Run by path from main. Put the 15e36b13b checkout and its src before main
on PYTHONPATH and set CASMI_SRC to the checkout's src. Emit aggregate JSON.
No spectra, owners, label files or trained inference on data are used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import torch

from casmi import usage

EMA_FILE = Path("runs/v33_joint_e2e/arm_a_20261211_live/last.pt")
INIT_FILE = Path("runs/forward_v10_oof2fold/full/foldA/stage1/ema_best.pt")

# Indices refer to the actual joint scatter in 15e36b13b, whose attribution
# order differs from the historical ATTRIB_CHANNEL_NAMES in bilateral_packer.
CELL = {
    "query": "mz nl intensity log_intensity ce has_ce absent scan pmz log_pmz survival proximity scan_min noise_floor suppressed",
    "joint": "ll unexplained llr matched pp log_pp ll_all ll_mean ll_sf pp_all pp_mean pp_sf matched_all matched_sf absent_pp",
    "occ": "prob log1m log",
    "attrib": "norm_ll int_residual h2o nl64 cuts entropy",
    "posterior": " ".join(map(str, range(32))),
}
HEAD = {"obs": 128, "absent": 128, "attention": 128, "summary": 8, "scalars": 48}


def check_digest(path: Path, expected: str) -> None:
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Wrong file for 35964 analysis: {path}")


def block(name: str) -> str:
    parts = name.split(".")
    if parts[0] == "pairformer":
        if parts[1] == "layers":
            return f"pf.{parts[3]}"
        if parts[1].startswith("head_"):
            return "pf.readout"
        return "pf." + parts[1]
    if parts[0] == "forward_model":
        return "fwd." + parts[1]
    return parts[0]


def _motion(a, b, c):
    """Additive sufficient statistics, one parameter, no full-model concatenation."""
    if a.shape != b.shape or a.shape != c.shape:
        raise ValueError("shape mismatch")
    x = a.double()
    u = b.double() - x
    v = c.double() - x
    return torch.tensor(
        [
            a.numel(),
            float((x * x).sum()),
            float((u * u).sum()),
            float((x * u).sum()),
            float((v * v).sum()),
            float((u - v).square().sum()),
        ],
        dtype=torch.float64,
    )


def motion(initial, ema, online):
    """Decompose EMA displacement parallel and perpendicular to the block's initial vector."""
    stats = defaultdict(lambda: torch.zeros(6, dtype=torch.float64))
    for name, a in initial.items():
        m = _motion(a, ema[name], online[name])
        categories = [block(name)]
        if name.startswith("forward_model."):
            categories.extend(
                (
                    "forward",
                    "gnn" if name.startswith(("forward_model.mol.", "forward_model.obs.")) else "head",
                )
            )
        elif not name.startswith("pairformer.stream_b."):
            categories.append("residual")
        if name.startswith("pairformer.layers."):
            categories.append("layer." + name.split(".")[2])
        for category in categories:
            stats[category] += m
    result = {}
    for k, values in stats.items():
        n, s, d, inner, r, h = values.tolist()
        if not all(math.isfinite(v) for v in values.tolist()):
            raise ValueError(f"Nonfinite weights in {k}")
        result[k] = dict(
            n=int(n),
            init=math.sqrt(s),
            delta=math.sqrt(d),
            rel=math.sqrt(d / s) if s else None,
            radial=inner / s if s else None,
            orth=math.sqrt(max(d / s - (inner / s) ** 2, 0)) if s else None,
            online_rel=math.sqrt(r / s) if s else None,
            ema_online=math.sqrt(h),
        )
    return result


def adam_states(model, opts, checkpoint):
    """Rebuild Adam parameter ids from pinned training order. NorMuon stacks use different semantics."""
    names = {id(p): name for name, p in model.named_parameters()}
    states = {}
    for opt, raw in zip(opts, checkpoint, strict=True):
        if not isinstance(opt, torch.optim.AdamW):
            continue
        for group, saved in zip(opt.param_groups, raw["param_groups"], strict=True):
            for field in ("tag", "weight_decay", "betas"):
                if group[field] != saved[field]:
                    raise ValueError(f"Changed optimizer group {field}")
            for p, i in zip(group["params"], saved["params"], strict=True):
                name = names[id(p)]
                st = raw["state"].get(i)
                if st is not None and (p.shape != st["exp_avg_sq"].shape or p.shape != st["exp_avg"].shape):
                    raise ValueError(f"Changed Adam parameter order at {name}")
                if name in states:
                    raise ValueError(f"Duplicate Adam parameter {name}")
                states[name] = st
    return states


def fingerprint(init, online, ema, second, schedule):
    """Check three sets of ten exactly padded columns for the initialization RNG fingerprint."""
    cols = torch.tensor([init.shape[1] - 48 + 16 * j + i for j in range(3) for i in range(6, 16)])
    if init.shape != (128, 440) or torch.count_nonzero(second[:, cols]):
        raise ValueError("Expected 30 padded readout columns with zero Adam second moment")
    ref = init[:, cols]
    raw = ref.clone()
    avg = ref.clone()
    for decay, blend in schedule:
        raw.mul_(decay)
        avg.lerp_(raw, blend)
    report = {}
    for tag, value, expected in zip(("online", "ema"), (online, ema), (raw, avg), strict=True):
        y = value[:, cols]
        err = float((y - expected).norm() / ref.norm())
        if not err < 1e-6:
            raise ValueError(f"{tag} RNG or decay mismatch, relative error {err}")
        report[tag] = dict(exact_elements=int((y == expected).sum()), relative_error=err)
    return report


def decay_schedule(args, steps, scale_fn):
    for i in range(steps):
        scale = scale_fn(
            i,
            steps,
            warmup_steps=args.warmup_steps,
            schedule=args.schedule,
            stable_frac=args.stable_frac,
            min_lr_ratio=args.min_lr_ratio,
        )
        d = min(args.ema_decay, (i + 2) / (i + 11))
        yield 1 - args.pairformer_lr * scale * args.weight_decay, 1 - d


def channel_report(state, groups):
    """Report Adam second-moment mass shares within a single input map."""
    mass = state["exp_avg_sq"].double().sum(0)
    sizes = [len(cols.split()) if isinstance(cols, str) else cols for cols in groups.values()]
    if sum(sizes) != mass.numel() or not (mass >= 0).all() or not mass.sum() > 0:
        raise ValueError("Invalid groups or gradient moments")
    shares = mass / mass.sum()
    out = {}
    for (key, cols), v in zip(groups.items(), shares.split(sizes), strict=True):
        names = cols.split() if isinstance(cols, str) else list(map(str, range(len(v))))
        out[key] = dict(
            share=float(v.sum()),
            zero=[n for n, x in zip(names, v, strict=True) if x == 0],
            top=dict(sorted(zip(names, v.tolist(), strict=True), key=lambda p: -p[1])[:5]),
        )
    return dict(steps=int(state["step"]), groups=out)


def support(states):
    absent = []
    inactive = []
    partial_steps = defaultdict(list)
    for k, st in states.items():
        if st is None:
            absent.append(k)
        else:
            if not torch.count_nonzero(st["exp_avg_sq"]):
                inactive.append(k)
            n = int(st["step"])
            if n != 3350:
                partial_steps[n].append(k)
    projections = {
        "in_proj.0": CELL,
        "head_fc1": HEAD,
        "tmpl_encoder.0": {"static": 8, "sketch": 32},
        "peak_det_head.fc1": {
            "query": "mz nl ce has_ce pmz log_pmz proximity min floor suppressed",
            "instrument": 8,
            "intensity": "pp log_pp log1p_pp",
        },
        "ce_inst_film.fc1": {"ce": 14, "instrument": 8, "adduct": 8},
    }
    reports = {k: channel_report(states["pairformer." + k + ".weight"], v) for k, v in projections.items()}
    for name in ("peak_det_head.inst_emb", "ce_inst_film.inst_emb", "ce_inst_film.adduct_emb"):
        st = states["pairformer." + name + ".weight"]
        values = st["exp_avg_sq"].double().sum(1)
        reports[name] = {"used_rows": torch.where(values > 0)[0].tolist(), "n": len(values)}
    return dict(
        adam_tensors=len(states),
        absent=absent,
        zero=inactive,
        partial_steps=dict(partial_steps),
        maps=reports,
    )


def read():
    from casmi.forward import physics_v5
    from casmi.v33 import bilateral_pairformer as pair
    from casmi.v33 import joint_forward_pairformer as joint
    from scripts.v33 import train_joint_v33 as train

    for path, digest in (
        (Path(train.__file__), "c4a22f908e47572a6fff12b8646bee2375b7b0725d189e3ecd384c4f5dd56c31"),
        (Path(joint.__file__), "b2fa504511ecdb0b7b457c413f582502d8629de014ed3b79bbb1fcb5c0a71991"),
        (Path(pair.__file__), "9f27863324c0868995b16f2e6b88cc100aa99b430a2099bed61742fd856f2023"),
        (Path(physics_v5.__file__), "5084292e9bc330cdc3433d5620a8108d8d176de78670fb47d7e1ecad1dd8a610"),
        (INIT_FILE, "be0e1c8a9b0a58de0ed3f034be82b719be4074365afb7b87b069c2c030103bee"),
        (EMA_FILE, "4d352760016f012ca9f4843b40c2d65389e59e08b5c2bfce4fe24c0ce4699c0c"),
    ):
        check_digest(path, digest)
    ck = torch.load(EMA_FILE, map_location="cpu", weights_only=False, mmap=True)
    args = argparse.Namespace(**ck["training_args"])
    if ck["step"] != 3350 or ck["epoch"] != 5 or args.init_joint_ckpt or args.seed != 2026:
        raise ValueError("Expected step 3350 with seeded cold residual")
    # Both constructors initialize on CPU before the original .to(cuda).
    torch.manual_seed(args.seed)
    forward = train.load_forward_checkpoint(INIT_FILE, torch.device("cpu"))
    model = joint.JointForwardPairformerV33(forward, *train.build_configs_from_args(args)).eval()
    for key, cfg in (
        ("forward_cfg", forward.cfg),
        ("joint_cfg", model.joint_cfg),
        ("pairformer_cfg", model.pairformer.cfg),
    ):
        if asdict(cfg) != ck[key]:
            raise ValueError(f"Incompatible {key}")
    bundle = joint.build_joint_v33_optimizers(
        model,
        optim=args.optim,
        fwd_gnn_lr=args.fwd_gnn_lr,
        fwd_head_lr=args.fwd_head_lr,
        pairformer_lr=args.pairformer_lr,
        muon_lr=args.muon_lr,
        weight_decay=args.weight_decay,
        muon_wd=args.muon_wd,
        compile_muon=False,
        forward_l2sp_active=True,
    )
    states = adam_states(model, bundle.optimizers, ck["optimizer_state_dict"])
    init = {k: v.detach() for k, v in model.named_parameters() if v.requires_grad}
    ema = ck["ema_model_state_dict"]
    raw = ck["model_state_dict"]
    key = "pairformer.head_fc1.weight"
    control = fingerprint(
        init[key],
        raw[key],
        ema[key],
        states[key]["exp_avg_sq"],
        decay_schedule(args, ck["step"], pair.compute_lr_scale),
    )
    drift = motion(init, ema, raw)
    for (key, field), expected in zip(
        ((k, f) for k in ("forward", "gnn", "head") for f in ("rel", "online_rel")),
        (0.013837, 0.013909, 0.007762, 0.0078, 0.019591, 0.019693),
        strict=True,
    ):
        if abs(drift[key][field] - expected) > 1e-6:
            raise ValueError(f"Logged drift differs at {key} {field}")
    gates = []
    for i in range(args.n_layers):
        gate = ema[f"pairformer.layers.{i}.tmpl_attn.res_gate"].tanh()
        sf = ema[f"pairformer.layers.{i}.same_formula_bias"]
        gates.append(
            dict(
                template_rms=float(gate.square().mean().sqrt()),
                template_max=float(gate.abs().max()),
                same_formula_odds=sf.exp().tolist(),
            )
        )
    report = dict(
        step=ck["step"],
        fingerprint=control,
        motion=drift,
        support=support(states),
        gates=gates,
        absence_weight=forward.cfg.absence_weight,
        absence_floor=forward.cfg.absence_floor_nats,
        timstof=dict(
            sigma_ppm=float(ema["forward_model.obs.log_sigma_ppm"][0].exp()),
            sigma_abs=float(ema["forward_model.obs.log_sigma_abs"][0].exp()),
            offset_ppm=ema["forward_model.obs.offset_ppm"][0].tolist(),
        ),
    )
    return (
        model.pairformer,
        {k.removeprefix("pairformer."): v for k, v in ema.items() if k.startswith("pairformer.")},
        report,
    )


def main():
    from scripts.v33.weight_physics_probe import audit, gaussian_sweep

    model, ema, report = read()
    print(json.dumps({"weights": report}, allow_nan=False), flush=True)
    probes = {}
    for adduct in (6, 19):
        if adduct not in report["support"]["maps"]["ce_inst_film.adduct_emb"]["used_rows"]:
            raise ValueError(f"Unsupported adduct {adduct}")
        probes[adduct] = audit(
            model, ema if not probes else None, report["absence_weight"], report["absence_floor"], adduct
        )
        probes[adduct]["gaussian"] = gaussian_sweep(model, report, adduct)
    print(json.dumps({"probes": probes, "usage": usage.process()}, allow_nan=False))


if __name__ == "__main__":
    main()
