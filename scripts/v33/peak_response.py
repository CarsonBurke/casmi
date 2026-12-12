"""One frozen 35964 response to observed and absent peak allocations.

Run only from main with the import tree and job in the peak-response record.
All selection is on stored development measurements before issuing blind slates.
There are no custom inputs, no checkpoint choice and no per-owner output.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from casmi import metric, molstore
from casmi.forward import physics_v5
from casmi.usage import Scope, process
from casmi.v33 import async_pack, static_batch
from casmi.v33 import bilateral_pairformer as pair
from casmi.v33 import joint_forward_pairformer as joint
from scripts.v33 import eval_joint_v33_panel as panel
from scripts.v33 import peak_response_report as report
from scripts.v33 import reciprocal_score as source
from scripts.v33 import reciprocal_swap
from scripts.v33.verify_blind_split import ARM_A_SHA256, SPECTRA, _check_hash, _check_shards

BASE = "5c882b188f8a166e55e55faad62783b48aa1fe07"
OUTPUT = Path("data/tmp/v33_peak_response_20261211/report.json")
EDGES = (
    "peak_ll",
    "peak_explained",
    "peak_llr",
    "peak_matched",
    "p_pred",
    "attrib",
    "frag_post",
    "cand_sketch",
)
N = 96


def verify_code():
    for module, digest in (
        (source, "be2e1bd4262f618932a84fa96e2fa946b4ce08fb0b5e3d828171d4a67b6f055e"),
        (reciprocal_swap, "9bc1bbf1b26c41f9ab6d315bc4d74d81d42bd73f0531c8788dec89ae701e1654"),
        (joint, "6abb39e1351b510de31f19405ca70f6ec3514fd269a81cf4bc7cbeb314868bf3"),
        (pair, "b8258ad7aa9a74ec03005a06381ca6929be2eff8543084847caa721399876e91"),
        (panel, "699281658dc0cd604c3e19a7095c36c521aa8e5f43aaa8515d3602d7faea607c"),
        (async_pack, "e0adc64b1f22d32916afefa2ceddb6669cc2d49118e6689fb7ee074e0af9d71b"),
        (static_batch, "6b032192abb65e34e13b4a82d0917ea2d9c577767e93e086340684923e8b12df"),
        (metric, "eb8c71c9160d6e97da33868d00711d660221c3a7764367aaf2ffbce6f0030b2e"),
        (molstore, "e986e22dd892817f65487b9e83a8883b91b48c7045da14708fba691dbae38cd7"),
        (physics_v5, "5084292e9bc330cdc3433d5620a8108d8d176de78670fb47d7e1ecad1dd8a610"),
    ):
        _check_hash(Path(module.__file__), digest)


def _eligible(bag, spectra, cfg):
    scans = np.asarray(bag.scan_ids[: cfg.max_scans_per_bag], dtype=int)
    n = int((spectra.off[scans + 1] - spectra.off[scans]).sum())
    if n <= cfg.max_obs_peaks:
        return False
    info = joint._select_bag_obs_peaks(
        bag,
        spectra,
        scans,
        max_obs_peaks=cfg.max_obs_peaks + 1,
        separate_precursor_peak=cfg.separate_precursor_peak,
        precursor_ppm_tol=cfg.precursor_ppm_tol,
        precursor_min_da=cfg.precursor_min_da,
    )
    return info["n_obs"] > cfg.max_obs_peaks


def prepare(cfg):
    root = Path("data/tmp/v33_blind_20261211")
    manifest = root / "manifest.json"
    _check_hash(manifest, ARM_A_SHA256)
    split = json.loads(manifest.read_bytes())
    shards = sorted((root / "dev").glob("*.pt"))
    _check_shards(shards, split["dev_sha256"], "development")
    arrays = {Path(k).name: s for k, s in split["inputs_sha256"].items() if Path(k).parent == SPECTRA}
    _check_shards(sorted(SPECTRA.glob("*.npy")), arrays, "acquisition")
    bags, meta = panel.load_bags_and_meta(shards)
    panel.validate_panel_bags(bags, meta, k_cap=128)
    if len(bags) != 2951 or len({b.owner_id for b in bags}) != len(bags):
        raise ValueError("Development roster changed")
    spectra = panel.load_packed_spectra(SPECTRA)
    order = sorted(
        (hashlib.sha256(f"peak-response-v1/{b.owner_id}".encode()).digest(), i)
        for i, b in enumerate(bags)
        if _eligible(b, spectra, cfg)
    )
    if len(order) < N:
        raise ValueError("Insufficient affected development questions")
    roster = hashlib.sha256()
    batches, grading = [], []
    for _, i in order[:N]:
        b, m = bags[i], meta[i]
        if not b.bag_formula or not b.owner_id or b.fold_id != 0:
            raise ValueError("Missing formula or nondevelopment acquisition")
        offer = reciprocal_swap.Offers.blind(b, m["metric_keys"], m["formulas"])
        roster.update(json.dumps([b.owner_id, list(map(int, b.scan_ids)), offer.keys]).encode())
        batches.append([offer.bag])
        grading.append((b.bag_formula, offer.keys, np.asarray(m["is_true"], bool)))
    return (
        spectra,
        batches,
        grading,
        dict(eligible=len(order), ungraded=len(bags) - N, roster_sha256=roster.hexdigest()),
    )


def _native(model, bags, ms, spectra, host=None):
    captured = []
    handle = model.pairformer.register_forward_pre_hook(
        lambda _m, _a, kw: captured.append(kw), with_kwargs=True
    )
    try:
        out = model(bags, ms, spectra, prepacked_all=host)
    finally:
        handle.remove()
    (kwargs,) = captured
    return out, kwargs


def _issue(model, bags, ms, spectra, host, remaining):
    """Retain both absence selections before Forward tensors leave scope.

    The live selector first chooses a prefix in priority order and then reorders
    it for scoring. Selecting a prefix of the scored columns is incorrect.
    Replay only the sparse selection, never the physical model.
    """
    discovered = []
    discover = model._discover_all_bags_absent

    def collect(*args, **kwargs):
        (full,) = discover(*args, **kwargs)
        if remaining >= full["n_abs"]:
            reduced = full
        elif not remaining:
            reduced = model._empty_abs_info()
        else:
            cfg = replace(model.joint_cfg, max_absent_peaks=remaining)
            with patch.object(model, "joint_cfg", cfg):
                (reduced,) = discover(*args, **kwargs)
            if reduced["n_abs"] != remaining:
                raise ValueError("Incomplete priority prefix")
        discovered.append((full, reduced))
        return [full]

    with patch.object(model, "_discover_all_bags_absent", collect):
        out, kwargs = _native(model, bags, ms, spectra, host)
    ((full, reduced),) = discovered
    return out, kwargs, full, reduced


def _indices(full, subset, axis):
    def keys(info):
        if axis == "abs":
            # FP32 mass is the native bin center, unique within a scan.
            return list(zip(info["abs_scan_idx"], info["abs_mz"], strict=True))
        return list(zip(info["obs_scan_idx"], info["obs_local_pk"], strict=True))

    table = {key: i for i, key in enumerate(keys(full))}
    wanted = keys(subset)
    if (
        len(table) != full["n_" + axis]
        or len(set(wanted)) != subset["n_" + axis]
        or not table.keys() >= set(wanted)
    ):
        raise ValueError("Non-nested or ambiguous scan coordinates")
    return np.asarray([table[k] for k in wanted], dtype=np.int64)


def _slice(kwargs, inputs, absent, obs_columns, abs_columns, cfg, pc):
    """Rebuild all normalized metadata and query-dependent template flags."""
    if kwargs.get("cleavage") is not None:
        raise ValueError("This experiment requires the original physical grid")
    dev = kwargs["cand_valid"].device
    index = torch.from_numpy(np.concatenate((obs_columns, abs_columns))).to(dev)
    static = static_batch.judge_inputs(
        inputs, [absent], kwargs["cand_valid"].shape[1], len(index), cfg, pc, dev
    )
    static.pop("extra_phys", None)  # Already included in the unchanged candidate vector.
    args = {**kwargs, **static}
    for key in EDGES:
        if kwargs[key] is not None:
            args[key] = kwargs[key].index_select(2, index)
    return args


def _heads(pf, out, kw):
    cleared = pf.forward_stream_b_from_oof(
        out["ll_phys"],
        kw["ctx_feat"],
        kw["cand_valid"],
        kw["same_formula"],
        out["bag_unexp_summary"],
        kw["precursor_survival"],
        clear_priors=True,
    )
    return torch.stack((out["ll_total"][0], out["ll_phys"][0], cleared["ll_total"][0])).float()


def _verify(model, bags, ms, spectra, kwargs, cfg):
    # Independent descriptor preparation, host pack, selection and physical pass.
    pc = replace(model.pairformer.cfg, max_obs_peaks=cfg.max_obs_peaks, max_absent_peaks=cfg.max_absent_peaks)
    with patch.object(model, "joint_cfg", cfg), patch.object(model.pairformer, "cfg", pc):
        native, ref = _native(model, bags, ms, spectra)
        if ref.keys() != kwargs.keys():
            raise ValueError("Incomplete captured fields")
        for k, x in ref.items():
            y = kwargs[k]
            if not torch.is_tensor(x):
                if y != x:
                    raise ValueError(f"Non-tensor changed: {k}")
                continue
            dynamic = k in (*EDGES, "ll_fwd", "cand_phys_feat") and x.is_floating_point()
            torch.testing.assert_close(
                y,
                x,
                atol=5e-5 if dynamic else 0.0,
                rtol=1e-5 if dynamic else 0.0,
                msg=lambda text, k=k: f"{k}: {text}",
            )
        return _heads(model.pairformer, native, ref)


@torch.no_grad()
def score(model, bags, ms, spectra, host, *, check=False):
    """Score the four treatments on one owner with the expanded config active."""
    full = model.joint_cfg
    pf = model.pairformer
    pc = pf.cfg
    (bag,) = bags
    if (
        model.training
        or bag.target != -1
        or bag.owner_id
        or bag.bag_formula
        or bag.fold_id != -1
        or bag.cand_ik14 is not None
        or len(bag.cand_mc_rows) > full.k_total
        or full.measured_first
    ):
        raise ValueError("Require one blinded untruncated question in eval mode")
    base = replace(full, max_obs_peaks=full.max_obs_peaks - full.max_absent_peaks)
    (large,) = host.obs_infos
    n = large["n_obs"]
    if n <= base.max_obs_peaks:
        raise ValueError("Unaffected question entered the diagnostic")
    remaining = full.max_obs_peaks - n
    first = replace(base, measured_first=True)
    reduced = replace(base, max_absent_peaks=remaining)
    small = async_pack.prepare_joint_inputs(bags, spectra, base, pc, training=False)
    out, kw, a_full, a_low = _issue(model, bags, ms, spectra, host, remaining)
    all_obs = np.arange(n)
    old_obs = _indices(large, small.obs_infos[0], "obs")
    all_abs = n + np.arange(a_full["n_abs"])
    less_abs = n + _indices(a_full, a_low, "abs")
    values = {"expanded": _heads(pf, out, kw)}
    direct = {}
    for name, cfg, inputs, absent, obs_idx, abs_idx in (
        ("fixed", base, small, a_full, old_obs, all_abs),
        ("drop", reduced, small, a_low, old_obs, less_abs),
        ("first", first, host, a_low, all_obs, less_abs),
    ):
        args = _slice(kw, inputs, absent, obs_idx, abs_idx, cfg, pc)
        values[name] = _heads(pf, pf(**args), args)
        if check:
            direct[name] = _verify(model, bags, ms, spectra, args, cfg)
    extra = np.ones(n, bool)
    extra[old_obs] = False
    changes = 0
    if host.tmpl_packed[0] is not None:
        changes = int(
            np.count_nonzero(host.tmpl_packed[0]["tmpl_peak_feat"] != small.tmpl_packed[0]["tmpl_peak_feat"])
        )
    counts = dict(
        added=int(extra.sum()),
        added_weight=float(large["obs_w_safe"][extra].sum()),
        removed=len(all_abs) - len(less_abs),
        absent=len(all_abs),
        saturated=int(remaining == 0),
        prefix_wrong=int(not np.array_equal(less_abs, all_abs[: len(less_abs)])),
        template_flag_changes=changes,
    )
    array = torch.stack([*values.values(), *direct.values()]).cpu().numpy()
    if array.shape[1:] != (3, len(bag.cand_mc_rows)) or not np.isfinite(array).all():
        raise ValueError("Missing, nonfinite or truncated scores")
    return dict(zip(values, array[:4], strict=True)), dict(zip(direct, array[4:], strict=True)), counts


def measure():
    verify_code()
    ckpt = source.LIVE / "last.pt"
    _check_hash(source.LIVE / "summary.json", source.SUMMARY_SHA)
    source._validate_summary(json.loads((source.LIVE / "summary.json").read_bytes()))
    _check_hash(ckpt, source.CHECKPOINT_SHA)
    model, info, _ = panel.load_joint_checkpoint(ckpt, device=torch.device("cuda"))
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
        raise ValueError("Expected failed 35964 EMA and historical configuration")
    spectra, batches, grading, support = prepare(jc)
    if support["eligible"] != 848 or support["roster_sha256"] != (
        "e6c53286378a329141c3c4ba4903e9a348022d3e39e1a00326fad372457ec058"
    ):
        raise ValueError("Affected development roster differs from the preflight")
    model.joint_cfg = replace(jc, max_obs_peaks=128)
    model.pairformer.cfg = replace(pc, max_obs_peaks=128)
    ms = molstore.Heavy3CutMolStore(molstore.mol_cache(), persistent=True)
    results, verified = [], set()
    start = time.monotonic()
    with (
        async_pack.AsyncJointBatchPrefetcher(
            batches,
            ms,
            spectra,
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
            if bags[0] is not expected[0]:
                raise ValueError("Changed development order")
            group = host.obs_infos[0]["n_obs"] == 128
            results.append(score(model, bags, ms, spectra, host, check=group not in verified))
            verified.add(group)
            del host
    if len(results) != N:
        raise ValueError("Incomplete response")
    return dict(
        diagnostic_only=True,
        allow_promotion=False,
        checkpoint=info,
        checkpoint_sha256=source.CHECKPOINT_SHA,
        code=BASE,
        split_sha256=ARM_A_SHA256,
        support=support,
        pack_inference_s=time.monotonic() - start,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        **report.summarize(results, grading),
    )


if __name__ == "__main__":
    if not os.environ.get("MLQ_JOB_ID") or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Requires mlq and BF16 CUDA")
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    with Scope() as scope:
        summary = measure()
    summary.update(scope=scope.report(), usage=process())
    payload = json.dumps(summary, indent=2, allow_nan=False)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("x") as f:
        f.write(payload + "\n")
    print(payload)
