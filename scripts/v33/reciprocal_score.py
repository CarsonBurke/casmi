"""Diagnostic-only score of the failed 35964 EMA on the 35 fixed development pairs.

Launch by path from main using the pinned import paths in the reciprocal-score
record. No checkpoint, cohort, inference mode or output path selection.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from casmi import molstore
from casmi.forward import physics_v5
from casmi.usage import Scope, process
from casmi.v33 import async_pack
from scripts.v33 import reciprocal_swap as reciprocal
from scripts.v33 import swap_decomposition as swap
from scripts.v33.verify_blind_split import ARM_A_SHA256, SPECTRA, _check_hash, _check_shards

LIVE = Path("runs/v33_joint_e2e/arm_a_20261211_live")
CHECKPOINT_SHA = "4d352760016f012ca9f4843b40c2d65389e59e08b5c2bfce4fe24c0ce4699c0c"
SUMMARY_SHA = "65145faa58489a98f76e7733d71253c9740797a42e99e60c5811bb100b610592"
OUTPUT = Path("data/tmp/v33_reciprocal_score_20261211/report.json")
TEMPLATES = ("tmpl_peak_feat", "tmpl_sketch", "tmpl_mz", "tmpl_dpmz", "tmpl_pmz", "tmpl_valid", "cand_sketch")


def _validate_summary(summary):
    last = summary["history"][-1]
    if (
        summary["blind_split_sha256"] != ARM_A_SHA256
        or last["epoch"] != 5
        or last["steps"] != 3350
        or last["gates_passed"] is not False
        or len(last["failed_gates"]) != 3
    ):
        raise ValueError("Expected the failed diagnostic arm")


def _prepare():
    from scripts.v33 import eval_joint_v33_panel as panel

    for module, digest in (
        (reciprocal, "9bc1bbf1b26c41f9ab6d315bc4d74d81d42bd73f0531c8788dec89ae701e1654"),
        (swap, "501ceac75a287b7f32e57dde6db6cbfcab7dc1394f1cbfbc5c0bfcb095d1418a"),
        (swap.joint, "b2fa504511ecdb0b7b457c413f582502d8629de014ed3b79bbb1fcb5c0a71991"),
        (swap.pair, "9f27863324c0868995b16f2e6b88cc100aa99b430a2099bed61742fd856f2023"),
        (panel, "ca85bf21e36873ba98e12e4e21add1066658fe5c39b47379f04c2a3a15123d9c"),
        (async_pack, "c28961963a3bece6b00efe5b2d8ecefb250306f8dfcbf9fb5dbb5f3fda8f2653"),
        (molstore, "e986e22dd892817f65487b9e83a8883b91b48c7045da14708fba691dbae38cd7"),
        (physics_v5, "5084292e9bc330cdc3433d5620a8108d8d176de78670fb47d7e1ecad1dd8a610"),
    ):
        _check_hash(Path(module.__file__), digest)
    _check_hash(LIVE / "summary.json", SUMMARY_SHA)
    _validate_summary(json.loads((LIVE / "summary.json").read_bytes()))
    _check_hash(LIVE / "last.pt", CHECKPOINT_SHA)

    root = Path("data/tmp/v33_blind_20261211")
    path = root / "manifest.json"
    _check_hash(path, ARM_A_SHA256)
    manifest = json.loads(path.read_bytes())
    shards = sorted((root / "dev").glob("*.pt"))
    _check_shards(shards, manifest["dev_sha256"], "development")
    source = {Path(k).name: v for k, v in manifest["inputs_sha256"].items() if Path(k).parent == SPECTRA}
    _check_shards(sorted(SPECTRA.glob("*.npy")), source, "acquisition")
    bags, meta = panel.load_bags_and_meta(shards)
    panel.validate_panel_bags(bags, meta, k_cap=128)

    # The collector only receives blinded, aligned inputs. Resolve labels for
    # grading afterwards. Reuse the exact same disjoint matching as 36476.
    batches = []

    def collect(views):
        batches.append(views[:2])
        return reciprocal.controls(views)

    support = reciprocal.audit(bags, meta, collect)
    counts = support["counts"]
    if (
        len(bags) != 2951
        or len(batches) != 35
        or support["formulas"] != 35
        or counts["both_directed"] != 248
        or counts["aligned_distinct"] != 46
        or counts["both_answers_always_catalogue"] != 34
        or counts["both_have_templates"] != 35
    ):
        raise ValueError("Development support changed")
    return batches, _grade_positions(bags, meta, batches), support


def _grade_positions(bags, meta, batches):
    # Use the metric key even if a structure ID occurs more than once.
    by_scans = {tuple(b.scan_ids): (b, m) for b, m in zip(bags, meta, strict=True)}
    if len(by_scans) != len(bags):
        raise ValueError("Ambiguous acquisition")
    labels = []
    for batch in batches:
        origins = [by_scans[tuple(b.scan_ids)] for b in batch]
        keys, expected = reciprocal.common(
            *(reciprocal.Offers.blind(b, m["metric_keys"], m["formulas"]) for b, m in origins)
        )
        if any(b.target < 0 for b, _ in origins) or not np.array_equal(
            batch[0].cand_mc_rows, expected[0].cand_mc_rows
        ):
            raise ValueError("Ambiguous or missing answer")
        labels.append(tuple(keys.index(m["metric_keys"][b.target]) for b, m in origins))
    return labels


def _intervention(kwargs, *, templates, extras):
    changed = kwargs.copy()
    if not templates:
        changed.update(dict.fromkeys(TEMPLATES))
    if not extras:
        live = kwargs["cand_phys_feat"].clone()
        live[..., 4:] = 0
        changed["cand_phys_feat"] = live
    return changed


def _crossed_total(pf, out, kwargs):
    # Both slates use identical graph rows. Only the five live route
    # columns move. Mass, isotope, templates and all other inputs stay put.
    x = kwargs["ctx_feat"]
    crossed = x.clone()
    crossed[..., swap.LIVE_CTX] = x.flip(0)[..., swap.LIVE_CTX]
    return pf.forward_stream_b_from_oof(
        out["ll_phys"],
        crossed,
        kwargs["cand_valid"],
        kwargs["same_formula"],
        out["bag_unexp_summary"],
        kwargs["precursor_survival"],
        clear_priors=True,
    )["ll_total"]


def score_pair(model, bags, ms, spectra, host):
    """One Forward, four physical comparisons and four cheap crossed Stream B rescoring calls."""
    pf = model.pairformer
    if model.training or pf.cfg.context_mode != "dual_stream" or len(bags) != 2:
        raise ValueError("Expected a paired, dual-stream evaluation")
    x, y = bags
    if (
        any(b.target != -1 or b.owner_id or b.bag_formula or b.fold_id != -1 for b in bags)
        or not np.array_equal(x.cand_mc_rows, y.cand_mc_rows)
        or not np.array_equal(x.formula_ids, y.formula_ids)
        or len(x.cand_mc_rows) > model.joint_cfg.k_total
    ):
        raise ValueError("Expected blinded and aligned, untruncated graphs")
    captured = []

    def capture(module, args, kwargs):
        captured.append(kwargs)

    handle = pf.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        native = model(bags, ms, spectra, clear_priors=True, prepacked_all=host)
    finally:
        handle.remove()
    (inputs,) = captured
    if inputs["tmpl_peak_feat"] is None or inputs["cand_phys_feat"].shape[-1] < 6:
        raise ValueError("Missing templates or inherited physical features")

    def rows(normal, crossed):
        # Native A, native B, acquisition B with A's route, A with B's route.
        return torch.cat((normal, crossed.flip(0)))

    fwd = native["ll_fwd"]
    scores = {"forward": rows(fwd, fwd)}
    for suffix, templates, extras in (
        ("", True, True),
        ("_no_templates", False, True),
        ("_no_extras", True, False),
        ("_neither", False, False),
    ):
        out = native if not suffix else pf(**_intervention(inputs, templates=templates, extras=extras))
        scores["physical" + suffix] = rows(out["ll_phys"], out["ll_phys"])
        scores["cleared" + suffix] = rows(out["ll_total"], _crossed_total(pf, out, inputs))
    arrays = torch.stack(list(scores.values())).float().cpu().numpy()
    return dict(zip(scores, arrays, strict=True))


def summarize(values):
    """Pointwise paired bootstrap over exactly one pair per formula."""
    n = len(values)
    draws = np.random.default_rng(swap.SEED).integers(n, size=(4096, n))
    means = {}
    for head, metrics in values[0].items():
        means[head] = {k: float(np.mean([v[head][k] for v in values])) for k in metrics}
    intervals = {}
    for name in ("physical", "cleared"):
        for field in ("correct_reversal", "exchange", "original_auc", "swapped_auc"):
            score = np.array([v[name][field] for v in values])
            for control in (None, "forward", name + "_no_templates", name + "_no_extras", name + "_neither"):
                delta = score if control is None else score - [v[control][field] for v in values]
                label = name if control is None else f"{name}_minus_{control}"
                intervals.setdefault(label, {})[field] = np.quantile(
                    delta[draws].mean(1), [0.025, 0.975]
                ).tolist()
    return {"pairs": n, "means": means, "paired_ci95": intervals}


def measure():
    batches, labels, support = _prepare()
    from scripts.v33.eval_joint_v33_panel import load_joint_checkpoint, load_packed_spectra

    device = torch.device("cuda")
    model, checkpoint, _ = load_joint_checkpoint(LIVE / "last.pt", device=device, prefer_ema=True)
    if (
        not checkpoint["used_ema"]
        or checkpoint["epoch"] != 5
        or checkpoint["step"] != 3350
        or checkpoint["effective_k_total"] != 128
        or tuple(model.pairformer.cfg.prior_clear_col_indices) != tuple(range(1, 12))
    ):
        raise ValueError("Wrong EMA, physical budget or clearing policy")
    ms = molstore.Heavy3CutMolStore(molstore.mol_cache(), persistent=True)
    spectra = load_packed_spectra(SPECTRA)
    values = []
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
        for (bags, host), expected, (a, b) in zip(stream, batches, labels, strict=True):
            if any(i is not j for i, j in zip(bags, expected, strict=True)):
                raise ValueError("Acquisition order changed")
            scores = score_pair(model, bags, ms, spectra, host)
            values.append({k: reciprocal.contrast(s, bags[0].formula_ids, a, b) for k, s in scores.items()})
            del host
    return {
        "allow_promotion": False,
        "diagnostic_only": True,
        "ema": checkpoint,
        "checkpoint_sha256": CHECKPOINT_SHA,
        "split_sha256": ARM_A_SHA256,
        "code": "15e36b13bcce0710fa1ec987f850db040262100b",
        "support_and_controls": support,
        "learned": summarize(values),
        "packing_and_inference_s": time.monotonic() - start,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }


if __name__ == "__main__":
    with Scope() as scope:
        report = measure()
    report.update(scope=scope.report(), usage=process())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(report, indent=2, allow_nan=False)
    OUTPUT.write_text(encoded + "\n")
    print(encoded)
