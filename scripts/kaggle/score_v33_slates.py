#!/usr/bin/env python3
"""Score a strict, unlabelled run_v33_serve.py --export-slates directory with panel numerics.

The export is bound to the Pass-1 checkpoint. Run it again for a different Forward model.
No catalogue, generation assets, answer key, or previous serving predictions are read.
Historical v8 slates are an optional, separate Rule-4 diagnostic invocation.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT / "src"), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from casmi.chem import metric_key  # noqa: E402
from casmi.e2s.kpack import PackedSpectra  # noqa: E402
from casmi.molstore import Heavy3CutMolStore, mol_cache  # noqa: E402
from casmi.v33.joint_forward_pairformer import ValidationPrefetch  # noqa: E402
from casmi.v33.rule4_trace import packed_inputs, trace_model  # noqa: E402
from casmi.v33.serve_pipeline import (  # noqa: E402
    empty_slate_digest,
    full_slate_inference,
    load_joint_v33_checkpoint,
    rank_joint_predictions_top_k,
    resolve_serve_amp_dtype,
    score_joint_bags_v33,
    semantic_slate_digest,
    slate_file_sha256,
)
from scripts.v33.eval_joint_v33_panel import (  # noqa: E402
    DEFAULT_V32_ROWS,
    bind_issued_keys,
    list_bag_shards,
    load_bags_and_meta,
    run_joint_inference,
)


def verify_export(root: Path, ckpt: Path, *, training_cache: dict[str, str] | None = None) -> dict[str, Any]:
    """Verify all files, including mutable store indices and data, before deserializing."""
    path = root / "receipt.json"
    receipt = json.loads(path.read_text())
    if receipt["version"] != 1 or receipt["assembly_only"] is not True:
        raise ValueError("Expected a stage-6 export")
    if receipt.get("training_cache") != training_cache:
        raise ValueError("Training cache binding differs or is ineligible for isolated replay")
    from casmi.v33.precursor_policy import check_physics

    policy = receipt["provenance"].get("policy", {})
    check_physics(policy.get("precursor_physics"), disabled=policy.get("disable_alt_hyps", False))
    if receipt.get("precursor_physics") != policy.get("precursor_physics"):
        raise ValueError("Precursor physics differs from exported policy")
    if receipt["provenance"]["checkpoint_sha256"] != slate_file_sha256(ckpt):
        raise ValueError("Checkpoint differs from the Forward used to seed Pass-2")
    files = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p != path}
    if not files or files != receipt["files"].keys():
        raise ValueError("Incomplete export or unexpected file")
    for name in files:
        if slate_file_sha256(root / name) != receipt["files"][name]:
            raise ValueError(f"Export file digest mismatch for {name}")
    if not receipt["roster"] or list(receipt["digests"]) != receipt["roster"]:
        raise ValueError("Invalid export roster")
    return receipt


def _check_shard(bags, metas, cache, spectra, receipt) -> None:
    drawings = pl.Series("smiles", [s for m in metas for s in m["smiles"]], dtype=pl.String)
    rows = dict(cache.found(drawings).iter_rows())
    for bag, m in zip(bags, metas, strict=True):
        if m.get("precursor_physics") != receipt.get("precursor_physics"):
            raise ValueError("Precursor physics differs between slate and receipt")
        if m.get("a1_context") != receipt.get("a1_context"):
            raise ValueError("A1 context differs between slate and receipt")
        if semantic_slate_digest(bag, m, spectra, rows) != receipt["digests"].get(m["query_id"]):
            raise ValueError(f"{m['query_id']}: semantic slate digest mismatch")


def _verified_empty_support(receipt: dict[str, Any], spectra: PackedSpectra) -> list[str]:
    """Only an explicitly attested catalogue miss may lack a scored bag."""
    if "catalogue_exclusions_sha256" not in receipt["provenance"]:
        if "empty_support" in receipt or "empty_scan_ids" in receipt:
            raise ValueError("Empty support requires catalogue replay")
        return []
    empty = receipt["empty_support"]
    scans = receipt["empty_scan_ids"]
    if empty != list(scans) or empty != [uid for uid in receipt["roster"] if uid in scans]:
        raise ValueError("Empty support differs from the capture roster")
    for uid, sids in scans.items():
        if not isinstance(sids, list) or any(type(i) is not int for i in sids):
            raise ValueError(f"{uid}: invalid empty support scan IDs")
        actual = empty_slate_digest(uid, np.asarray(sids, dtype=np.int64), spectra)
        if actual != receipt["digests"][uid]:
            raise ValueError(f"{uid}: empty support digest mismatch")
    return empty


def _offline_ranking(g: pl.DataFrame, meta: dict[str, Any]) -> dict[str, Any]:
    uid = meta["query_id"]
    if g["metric_key"].to_list() != list(meta["metric_keys"]) or g["smiles"].to_list() != list(
        meta["smiles"]
    ):
        raise ValueError(f"Eval metadata misalignment for {uid}")
    mks = g["issued_key"].to_list()
    if "issued_keys" in meta and mks != meta["issued_keys"]:
        raise ValueError(f"{uid}: issued keys differ from captured drawings")
    lt, lp = g["ll_total"].to_numpy(), g["ll_phys"].to_numpy()
    if not (np.isfinite(lt).all() and np.isfinite(lp).all()):
        raise ValueError(f"Non-finite reference scores for {uid}")
    # Independent tie-break and key deduplication, without invoking the serving ranker.
    order = sorted(range(len(mks)), key=lambda i: (-float(lt[i]), -float(lp[i]), mks[i]))
    top = list(dict.fromkeys(mks[i] for i in order))[:25]
    return {"eval_top25": top, "eval_all_mks": sorted(set(mks)), "eval_slots": mks}


def _same_slate_check(g: pl.DataFrame, out: dict[str, np.ndarray], ref: dict[str, Any]) -> None:
    candidates = g.select("smiles", pl.col("issued_key").alias("metric_key")).to_dicts()
    by_drawing = dict(g.select("smiles", "issued_key").iter_rows())

    def issued(s):
        return by_drawing.get(s) or metric_key(s)

    top = rank_joint_predictions_top_k(candidates, out["ll_total"], out["ll_phys"], top_k=25, mk_fn=issued)
    serve = [issued(s) for s in top]
    offline = ref["eval_top25"]
    diff = np.abs(out["ll_total"] - g["ll_total"].to_numpy())
    if not np.isfinite(diff).all():
        raise ValueError("Non-finite serving scores")
    ref.update(
        serve_top25=serve,
        same_slate_ov25=len(set(offline) & set(serve)) / 25.0,
        same_slate_top1=float(bool(offline and serve and offline[0] == serve[0])),
        same_slate_max_abs_diff=float(diff.max()),
    )


def score_shard(
    model, bags, metas, ms, spectra, key_rows, *, check_serving: bool, amp_dtype, audit_stages: bool = False,
):
    """Use the panel reference scorer with full slates. Never pass targets into either model."""
    if any(b.target != -1 or np.any(m["is_true"]) for b, m in zip(bags, metas, strict=True)):
        raise ValueError("Replay scoring requires unlabelled bags")
    uids = [m["query_id"] for m in metas]
    panel_trace, serving_trace = {}, {}
    with (
        full_slate_inference(model, bags, fast_eval_kernels=False),
        trace_model(model, bags, uids, panel_trace if audit_stages else None),
    ):
        df = run_joint_inference(
            model,
            bags,
            metas,
            ms,
            spectra,
            batch_size=1,
            prefetch=ValidationPrefetch() if audit_stages else None,
            use_bf16=resolve_serve_amp_dtype("auto", model._device()) == torch.bfloat16,
        )
    df = bind_issued_keys(df, key_rows).drop("is_true")
    checks = {}
    groups = df.partition_by("qid", maintain_order=True)
    for b, m, g in zip(bags, metas, groups, strict=True):
        ref = _offline_ranking(g, m)
        if check_serving:
            uid = m["query_id"]
            if audit_stages:
                ref["packed"] = packed_inputs(b, spectra, ref["eval_slots"])
                ref["panel_trace"] = panel_trace[uid]
            checks[uid] = ref
    if check_serving:
        with (
            full_slate_inference(model, bags),
            trace_model(model, bags, uids, serving_trace if audit_stages else None),
        ):
            outs, stats = score_joint_bags_v33(
                model,
                bags,
                ms,
                spectra,
                batch_size=1,
                amp_dtype=amp_dtype,
                strict_no_failsafe=True,
            )
        if stats["n_fp32_fallbacks"]:
            raise ValueError("Unexpected fallback in same-slate scorer")
        for m, g, out in zip(metas, groups, outs, strict=True):
            if out is None:
                raise ValueError("Missing same-slate predictions")
            ref = checks[m["query_id"]]
            if audit_stages:
                ref["serve_trace"] = serving_trace[m["query_id"]]
            _same_slate_check(g, out, ref)
    return df, checks


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--export-dir", type=Path)
    source.add_argument("--historical-bags", type=Path)
    p.add_argument("--historical-keys", type=Path)
    p.add_argument("--historical-uids", nargs="+")
    p.add_argument("--joint-ckpt", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--amp-dtype", default="auto", choices=("auto", "none", "fp32", "fp16", "bf16"))
    p.add_argument("--check-serving", action="store_true", help="Also score in serve mode and compare top 25")
    args = p.parse_args(argv)
    if args.export_dir:
        if args.historical_keys or args.historical_uids:
            p.error("Historical inputs are forbidden for a production export")
        root = args.export_dir
        receipt = verify_export(root, args.joint_ckpt)
        roster = receipt["roster"]
        key_path = root / "issued_keys.parquet"
        cache = mol_cache(root / "molstore")
    else:
        if not args.historical_uids:
            p.error("--historical-bags requires --historical-uids")
        root = args.historical_bags
        receipt = None
        roster = args.historical_uids
        key_path = args.historical_keys or DEFAULT_V32_ROWS
        cache = mol_cache()
    requested = set(roster)
    if len(requested) != len(roster):
        raise ValueError("Duplicate query in replay roster")
    dev = torch.device(args.device)
    amp_dtype = resolve_serve_amp_dtype(args.amp_dtype, dev)
    model, _, _ = load_joint_v33_checkpoint(args.joint_ckpt, device=dev, fast_eval_kernels=True)
    # Historical diagnostics deliberately replay archived proposals. They have
    # no producer receipt and are never substituted for the current policy.
    if receipt and model.joint_cfg.precursor_physics and model.joint_cfg.precursor_physics != receipt.get("precursor_physics"):
        raise ValueError("Precursor physics differs between scoring inputs and checkpoint")
    if model.joint_cfg.a1_context != (receipt or {}).get("a1_context"):
        raise ValueError("A1 context differs between scoring inputs and checkpoint")
    ms = Heavy3CutMolStore(cache)
    spectra = PackedSpectra.load(root / "spectra")
    empty = _verified_empty_support(receipt, spectra) if receipt is not None else []
    requested.difference_update(empty)
    if empty and pl.scan_parquet(key_path).filter(pl.col("uid").is_in(empty)).select(pl.len()).collect().item():
        raise ValueError("Unexpected issued drawings for empty support")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    seen: dict[str, None] = {}
    checks = {}
    for i, shard in enumerate(list_bag_shards([root])):
        bags, metas = load_bags_and_meta([shard])
        if receipt is not None:
            _check_shard(bags, metas, cache, spectra, receipt)
        else:
            # The legacy archive includes targets. Erase them before any historical inference.
            keep = [j for j, m in enumerate(metas) if m["query_id"] in requested]
            bags = [replace(bags[j], target=-1, bag_formula="") for j in keep]
            metas = [dict(metas[j], is_true=np.zeros_like(metas[j]["is_true"])) for j in keep]
            if any(m.get("precursor_physics") is not None for m in metas):
                raise ValueError("Versioned precursor physics requires a signed slate export")
        if not bags:
            continue
        uids = [m["query_id"] for m in metas]
        if seen.keys() & set(uids) or not set(uids) <= requested:
            raise ValueError("Duplicate or unexpected query")
        seen.update(dict.fromkeys(uids))
        keys = (
            pl.scan_parquet(key_path)
            .select("uid", "metric_key", "smiles", "mk")
            .filter(pl.col("uid").is_in(uids))
            .collect()
        )
        if receipt is not None and keys.height != sum(len(b.cand_mc_rows) for b in bags):
            raise ValueError("Unexpected number of issued drawings")
        df, same = score_shard(
            model,
            bags,
            metas,
            ms,
            spectra,
            keys,
            check_serving=args.check_serving,
            audit_stages=args.check_serving and (receipt is None or "trace" in receipt),
            amp_dtype=amp_dtype,
        )
        df.write_parquet(args.output_dir / f"scores_{i:05d}.parquet")
        checks.update(same)
        del bags, metas, df
    if seen.keys() != requested or (receipt is not None and list(seen) != [u for u in roster if u in requested]):
        raise ValueError("Missing or reordered query")
    summary = {
        "roster": roster,
        "input_precursor_physics": (receipt or {}).get("precursor_physics"),
        "trained_precursor_physics": model.joint_cfg.precursor_physics,
        "empty_support": empty,
        "checks": checks,
        "receipt_sha256": slate_file_sha256(root / "receipt.json") if receipt is not None else None,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
