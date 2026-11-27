"""Stage diagnostic v7/v4 weights and profile a signed native v7 FP16 replay."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import torch

from casmi import receipt

HEAD = "runs/isoformer/e2e-v7-omni-v4-rdrop50-scalar-qstrip/ema_fixed.pt"
BASE = "runs/omni/omni-np/v4-joint/ema_15528.pt"
WRITER = "data/tmp/writer_analog_20261124/runs/analog_v4_24k"
WRITER_SHA256 = "8a7799d66021d5e3be441355601ba3b09054487044c03091dfd4c867e6fa70a3"
NATIVE = Path("data/tmp/gemini_20261125")
RAG = Path("data/tmp/iso_rag_20261125")
KEYS = ["bag_id", "qid", "ik14"]


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def bound(path: Path, expected: dict) -> Path:
    if receipt.file_digest(path) != expected:
        raise ValueError(f"{path} differs from the original scoring receipt")
    return path


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stage(root: Path, out: Path) -> None:
    release = load_module(root / "kaggle/build_assets.py")
    source = read(root / NATIVE / "e2e_v7/w1.receipt.json")["inputs"]
    head = bound(root / HEAD, source["checkpoint"])
    base = bound(root / BASE, source["backbone"])
    writer = root / WRITER
    writer_digest = receipt.file_digest(writer / "best.pt")
    if writer_digest["sha256"] != WRITER_SHA256:
        raise ValueError("v4 writer differs from the audited endpoint")
    status = read(writer / "status.json")
    if status.get("step") != 24_000 or not status.get("done") or status.get("culled"):
        raise ValueError("v4 writer did not complete its registered training run")
    try:
        release.isoformer_binding(head, base, donor_width=25)
    except ValueError as error:
        blocker = str(error)
    else:
        raise ValueError("staging assumptions changed; audit the live adapter before releasing v7")

    state = torch.load(head, map_location="cpu", mmap=True, weights_only=False)
    cfg = state["model_config"]
    weights = out / "native-isoformer"
    release.snapshot(head, weights / "checkpoint.pt")
    release.snapshot(base, weights / "backbone.pt")
    bound(weights / "checkpoint.pt", source["checkpoint"])
    bound(weights / "backbone.pt", source["backbone"])
    slug = "casmi-local-diagnostic-v4-blind"
    writer_manifest = out / "kaggle" / slug / "casmi-writer.json"
    if not writer_manifest.exists():
        release.stage_writer(slug, writer, 1.0, 128, {"policy": "fused"}, data_root=out)
    bound(writer_manifest.parent / "run/best.pt", writer_digest)
    writer_doc = read(writer_manifest)
    if writer_doc["step"] != 24_000 or writer_doc["arguments"] != {"weight": 1.0, "top": 128, "policy": "fused"}:
        raise ValueError("the staged writer is not the expected diagnostic lane")
    receipt.write(out / "status.json", {
        "deployable": False,
        "isoformer_stock_builder_error": blocker,
        "native_weight_inputs": {k: source[k] for k in ("checkpoint", "backbone")},
        "isoformer_config": {k: cfg.get(k) for k in ("library_flash_analog", "library_topology",
                               "library_route_events", "mol_contrastive_fp", "fp_hidden", "p_max", "s_max")},
        "backbone_mode": state["train_config"]["unfreeze_backbone_mode"],
        "backbone_overlay_tensors": len(state["backbone_state"]),
        "writer": {"diagnostic_only": "empty analog context and legacy within-formula fusion",
                   "manifest": str(writer_manifest), "weights": writer_digest, "step": status["step"]},
    })



def verify_writer(root: Path, out: Path) -> None:
    import casmi
    from casmi.aligned.score import load

    path = out / "kaggle/casmi-local-diagnostic-v4-blind"
    source = Path(casmi.__file__).resolve()
    if not source.is_relative_to(path / "src"):
        raise ValueError("verify writer with the staged source first on PYTHONPATH")
    kernel = load_module(root / "kaggle/writer/casmi_w1_writer.py")
    kernel.verify(path)
    model, state = load(path / "run", torch.device("cpu"))
    if state["step"] != 24_000 or model.config.context != 4 or not model.config.context_v2:
        raise ValueError("staged writer is not the expected 24k, four-slot context-v2 model")
    receipt.write(out / "writer-verify.json", {"source": str(source), "step": state["step"],
                  "context_slots": model.config.context, "context_v2": model.config.context_v2})
    print("Writer payload and exact CPU checkpoint load passed", flush=True)

def sample(nominees: pl.DataFrame, bags: pl.DataFrame, count: int) -> list[int]:
    """Select half high-instance bags and half systematically across the remainder."""
    head = (nominees.filter("ok").group_by("bag_id").len()
            .join(bags.select("bag_id", "qid", "spectra"), on="bag_id", validate="1:1")
            .with_columns(instances=pl.col("len") * pl.col("spectra").list.len())
            .sort(["instances", "len", "qid"], descending=[True, True, False]))
    if count < 2 or count > head.height:
        raise ValueError("representative sample size must be between two and the primary bag count")
    n_wide = (count + 1) // 2
    tail = head["bag_id"].slice(n_wide)
    stride = np.linspace(0, len(tail) - 1, count - n_wide).round().astype(np.int64)
    return head["bag_id"].head(n_wide).to_list() + tail.gather(stride).to_list()


def compare(rows: pl.DataFrame, source: pl.DataFrame, signed: pl.DataFrame) -> dict:
    from casmi.metric import grouped_rr

    cols = ["score", "ll_weighted", "r_iso", "w_ll", "z_absent", "p_absent"]
    a = rows.join(signed.select(*KEYS, "is_true", "key", "ok"), on=KEYS, validate="1:1")
    a = a.join(source.select(*KEYS, *cols), on=KEYS, validate="1:1", suffix="_ref").sort("bag_id", "ik14")
    if a.height != rows.height or a.height != signed.height:
        raise ValueError("the replay, source and signed candidate keys differ")
    finite = a["score"].is_finite().fill_null(False)
    if not finite.equals(a["ok"]) or not finite.equals(a["score_ref"].is_finite().fill_null(False)):
        raise ValueError("finite score coverage differs from the signed evaluator")
    a_live = a.filter("ok")
    ds = {
        c: float(np.max(np.abs(a_live[c].to_numpy() - a_live[f"{c}_ref"].to_numpy())))
        for c in cols
    }
    if not all(np.isfinite(list(ds.values()))):
        raise ValueError("a live score channel differs in finite coverage")
    starts = np.flatnonzero(np.r_[True, a["bag_id"].to_numpy()[1:] != a["bag_id"].to_numpy()[:-1]])
    args = (starts, a["is_true"].to_numpy())
    arr = [np.nan_to_num(grouped_rr(*args, a[c].to_numpy(), a["key"].to_list())) for c in ("score", "score_ref")]
    tops = []
    for name in ("score", "score_ref"):
        unique = (a_live.sort(["bag_id", name, "ik14"], descending=[False, True, False])
                  .unique(["bag_id", "key"], keep="first", maintain_order=True))
        tops.append(unique.group_by("bag_id", maintain_order=True).agg(pl.col("key").head(25))["key"].to_list())
    diff = list(zip(*tops, strict=True))
    return {"rows": a.height, "finite_rows": a_live.height, "max_abs_vs_archived": ds,
            "top1_key_changes": sum(x[0] != y[0] for x, y in diff),
            "top25_order_changes": sum(x != y for x, y in diff),
            "top25_membership_changes": sum(set(x) != set(y) for x, y in diff),
            "mrr25_subset": [float(x.mean()) for x in arr]}


def review(root: Path, out: Path, panel: str, report: dict) -> dict:
    signed = root / NATIVE / "e2e_v7" / f"{panel}.parquet"
    archived = bound(signed, read(signed.with_suffix(".receipt.json"))["output"])
    result = out / f"{panel}-fp16.parquet"
    result_receipt = result.with_suffix(".receipt.json")
    replay = bound(result, read(result_receipt)["output"])
    labels_dir = root / f"data/tmp/iso_unified_20261124/eval/{panel}"
    manifest = read(labels_dir / "eval.json")["outputs"]["lists_s3.parquet"]
    labels = pl.read_parquet(bound(labels_dir / "lists_s3.parquet", manifest))
    chosen = labels.filter(pl.col("bag_id").is_in(report["bag_ids"]))
    return compare(pl.read_parquet(replay), pl.read_parquet(archived), chosen) | {
        "output": receipt.file_digest(replay), "native_receipt": receipt.file_digest(result_receipt)
    }


def proxy(root: Path, out: Path, panel: str, count: int, allocator_gib: float) -> None:
    from casmi.isoformer import eval as native
    from casmi.isoformer import model
    from casmi.isoformer.kaggle_serve import configure_fp16

    signed = root / NATIVE / "e2e_v7" / f"{panel}.parquet"
    spec = read(signed.with_suffix(".receipt.json"))
    inp = spec["inputs"]
    is_w1 = panel == "w1"
    bags = root / RAG / f"wide-donors/{panel}-input"
    table = root / "data/tmp/iso_unified_20261124/w1-packed" if is_w1 else bags / "read-table"
    lib = root / RAG / ("e2e-topology-w1-full/w1-r25" if is_w1 else f"e2e-topology-lanes/{panel}")
    fp = root / NATIVE / "fp_sidecars" / panel
    for path, key in [
        (out / "native-isoformer/checkpoint.pt", "checkpoint"), (out / "native-isoformer/backbone.pt", "backbone"),
        (bags / "bags.parquet", "bags"), (bags / "lists_s3.parquet", "candidates"),
        (lib / "manifest.json", "default/library"), (lib / "topology/manifest.json", "default/library_topology"),
        (fp / "manifest.json", "default/fp_sidecar"), (table / "build.json", "default/table"),
    ]:
        bound(path, inp[key])
    bound(signed, spec["output"])
    labels_dir = root / f"data/tmp/iso_unified_20261124/eval/{panel}"
    label_manifest = read(labels_dir / "eval.json")["outputs"]
    primary = pl.read_parquet(bound(labels_dir / "bags.parquet", label_manifest["bags.parquet"])).filter(variant="primary")
    labeled = pl.read_parquet(bound(labels_dir / "lists_s3.parquet", label_manifest["lists_s3.parquet"]))
    if is_w1:
        from scripts.iso_rag.donor_signal_audit import quarantine

        mask, _ = quarantine(root / RAG / "wide-donors", primary, label_manifest["bags.parquet"],
                             receipt.file_digest(labels_dir / "eval.json"))
        primary = primary.filter(~mask)
    selected = sample(labeled, primary, count)
    configure_fp16()
    report = {"device": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
              "allocator_gib": allocator_gib, "panel": panel, "bag_ids": selected,
              "scope": "archived whole bags; forced FP16, no FlexAttention; no live sidecar construction"}
    profile_path = out / f"{panel}-fp16-profile.json"
    target = out / f"{panel}-fp16.parquet"
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(1., allocator_gib * 2**30 / props.total_memory))
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    model._can_flex = lambda _: False
    model.IsoFormer.compile_hot_blocks = lambda _: None
    native.device_amp_dtype = lambda _: torch.float16

    started = perf_counter()
    try:
        native.score_bags(out / "native-isoformer/checkpoint.pt", bags, {"default": table}, target,
                          cands=128, ctx_k=32, max_units=1, hits=32, library_map={"default": lib},
                          fp_map={"default": fp}, bag_ids=selected, backbone_ckpt=out / "native-isoformer/backbone.pt",
                          backbone_sha256=inp["backbone"]["sha256"])
        report.update(review(root, out, panel, report))
        report["status"] = "scored"
    except (RuntimeError, ValueError, pl.exceptions.PolarsError) as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        report.update(wall_s=perf_counter() - started, allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                      reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
        receipt.write(profile_path, report)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True, help="main repository holding immutable inputs")
    ap.add_argument("--out", type=Path, required=True)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--panel", choices=("w1", "h1-k128"))
    mode.add_argument("--verify-writer", action="store_true")
    mode.add_argument("--review-proxy", choices=("w1", "h1-k128"))
    ap.add_argument("--bags", type=int, default=32)
    ap.add_argument("--allocator-gib", type=float, default=13.5)
    args = ap.parse_args()
    if args.verify_writer:
        verify_writer(args.root, args.out)
    elif args.review_proxy is not None:
        path = args.out / f"{args.review_proxy}-fp16-profile.json"
        current = read(path)
        if current["status"] != "scored":
            raise ValueError("cannot review a profile that did not complete")
        receipt.write(path, current | review(args.root, args.out, args.review_proxy, current))
    elif args.panel is not None:
        proxy(args.root, args.out, args.panel, args.bags, args.allocator_gib)
    else:
        stage(args.root, args.out)


if __name__ == "__main__":
    main()
