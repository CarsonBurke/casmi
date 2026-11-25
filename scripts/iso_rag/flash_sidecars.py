"""Add guarded Flash-Entropy and literal candidate-own-key fields to native V4 packs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import receipt, usage
from casmi.disk import clone
from scripts.iso_rag import v4_preflight as native
from scripts.iso_rag.c1_census import ANALOG
from scripts.iso_rag.flash_fields import flash_fields
from scripts.iso_rag.stage_clean_z import SHARDS

PREFLIGHT = Path("tmp/iso_rag_20261125/v4-preflight")
W1_COVERAGE = ANALOG.parent.parent / "eval/w1/eval-pack.json"


def _pair(root: Path, stem: str) -> tuple[Path, Path]:
    return root / f"{stem}-input/input.json", root / f"{stem}-sidecar"


def views(data: Path) -> dict[str, tuple[Path, Path]]:
    """Reuse aligned controls and copy-qualified R25 packs for every panel."""
    wide, old, guarded = (data / path for path in (native.WIDE, native.ORIGINAL, PREFLIGHT))
    result = {
        "fit-r4": (old / "fit-input/input.json", guarded / "fit-r4"),
        "fit-r25": (wide / "fit-input/input.json", guarded / "fit-r25"),
        "held-r4": (old / "held-library-input/input.json", old / "held-sidecar"),
        "held-r25": (wide / "held-input/input.json", guarded / "held-r25"),
        "w1-r4": _pair(old, "eval-w1"),
        "w1-r25": _pair(wide, "w1"),
        "h1-k128-r4": (wide / "h1-k128-r4-control.json", wide / "h1-k128-r4-control"),
        "h1-k128-r25": _pair(wide, "h1-k128"),
        "np500-k128-r4": _pair(old, "eval-np500-k128"),
        "np500-k128-r25": _pair(wide, "np500-k128"),
    }
    for name in SHARDS:
        result[f"{name}-r4"] = (old / "clean-z-stage" / name / "input.json", old / "clean-z-sidecars" / name)
        result[f"{name}-r25"] = (wide / "clean-z-input" / name / "input.json", wide / "clean-z-sidecars" / name)
    return result


def augment(spec: Path, source: Path, out: Path, *, w1_coverage: Path | None = None) -> dict:
    """Extend the manifest without rebuilding or editing the original physical features."""
    parent = source / "manifest.json"
    manifest = native.read(parent)
    identity = receipt.file_digest(parent)
    flash, same, inputs = flash_fields(spec, source, w1_coverage=w1_coverage)
    width = manifest["width"]
    peak_width = manifest.get("peak_width", width)
    clone(source, out)
    for name, values in (("flash_entropy.npy", flash), ("same_metric_key.npy", same)):
        path = out / name
        np.save(path, values, allow_pickle=False)
        manifest["outputs"][name] = receipt.file_digest(path)
    new = out / "manifest.json"
    receipt.write(new, manifest | {
        "format": "iso-rag-sidecar-v3", "peak_width": peak_width,
        "flash_projection": {"original_sidecar": identity, **inputs},
    })
    features = native.open_sidecar(spec, out, flash_analog=True)
    peak_present = np.zeros((len(features.bag_ids), peak_width), dtype=bool)
    np.logical_or.at(peak_present, np.searchsorted(features.bag_ids, features.peak_keys[:, 0]), features.peak_valid)
    present = features.donor_present.copy() if features.donor_present is not None else peak_present
    present[:, :peak_width] = peak_present
    represented = flash > 0
    return {
        "width": width, "peak_width": peak_width, "manifest": receipt.file_digest(new),
        "input_spec": str(spec),
        "bags": len(features.bag_ids), "candidates": len(features.candidate_keys),
        "matched_flash_slots": int((represented & present).sum()),
        "measured_slots": int(present.sum()),
        "flash_prefix_slots": int((represented & present)[:, :peak_width].sum()),
        "literal_equal_candidate_pairs": int(same.sum()),
        "unauthorized_literal_equal_pairs": int((same & ~features.same_key).sum()),
    }


def check_prefix(out: Path, view_names) -> None:
    for name in view_names:
        if not name.endswith("-r4"):
            continue
        wide = name.removesuffix("-r4") + "-r25"
        for field in ("bag_ids.npy", "candidate_keys.npy", "flash_entropy.npy", "same_metric_key.npy"):
            narrow = np.load(out / name / field, mmap_mode="r", allow_pickle=False)
            expanded = np.load(out / wide / field, mmap_mode="r", allow_pickle=False)
            if field in ("flash_entropy.npy", "same_metric_key.npy"):
                expanded = expanded[:, :4]
            if not np.array_equal(narrow, expanded):
                raise ValueError(f"{name}: wide sidecars changed the aligned {field} prefix")


def prepare(data: Path, out: Path) -> dict:
    blocked = data / PREFLIGHT / "blocked-fit-bags.parquet"
    clone(blocked, out / blocked.name)
    results = {
        name: augment(spec, source, out / name, w1_coverage=(data / W1_COVERAGE if name.startswith("w1-") else None))
        for name, (spec, source) in views(data).items()
    }
    check_prefix(out, results)
    fit = native.fit_probe(data, out, flash_analog=True)
    return {
        "sidecars": results, "four_donor_prefix_equal": True,
        "native_fit": fit,
        "fit_exclusions": receipt.file_digest(blocked),
        "v4_embargo_projection": receipt.file_digest(data / PREFLIGHT / "preflight.json"),
        "w1_query_flags": receipt.file_digest(data / native.WIDE / "fit-impact/w1-query-flags.parquet"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data, out = args.data.resolve(), args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".v4-flash-") as scratch:
        stage = Path(scratch) / "flash"
        stage.mkdir()
        with usage.Scope() as scope:
            result = prepare(data, stage)
        receipt.write(stage / "manifest.json", result | {
            "usage": scope.report(), "source": receipt.source_digests(),
        })
        stage.rename(out)
    print(json.dumps({"sidecars": len(result["sidecars"]), "batch": result["native_fit"]["batch_probes"],
                      "usage": scope.report()}), flush=True)


if __name__ == "__main__":
    main()
