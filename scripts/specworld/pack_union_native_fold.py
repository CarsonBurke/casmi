"""Assemble the newly completed matched-formula fold and pack all available fit folds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from casmi import receipt
from casmi.specworld.data import check_unsealed
from scripts.specworld import assemble_union_native_features as features
from scripts.specworld import build_union_fit_ancestry as ancestry
from scripts.specworld import combine_union_feature_shards as shards
from scripts.specworld import pack_union_ranker as ranker
from scripts.specworld import run_union_native_fold as native
from scripts.specworld.score_union_physics_v5 import _ref, _signed


def _read(path: Path) -> dict:
    return json.loads(check_unsealed(path).read_text())


def build(data: Path, fold: int, *, stack: Path | None = None, exact_top5: bool = False,
          assemble_only: bool = False) -> dict:
    data = check_unsealed(data)
    root = data / ancestry.ROOT
    catalogue = root / "matched-formula-stack/catalogue-roles/manifest.json"
    if exact_top5 and stack is None:
        raise ValueError("exact Top5 packing needs its separate artifact root")
    stack = check_unsealed(stack) if stack is not None else root / "matched-formula-stack"
    prefix = "top5" if exact_top5 else "k40"
    current = stack / f"{prefix}-fold{fold}"
    nomination = current.with_name(f"{current.name}-nomination")
    plan = current.with_name(f"{current.name}-plan") / "manifest.json"
    scored = current.with_name(f"{current.name}-native") / "manifest.json"
    planned, measured = _read(plan), _read(scored)
    native_producers = {"physics-v5"} if exact_top5 else {"physics-v5", "forward-v4.0"}
    if (planned["format"] != native.FORMAT or measured["format"] != native.FORMAT
            or planned["fold"] != fold or measured["fold"] != fold or measured["plan"] != _ref(plan)
            or set(planned["sessions"]) != native_producers or set(measured["sessions"]) != native_producers
            or planned["nomination"] != _ref(nomination / "manifest.json")
            or [part["number"] for part in planned["parts"]] != [part["number"] for part in measured["parts"]]):
        raise ValueError("feature assembly needs a completed matching native fold")
    if exact_top5 and (planned.get("cap") != ranker.TOP5_K128["cap"]
                       or planned.get("formula_limit") != ranker.TOP5_K128["formula_limit"]
                       or planned.get("training_sampling") is not None):
        raise ValueError("exact Top5 packing needs the signed unsampled K128 native fold")
    formula = features.FormulaReplay.load(stack / "formula-wrong-full" / f"fold{fold}")
    feature_root = current.with_name(f"{current.name}-features")
    assembled = []
    for before, after in zip(planned["parts"], measured["parts"], strict=True):
        prepared = _signed(plan.parent, before["prepared"])
        physics = _signed(scored.parent, after["producers"]["physics-v5"])
        forward = None if exact_top5 else _signed(scored.parent, after["producers"]["forward-v4.0"])
        out = feature_root / f"part-{before['number']:06d}"
        manifest = out / "manifest.json"
        if not manifest.exists():
            features.assemble(nomination, prepared.parent, formula, physics.parent,
                              forward.parent if forward is not None else None, out)
        report = _read(manifest)
        sources = {"formula-picker": formula.stamp, "physics-v5": receipt.file_digest(physics)}
        if forward is not None:
            sources["forward-v4.0"] = receipt.file_digest(forward)
        if (report["prepared"] != receipt.file_digest(prepared) or report["sources"] != sources
                or report["part"] != before["number"] or report["rows"] != before["rows"]):
            raise ValueError("existing feature shard differs from the exact native fold part")
        assembled.append(_ref(manifest))
    feature_receipt = feature_root / "manifest.json"
    sealed_features = {"native": _ref(scored), "fold": fold, "parts": assembled}
    receipt.write(feature_receipt, sealed_features)
    if assemble_only:
        return sealed_features

    fit_folds = list(range(fold + 1))
    plateau = stack / "reserve/plateau-features"
    exposure = current.with_name(f"{current.name}-ancestry")
    if not exposure.exists():
        ancestry.build(data, plateau, exposure, fit_folds, stack=stack, exact_top5=exact_top5)
    guard = _read(exposure / "manifest.json")
    if guard["format"] != ancestry.FORMAT or guard["fit_folds"] != fit_folds:
        raise ValueError("fit exposure must cover the same complete folds")
    training_shards = []
    for fitted in fit_folds:
        sealed = _read(stack / f"{prefix}-fold{fitted}-features/manifest.json")
        if sealed["fold"] != fitted:
            raise ValueError("feature tape has a different fit fold")
        _signed(stack, sealed["native"])
        training_shards.extend(sealed["parts"])
    plan_path = current.with_name(f"{current.name}-combine.json")
    receipt.write(plan_path, {
        "format": shards.PLAN_FORMAT,
        **({"candidate_law": ranker.TOP5_K128} if exact_top5 else {}),
        "fit_folds": fit_folds,
        "training_shards": training_shards,
        "plateau_shard": _ref(plateau / "manifest.json"),
        "catalogue_roles": _ref(catalogue),
        "v4_fold_receipt": _ref(root / "family-routes/manifest.json"),
        "selection_receipt": _ref(root / "selection-roles/manifest.json"),
        "ancestry": {
            name: {"path": str(exposure / f"{name}-ancestry.parquet"), **guard["outputs"][f"{name}-ancestry.parquet"]}
            for name in (shards.TOP5_PRODUCERS if exact_top5 else shards.PRODUCERS)
        },
    })
    corpus = current.with_name(f"{current.name}-corpus")
    if not corpus.exists():
        shards.combine(plan_path, corpus)
    elif _read(corpus / "manifest.json")["combination_plan"] != _ref(plan_path):
        raise ValueError("existing corpus differs from the exact combination plan")
    return ranker.pack(corpus / "manifest.json", current.with_name(f"{current.name}-pack"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--fold", type=int, choices=range(4), required=True)
    parser.add_argument("--stack", type=Path)
    parser.add_argument("--exact-top5", action="store_true")
    parser.add_argument("--assemble-only", action="store_true")
    print(json.dumps(build(**vars(parser.parse_args()))), flush=True)


if __name__ == "__main__":
    main()
