"""Join measured-owner fit and calibration ledgers for a ranker pack."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from scripts.frag_physics.roster import Inputs
from scripts.specworld.assemble_union_plateau_features import (
    FAMILIES,
    ROOT,
    SELECTION,
    _artifact,
    _read,
    _roles,
)
from scripts.specworld.encode_union_v7_fold import _checkpoint
from scripts.specworld.pack_union_ranker import (
    FIT_FOLDS,
    FORMULA_PICKER_PRODUCERS,
    MATCHED_FORMULA_PRODUCERS,
    TOP5_K128,
)
from scripts.specworld.substructure_source import fold_guard, reserve_nodes

FORMAT = "casmi-union-crossfit-ancestry-v1"


def _v7(data: Path, root: Path, fold: int, inputs: Inputs, selection: dict, encoder_path: Path):
    teacher = root / "v7-teachers" / str(fold)
    encoder = _read(inputs, encoder_path)
    endpoint = _read(inputs, teacher / "v7/checked.json")
    source = _read(inputs, teacher / "source/source.json")
    if source["checkpoint"] != endpoint["checkpoint"] or source["fold_scope"] != endpoint["scope"]:
        raise ValueError("V7 checkpoint and its auxiliary source calibration differ")
    inputs.bind(check_unsealed(teacher / "v7/ema.pt"), endpoint["checkpoint"])
    prep_path = check_unsealed(teacher / "source-prep/prep.json")
    prep = _read(inputs, prep_path, source["inputs"][str(prep_path)])
    if prep["fold_scope"] != endpoint["scope"]:
        raise ValueError("V7 source preparation does not bind the same fit complement")
    guard_inputs = Inputs()
    guard = fold_guard(guard_inputs, root / "v7-fold-roles", root / "family-routes", fold,
                       root / "v7-source-formulas" / f"fold{fold}.parquet")
    if guard.scope != endpoint["scope"] or any(prep["inputs"].get(k) != v for k, v in guard_inputs.digests.items()):
        raise ValueError("the V7 source calibration changed its exclusion inputs")
    inputs.digests.update(guard_inputs.digests)
    proof_path = root / "v7-fold-roles-check/manifest.json"
    proof = _read(inputs, proof_path, encoder["inputs"][str(proof_path)])
    audit = proof["folds"][str(fold)]
    if any(audit.get(key) != value for key, value in guard.scope.items()):
        raise ValueError("the independently checked V7 rival/donor roles changed")
    fit_inputs = {
        path.name: _read(inputs, path, digest)
        for file, digest in encoder["inputs"].items()
        if (path := Path(file)).name in {"pack.json", "extra.json"}
    }
    _, _, checkpoint = _checkpoint(teacher.parent, fold, guard.scope, fit_inputs["pack.json"],
                                   fit_inputs["extra.json"], inputs)
    if checkpoint != endpoint["checkpoint"] or checkpoint != encoder["checkpoint"]:
        raise ValueError("the source and nomination did not use the checked V7 scratch chain")
    bags_path = check_unsealed(data / "tmp/iso_rag_20261124/held-roster/bags.parquet")
    bags = pl.read_parquet(inputs.bind(bags_path, prep["inputs"][str(bags_path)]))
    bags = bags.filter((pl.col("lane") == "calibration") & (pl.col("variant") == "primary")).sort("qid")
    eligible = reserve_nodes(bags, guard)
    selection_path = check_unsealed(data / SELECTION / "manifest.json")
    archive = _read(inputs, selection_path, selection["inputs"]["selection_manifest"])
    reserve = pl.read_parquet(_artifact(inputs, selection_path.parent, archive, "roster.parquet"),
                              columns=["qid", "mol_id", "metric_key", "component"])
    eligible = (eligible.select("qid", "mol_id").join(reserve, on=["qid", "mol_id"], validate="1:1")
                .join(guard.scaffold, on="mol_id", validate="1:1"))
    if eligible.height < prep["query_count"] or eligible["scaffold"].null_count():
        raise ValueError("cannot account for the full admitted V7 calibration query set")
    calibration = eligible.select(group=pl.concat_str(pl.lit("reserve:"), "component"), family=pl.when(pl.col("scaffold") != "")
                                  .then(pl.concat_str(pl.lit("murcko:"), "scaffold"))
                                  .otherwise(pl.concat_str(pl.lit("acyclic:"), "metric_key")))
    fit = guard.routes.filter(pl.col("fold") != fold).select(FAMILIES)
    if len(fit) != guard.scope["fit_owners"]:
        raise ValueError("V7 fit owner count changed")
    combined = pl.concat((fit, calibration)).unique()
    return combined.with_columns(checkpoint=pl.lit(source["checkpoint"]["sha256"]))


def _fold(data: Path, root: Path, fold: int, inputs: Inputs, selection: dict, encoder_path: Path,
          producers: frozenset[str]):
    fitted = root / "formula-picker" / f"fold{fold}"
    picker = _read(inputs, fitted / "manifest.json")
    if picker["config"]["held_fold"] != fold or picker["config"]["initializer"] is not None:
        raise ValueError("the formula picker must be trained on the same fresh complement")
    frames = {"formula-picker": pl.read_parquet(_artifact(inputs, fitted, picker, "ancestry.parquet")),
              "substructure-v7": _v7(data, root, fold, inputs, selection, encoder_path)}
    for producer, directory in (("physics-v5", "physics-v5"), ("forward-v4.0", "forward-v4")):
        if producer not in producers:
            continue
        path = root / directory / f"fit{fold}"
        manifest = _read(inputs, path / "ancestry.json")
        scope = manifest["selection"] if producer == "physics-v5" else manifest["inputs"]["selection"]
        if scope["held_fold"] != fold or manifest["initializer"] is not None:
            raise ValueError(f"{producer} is not the signed fresh complement")
        frames[producer] = pl.read_parquet(inputs.bind(check_unsealed(path / "ancestry.parquet"), manifest["ancestry"]))
    return frames


def build(data: Path, plateau: Path, out: Path, folds: list[int], *, stack: Path | None = None,
          exact_top5: bool = False) -> dict:
    data, plateau, out = map(check_unsealed, (data, plateau, out))
    root = data / ROOT
    stack = check_unsealed(stack) if stack is not None else root / "matched-formula-stack"
    producers = FORMULA_PICKER_PRODUCERS if exact_top5 else MATCHED_FORMULA_PRODUCERS
    if not folds or folds != sorted(set(folds)) or not set(folds).issubset(FIT_FOLDS) or out.exists():
        raise ValueError("expected a fresh directory for a sorted set of complete V4 folds")
    out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as tmp:
        stage = Path(tmp) / "ancestry"
        stage.mkdir()
        inputs = Inputs()
        selection, _, recipients, _ = _roles(data, inputs)
        stock = _read(inputs, plateau / "manifest.json")
        if stock.get("checkpoint_scope") != "stock_plateau" or stock.get("selection_views") != "right_only":
            raise ValueError("expected the signed stock selection ancestry")
        if exact_top5 and stock.get("candidate_law") != TOP5_K128:
            raise ValueError("exact Top5 ancestry needs the exact Top5 stock selection slate")
        encoder_template = "top5-fold{}-encoder" if exact_top5 else "v7-fold{}"
        sources = [_fold(data, root, fold, inputs, selection,
                         stack / encoder_template.format(fold) / "manifest.json", producers) for fold in folds]
        outputs = {}
        for producer in sorted(producers):
            name = f"{producer}-ancestry.parquet"
            selection_fit = pl.read_parquet(_artifact(inputs, plateau, stock, name))
            tables = [part[producer].select("checkpoint", *FAMILIES) for part in sources]
            frame = pl.concat([*tables, selection_fit.select("checkpoint", *FAMILIES)]).unique().sort("checkpoint", *FAMILIES)
            if any(frame.join(recipients.select(key).unique(), on=key, how="semi").height for key in FAMILIES):
                raise ValueError(f"{producer} fit or calibration ancestry overlaps the independent stock selection")
            frame.write_parquet(stage / name)
            outputs[name] = receipt.file_digest(stage / name)
        result = {"format": FORMAT, "fit_folds": folds, "inputs": inputs.digests, "outputs": outputs,
                  "scope": scope.report()}
        if exact_top5:
            result["candidate_law"] = TOP5_K128
        receipt.write(stage / "manifest.json", result)
        stage.rename(out)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    for name in ("plateau", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fold", type=int, action="append", dest="folds", required=True)
    parser.add_argument("--stack", type=Path)
    parser.add_argument("--exact-top5", action="store_true")
    result = build(**vars(parser.parse_args()))
    print(json.dumps({key: result[key] for key in ("fit_folds", "outputs", "scope")}), flush=True)


if __name__ == "__main__":
    main()
