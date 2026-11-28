"""Export ranker inputs from signed stock likelihood scores on exact held drawings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from scripts.frag_physics.roster import Inputs
from scripts.specworld.assemble_union_native_features import DRAWING, formula_scores
from scripts.specworld.assemble_union_plateau_features import _artifact, _one_input, _read, right_only
from scripts.specworld.held_formula_top3 import PANEL_SPEC, POLICY, PREP_FORMAT, ROOT, SLATE_FORMAT, _publish
from scripts.specworld.score_union_forward_v4 import PAIRED_SCORED, PRODUCERS, SESSION
from scripts.specworld.score_union_physics_v5 import KEY, _ref, _signed
from scripts.specworld.union_native_stock import HELD_SCOPES, NP500_RAW_SCOPE, STOCK_RELEASES

CAP = 128
FORMAT = "casmi-union-stock-held-features-v1"
UNION = "casmi-union-stock-held-legacy-formula-append-v1"
SCOPES = {value[0]: name for name, value in HELD_SCOPES.items()}
LEGACY_ORIGIN = "legacy_first_formula_v7_append"
LEGACY = {
    "h1-k128": ("h1-nomination", "159fc700684622f70e300e6d3fb6d7f1ad55d154e3c3a7af451abd8f7bd78b0c"),
    "w1": ("w1-archive-union", "03e451764f756e043a85c433b7479f75ab24712a43a0652a1933767a9b991a60"),
}


def _legacy_delta(top3: pl.DataFrame, legacy: pl.DataFrame, mask: pl.DataFrame, owners: pl.DataFrame) -> pl.DataFrame:
    legacy = legacy.filter(pl.col("source_rank") <= CAP)
    identity = [*KEY, "bag_id"]
    if (legacy.select(KEY).is_duplicated().any() or top3.select(KEY).is_duplicated().any()
            or legacy.join(owners, on=["qid", "bag_id"], how="anti").height
            or legacy.filter((pl.col("source_rank") < 1) | ~pl.col("substructure_ll").is_finite()).height
            or legacy.join(mask, on=identity, how="semi").height):
        raise ValueError("legacy formula lane is outside the legal exact held roster")
    return legacy.join(top3.select(KEY), on=KEY, how="anti").sort(KEY)


def legacy_append(data: Path, slate: Path, out: Path) -> dict:
    """Issue only additional K128 drawings and keep the existing Top3 prefix intact."""
    data, slate, out = map(check_unsealed, (data, slate, out))
    inputs = Inputs()
    base = _read(inputs, slate / "manifest.json")
    panel = base["panel"]
    if panel not in LEGACY or base["format"] != SLATE_FORMAT or base["policy"] != POLICY or base["limit"] < CAP:
        raise ValueError("legacy formula append requires the pinned W1 or H1 stock Top3 slate")
    picker_path = _one_input(inputs, base, "prep.json")
    picker = _read(inputs, picker_path)
    original = _artifact(inputs, slate, base, "slate.parquet")
    physical = _artifact(inputs, slate, base, "queries.parquet")
    mask = pl.read_parquet(_artifact(inputs, picker_path.parent, picker, "catalogue-exclusions.parquet"))
    lane, stamp = LEGACY[panel]
    directory = data / ROOT / lane / "score"
    receipt_path = directory / "nomination.json"
    source = _read(inputs, receipt_path, stamp)
    source_inputs = Inputs()
    old_prep = _read(source_inputs, _one_input(source_inputs, source, "prep.json"))
    raw = inputs.bind(directory / "nominations.parquet", source["nominations"])
    if (source["limit"] < CAP or source["queries"] != base["queries"]
            or source["mask_queries"] != mask["qid"].n_unique() or old_prep["checkpoint"] != picker["checkpoint"]):
        raise ValueError("legacy first formula used a different query count, stock V7, or mask")
    old_mask = _one_input(inputs, source, "c3-mask.parquet")
    if not pl.read_parquet(old_mask).sort(KEY).equals(mask.sort(KEY)):
        raise ValueError("legacy formula and Top3 do not have the same legal catalogue mask")
    original_rows = pl.read_parquet(original).filter(pl.col("source_rank") <= CAP)
    extra = _legacy_delta(original_rows, pl.read_parquet(raw), mask, pl.read_parquet(physical))
    return _publish(inputs, {**base, "global_limit": CAP}, physical, extra, out, LEGACY_ORIGIN)


def session_plans(prepared: Path) -> None:
    prepared = check_unsealed(prepared)
    plan = json.loads(check_unsealed(prepared / "manifest.json").read_text())
    if (plan["checkpoint_scope"] not in HELD_SCOPES.keys() | {NP500_RAW_SCOPE} or plan["cap"] != CAP or plan["fold"] != 4
            or not plan["parts"]):
        raise ValueError("expected one prepared stock held K128 slate")
    for producer in PRODUCERS:
        refs = [part["requests"][producer] for part in plan["parts"]]
        for ref in refs:
            _signed(prepared, ref)
        receipt.write(prepared / f"session-{producer}.json", {"format": SESSION, "requests": refs})


def _scores(inputs, data, prepared, prep, producer, owners, slate):
    scope = prep["checkpoint_scope"]
    root = prepared / f"score-{producer}"
    path = root / "manifest.json"
    session = _read(inputs, path)
    release, stamp = STOCK_RELEASES[producer]
    binding = _read(inputs, data / release / "held-scores/scores.json", stamp)["binding"]
    law, feature = PRODUCERS[producer]
    if (session["format"] != SESSION or session["checkpoint_scope"] != scope
            or session["producer_fold"] != [producer, 4, False] or len(session["parts"]) != len(prep["parts"])):
        raise ValueError(f"{producer}: stock held session changed")
    parts, issued = [], []
    for scored, part in zip(session["parts"], prep["parts"], strict=True):
        request, count, score = (_signed(root, scored[name]) for name in ("request", "count", "score"))
        actual, counted = _read(inputs, score), _read(inputs, count)
        expected = part["requests"][producer]
        if (request != _signed(prepared, expected) or actual["format"] != PAIRED_SCORED
                or actual["producer"] != producer or actual["fold"] != 4 or actual["checkpoint_scope"] != scope
                or actual["matching_law"] != law or actual["inputs"]["request"] != receipt.file_digest(request)
                or (actual["candidates"], actual["physical_pairs"]) != (part["rows"], part["physical_terms"])
                or actual["inputs"]["checkpoint"] != binding["checkpoint"]
                or actual["inputs"]["proof"] != binding["guard"] or actual["inputs"] != counted["inputs"]
                or (scope == NP500_RAW_SCOPE and (actual["inputs"].get("raw_permutation")
                                                  != prep["spectra"]["raw_permutation"]
                                                  or actual["inputs"]["view"] != "archive_raw_donor"))
                or _signed(score.parent, actual["counts_receipt"]) != count):
            raise ValueError(f"{producer}: wrong native likelihood receipts for the held slate")
        plan = _read(inputs, request)
        drawing_path = _signed(prepared, plan["slate"])
        bag_path = _signed(prepared, plan["query_owners"])
        table = pl.read_parquet(inputs.bind(score.parent / "scores.parquet", actual["outputs"]["scores"]))
        rows = right_only(table, pl.read_parquet(drawing_path, columns=DRAWING), feature)
        bags = pl.read_parquet(bag_path, columns=["qid"])
        issuance = pl.read_parquet(inputs.bind(score.parent / "issued.parquet", actual["outputs"]["issued"]),
                                   columns=["qid", "checkpoint", "swap_qid"])
        if (not issuance["qid"].equals(bags["qid"]) or issuance["swap_qid"].is_not_null().any()
                or issuance["checkpoint"].unique().to_list() != [binding["checkpoint"]["sha256"]]):
            raise ValueError(f"{producer}: wrong stock physical query issuance")
        issued.append(bags)
        parts.append(rows)
    values = pl.concat(parts)
    if not values.select(DRAWING).equals(slate.select(DRAWING)) or not pl.concat(issued).equals(owners):
        raise ValueError(f"{producer}: held scores changed the complete owner or drawing roster")
    return values[f"right_{feature}"].alias(feature), _ref(path)


def assemble(data: Path, slate: Path, prepared: Path, out: Path) -> dict:
    data, slate, prepared, out = map(check_unsealed, (data, slate, prepared, out))
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    with usage.Scope() as scope, TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch:
        manifest = _read(inputs, slate / "manifest.json")
        plan = _read(inputs, prepared / "manifest.json")
        panel = manifest["panel"]
        if (panel not in SCOPES or manifest["format"] != SLATE_FORMAT or manifest["policy"] != POLICY
                or plan["cap"] != CAP or plan["fold"] != 4 or plan["checkpoint_scope"] != SCOPES[panel]
                or plan["inputs"][str(slate / "manifest.json")] != receipt.file_digest(slate / "manifest.json")):
            raise ValueError("expected the exact stock held K128 slate")
        roster = pl.read_parquet(_artifact(inputs, slate, manifest, "queries.parquet")).sort("qid")
        owners = roster.select("qid")
        rows = (pl.read_parquet(_artifact(inputs, slate, manifest, "slate.parquet"))
                .filter(pl.col("source_rank") <= CAP).sort(KEY))
        source = _read(inputs, _one_input(inputs, manifest, "prep.json"))
        if (source["format"] != PREP_FORMAT or source["panel"] != panel or source["policy"] != POLICY
                or len(rows) != plan["rows"] or len(owners) != HELD_SCOPES[SCOPES[panel]][-1]
                or rows.select(KEY).is_duplicated().any()):
            raise ValueError("stock feature preparation changed the held panel")
        formula_dir, formula_stamp, _, _ = PANEL_SPEC[panel]
        model = data / ROOT / "formula-picker" / formula_dir
        prediction = _read(inputs, model / "prediction.json", formula_stamp)
        ranks = _artifact(inputs, model, prediction, "ranks.parquet")
        forms = pl.read_parquet(ranks, columns=["qid", "formula", "rank", "posterior"]).select(
            "qid", "formula", right_rank="rank", right_posterior="posterior",
            wrong_rank=pl.lit(None, pl.UInt32), wrong_posterior=pl.lit(None, pl.Float64),
        )
        if manifest["nomination_origin"] == LEGACY_ORIGIN:
            # The blind stock picker may not have issued the legacy formula. Pass its actual
            # full-window evidence when available, preserving absence as a missing channel.
            formula = (rows.select("qid", "formula").join(
                forms.select("qid", "formula", "right_rank", "right_posterior"),
                on=["qid", "formula"], how="left", validate="m:1", maintain_order="left",
            ).select(formula_rank="right_rank", formula_logp=pl.col("right_posterior").log()))
        else:
            formula = formula_scores(rows, forms).select(
                formula_rank="right_formula_rank", formula_logp="right_formula_logp",
            )
        result = rows.select(*DRAWING, substructure_rank="source_rank", substructure_ll="substructure_ll")
        result = result.hstack(formula)
        sources = {}
        for producer in PRODUCERS:
            score, sources[producer] = _scores(inputs, data, prepared, plan, producer, owners, rows)
            result = result.with_columns(score)
        stage = Path(scratch) / "features"
        stage.mkdir()
        result.write_parquet(stage / "features.parquet")
        owners.write_parquet(stage / "queries.parquet")
        report = {"format": FORMAT, "panel": panel, "origin": manifest["nomination_origin"],
                  "slate": _ref(slate / "manifest.json"),
                  "rows": len(rows), "owners": len(owners),
                  "native": sources, "inputs": inputs.digests, "usage": scope.report(),
                  "outputs": {file.name: receipt.file_digest(file) for file in stage.iterdir()}}
        receipt.write(stage / "manifest.json", report)
        stage.rename(out)
    return report


def combine(top3: Path, delta: Path, out: Path) -> dict:
    top3, delta, out = map(check_unsealed, (top3, delta, out))
    if out.exists():
        raise FileExistsError(out)
    inputs = Inputs()
    base, extra = (_read(inputs, source / "manifest.json") for source in (top3, delta))
    if (base["format"] != FORMAT or extra["format"] != FORMAT or base["panel"] != extra["panel"]
            or base["origin"] != "native" or extra["origin"] != LEGACY_ORIGIN
            or base["outputs"]["queries.parquet"] != extra["outputs"]["queries.parquet"]):
        raise ValueError("legacy formula comparison must preserve the same exact panel")
    origin = _read(inputs, _signed(delta, extra["slate"]))
    _signed(top3, base["slate"])
    if origin["inputs"].get(base["slate"]["path"]) != {k: base["slate"][k] for k in ("sha256", "bytes")}:
        raise ValueError("the legacy append was issued against a different Top3 slate")
    left, right = (_artifact(inputs, source, spec, "features.parquet")
                   for source, spec in ((top3, base), (delta, extra)))
    first = pl.read_parquet(left)
    second = pl.read_parquet(right).cast(first.schema)
    offered = pl.concat((first.with_columns(from_legacy_formula=pl.lit(False)),
                         second.with_columns(from_legacy_formula=pl.lit(True)))).sort(KEY)
    owners = _artifact(inputs, top3, base, "queries.parquet")
    if (len(first) != base["rows"] or len(second) != extra["rows"] or offered.select(KEY).is_duplicated().any()
            or offered.group_by("qid").len()["len"].max() > 2 * CAP):
        raise ValueError("the legacy append must add distinct exact keys within the registered width")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch:
        stage = Path(scratch) / "union"
        stage.mkdir()
        offered.write_parquet(stage / "features.parquet")
        (stage / "queries.parquet").symlink_to(owners)
        result = {"format": UNION, "panel": base["panel"], "owners": base["owners"], "rows": len(offered),
                  "added": len(second), "cap": 2 * CAP, "inputs": inputs.digests,
                  "outputs": {file.name: receipt.file_digest(file) for file in stage.iterdir()}}
        receipt.write(stage / "manifest.json", result)
        stage.rename(out)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("session-plans", "assemble"):
        sub = modes.add_parser(mode)
        sub.add_argument("--prepared", type=Path, required=True)
        if mode == "assemble":
            sub.add_argument("--data", type=Path, default=Path("data"))
            for arg in ("slate", "out"):
                sub.add_argument(f"--{arg}", type=Path, required=True)
    append = modes.add_parser("legacy-append")
    append.add_argument("--data", type=Path, default=Path("data"))
    append.add_argument("--slate", type=Path, required=True)
    append.add_argument("--out", type=Path, required=True)
    merged = modes.add_parser("combine")
    for arg in ("top3", "delta", "out"):
        merged.add_argument(f"--{arg}", type=Path, required=True)
    params = vars(parser.parse_args())
    mode = params.pop("mode")
    if mode == "session-plans":
        session_plans(**params)
    else:
        build = {"assemble": assemble, "legacy-append": legacy_append, "combine": combine}[mode]
        print(json.dumps(build(**params)), flush=True)


if __name__ == "__main__":
    main()
