"""Publish paired ranker evidence from one signed exact native nominee part."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from scripts.frag_physics.roster import Inputs
from scripts.specworld.nominate_union_v7_fold import wrong_rank
from scripts.specworld.pack_union_ranker import TOP5_K128
from scripts.specworld.prepare_union_native_shard import _nomination
from scripts.specworld.score_union_formula_wrong import FORMAT as FORMULA_FORMAT
from scripts.specworld.score_union_forward_v4 import PAIRED_SCORED, PRODUCERS, SESSION
from scripts.specworld.score_union_physics_v5 import KEY, _signed

FORMAT = "casmi-specworld-union-native-feature-shard-v1"
DRAWING = [*KEY, "isomer_row"]


def _read(path: Path) -> dict:
    return json.loads(check_unsealed(path).read_text())


@dataclass(frozen=True)
class FormulaReplay:
    manifest: dict
    stamp: dict
    owners: pl.DataFrame
    ranks: pl.DataFrame

    @classmethod
    def load(cls, root: Path) -> FormulaReplay:
        path = check_unsealed(root / "prediction.json")
        stamp = receipt.file_digest(path)
        manifest = _read(path)
        if manifest["format"] != FORMULA_FORMAT:
            raise ValueError("expected a signed wrong formula replay")
        tables = {}
        for name in ("queries", "ranks"):
            file = f"{name}.parquet"
            tables[name] = pl.read_parquet(_signed(path.parent, {"path": file, **manifest["outputs"][file]}))
        if receipt.file_digest(path) != stamp:
            raise ValueError("formula replay changed while opening its score tape")
        return cls(manifest, stamp, tables["queries"], tables["ranks"])


def _native(root: Path, producer: str, fold: int, parts: list[dict], swap: dict):
    manifest = check_unsealed(root / "manifest.json")
    session = _read(manifest)
    if (session["format"] != SESSION or session["producer_fold"] != [producer, fold, True]
            or "checkpoint_scope" in session
            or len(session["parts"]) != len(parts)):
        raise ValueError("native score session differs from the signed split of the fixed part")
    rows, issued = [], []
    for part, done in zip(parts, session["parts"], strict=True):
        request, path = (_signed(root, done[name]) for name in ("request", "score"))
        plan, score = _read(request), _read(path)
        if (score["format"] != PAIRED_SCORED or score["producer"] != producer or score["fold"] != fold
                or score["matching_law"] != PRODUCERS[producer][0] or score["inputs"]["swap"] != swap
                or score["inputs"]["request"] != receipt.file_digest(request)
                or any(score["inputs"]["request"][field] != part["requests"][producer][field]
                       for field in ("sha256", "bytes"))
                or (score["candidates"], score["physical_pairs"]) != (part["rows"], part["physical_terms"])):
            raise ValueError(f"{producer} differs from exact drawing, acquisition, checkpoint or request roles")
        for name, frames in (("scores", rows), ("issued", issued)):
            bound = _signed(path.parent, {"path": f"{name}.parquet", **score["outputs"][name]})
            frames.append(pl.read_parquet(bound))
        if issued[-1]["checkpoint"].unique().to_list() != [plan["checkpoint"]["sha256"]]:
            raise ValueError(f"{producer} issuance checkpoint differs from the score request")
    return pl.concat(rows), pl.concat(issued), receipt.file_digest(manifest)


def _owners(prepared: Path, parts: list[dict], producer: str = "forward-v4.0") -> pl.DataFrame:
    blocks = []
    for part in parts:
        ref = dict(part["requests"][producer])
        ref.setdefault("path", f"{producer}.json")
        plan = _read(_signed(prepared, ref))
        blocks.append(pl.read_parquet(_signed(prepared, plan["query_owners"]), columns=["qid"]))
    owners = pl.concat(blocks)
    if (owners.height != sum(part["owners"] for part in parts) or not owners["qid"].is_sorted()
            or owners["qid"].n_unique() != owners.height):
        raise ValueError("native owner parts are not complete and strictly ordered")
    return owners


def formula_scores(nomination: pl.DataFrame, paired: pl.DataFrame) -> pl.DataFrame:
    combined = nomination.join(paired, on=["qid", "formula"], how="left", validate="m:1", maintain_order="left")
    if (combined.filter(
        (pl.col("right_rank") != pl.col("formula_rank")).fill_null(True)
        | (pl.col("right_posterior") != pl.col("formula_posterior")).fill_null(True)
        | ~pl.col("right_posterior").is_between(0, 1, closed="right").fill_null(False)
        | (pl.col("wrong_posterior").is_not_null() & ~pl.col("wrong_posterior").is_between(0, 1, closed="right"))
        | (pl.col("wrong_rank").is_null() != pl.col("wrong_posterior").is_null())
    ).height):
        raise ValueError("formula evidence changed the right-issued full-window hypotheses")
    return combined.select(*DRAWING, right_formula_rank="right_rank", wrong_formula_rank="wrong_rank",
                           right_formula_logp=pl.col("right_posterior").log(),
                           wrong_formula_logp=pl.col("wrong_posterior").log())


def conditioned_v7_ranks(nomination: pl.DataFrame, paired: pl.DataFrame) -> pl.DataFrame:
    """Apply the wrong formula probabilities to wrong V7 scores on the fixed right slate."""
    clean = nomination.drop("wrong_source_rank", strict=False)
    wrong = clean.join(
        paired.select("qid", "formula", "wrong_rank", "wrong_posterior"),
        on=["qid", "formula"], how="left", validate="m:1",
    ).with_columns(
        formula_rank=pl.coalesce("wrong_rank", pl.col("formula").rank("dense").over("qid")),
        # If no peak survives the picker-specific comparison, only the fixed menu remains.
        formula_posterior=pl.coalesce("wrong_posterior", 1. / pl.col("formula").n_unique().over("qid")),
    )
    ranks = wrong_rank(wrong).select(*KEY, "wrong_source_rank")
    # A sampled slate has gaps in its original rank space. Reorder the same rank slots in each view.
    slots = (clean.select("qid", "source_rank").sort("qid", "source_rank")
             .with_columns(wrong_source_rank=pl.col("source_rank").cum_count().over("qid")))
    ranks = (ranks.with_columns(pl.col("wrong_source_rank").cast(pl.UInt32))
             .join(slots, on=["qid", "wrong_source_rank"], how="left", validate="m:1")
             .select(*KEY, wrong_source_rank="source_rank"))
    return clean.join(ranks, on=KEY, how="left", validate="1:1", maintain_order="left")


def assemble(
    nomination: Path, prepared: Path, formula: Path | FormulaReplay, physics: Path, forward: Path | None, out: Path,
) -> dict:
    nomination, prepared, physics, out = map(check_unsealed, (nomination, prepared, physics, out))
    native = {"physics-v5": physics}
    if forward is not None:
        native["forward-v4.0"] = check_unsealed(forward)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as tmp:
        stage = Path(tmp) / "features"
        stage.mkdir()
        path = prepared / "manifest.json"
        prep = _read(path)
        if prep["format"] != "casmi-union-native-prefix-v1":
            raise ValueError("expected the exact bound nominated native part")
        parts = prep.get("parts") or [prep]
        fold = prep["fold"]
        inputs = Inputs()
        manifest, source, slate = _nomination(nomination, prep["part"], prep["cap"], inputs)
        exact = forward is None
        if exact and (prep["cap"] != manifest["limit"] or manifest["limit"] != TOP5_K128["cap"]
                      or prep.get("formula_limit") != manifest["formula_limit"]
                      or manifest["formula_limit"] != TOP5_K128["formula_limit"]
                      or manifest.get("training_sampling") is not None):
            raise ValueError("Physics-only native features need the exact Top5 K128 slate")
        if (manifest["scope"]["excluded_fold"] != fold
                or manifest.get("training_sampling") != prep.get("training_sampling")
                or any(prep["inputs"].get(key) != value for key, value in inputs.digests.items())):
            raise ValueError("nomination and physical scoping no longer bind the same exact part")
        detail = pl.read_parquet(Path(next(key for key in inputs.digests if key.endswith("nominations.parquet"))))
        detail = detail.filter(pl.col("source_rank") <= prep["cap"]).sort(KEY)
        if not detail.select(DRAWING).equals(slate):
            raise ValueError("fixed V7 ordering changed the issued physical candidate rows")
        replay = formula if isinstance(formula, FormulaReplay) else FormulaReplay.load(formula)
        form = replay.manifest
        encoder = [Path(name) for name, digest in manifest["inputs"].items()
                   if digest == source["plan"] and name.endswith("/plan.json")]
        if (form["format"] != FORMULA_FORMAT or form["fold"] != fold or form["physical"] != prep["spectra"]
                or form.get("formula_limit", 3) != manifest["formula_limit"]
                or len(encoder) != 1 or form["right_prediction"] not in _read(
                    inputs.bind(encoder[0], source["plan"]),
                )["inputs"].values()):
            raise ValueError("wrong formula receipt does not replay the exact nomination formula prefix")
        owners = _owners(prepared, parts, "physics-v5" if exact else "forward-v4.0")
        formula_owners = replay.owners.join(owners, on="qid", how="semi").sort("qid")
        if not formula_owners.select("qid").equals(owners):
            raise ValueError("one or more native owners have no formula issuance proof")
        form_ranks = replay.ranks.join(owners, on="qid", how="semi")
        formula_proof = formula_scores(detail, form_ranks)
        detail = conditioned_v7_ranks(detail, form_ranks)
        rank_proof = detail.select(*DRAWING, right_substructure_rank="source_rank",
                                   wrong_substructure_rank="wrong_source_rank",
                                   right_substructure_ll="substructure_ll", wrong_substructure_ll="wrong_substructure_ll")
        tables = {"substructure-v7": rank_proof, "formula-picker": formula_proof}
        source_receipts = {"formula-picker": replay.stamp}
        expected = formula_owners.select("qid", "swap_qid").sort("qid")
        checkpoints = {"substructure-v7": manifest["checkpoint"]["sha256"], "formula-picker": form["inputs"]["coef"]["sha256"]}
        for producer, digest in checkpoints.items():
            issued = formula_owners.select("qid", "swap_qid", "used_peers") if producer == "formula-picker" else expected
            issued.with_columns(checkpoint=pl.lit(digest)).write_parquet(stage / f"{producer}-issued.parquet")
        for producer, root in native.items():
            rows, issued, source_receipts[producer] = _native(root, producer, fold, parts, prep["spectra"])
            if not rows.select(DRAWING).equals(slate) or not issued.select("qid", "swap_qid").equals(expected):
                raise ValueError(f"{producer} changed the fixed physical slate or owner pairing")
            tables[producer] = rows
            issued.write_parquet(stage / f"{producer}-issued.parquet")
        slate.with_columns(substructure_rank=rank_proof["right_substructure_rank"]).write_parquet(stage / "slate.parquet")
        for producer, table in tables.items():
            table.write_parquet(stage / f"{producer}.parquet")
        result = {"format": FORMAT, "fold": fold, "part": prep["part"], "cap": prep["cap"], "rows": len(slate),
                  "prepared": receipt.file_digest(path), "nomination": inputs.digests, "sources": source_receipts,
                  "outputs": {file.name: receipt.file_digest(file) for file in stage.iterdir()}, "usage": scope.report()}
        if "training_sampling" in prep:
            result["training_sampling"] = prep["training_sampling"]
        if exact:
            result["candidate_law"] = TOP5_K128
        receipt.write(stage / "manifest.json", result)
        stage.rename(out)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("nomination", "prepared", "formula", "physics", "forward", "out"):
        parser.add_argument(f"--{name}", type=Path, required=name != "forward")
    print(json.dumps(assemble(**vars(parser.parse_args()))), flush=True)


if __name__ == "__main__":
    main()
