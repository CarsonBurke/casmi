"""Build and verify signed Judge v2 bags from frozen whole-graph generator draws."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from scripts.specworld.train_judge import (
    AUDIT,
    FORMAT,
    PANELS,
    PERM,
    PHYSICS_RELEASES,
    TRAIN_SPLITS,
    _unsealed,
)

ROLLOUT_FORMAT = "casmi-specworld-generator-rollouts-v1"
HELD_SPLITS = {"w1-disjoint": "w1", "np500-table": "np500", PERM: "np500"}
DRAW_IDS = ("split", "qid", "draw")
IDENTITY = ("qid", "ik14", "key")
TRAIN_IDS = ("split", "qid", "owner", "scans", "truth_key", "formula")


def binding(path: Path) -> dict:
    path = _unsealed(path)
    return {"path": str(path), "digest": receipt.file_digest(path)}


@dataclass(frozen=True)
class Rollouts:
    roster: pl.DataFrame
    draws: pl.DataFrame

    def issued(self, split: str) -> pl.DataFrame:
        return self.draws.filter(pl.col("issued") & (pl.col("split") == split)).select(
            *IDENTITY, "smiles", "formula", gen_rank=pl.col("draw"),
        )


def open_rollouts(
    ledger: Path, training_queries: Path, proof: dict, *, expected_corpus: dict | None = None,
) -> Rollouts:
    """Check tape and sidecar schemas after their digests have been bound."""
    config = proof.get("config", {})
    if config.get("format") != ROLLOUT_FORMAT:
        raise ValueError("unsupported signed generator rollout format")
    if expected_corpus is not None and proof.get("inputs", {}).get("v4_corpus") != expected_corpus:
        raise ValueError("generator rollout receipt binds another V4 corpus")
    attempts, cap = config.get("draws"), config.get("issue_cap")
    if type(attempts) is not int or type(cap) is not int or not 1 <= cap <= attempts:
        raise ValueError("generator rollout receipt lacks the draw or issuance budget")
    draws = pl.read_parquet(_unsealed(ledger), columns=[*DRAW_IDS, "valid", "issued", "ik14", "key", "smiles", "formula"])
    if (
        draws.schema["valid"] != pl.Boolean or draws.schema["issued"] != pl.Boolean
        or not draws.schema["qid"].is_integer() or not draws.schema["draw"].is_integer()
        or any(draws.select(*DRAW_IDS, "valid", "issued").null_count().row(0))
        or not set(draws["split"]).issubset({*TRAIN_SPLITS, *HELD_SPLITS.values(), "z_np"})
        or draws.select(DRAW_IDS).is_duplicated().any()
        or (draws["issued"] & ~draws["valid"]).any()
    ):
        raise ValueError("each registered generator draw must have a unique valid attempt ordinal")
    coverage = draws.group_by("split", "qid").agg(
        n=pl.len(), lo=pl.col("draw").min(), hi=pl.col("draw").max(), issued=pl.col("issued").sum(),
    )
    if coverage.filter((pl.col("n") != attempts) | (pl.col("lo") != 0)
                       | (pl.col("hi") != attempts - 1) | (pl.col("issued") > cap)).height:
        raise ValueError("generator tape differs from the complete registered attempt budget")
    issued = draws.filter("issued")
    if (issued.select("split", "qid", "key").is_duplicated().any()
            or any(issued.select(*IDENTITY, "smiles", "formula").null_count().row(0))):
        raise ValueError("issued generator draws require unique metric keys and exact drawings")

    roster = pl.read_parquet(_unsealed(training_queries)).rename({"key": "truth_key"}).select(*TRAIN_IDS)
    if (any(roster.null_count().row(0))
            or roster.select("split", "qid").is_duplicated().any()
            or roster.filter((~pl.col("split").is_in(TRAIN_SPLITS))
                             | (pl.col("scans").list.len() == 0)
                             | pl.col("scans").list.eval(pl.element().is_null()).list.any()).height):
        raise ValueError("invalid generator training query roster")
    training = coverage.filter(pl.col("split").is_in(TRAIN_SPLITS)).select("split", "qid")
    claimed = roster.select("split", "qid").cast(training.schema)
    if not claimed.sort("split", "qid").equals(training.sort("split", "qid")):
        raise ValueError("generator training queries do not cover the tape")
    for split, config_name in (("fit", "fit_queries"), ("source-calibration", "calibration_queries")):
        if roster.filter(pl.col("split") == split).height != config.get(config_name):
            raise ValueError(f"{split}: generator query count differs from receipt")
    issued_fit = issued.filter(pl.col("split").is_in(TRAIN_SPLITS)).select("split", "qid", "formula").unique()
    if issued_fit.join(roster.select("split", "qid", "formula").cast(issued_fit.schema),
                       on=["split", "qid", "formula"], how="anti").height:
        raise ValueError("training generator draw differs from its registered formula")
    return Rollouts(roster, draws)


def project_issued(
    draws: pl.DataFrame, queries: pl.DataFrame, native: pl.DataFrame, *, training: bool,
) -> pl.DataFrame:
    """Use issued draws only. Keep generated exact truth roles eligible for DB deletion."""
    scope = queries.select("qid", "truth_key").cast({"qid": draws.schema["qid"]})
    drawn = draws.join(scope, on="qid", validate="m:1", how="inner")
    collision = native.select("qid", "key").cast({"qid": draws.schema["qid"]}).unique()
    if training:
        collision = collision.join(scope, on="qid", validate="m:1").filter(pl.col("key") != pl.col("truth_key")).drop(
            "truth_key"
        )
    return drawn.drop("truth_key").join(collision, on=["qid", "key"], how="anti").sort("qid", "gen_rank")


def training_queries(roster: pl.DataFrame, data) -> dict[str, pl.DataFrame]:
    """Retain the sampled acquisition roster, with disjoint V4 controls and calibration groups."""
    owners = pl.DataFrame({
        "owner": data.owners, "family": data.groups, "_formula": data.formulas, "_truth_key": data.keys,
    }).cast({"owner": roster.schema["owner"]})
    joined = roster.join(owners, on="owner", validate="m:1", how="left", maintain_order="left")
    if joined.filter(
        pl.col("_truth_key").is_null() | (pl.col("truth_key") != pl.col("_truth_key"))
        | (pl.col("formula") != pl.col("_formula"))
    ).height:
        raise ValueError("generator fit rows disagree with signed V4 owner identities")
    joined = joined.drop("_formula", "_truth_key")
    fit = joined.filter(pl.col("split") == "fit")
    right, wrong, keys = [], [], []
    for owner, key, scans in fit.select("owner", "truth_key", "scans").iter_rows():
        if min(scans) < 0 or max(scans) >= len(data.wrong_scan):
            raise ValueError("generator scan is outside the V4 physical roster")
        observed, swapped, donors = [], [], []
        for original in scans:
            scan = int(data.wrong_scan[original])
            index = data.scan_member[scan] if scan >= 0 else -1
            if index < 0 or scan in swapped:
                continue
            if data.owners[index] == owner or data.keys[index] == key:
                raise ValueError("wrong-spectrum archive selected the measured identity")
            observed.append(original)
            swapped.append(scan)
            if data.keys[index] not in donors:
                donors.append(data.keys[index])
        right.append(observed)
        wrong.append(swapped)
        keys.append(donors)
    fit = fit.rename({"scans": "generator_scans"}).with_columns(
        pl.Series("scans", right, dtype=pl.List(pl.Int64)),
        pl.Series("wrong_scans", wrong, dtype=pl.List(pl.Int64)),
        pl.Series("wrong_keys", keys, dtype=pl.List(pl.String)),
    ).filter(pl.col("scans").list.len() > 0)
    calibration = joined.filter(pl.col("split") == "source-calibration").join(
        fit.select("family").unique(), on="family", how="anti",
    )
    output = {}
    for split, rows in (("fit", fit), ("source-calibration", calibration)):
        if rows.is_empty():
            raise ValueError(f"{split}: no usable generator training queries")
        output[split] = rows.with_columns(
            pl.lit([], dtype=pl.List(pl.Int64)).alias("donor_scans"),
            pl.lit(False).alias("heavy"),
        ).drop("split").sort("qid")
    return output


def native_training_roles(queries: pl.DataFrame, data, cap: int) -> pl.DataFrame:
    from scripts.specworld.physics_data import bag_rows

    output = []
    for qid, owner, group, formula, key in queries.select("qid", "owner", "family", "formula", "truth_key").iter_rows():
        i = np.searchsorted(data.owners, owner)
        candidates = bag_rows(
            int(data.rows[i]), key, data.nearest.get((group, formula, owner), ()),
            data.candidates.get((group, formula), ()), cap - 1,
        )
        output.extend((qid, metric, metric, formula, row, True, 0.) for metric, row in candidates.items())
    # For the signed V4 DB roles the metric key and native packed row form
    # the identity. The ik14 field is used for exact sampled drawings.
    return pl.DataFrame(
        output, schema={"qid": queries.schema["qid"], "ik14": pl.String, "key": pl.String,
                        "formula": pl.String, "row": pl.Int64, "from_db": pl.Boolean, "baseline": pl.Float32},
        orient="row",
    )


def attach_draws(
    native: pl.DataFrame, generated: pl.DataFrame, queries: pl.DataFrame, offset: int,
) -> pl.DataFrame:
    gen = generated.with_columns(
        pl.col("row") + offset, from_db=pl.lit(False), baseline=pl.lit(-float("inf"), dtype=pl.Float32),
    ).select(*native.columns).cast(native.schema)
    return (
        pl.concat([native, gen]).join(queries.select("qid", "truth_key"), on="qid", validate="m:1",
                                    maintain_order="left")
        .with_columns(is_true=pl.col("key") == pl.col("truth_key"), slot=pl.col("qid").cum_count().over("qid") - 1)
        .drop("truth_key").sort("qid", "slot")
    )


def verify_projection(rollouts: Rollouts, queries: dict[str, pl.DataFrame], candidates: dict[str, pl.DataFrame]) -> None:
    """Reconstruct the deterministic issued projection on the bound native rosters."""
    tape_queries = rollouts.draws.select("split", "qid").unique()
    for split, target in (("w1", "w1-disjoint"), ("np500", "np500-table")):
        signed = queries[target].select("qid").cast({"qid": tape_queries.schema["qid"]})
        sampled = tape_queries.filter(pl.col("split") == split).select("qid")
        if (sampled.is_empty() or sampled.join(signed, on="qid", how="anti").height
                or (split == "np500" and sampled.height != signed.height)):
            raise ValueError(f"{target}: generator draw roster differs from the signed query panel")
    np_db = pl.concat([
        candidates[name].filter("from_db").select("qid", "key") for name in ("np500-table", PERM)
    ], how="vertical_relaxed")
    for split in (*TRAIN_SPLITS, *PANELS):
        query = queries[split]
        expected = candidates[split].filter(~pl.col("from_db")).select(*IDENTITY).sort(*IDENTITY)
        if split == "h1-k128":
            if expected.height:
                raise ValueError("H1 has no registered generator tape")
            continue
        is_training = split in TRAIN_SPLITS
        if is_training:
            source = rollouts.roster.filter(pl.col("split") == split).drop("split")
            selected = query
            if split == "fit":
                bad_pair = (
                    (pl.col("scans").list.len() == 0)
                    | (pl.col("scans").list.len() != pl.col("wrong_scans").list.len())
                    | (pl.col("scans").list.set_difference("generator_scans").list.len() > 0)
                    | (pl.col("scans").list.n_unique() != pl.col("scans").list.len())
                    | (pl.col("wrong_scans").list.n_unique() != pl.col("wrong_scans").list.len())
                )
                if query.filter(bad_pair).height:
                    raise ValueError("fit: compared spectra must preserve matched widths inside generator queries")
                selected = query.drop("scans").rename({"generator_scans": "scans"})
            selected = selected.select(*source.columns).cast(source.schema)
            joined = selected.join(source, on=["qid", "owner", "truth_key", "formula"], how="left", validate="1:1",
                                   suffix="_receipt")
            if joined.filter(~pl.col("scans").eq(pl.col("scans_receipt")).fill_null(False)).height:
                raise ValueError(f"{split}: judge queries do not match signed generator acquisition roles")
        native = candidates[split].filter("from_db") if split not in ("np500-table", PERM) else np_db
        raw = rollouts.issued(split if is_training else HELD_SPLITS[split])
        projection = project_issued(raw, query, native, training=is_training).select(*IDENTITY).sort(*IDENTITY)
        if expected.is_duplicated().any() or not expected.equals(projection.cast(expected.schema)):
            raise ValueError(f"{split}: generated roles differ from the issued sampled rollout projection")
        if split in ("fit", "np500-table", PERM) and (expected.is_empty() or native.is_empty()):
            raise ValueError(f"{split} requires both usable generator samples and DB roles")


def prepare(args) -> None:
    from casmi.specworld.contracts import SpecWorldConfig
    from scripts.specworld.judge_panels import _pack_issued, _roles, _signed_queries, joint_native
    from scripts.specworld.physics_data import FitData

    out = _unsealed(args.out)
    files = {
        "physics_checkpoint": args.physics_checkpoint,
        "physics_fit_report": args.physics_checkpoint.with_name("fit.json"),
        "physics_held_report": args.physics_held_report,
        "generator_checkpoint": args.generator_checkpoint,
        "generator_rollouts": args.generator_dir / "generator-rollouts.parquet",
        "generator_rollout_receipt": args.generator_dir / "generator-rollout-receipt.json",
        "generator_training_queries": args.generator_dir / "training-queries.parquet",
    }
    inputs = {name: binding(path) for name, path in files.items()}
    physics_fit = json.loads(_unsealed(files["physics_fit_report"]).read_text())
    physics_held = json.loads(_unsealed(files["physics_held_report"]).read_text())
    checkpoint = inputs["physics_checkpoint"]["digest"]
    release = physics_fit.get("format")
    if release not in PHYSICS_RELEASES or any(
        report.get("format") != release or report.get("max_cuts") != 3 or report.get("checkpoint") != checkpoint
        for report in (physics_fit, physics_held)
    ):
        raise ValueError("physics fit and held receipts must bind the same three-cut checkpoint")
    proof = json.loads(_unsealed(files["generator_rollout_receipt"]).read_text())
    _verify_tape_receipt(proof, inputs)
    cfg = SpecWorldConfig()
    fit_data = FitData(max_cuts=3)
    if physics_fit.get("fit_binding") != fit_data.binding:
        raise ValueError("physics fit receipt binds another V4 acquisition and graph roster")
    rollouts = open_rollouts(
        files["generator_rollouts"], files["generator_training_queries"], proof,
        expected_corpus=fit_data.binding["corpus"],
    )
    queries = training_queries(rollouts.roster, fit_data)
    panels, _ = joint_native(max_cuts=3)
    queries.update({name: _signed_queries(name, panel) for name, panel in panels.items()})
    native = {name: native_training_roles(queries[name], fit_data, cfg.top_k_db) for name in TRAIN_SPLITS}
    native.update({
        name: _roles(panel, queries[name], None, cfg.top_k_db, 0).drop("slot", "is_true")
        for name, panel in panels.items()
    })
    np_db = pl.concat([native[name].select("qid", "key") for name in ("np500-table", PERM)], how="vertical_relaxed")
    distinct = {}
    for split in (*TRAIN_SPLITS, *HELD_SPLITS):
        is_training = split in TRAIN_SPLITS
        drawn = rollouts.issued(split if is_training else HELD_SPLITS[split])
        db = np_db if split in ("np500-table", PERM) else native[split]
        distinct[split] = project_issued(drawn, queries[split], db, training=is_training)
    out.mkdir(parents=True, exist_ok=False)
    tagged = pl.concat([drawn.with_columns(pl.lit(split).alias("split")) for split, drawn in distinct.items()])
    packed = _pack_issued(tagged, out / "generated-pack")
    inputs["generated_pack_header"] = binding(packed.store.path / "packed.json")
    inputs.update({
        f"generated_pack_{path.stem}": binding(path)
        for path in packed.store.path.glob("*.npy")
    })
    candidates = {}
    for name, db in native.items():
        if name in distinct:
            generated = packed.rows.filter(pl.col("split") == name)
            offset = len(fit_data.graph.store.atom_off) - 1 if name in TRAIN_SPLITS else (
                len(panels[name].graph.store.atom_off) - 1
            )
            candidates[name] = attach_draws(db, generated, queries[name], offset)
        else:
            candidates[name] = attach_draws(db, db.head(0), queries[name], 0)
    verify_projection(rollouts, queries, candidates)
    splits, counts = {}, {}
    sampled = dict(rollouts.draws.group_by("split").agg(pl.col("qid").n_unique()).iter_rows())
    for name, query in queries.items():
        roster, slots = out / f"{name}-roster.parquet", out / f"{name}-slots.parquet"
        query.write_parquet(roster)
        candidates[name].write_parquet(slots)
        splits[name] = {"queries": binding(roster), "candidates": binding(slots)}
        generated = candidates[name].filter(~pl.col("from_db"))
        counts[name] = {
            "queries": len(query),
            "generator_queries": sampled.get(HELD_SPLITS.get(name, name), 0),
            "db": int(candidates[name]["from_db"].sum()),
            "generated": len(generated),
            "generated_exact_queries": generated.filter("is_true")["qid"].n_unique(),
        }
    counts["fit"]["matched_acquisition_pairs"] = int(queries["fit"]["scans"].list.len().sum())
    receipt.write(out / "plan.json", {
        "format": FORMAT, "v4_audit": binding(AUDIT),
        "provider": binding(Path(__file__).with_name("judge_panels.py")) | {"module": "scripts.specworld.judge_panels"},
        "upstream_inputs": inputs, "splits": splits, "counts": counts,
    })
    print(json.dumps(counts, indent=2))


def _verify_tape_receipt(proof: dict, bindings: dict) -> None:
    if (
        proof.get("inputs", {}).get("generator_checkpoint") != bindings["generator_checkpoint"]["digest"]
        or proof.get("outputs", {}).get("generator_rollouts") != bindings["generator_rollouts"]["digest"]
        or proof.get("outputs", {}).get("training_queries") != bindings["generator_training_queries"]["digest"]
    ):
        raise ValueError("generator rollout receipt does not bind the current checkpoint, ledger and training queries")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physics-checkpoint", required=True, type=Path)
    parser.add_argument("--physics-held-report", required=True, type=Path)
    parser.add_argument("--generator-checkpoint", required=True, type=Path)
    parser.add_argument("--generator-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
