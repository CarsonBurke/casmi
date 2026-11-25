"""Seal a fixed-width W1 control and verified beam injection pair, then read late truth keys."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_feedback_verify import NEIGHBOR_PROTOCOL, STAGE, signed
from scripts.editsearch.c3_neighbor_beam import FORMAT as BEAM_FORMAT
from scripts.editsearch.c3_neighbor_w1 import w1_truths
from scripts.iso_unified.evaluate import expected_rr, paired
from scripts.iso_unified.score import evidence_stamps

PAIR = Path("tmp/iso_unified_20261124/w1-pair")
BEAM = Path("tmp/c3_neighbor_beam_20261125")
SLATES = Path("tmp/c3_neighbor_20261125/slates")
FORMAT = "c3-w1-beam-injection-v1"
ID = ("bag_id", "qid", "ik14")
KEY = ("bag_id", "qid", "key")
NATIVE = (*ID, "formula", "row", "rank", "ok")
K, TOP = 128, 25


def _paths(data: Path) -> dict[str, Path]:
    pair, beam = data / PAIR, data / BEAM
    return {
        "pair": pair / "pair.json", "eval": pair / "eval/four/eval.json",
        "evidence": pair / "evidence/four/evidence.json", "base": pair / "shared",
        "draws": beam / "first/draws.json", "verify": beam / "first-score/scores.json",
        "graph": beam / "first-stage/stage.json", "slates": data / SLATES / "slates.json",
    }


def _dense(rows: pl.DataFrame, start: int, cap: int) -> bool:
    return not rows.group_by("bag_id").agg(
        pl.len().alias("n"), pl.col("rank").min().alias("lo"),
        pl.col("rank").max().alias("hi"), pl.col("rank").n_unique().alias("nu"),
    ).filter((pl.col("lo") != start) | (pl.col("hi") != pl.col("n") + start - 1)
             | (pl.col("n") != pl.col("nu")) | (pl.col("n") > cap)).height


def inject(base: pl.DataFrame, beam: pl.DataFrame, width: int = K) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Put a fixed exact-key-deduped beam prefix behind the highest retained incumbent rows."""
    if (not _dense(base, 0, width) or base.select(KEY).is_duplicated().any()
            or base.select(ID).is_duplicated().any() or beam.select(KEY).is_duplicated().any()
            or beam.select(ID).is_duplicated().any()):
        raise ValueError("the incumbent or beam violates signed rank or drawing uniqueness")
    extra = beam.join(base.select(KEY), on=KEY, how="anti", maintain_order="left")
    if extra.join(base.select(ID), on=ID, how="semi").height:
        raise ValueError("one drawing ID addresses different exact keys")
    size = extra.group_by("bag_id").len().rename({"len": "_n_extra"})
    candid = base.join(size, on="bag_id", how="left", validate="m:1").with_columns(pl.col("_n_extra").fill_null(0))
    drop = candid.filter(pl.col("rank") >= width - pl.col("_n_extra")).drop("_n_extra")
    kept = candid.filter(pl.col("rank") < width - pl.col("_n_extra")).drop("_n_extra")
    before = kept.group_by("bag_id").len().rename({"len": "_prefix"})
    suffix = (extra.sort("bag_id", "rank").join(before, on="bag_id", how="left", validate="m:1")
              .with_columns(rank=pl.col("_prefix").fill_null(0) + pl.col("rank").cum_count().over("bag_id") - 1)
              .drop("_prefix").select(kept.columns))
    result = pl.concat([kept, suffix]).sort("bag_id", "rank")
    if not _dense(result, 0, width):
        raise ValueError("beam injection overfilled or left a hole in the served rank positions")
    return result, suffix, drop


def sources(data: Path) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, dict[str, Path]]:
    path = _paths(data)
    pair = read_json(path["pair"])["outputs"]
    base = path["base"]
    for role, rel in (("eval", "eval/four/eval.json"), ("evidence", "evidence/four/evidence.json")):
        require_digest(path[role], pair[rel])
    path["base_build"] = require_digest(base / "build.json", pair["shared/build.json"])
    frozen, evidence = read_json(path["eval"]), read_json(path["evidence"])
    if (evidence["slate"] != pair["eval/four/eval.json"] or Path(evidence["table"]).resolve() != base.resolve()
            or evidence["table_files"] != evidence_stamps(base)):
        raise ValueError("W1 control no longer points at the exact counted graph and spectrum generation")
    path["bags"] = require_digest(path["evidence"].with_name("bags.parquet"), evidence["outputs"]["bags.parquet"])
    path["control"] = require_digest(path["evidence"].with_name("lists_s3.parquet"), evidence["outputs"]["lists_s3.parquet"])
    path["eval_bags"] = require_digest(path["eval"].with_name("bags.parquet"), frozen["outputs"]["bags.parquet"])
    path["eval_rows"] = require_digest(path["eval"].with_name("lists_s3.parquet"), frozen["outputs"]["lists_s3.parquet"])
    bags = pl.read_parquet(path["eval_bags"], columns=["bag_id", "qid", "spectra"])
    base_input = pl.read_parquet(path["control"])
    control = pl.read_parquet(path["eval_rows"], columns=[*ID, "key", "formula", "rank", "ok"])
    if (len(bags) != evidence["bags"] or bags["qid"].is_duplicated().any() or bags["bag_id"].is_duplicated().any()
            or not bags.select("bag_id", "spectra").equals(pl.read_parquet(path["bags"]))
            or not control.select(c for c in NATIVE if c != "row").equals(base_input.drop("row"))):
        raise ValueError("W1 evaluation and native packed candidate identities or acquisitions differ")
    control = control.with_columns(base_input["row"])
    if (not control["ok"].all() or control.select("bag_id", "qid").unique().join(
            bags.select("bag_id", "qid"), on=["bag_id", "qid"], how="anti").height):
        raise ValueError("an incumbent drawing has no admitted W1 bag or packed graph")
    compact = pl.read_parquet(base / "table.parquet", columns=["qid", "ik14", "mkey", "formula", "row", "ok"])
    if control.select("qid", "ik14", "key", "formula", "row", "ok").join(
            compact.rename({"mkey": "key"}), on=["qid", "ik14", "key", "formula", "row", "ok"], how="anti").height:
        raise ValueError("W1 native candidate rows differ from the signed graph table")

    ledger, graph, verifier = (read_json(path[role]) for role in ("draws", "graph", "verify"))
    if (ledger["config"]["format"] != BEAM_FORMAT or ledger["config"]["phase"] != "first"
            or graph["format"] != STAGE or graph["config"]["scope"] != "neighbor"
            or verifier["config"]["protocol"] != NEIGHBOR_PROTOCOL
            or verifier["inputs"]["stage"] != receipt.file_digest(path["graph"])
            or graph["inputs"]["draws"] != receipt.file_digest(path["draws"])
            or graph["inputs"]["slates"] != ledger["inputs"]["slates"]):
        raise ValueError("verifier, graph stage or fixed first-round issue is outside the verified K8 beam")
    require_digest(path["slates"], ledger["inputs"]["slates"])
    config = read_json(path["slates"])
    path["cohort"] = signed(path["slates"].with_name("queries.parquet"), config["outputs"]["queries.parquet"])
    path["arms"] = signed(path["draws"].with_name("arms.parquet"), ledger["outputs"]["arms.parquet"])
    path["draw_rows"] = signed(path["draws"].with_name("candidates.parquet"), ledger["outputs"]["candidates.parquet"])
    signed(path["verify"].with_name("candidates.parquet"), ledger["outputs"]["candidates.parquet"])
    path["beam_scores"] = signed(path["verify"].with_name("scores.parquet"), verifier["outputs"]["scores.parquet"])
    path["beam_table"] = signed(path["graph"].with_name("table.parquet"), graph["outputs"]["table.parquet"])
    path["beam_queries"] = signed(path["graph"].with_name("queries.parquet"), graph["outputs"]["queries.parquet"])
    path["beam_map"] = signed(path["graph"].with_name("query-map.parquet"), graph["outputs"]["query-map.parquet"])
    cohort = pl.read_parquet(path["cohort"]).filter(panel="w1").cast({"qid": pl.UInt32})
    cross = bags.join(cohort.select("qid", "exclude_from_strict_w1", beam_scans="spectra", observed="formula"),
                      on="qid", validate="1:1")
    if (cross.height != sum(config["config"]["w1"]["denominator"].values())
            or not cross["beam_scans"].equals(cross["spectra"])):
        raise ValueError("the beam and native W1 scored acquisition rosters are different")
    top = (pl.read_parquet(path["arms"]).filter(
           pl.col("panel").eq("w1") & pl.col("arm").eq("first") & pl.col("round").eq(1) & pl.col("rank").is_between(1, TOP))
           .join(pl.read_parquet(path["draw_rows"]), on=["panel", "qid", "ik14"], how="left", validate="1:1")
           .join(pl.read_parquet(path["beam_scores"]), on=["panel", "qid", "mkey", "smiles"], how="left", validate="1:1")
           .join(pl.read_parquet(path["beam_map"]), on=["panel", "qid"], how="left", validate="m:1")
           .cast({"qid": pl.UInt32, "rank": pl.UInt32})
           .join(cross, on="qid", how="left", validate="m:1")
           .join(pl.read_parquet(path["beam_queries"]).rename({"qid": "native_qid", "spectra": "staged_scans"}),
                 on="native_qid", how="left", validate="m:1")
           .join(pl.read_parquet(path["beam_table"]).rename({"qid": "native_qid"}),
                 on=["native_qid", "ik14"], how="left", validate="1:1"))
    if (not top.select((pl.col("spectral").is_finite() & (pl.col("formula") == pl.col("observed"))
                       & ~pl.col("exclude_from_strict_w1") & (pl.col("staged_scans") == pl.col("spectra"))
                       & pl.col("ok") & pl.col("row").is_not_null()
                       & pl.col("mkey").str.contains(r"^[A-Z]{14}$")).fill_null(False).all()).item()
            or not _dense(top, 1, TOP)):
        raise ValueError("a top-25 beam nominee lacks a verified formula, key, score, graph or exact W1 acquisitions")
    beam = top.rename({"mkey": "key"}).select(*control.columns, "move")
    return bags, control, beam, cohort, {role: p for role, p in path.items() if role != "base"}


def stage(data: Path, out: Path) -> dict:
    with usage.Scope() as scope:
        bags, base, beam, cohort, paths = sources(data)
        mixed, added, dropped = inject(base, beam)
        out.parent.mkdir(parents=True, exist_ok=True)
        with _sealed_directory(out) as dest:
            shortlist = ["control", "injected", "added", "dropped", "issued"]
            for name, frame in zip(shortlist, (base, mixed, added, dropped, beam), strict=True):
                frame.write_parquet(dest / f"{name}.parquet")
            bags.write_parquet(dest / "bags.parquet")
            meta = receipt.receipt(paths, {
                "format": FORMAT, "cap": K, "beam_head": TOP, "oracle": False,
                "paths": {k: str(p.resolve()) for k, p in paths.items()},
                "queries": len(bags), "cohort": len(cohort), "control": len(base), "injected": len(mixed),
                "issued": len(beam), "new": len(added), "dropped": len(dropped),
                "changed_queries": added["qid"].n_unique(), "usage": scope.report(),
            })
            meta["outputs"] = {p.name: receipt.file_digest(p) for p in dest.iterdir()}
            receipt.write(dest / "injection.json", meta)
    return meta["config"]


def open_stage(root: Path) -> tuple[dict, dict[str, Path]]:
    meta = read_json(root / "injection.json")
    config = meta["config"]
    if config.get("format") != FORMAT or config["cap"] != K or config["beam_head"] != TOP or config["oracle"]:
        raise ValueError("expected the signed fixed-budget label-free W1 intervention")
    for k, path in config["paths"].items():
        require_digest(Path(path), meta["inputs"][k])
    paths = {name.removesuffix(".parquet"): require_digest(root / name, stamp) for name, stamp in meta["outputs"].items()}
    return meta, paths


def support(bags: pl.DataFrame, base: pl.DataFrame, mixed: pl.DataFrame, changed: pl.DataFrame) -> pl.DataFrame:
    answer = bags.select("bag_id", "truth_key")
    for arm, frame in (("control", base), ("injected", mixed)):
        present = frame.join(answer, on="bag_id", validate="m:1").filter(pl.col("key") == pl.col("truth_key"))
        bags = bags.with_columns(pl.col("bag_id").is_in(present["bag_id"].implode()).alias(f"{arm}_hit"))
    return bags.with_columns(changed=pl.col("bag_id").is_in(changed["bag_id"].implode())).with_columns(
        gained=~pl.col("control_hit") & pl.col("injected_hit"),
        dropped=pl.col("control_hit") & ~pl.col("injected_hit"),
    )


def summary(q: pl.DataFrame, *, scored: bool = False) -> dict:
    def block(rows: pl.DataFrame) -> dict:
        n = len(rows)
        control = int(rows["control_hit"].sum())
        injected = int(rows["injected_hit"].sum())
        changed_before = int(rows.filter("changed")["control_hit"].sum())
        changed_after = int(rows.filter("changed")["injected_hit"].sum())
        info = {"queries": n, "changed": int(rows["changed"].sum()), "control": control, "injected": injected,
                "gained": int(rows["gained"].sum()), "dropped": int(rows["dropped"].sum()),
                "support_oracle_delta": (injected - control) / n,
                "paired_rr_delta_bounds": [-changed_before / n, changed_after / n]}
        if scored:
            delta = rows["rr_delta"].to_numpy()
            info |= {"paired_mrr25": paired(delta, rows["family"].to_numpy()),
                     "new_truth_in_scored_top25": int((delta > 0).sum())}
        return info

    return {"w1": block(q), "w1_470": block(q.filter("in_470"))}


def labels(data: Path, meta: dict, bags: pl.DataFrame) -> pl.DataFrame:
    source = {k: Path(p) for k, p in meta["config"]["paths"].items()}
    q = pl.read_parquet(source["eval_bags"], columns=["bag_id", "qid", "family", "pool", "cls", "truth_key", "truth_formula"])
    cohort = pl.read_parquet(source["cohort"]).filter(panel="w1")
    w1 = read_json(source["slates"])["config"]["w1"]
    answer = w1_truths(data, cohort, binding=w1).cast({"qid": bags.schema["qid"]})
    check = (q.select("qid", "truth_key", "truth_formula", "pool").join(answer, on="qid", validate="1:1")
             .join(cohort.select(pl.col("qid").cast(bags.schema["qid"]), "subset"), on="qid", validate="1:1"))
    if (not q.select("qid", "bag_id").equals(bags.select("qid", "bag_id")) or len(check) != len(cohort)
            or not check["mkey"].equals(check["truth_key"]) or not check["formula"].equals(check["truth_formula"])
            or not check["pool"].equals(check["subset"])):
        raise ValueError("the W1 late label key and stratum crosswalk changed")
    return q.with_columns(in_470=pl.col("qid").is_in(answer["qid"].implode()))


def measure(data: Path, root: Path, out: Path, scores: Path | None = None) -> dict:
    with usage.Scope() as scope:
        meta, paths = open_stage(root)
        bags, base, mixed, extra = (pl.read_parquet(paths[k]) for k in ("bags", "control", "injected", "added"))
        reads = None
        inputs = {"stage": root / "injection.json"}
        if scores is not None:
            from scripts.editsearch.c3_w1_inject_score import open_scores

            reads = open_scores(scores, root, bags, mixed, extra)
            inputs["scores"] = scores / "scores.json"
        q = labels(data, meta, bags)
        per = support(q, base, mixed, extra)
        if reads is not None:
            if per.filter("changed")["control_hit"].any():
                raise ValueError("changed-only score proof requires every changed control to lack the exact truth")
            known = mixed.join(q.select("bag_id", "truth_key"), on="bag_id", validate="m:1").with_columns(
                is_true=(pl.col("key") == pl.col("truth_key")))
            scored = known.join(reads, on=ID, validate="1:1").rename({"score": "rr_delta"})
            per = expected_rr(per, scored, ("rr_delta",))
        result = summary(per, scored=reads is not None)
        out.parent.mkdir(parents=True, exist_ok=True)
        with _sealed_directory(out) as dest:
            per.drop("truth_key", "truth_formula").write_parquet(dest / "per-query.parquet")
            report = receipt.receipt(inputs, {"format": FORMAT, "mode": "exact-changed-delta" if reads is not None else "support",
                                              "cutoff": TOP, "usage": scope.report(), **result})
            report["outputs"] = {"per-query.parquet": receipt.file_digest(dest / "per-query.parquet")}
            receipt.write(dest / "read.json", report)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="phase", required=True)
    stage_p = cmds.add_parser("stage")
    read_p = cmds.add_parser("read")
    read_p.add_argument("--stage", type=Path, required=True)
    read_p.add_argument("--scores", type=Path)
    for cmd in (stage_p, read_p):
        cmd.add_argument("--data", type=Path, default=Path("data"))
        cmd.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.phase == "stage":
        result = stage(a.data.resolve(), a.out.resolve())
    else:
        result = measure(a.data.resolve(), a.stage, a.out.resolve(), a.scores)
    print(result, flush=True)


if __name__ == "__main__":
    main()
