"""Stage the frozen four- and five-reader W1 K128 evaluations on one counted store."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from casmi import disk, receipt, usage
from casmi.setrank_nomination import nominate
from scripts.iso_unified import evaluate, pack_w1, score
from scripts.setrank import current_w1, union_w1
from scripts.setrank.current_w1 import ID, ROWS, current_rows
from scripts.setrank.union_w1 import ARCHIVES, CHANNELS, hit_rows

EXPERIMENT = Path("tmp/iso_unified_20261124")
LEGACY_EVAL = EXPERIMENT / "eval/w1"
LEGACY_TABLE = EXPERIMENT / "w1-packed"
LEGACY_EVIDENCE = EXPERIMENT / "scorer-input-v2/w1/evidence.json"
RECOVERY = EXPERIMENT / "w1-recovery/report.json"
SLATES = ("four", "five")


def replay(data: Path, out: Path) -> dict[str, dict]:
    """Rebuild only the fifth-reader order from the signed inputs of the original replay."""
    base, frozen_queries, authority, inputs = pack_w1.load_slates(data)
    q, native, source_paths, _ = current_rows(data)
    if not q.select("qid", "metric_key", spectra="scans").equals(frozen_queries):
        raise ValueError("current physical acquisition ledger changed")
    native = native.select(*ID, "mkey", "formula", "row", "source", "score", "ll", "r_cell", "spec_min")
    physical = pl.read_parquet(data / ROWS, columns=ID)
    for name, (relative, channels) in ARCHIVES.items():
        path = data / relative
        scores = pl.read_parquet(path, columns=[*ID, *channels])
        if not scores.select(ID).equals(physical):
            raise ValueError(f"{name}: archived W1 channel row order changed")
        native = native.join(scores, on=ID, how="left", validate="1:1")
        source_paths[name] = path
    for name, path in source_paths.items():
        pack_w1.signed(path, authority[name])
    native = native.with_columns(pl.when(pl.col(c) > 0).then(pl.col(c)).alias(c)
                                 for c in ("anb_wmean", "lib_sim_max"))
    five = (nominate(native, (*CHANNELS, "fwd_ll")).rename({"score": "kin2"})
            .with_columns(score=-pl.col("nomination_rank").cast(pl.Float32)))
    base = base.rename({"source_row": "row"})
    five = five.select(base.columns)
    reach = {arm: hit_rows(q, frame)["qid"].to_list() for arm, frame in zip(SLATES, (base, five), strict=True)}
    previous = score.read(data / RECOVERY)
    old = previous["all"]
    if (len(base), len(five), len(q), len(reach["four"]), len(reach["five"])) != (
        old["union128_length"], old["five128_length"], old["queries"], old["union128_hit"], old["five128_hit"],
    ) or len(set(reach["five"]) - set(reach["four"])) != old["five128_gains"] or len(
        set(reach["four"]) - set(reach["five"])
    ) != old["five128_losses"]:
        raise ValueError("the replay does not reproduce the four-/five-reader K128 recovery counts")
    out.mkdir()
    src = data / pack_w1.NOMINATION / "w1-union-top128-diagnostic.parquet"
    disk.clone(src, out / "four.parquet", keep_times=True)
    five.write_parquet(out / "five.parquet")
    common = {"format": 1, "queries": inputs["w1-current-queries.parquet"], "four": inputs[src.name],
              "source_bindings": authority, "recovery": receipt.file_digest(data / RECOVERY)}
    manifests = {}
    for arm in SLATES:
        readers = CHANNELS if arm == "four" else (*CHANNELS, "fwd_ll")
        body = common | {"readers": list(readers), "cap": 128, "rows": old["union128_length"],
                         "n_queries": len(q), "reach": len(reach[arm]),
                         "slate": receipt.file_digest(out / f"{arm}.parquet")}
        receipt.write(out / f"{arm}.json", body)
        manifests[arm] = body
    return manifests


def check_eval(four: dict, five: dict, shared: dict, recovery: dict) -> None:
    """Pin every original OOF/acquisition input and exact archived MRR before scoring."""
    inputs = {k: v for k, v in four["inputs"].items() if k not in ("union", "union_receipt")}
    if any(five["inputs"].get(k) != v for k, v in inputs.items()):
        raise ValueError("alternate evaluation changed a frozen baseline or acquisition source")
    for arm, hold, name in (("four", four, "union128"), ("five", five, "five128")):
        primary = hold["baseline_rankings"]["primary"]
        if (primary["queries"] != recovery["queries"] or primary["truth_reachable"] != recovery[name + "_hit"]
                or hold["counts"]["rows"] != recovery[name + "_length"]):
            raise ValueError(f"{arm}: held evaluation does not reproduce archived support")
        ranks = primary["mrr_at_25_expected_ties"]
        for scorer in ("w1_e_m1_2q", "w1_e_m1_noprov_2q"):
            if not abs(ranks[scorer] - recovery[name + "_" + scorer]) <= 1e-10:
                raise ValueError(f"{arm}: {scorer} does not reproduce its archived MRR")
    if shared["queries"] != recovery["queries"]:
        raise ValueError("shared packed table changed the W1 query denominator")


def build(data: Path, out: Path, final: Path) -> dict:
    prefix = data / LEGACY_TABLE
    legacy = data / LEGACY_EVAL
    original_evidence = score.read(data / LEGACY_EVIDENCE)
    if (original_evidence["table_files"] != score.evidence_stamps(prefix)
            or original_evidence["slate"] != receipt.file_digest(legacy / "eval.json")):
        raise ValueError("the original W1 table or held evaluator differs from its frozen evidence")
    slates = out / "slates"
    manifests = replay(data, slates)
    shared = out / "shared"
    shared.mkdir()
    alternate = (slates / "five.parquet", slates / "five.json")
    shared_report = pack_w1.build(data, shared, extra=alternate, prefix=prefix)
    evaluation = out / "eval"
    evaluation.mkdir()
    disk.clone(legacy, evaluation / "four", keep_times=True)
    four = score.read(evaluation / "four/eval.json")
    if four["inputs"]["union"] != manifests["four"]["slate"]:
        raise ValueError("the original eval pack used another W1 control slate")
    five = evaluate.prepare(data, "w1", evaluation / "five", w1_nomination=alternate)
    check_eval(four, five, shared_report, score.read(data / RECOVERY)["all"])
    sources = receipt.source_digests() | {m.__name__: receipt.file_digest(Path(m.__file__))["sha256"]
                                         for m in (evaluate, pack_w1, score, current_w1, union_w1)}
    receipt.write(evaluation / "five/eval.json", five | {"sources": sources})
    evidence = out / "evidence"
    evidence.mkdir()
    staged = {}
    for arm in SLATES:
        target = evidence / arm
        target.mkdir()
        projection = score.stage(evaluation / arm, shared, target) | {"table": str((final / "shared").resolve()),
                                                                     "sources": sources}
        if projection["max_candidates"] > 128 or projection["rows"] != manifests[arm]["rows"]:
            raise ValueError(f"{arm}: staged scorer exceeded the registered candidate budget")
        receipt.write(target / "evidence.json", projection)
        staged[arm] = {k: projection[k] for k in ("bags", "rows", "instances", "max_candidates")}
    for name, digest in original_evidence["outputs"].items():
        original = (data / LEGACY_EVIDENCE).parent / name
        if not pl.read_parquet(pack_w1.signed(original, digest)).equals(pl.read_parquet(evidence / "four" / name)):
            raise ValueError(f"the four-reader scorer input changed observations in {name}")
    if (staged["four"]["instances"] != original_evidence["instances"]
            or score.evidence_stamps(prefix) != original_evidence["table_files"]):
        raise ValueError("the four-reader evidence instances changed while adding the alternate slate")
    files = {f"{base}/{arm}/{name}": receipt.file_digest(out / base / arm / name)
             for base, name in (("eval", "eval.json"), ("evidence", "evidence.json")) for arm in SLATES}
    return {"table": str((final / "shared").resolve()), "shared": {k: shared_report[k] for k in (
                "records", "rows", "instances", "queries", "queries_with_candidates", "extension")},
            "arms": {a: staged[a] | {"reach": manifests[a]["reach"], "slate": manifests[a]["slate"]} for a in SLATES},
            "outputs": files | {"shared/build.json": receipt.file_digest(shared / "build.json")}, "sources": sources}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".w1-pair-") as tmp:
        stage = Path(tmp) / "pair"
        stage.mkdir()
        with usage.Scope() as scope:
            result = build(args.data.resolve(), stage, args.out)
        receipt.write(stage / "pair.json", result | {"usage": scope.report()})
        stage.rename(args.out)
    print(json.dumps({k: result[k] for k in ("table", "shared", "arms")} | {"usage": scope.report()}), flush=True)


if __name__ == "__main__":
    main()
