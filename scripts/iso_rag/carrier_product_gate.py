"""Score the guarded carrier-product A/B on sealed H1 and NP500 raw acquisitions."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from casmi import receipt, usage
from scripts.iso_rag.c1_census import checked, read
from scripts.iso_rag.h1_slate_physics import strata
from scripts.iso_unfreeze.held import ID, _part
from scripts.omni_np.evaluate import query_rr, spearman, summaries

ARMS = ("control", "carrier")
FIT_STEPS = 3_424
SCORES = (*ARMS, "control_r_iso", "carrier_r_iso")
PAIRS = (("carrier", "control"), ("carrier_r_iso", "control_r_iso"))
HELD = Path("tmp/iso_unfreeze_20261124/held")
H1_CONDITIONS = Path("tmp/iso_rag_20261125/h1-adduct-physics/slate")
BACKBONE_SHA = "f07f0c89c9b07407beef21fb67e3765b7cdca5748a3f62986ec82336d5a1d3ea"
ROSTER_SHA = "68ba373a4c60f6c3f67cc4e81f1ed8c681ae01d49ebebf2ad4f615018efb3710"
EXCLUSIONS_SHA = "ed3d8a34d2619d08d942028ae32472c27d2d0a5d327145627b8672184446b579"



def raw_source(part: Path, data: Path) -> Path:
    declared = Path(read(part / "build.json")["store"])
    source = declared if declared.is_absolute() else data.resolve().parent / declared
    if not source.resolve().is_relative_to(data.resolve()):
        raise ValueError("held raw acquisitions must address the signed physical data root")
    return source


def evidence_paths(part: Path, raw_store: Path) -> dict[str, Path]:
    paths = {name: part / name for name in ("edges.npz", "count.json", "packed/packed.json")}
    paths.update((str(path.relative_to(part)), path) for path in sorted((part / "spectra").glob("*.npy")))
    if (part / "raw_peaks.npy").is_file():
        paths["raw_peaks.npy"] = part / "raw_peaks.npy"
    else:
        paths["raw/peak_off.npy"] = raw_store / "peak_off.npy"
        paths["raw/meta.parquet"] = raw_store / "meta.parquet"
    return paths


def attest(data: Path, run: Path) -> dict:
    """Freeze native score evidence before training can inform the held read."""
    fit_roster = data / "tmp/iso_unified_20261124/lists-s3-strict"
    fit_manifest = fit_roster / "manifest.json"
    if receipt.file_digest(fit_manifest)["sha256"] != ROSTER_SHA:
        raise ValueError("strict fit roster differs from its registered identity")
    fit_keys = pl.read_parquet(checked(
        fit_roster / "lists_s3.parquet", read(fit_manifest)["outputs"]["lists_s3.parquet"],
    ), columns=["key"])["key"].unique()
    panels = {}
    for name, prepared_name in (("h1", "h1-formula-sharded"), ("np500", "np500")):
        prepared = data / HELD / prepared_name
        manifest = prepared / "manifest.json"
        config = read(manifest)["config"]
        queries = pl.read_parquet(checked(prepared / "queries.parquet", config["queries"]),
                                  columns=["qid", "metric_key", "scans"])
        if queries["metric_key"].is_in(fit_keys.implode()).any():
            raise ValueError(f"{name} exact truth occurs in the registered fit candidate roster")
        acquired = []
        parts = {}
        for part_name in config["parts"]:
            part, _, _ = _part(prepared, part_name)
            evidence = evidence_paths(part, raw_source(part, data))
            if "spectra/off.npy" not in evidence:
                raise ValueError("native matched scorer requires a complete packed spectrum store")
            parts[part_name] = {label: receipt.file_digest(file) for label, file in evidence.items()}
            bags = pl.read_parquet(part / "queries.parquet", columns=["qid", "spectra"])
            if part_name != "perm":
                acquired.append(bags)
            elif bags.join(queries, on="qid", validate="1:1").filter(
                    pl.col("spectra").list.sort() == pl.col("scans").cast(pl.List(pl.Int64)).list.sort()).height:
                raise ValueError("the NP500 wrong-scan control retains a right physical bag")
        native = pl.concat(acquired).sort("qid")
        if not native.select("qid", pl.col("spectra").list.sort()).equals(
            queries.select("qid", pl.col("scans").cast(pl.List(pl.Int64)).list.sort().alias("spectra")).sort("qid")
        ):
            raise ValueError(f"{name} acquired bags differ from the sealed panel roster")
        panels[name] = {"prepared": receipt.file_digest(manifest), "parts": parts, "owners": queries.height}
    result = {"fit_roster": receipt.file_digest(fit_manifest), "panels": panels,
              "source": receipt.source_digests()}
    receipt.write(run / "gate-input.json", result)
    return {name: item["owners"] for name, item in panels.items()}


def fit_contract(checkpoint: Path, backbone: Path, arm: str) -> dict:
    """Require the completed fixed common fit and remove its sole matched intervention."""
    from casmi.isoformer.checkpoints import checkpoint_digest, load_checkpoint, require_frozen_backbone

    bb = receipt.file_digest(backbone)
    if bb["sha256"] != BACKBONE_SHA:
        raise ValueError("carrier gate expects the independently copy-closed Omni V2 final EMA")
    identity = checkpoint_digest(checkpoint)
    saved = load_checkpoint(checkpoint)
    require_frozen_backbone(saved, checkpoint)
    desired = arm == "carrier"
    fit = dict(saved["fit_binding"])
    config = dict(fit["config"])
    model = dict(saved["model_config"])
    source = fit["plan"]["strict_inputs"]
    outcome = read(checkpoint.parent / "result.json")
    if (saved["backbone_sha256"] != bb["sha256"] or config.pop("use_carrier_product") is not desired
            or model.pop("use_carrier_product") is not desired
            or source["roster"]["sha256"] != ROSTER_SHA
            or source["fit_exclusions"]["sha256"] != EXCLUSIONS_SHA
            or config["r_only_weight"] != .5 or outcome["status"] != "done"
            or config["epochs"] != 1 or saved["step"] != FIT_STEPS or outcome["opt_steps"] != FIT_STEPS):
        raise ValueError("checkpoint does not complete the registered exact matched fit")
    if any(name.startswith("carrier_product.") for name in saved["model"]) is not desired:
        raise ValueError("carrier checkpoint parameters do not agree with its active architecture")
    return {"arm": arm, "checkpoint": identity, "backbone": bb, "step": int(saved["step"]),
            "common": fit | {"config": config, "model": model}}


def score(prepared: Path, name: str, ckpt: Path, backbone: Path, out: Path, arm: str,
          gate_input: Path) -> None:
    import torch

    from casmi.isoformer.eval import score_table
    from casmi.omni.evaluate import count_basis

    if not torch.cuda.is_available():
        raise RuntimeError("carrier gate scoring requires an admitted GPU")
    part, config, binding = _part(prepared, name)
    if binding["config"]["panel"] not in ("h1", "np500") or "formula" not in pl.read_parquet_schema(
            part / "table.parquet"):
        raise ValueError("the carrier gate requires a sealed within-formula H1 or NP500 part")
    sealed = read(gate_input)["panels"][binding["config"]["panel"]]
    checked(prepared / "manifest.json", sealed["prepared"])
    raw_store = raw_source(part, Path(binding["config"]["data"]))
    for role, file in evidence_paths(part, raw_store).items():
        checked(file, sealed["parts"][name][role])
    fit = fit_contract(ckpt, backbone, arm)
    base = torch.load(backbone, map_location="cpu", mmap=True, weights_only=True)
    adducts = tuple(base["omni"]["adducts"])
    del base
    counts = read(part / "count.json")
    if counts["basis"] != count_basis(part, adducts):
        raise ValueError("the frozen edge arrays address the wrong physical table")
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as tmp, usage.Scope() as scope:
        path = Path(tmp) / "scores.parquet"
        score_table(ckpt, part, path, mode="fixed-formula-ctx", proposal_path=part / "proposal.parquet",
                    max_units=1, hits=32, backbone_ckpt=backbone, raw_spectra_store=raw_store)
        rows = pl.read_parquet(path)
        truthless = pl.read_parquet(part / "table.parquet", columns=[*ID, "ok"])
        if (not rows.select(ID).equals(truthless.select(ID)) or len(rows) != config["rows"]
                or not rows["scored_by_iso"].equals(truthless["ok"], check_names=False)
                or rows.filter(pl.col("scored_by_iso") & ~pl.all_horizontal(
                    pl.col("score", "r_iso").is_finite().fill_null(False))).height):
            raise ValueError("native score output differs from the sealed roster or has nonfinite scores")
        path.replace(out)
    result = receipt.receipt({"prepared": prepared / "manifest.json", "edges": part / "edges.npz",
                              "count": part / "count.json", "scores": out, "checkpoint": ckpt,
                              "gate_input": gate_input},
                             {"fit": fit, "part": name, "mode": "fixed-formula-ctx", "usage": scope.report()})
    receipt.write(out.with_suffix(".json"), result)


def paired_part(prepared: Path, part_name: str, scores: Path, gate_input: Path
                ) -> tuple[pl.DataFrame, list[dict], list[Path]]:
    part, _, _ = _part(prepared, part_name)
    rows = pl.read_parquet(part / "labels.parquet")
    witnesses, score_files = [], []
    for arm in ARMS:
        src = scores / arm / f"{part_name}.parquet"
        log = src.with_suffix(".json")
        manifest = read(log)
        witness = manifest["config"]["fit"]
        if (witness["arm"] != arm or manifest["config"]["part"] != part_name
                or manifest["config"]["mode"] != "fixed-formula-ctx"
                or manifest["inputs"]["checkpoint"] != witness["checkpoint"]):
            raise ValueError(f"{src}: wrong registered model arm or score part")
        for role, source in {"prepared": prepared / "manifest.json", "count": part / "count.json",
                             "edges": part / "edges.npz", "scores": src, "gate_input": gate_input}.items():
            checked(source, manifest["inputs"][role])
        raw = pl.read_parquet(src, columns=[*ID, "score", "r_iso", "scored_by_iso"])
        if not raw.select(ID).equals(rows.select(ID)):
            raise ValueError("the scored physical drawing order differs across arms")
        rows = rows.hstack(raw.select(
            pl.when("scored_by_iso").then("score").alias(arm),
            pl.when("scored_by_iso").then("r_iso").alias(f"{arm}_r_iso"),
        ))
        witnesses.append(witness)
        score_files.append(log)
    return rows, witnesses, score_files


def matched_fit(arms: list[dict], prior: list[dict] | None = None) -> None:
    common = []
    for arm in arms:
        fit = arm["common"]
        if not fit["plan"].get("strict_inputs") or not fit["config"].get("strict_pack"):
            raise ValueError("the matched gate requires the sealed Stage 3 fit path")
        # Legacy fallback paths are resolved per snapshot and unused by the strict loader.
        common.append(fit | {"config": {k: v for k, v in fit["config"].items() if k not in {"groups", "sel"}}})
    control, carrier = arms
    if (common[0] != common[1] or control["backbone"] != carrier["backbone"]
            or any(arm["step"] != FIT_STEPS for arm in arms) or control["checkpoint"] == carrier["checkpoint"]
            or (prior is not None and arms != prior)):
        raise ValueError("A/B outputs come from different initializer, update counts or fit recipes")


def bootstrap_queries(queries: pl.DataFrame) -> pl.DataFrame:
    if queries.filter(pl.col("family").is_null() & pl.col("formula").is_null()).height:
        raise ValueError("each held owner needs either a certified family or a formula for resampling")
    # Exact formula conservatively groups the few owners without a certified family.
    return queries.with_columns(family=pl.coalesce(
        pl.lit("family:") + pl.col("family"), pl.lit("formula:") + pl.col("formula"),
    ))


def compare(data: Path, run: Path) -> dict:
    """Join both treatments before reading truth or choosing any evaluation cohorts."""
    gate_input = run / "gate-input.json"
    fit, panels, sources = None, {}, [gate_input]
    for name, prepared_name, expected in (("h1", "h1-formula-sharded", 154), ("np500", "np500", 500)):
        prepared = data / HELD / prepared_name
        manifest = prepared / "manifest.json"
        config = read(manifest)["config"]
        queries = pl.read_parquet(checked(prepared / "queries.parquet", config["queries"])).sort("qid")
        if queries.height != expected or queries["qid"].n_unique() != expected or config["panel"] != name:
            raise ValueError("outer query denominator changed")
        if name == "h1":
            physical = data / H1_CONDITIONS
            receipt_path = physical / "manifest.json"
            strata_table = pl.read_parquet(checked(physical / "queries.parquet",
                                                   read(receipt_path)["outputs"]["queries.parquet"]),
                                          columns=["qid", "query_mass", "adduct", "n_scans"])
            queries = queries.join(strata_table, on="qid", validate="1:1")
            if len(queries) != expected:
                raise ValueError("H1 physical cohort labels address another roster")
            groups = strata(queries)
            sources.append(receipt_path)
        else:
            groups = {"all": pl.lit(True), "tan_ge_08": pl.col("nn_tanimoto") >= .8,
                      "heavy_ge_40": pl.col("heavy") >= 40}
        queries = bootstrap_queries(queries)
        blocks = {}
        for part in config["parts"]:
            rows, seen, score_logs = paired_part(prepared, part, run / "scores" / name, gate_input)
            blocks[part] = rows
            sources.extend(score_logs)
            matched_fit(seen, fit)
            fit = seen
        sources.append(manifest)
        right_rows = pl.concat(list(blocks.values())) if name == "h1" else blocks["right"]
        per = query_rr(queries, right_rows, SCORES)
        if per.height != expected or per["truth_present"].sum() != {"h1": 145, "np500": 482}[name]:
            raise ValueError("outer ranking changed the pre-registered evidence reach")
        block = {"groups": summaries(per, groups, SCORES, PAIRS), "rows": len(right_rows)}
        if name == "np500":
            permuted = blocks["perm"]
            p = query_rr(queries, permuted, SCORES).sort("qid")
            per = per.sort("qid")
            if not per["qid"].equals(p["qid"]):
                raise ValueError("right and wrong acquisitions have different owner denominators")
            all_rows = right_rows.join(permuted, on=[*ID, "mkey", "is_true"], validate="1:1", suffix="_perm")
            if len(all_rows) != len(right_rows) or len(all_rows) != len(permuted):
                raise ValueError("matched NP500 permutation changed exact candidate membership")
            changes = per.with_columns(*(per[c] - p[c] for c in SCORES))
            block["permutation"] = {
                "groups": summaries(p, groups, SCORES, PAIRS),
                "rho_r_iso": {a: spearman(all_rows, (f"{a}_r_iso", f"{a}_r_iso_perm")) for a in ARMS},
                "right_minus_wrong": summaries(changes, groups, SCORES, PAIRS),
            }
        per_path = run / f"{name}-by-query.parquet"
        per.write_parquet(per_path)
        sources.append(per_path)
        panels[name] = block
    deltas = {name: panel["groups"]["all"]["paired_95"]["carrier-control"][0]
              for name, panel in panels.items()}
    h1 = panels["h1"]["groups"]["heavy_minor"]["paired_95"]["carrier-control"][0]
    close = panels["np500"]["groups"]["tan_ge_08"]["paired_95"]["carrier-control"][0]
    interaction = panels["np500"]["permutation"]["right_minus_wrong"]["all"]["paired_95"]["carrier-control"][0]
    gate = {"passed": min(deltas.values()) >= .02 and h1 > 0 and close > 0 and interaction > 0,
            "all_owner_deltas": deltas, "h1_heavy_minor_delta": h1, "np500_close_delta": close,
            "np500_right_minus_wrong_delta": interaction}
    result = receipt.receipt({"frozen_held_outputs": sources}, {"fit": fit, "panels": panels, "gate": gate})
    receipt.write(run / "gate.json", result)
    return panels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("score")
    for name in ("prepared", "checkpoint", "backbone", "out", "gate-input"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--part", required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    for name in ("attest", "read"):
        stage = commands.add_parser(name)
        stage.add_argument("--data", type=Path, required=True)
        stage.add_argument("--run", type=Path, required=True)
    a = parser.parse_args()
    if a.command == "score":
        score(a.prepared, a.part, a.checkpoint, a.backbone, a.out, a.arm, a.gate_input)
    elif a.command == "attest":
        print(attest(a.data, a.run))
    else:
        panels = compare(a.data, a.run)
        print({name: panel["groups"]["all"] for name, panel in panels.items()})


if __name__ == "__main__":
    main()
