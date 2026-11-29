"""Issue frozen v7-fix lists after changing q within occupied top-formula hypothesis slots.

Run "prepare" before inference to export blind (qid, ik14, smiles, formula, q, prior)
score support. "oracle" reads exact held-key headroom without a fit. "read" takes
one (qid, ik14, q_delta) Parquet per panel or lane from --scores. q_delta uses
the incumbent teacher-forced likelihood scale.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

KEYS = ("qid", "ik14")
COMPOSITION = "tmp/kaggle_v8_composition_20261128"
PANEL_RUN = "tmp/kaggle_v8_20261128/v7fix-slotfill-append"
WEIGHT_FILE = "kaggle/casmi-writer-c2-slotfill-safe/slot_fill.json"
LANES = tuple(f"lane-{n}" for n in range(7))
PANELS = (*LANES, "h1", "np500")
WORKER_COMMIT = "3687b589"
WORKER_REL = "scripts/kaggle/v8_writer_cpu_frozen.py"
WORKER_SHA = "cd5fc1c2be810da647398da7088d115d4a18f6b49df0d6ec9d3bb7855d79143b"
SLOT_SHA = "82aa0228de96a5b12919c0950dd093719a49a32b9eb2819b61a1877632501a76"
SUBMIT_SHA = "9f5bcc5514d895441d0a84c583b43df41957a93fc22a2495e8bb86253ba5fe2d"
WEIGHTS_SHA = "89f1e23321ab52cb7f454b64804f45d6ee74008eed909866cdbdde671e41f7c7"
PANEL_SHA = "1547a47d14a730ad59e005f9897d31c8b5de3694353a43a7b8b3dfb9c86627f7"
PANEL_SEALS = {
    "h1": "155cecc2ba910d47e9758ded693444a8a5b6e0a49bd20340bf5fbaa4e2e31a44",
    "np500": "0160f1eaef516fdfe696c8e04d16f243d1287a30d3094836f12ff83d98708e60",
}


def bound(path: Path, expected: str | dict) -> Path:
    from casmi import receipt
    from casmi.specworld.data import check_unsealed

    path = check_unsealed(path)
    actual = receipt.file_digest(path)
    if (actual["sha256"] if isinstance(expected, str) else actual) != expected:
        raise ValueError(f"frozen artifact changed: {path}")
    return path


@dataclass(frozen=True)
class Panel:
    ranked: Path
    slots: Path
    issued: Path
    answers: Path | None = None
    rr: Path | None = None
    formulas: Path | None = None
    queries: Path | None = None
    library: Path | None = None


def inputs(data: Path, name: str) -> Panel:
    if name in LANES:
        n = LANES.index(name)
        v8 = data / COMPOSITION
        root = v8 / "w1-refit-v2/writer-cpu"
        known = root / "issued" / f"lane{n}-v7fix_oof"
        work = root / "factorial/work" / f"lane{n}-v7fix_oof-actual"
        return Panel(v8 / "w1-comparator-v2" / name / "stage2.parquet",
                     work / "slot_fill.parquet", known / "issued.parquet",
                     rr=known / "rr.parquet", formulas=work / "flags.parquet")
    base = data / PANEL_RUN / ("h1" if name == "h1" else "np500-right")
    run = base / "scores"
    scores = json.loads(bound(run / "scores.json", PANEL_SEALS[name]).read_text())
    plan = json.loads(bound(base / "plan.json", scores["plan"]).read_text())
    manifest = json.loads(bound(run / "manifest.json", scores["outputs"]["manifest.json"]).read_text())
    return Panel(bound(Path(plan["ranked"]), manifest["inputs"]["ranked"]),
                 bound(run / "base-slots.parquet", manifest["outputs"]["base-slots.parquet"]),
                 bound(run / "base-issued.parquet", scores["outputs"]["base-issued.parquet"]),
                 answers=bound(run / "base-answers.parquet", manifest["outputs"]["base-answers.parquet"]),
                 queries=bound(base / "queries.parquet", plan["outputs"]["queries.parquet"]),
                 library=data / COMPOSITION / "frozen/data/corpus/structures.parquet")


def library_heads(panel: Panel, raw: pl.DataFrame, ranking: pl.LazyFrame) -> pl.DataFrame:
    """Pin direct-library heads even when the writer classifies them as hypotheses."""
    if panel.library is None:
        heads = (pl.read_parquet(panel.issued, columns=["qid", "ik14", "pos", "member"])
                 .filter((pl.col("pos") == 1) & ~pl.col("member")).drop_nulls("ik14").select(KEYS))
        return (ranking.filter(pl.col("in_library")).select(KEYS)
                .join(heads.lazy(), on=KEYS, how="semi").collect(engine="streaming"))
    # These archives omit in_library in ranked.parquet. The exact training-library
    # identities from their shared frozen corpus safely cover every direct hit.
    heads = archived_literals(panel.issued, False).select("qid", smiles=pl.col("smiles").list.first())
    keys = (pl.scan_parquet(panel.library).select(ik14=pl.col("train_ik14s").explode(empty_as_null=True))
            .drop_nulls("ik14").unique())
    return (raw.filter(~pl.col("member")).select(*KEYS, "smiles").lazy()
            .join(heads.lazy(), on=["qid", "smiles"], how="semi")
            .join(keys, on="ik14", how="semi").select(KEYS).collect(engine="streaming"))


def slot_rows(panel: Panel) -> pl.DataFrame:
    """Join each frozen listed drawing to its source formula, including nonwinning groups."""
    raw = pl.read_parquet(panel.slots).with_columns(pl.col("qid").cast(pl.Int64))
    ranking = pl.scan_parquet(panel.ranked).with_columns(pl.col("qid").cast(pl.Int64))
    if panel.formulas is not None:
        formulas = pl.read_parquet(panel.formulas, columns=["qid", "formula"]).with_columns(pl.col("qid").cast(pl.Int64))
    else:
        # Same order as the frozen writer's top_formulas.
        formulas = (ranking.group_by("qid").agg(
            pl.col("formula").sort_by("score", "ik14", descending=[True, False]).first()
        ).collect())
    listed = (ranking.select(*KEYS, "formula").join(
        raw.filter(~pl.col("written")).select(KEYS).lazy(), on=KEYS, how="semi"
    ).collect(engine="streaming"))
    pins = library_heads(panel, raw, ranking).with_columns(library_head=pl.lit(True))
    raw = (raw.join(listed, on=KEYS, how="left", maintain_order="left", validate="1:1")
           .join(formulas.rename({"formula": "served_formula"}), on="qid", how="left",
                 validate="m:1", maintain_order="left")
           .join(pins, on=KEYS, how="left", validate="1:1", maintain_order="left")
           .with_columns(formula=pl.when("written").then("served_formula").otherwise("formula"),
                         library_head=pl.col("library_head").fill_null(False)))
    if raw.select(pl.any_horizontal(pl.col("formula").is_null(), pl.col("served_formula").is_null()).any()).item():
        raise ValueError("a frozen slot row is missing its listed or served formula")
    return raw.with_columns(in_scope=(~pl.col("member") | pl.col("written")) &
                            ~pl.col("library_head") &
                            (pl.col("formula") == pl.col("served_formula")))


def eligible() -> pl.Expr:
    return pl.col("in_scope") & pl.col("q").is_finite().fill_null(False)


def apply_scores(raw: pl.DataFrame, scores: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Absent corrections leave the incumbent q in place and are counted."""
    scores = scores.select(*KEYS, pl.col("q_delta").cast(pl.Float64)).with_columns(pl.col("qid").cast(pl.Int64))
    need = raw.filter(eligible()).select(KEYS)
    if scores.select(KEYS).is_duplicated().any() or not scores["q_delta"].is_finite().fill_null(False).all():
        raise ValueError("score tape requires unique drawing keys and finite q_delta")
    if scores.join(need, on=KEYS, how="anti").height:
        raise ValueError("q_delta outside finite top-formula hypothesis support")
    changed = raw.join(scores, on=KEYS, how="left", maintain_order="left", validate="1:1")
    changed = changed.with_columns(q=pl.col("q") + pl.col("q_delta").fill_null(0))
    if changed.filter(pl.col("q_delta").is_not_null() & ~pl.col("q").is_finite()).height:
        raise ValueError("q_delta overflows incumbent q")
    return changed.drop("q_delta"), {"eligible": need.height, "scored": scores.height,
                                    "unscored": need.height - scores.height}


def arm_slots(raw: pl.DataFrame, weights, *, scores: pl.DataFrame | None = None,
              oracle: pl.DataFrame | None = None) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Use the archived scoring function with a refill restricted to incumbent occupied scope."""
    from casmi.absent import slotfill

    if (scores is None) == (oracle is None):
        raise ValueError("select one of scored or oracle")
    baseline = slotfill.serve(raw, weights)
    keep = eligible()
    if scores is not None:
        changed, coverage = apply_scores(raw, scores)
        features = slotfill.features(changed)
        if not baseline.select(KEYS).equals(features.select(KEYS)):
            raise ValueError("slot feature order differs across q arms")
        evidence = slotfill.score(features, weights)
    else:
        wanted = raw.filter(keep).select(KEYS)
        if oracle.select(KEYS).is_duplicated().any() or oracle.join(wanted, on=KEYS, how="anti").height:
            raise ValueError("oracle truth keys must be distinct and eligible")
        labels = baseline.select(KEYS).join(oracle.with_columns(truth=pl.lit(True)),
                                            on=KEYS, how="left", maintain_order="left", validate="1:1")
        evidence = labels["truth"].fill_null(False).cast(pl.Float64).to_numpy()
        coverage = {"eligible": wanted.height, "truth_candidates": oracle.height}
    fixed = baseline["slot_fill"].to_numpy()
    mask = baseline.select(keep).to_series().to_numpy()
    trial = slotfill.refill(baseline["qid"].to_numpy(), fixed, mask, evidence)
    return (baseline.select(*KEYS, "smiles", score="slot_fill"),
            baseline.select(*KEYS, "smiles").with_columns(score=trial), coverage)


def panel_owners(data: Path) -> pl.DataFrame:
    base = data / "tmp/issued_cell_panel_20261129"
    seal = json.loads(bound(base / "frozen.json", PANEL_SHA).read_text())
    return pl.read_parquet(bound(base / "owners.parquet", seal["output"]))


def truth_owners(data: Path, name: str, panel: Panel, registry: pl.DataFrame) -> pl.DataFrame:
    if name in LANES:
        from scripts.specworld.formula_picker_panels import W1_LEDGER, W1_SHA256

        base = pl.read_parquet(panel.rr).rename({"rank": "archive_rank", "rr": "archive_rr"})
        labels = registry.filter(panel="W1").select("qid", "truth_key", "pc_true", "catalogue_true")
        drawings = (pl.read_parquet(bound(data / W1_LEDGER, W1_SHA256),
                                    columns=["qid", "truth_key", "truth_smiles"])
                    .with_columns(pl.col("qid").cast(pl.Int64)))
        owners = (base.join(labels, on="qid", validate="1:1", how="left")
                  .join(drawings, on=["qid", "truth_key"], how="left", validate="1:1"))
        if owners["truth_smiles"].null_count():
            raise ValueError("owner is missing a signed W1 truth drawing")
    elif name == "h1":
        owners = registry.filter(panel="H1").select(
            "qid", "family", "cls", "truth_key", "pc_true", "catalogue_true",
            archive_rank="rank", archive_rr="issued_rr",
        ).with_columns(exact=pl.lit(True), draws_unverified=pl.lit(False))
        if owners.height != 154:
            raise ValueError("incomplete H1 truth roster")
    else:
        from scripts.kaggle.v7fix_np500_blind_ranker import BLIND_SHA
        from scripts.kaggle.v7fix_slotfill_np500 import SHELF_SHA, TRUTH, TRUTH_SHA
        from scripts.specworld.read_union_incumbent import ROOT

        shelf = data / ROOT / "incumbent-plus/np500-shelf"
        stamp = json.loads(bound(shelf / "manifest.json", SHELF_SHA).read_text())
        families = pl.read_parquet(bound(shelf / "queries.parquet", stamp["outputs"]["queries.parquet"]),
                                   columns=["qid", "truth_key", "family"])
        truth = pl.read_parquet(bound(data / TRUTH, TRUTH_SHA), columns=["molecule_id", "key"]).rename({"key": "truth_key"})
        blind = data / PANEL_RUN / "np500-blind"
        seal = json.loads(bound(blind / "manifest.json", BLIND_SHA).read_text())
        physical = pl.read_parquet(bound(blind / "right/queries.parquet", seal["outputs"]["right/queries.parquet"]))
        if not physical.select("qid", "spectra").sort("qid").equals(pl.read_parquet(panel.queries).sort("qid")):
            raise ValueError("writer NP500 owner or ordered physical spectra differ from blinded right view")
        owners = (physical.select("qid", "molecule_id")
                  .join(truth, on="molecule_id", validate="1:1")
                  .join(families, on=["qid", "truth_key"], validate="1:1")
                  .with_columns(pl.col("qid").cast(pl.Int64), exact=pl.lit(True), draws_unverified=pl.lit(False)))
        literal = bound(data / "tmp/verifier_20261122/np500/query_list.parquet",
                        "5466a68c18761c613d04ff3a9f8706a0b2f202bd2445da83141f0675a207f736")
        drawings = pl.read_parquet(literal, columns=["key", "smiles"]).rename({"key": "truth_key", "smiles": "truth_smiles"})
        owners = owners.join(drawings, on="truth_key", how="left", validate="1:1")
        if owners.height != 500 or owners["truth_smiles"].null_count():
            raise ValueError("incomplete NP500 truth roster or exact target spelling")
    if owners.select(pl.any_horizontal(pl.col("truth_key").is_null(), pl.col("family").is_null()).any()).item():
        raise ValueError("owner is missing a signed truth or family")
    return owners


def _keyed(smiles: list[str], workers: int) -> dict[str, str]:
    from casmi.chem import metric_keys

    unique = sorted(set(smiles))
    if not unique:
        return {}
    return dict(zip(unique, (key.decode("ascii") for key in metric_keys(unique, workers)), strict=True))


def truth_candidates(raw: pl.DataFrame, owners: pl.DataFrame, workers: int) -> pl.DataFrame:
    from casmi.chem import keys_sharing

    need = raw.filter(eligible()).select(*KEYS, "smiles").join(owners.select("qid"), on="qid", how="semi")
    if need.is_empty():
        return need.select(KEYS)
    if "truth_smiles" in owners.columns:
        keys = keys_sharing(need["smiles"], owners["truth_smiles"], workers,
                            groups=need["qid"], target_groups=owners["qid"])
        need = need.with_columns(metric_key=pl.Series(np.char.decode(keys, "ascii")))
    else:
        keyed = _keyed(need["smiles"].to_list(), workers)
        need = need.with_columns(pl.col("smiles").replace_strict(keyed).alias("metric_key"))
    return (need
            .join(owners.select("qid", "truth_key"), on="qid", validate="m:1")
            .filter(pl.col("metric_key") == pl.col("truth_key")).select(KEYS))


def issuance_ranks(owners: pl.DataFrame, base: pl.DataFrame, arm: pl.DataFrame, workers: int) -> pl.DataFrame:
    keyed = _keyed([sm for table in (base, arm) for row in table["smiles"] for sm in row if sm], workers)

    def ranks(table: pl.DataFrame, suffix: str) -> pl.DataFrame:
        rows = owners.select("qid", "truth_key").join(table, on="qid", how="left", validate="1:1", maintain_order="left")
        if rows["smiles"].null_count():
            raise ValueError("issuer omitted held owners")
        rank = []
        for key, guessed in rows.select("truth_key", "smiles").iter_rows():
            distinct = list(dict.fromkeys(keyed[s] for s in guessed if s and keyed[s]))
            rank.append(distinct.index(key) + 1 if key in distinct[:25] else None)
        return rows.select("qid").with_columns(pl.Series(f"{suffix}_rank", rank, dtype=pl.Int32)).with_columns(
            (1 / pl.col(f"{suffix}_rank")).fill_null(0.).alias(f"{suffix}_rr"))

    return (owners.join(ranks(base, "base"), on="qid", validate="1:1")
            .join(ranks(arm, "arm"), on="qid", validate="1:1")
            .with_columns(delta=pl.col("arm_rr") - pl.col("base_rr")))


def archived_literals(path: Path, lane: bool) -> pl.DataFrame:
    t = pl.read_parquet(path).with_columns(pl.col("qid").cast(pl.Int64))
    if lane:
        t = t.sort("qid", "pos").group_by("qid", maintain_order=True).agg("smiles")
    return t.select("qid", "smiles").sort("qid")


def summary(rows: pl.DataFrame) -> dict:
    from scripts.iso_unified.evaluate import paired

    if not rows.height:
        return {"queries": 0}
    base_head = pl.col("base_rank").eq(1).fill_null(False)
    arm_head = pl.col("arm_rank").eq(1).fill_null(False)
    improved, hurt = rows.filter(pl.col("delta") > 0), rows.filter(pl.col("delta") < 0)
    return {"queries": rows.height, "base": rows["base_rr"].mean(), "arm": rows["arm_rr"].mean(),
            **paired(rows["delta"].to_numpy(), rows["family"].to_numpy(), draws=5000),
            "rescues": improved.height, "rescue_rr": float(improved["delta"].sum()),
            "harms": hurt.height, "harm_rr": float(-hurt["delta"].sum()),
            "correct_heads": rows.filter(base_head).height,
            "correct_head_damage": rows.filter(base_head & ~arm_head).height,
            "new_correct_heads": rows.filter(~base_head & arm_head).height}


def cells(rows: pl.DataFrame) -> dict:
    if "pc_true" not in rows.columns:
        return {"all": summary(rows)}
    conditions = {
        "all": pl.lit(True),
        "exact": pl.col("exact"),
        "exact_verified_draws": pl.col("exact") & ~pl.col("draws_unverified"),
        "hard_present": pl.col("catalogue_true") & ~pl.col("base_rank").eq(1).fill_null(False),
        "hard_present_issued": pl.col("catalogue_true") & (pl.col("base_rank") > 1),
        "genuinely_pubchem_absent_c3": (pl.col("cls") == "C3") & ~pl.col("pc_true"),
        "genuinely_pubchem_absent_all": ~pl.col("pc_true"),
    }
    return {name: summary(rows.filter(condition)) for name, condition in conditions.items()}


def _frozen_fill(work: Path, weights_path: Path, answers_path: Path | None) -> None:
    from casmi.absent import slotfill

    raw = pl.read_parquet(work / "slots.parquet")
    oracle = work / "oracle.parquet"
    kwargs = {"oracle" if oracle.exists() else "scores": pl.read_parquet(
        oracle if oracle.exists() else work / "scores.parquet")}
    base, arm, coverage = arm_slots(raw, slotfill.Weights.load(weights_path), **kwargs)
    if answers_path is not None:
        # Only the original top 100 and the raw slots can enter the frozen answer reader.
        # Occupied positions are invariant, so the original non-slot tail below 100 never enters.
        src = pl.scan_parquet(answers_path).with_columns(pl.col("qid").cast(pl.Int64))
        stock = src.join(base.lazy().select(KEYS), on=KEYS, how="semi").collect(engine="streaming")
        if stock.schema != base.schema or not stock.sort(KEYS).equals(base.sort(KEYS)):
            raise ValueError("native answer score or literal disagrees with the frozen slot calculation")
        ranked = pl.struct("ik14", "smiles", "score").top_k_by(
            ["score", "ik14"], k=100, reverse=[False, True],
        )
        top = (src.group_by("qid").agg(row=ranked).explode("row", empty_as_null=False).unnest("row")
               .join(base.lazy().select(KEYS), on=KEYS, how="anti").collect(engine="streaming"))
        base, arm = pl.concat([base, top]), pl.concat([arm, top])
    for name, frame in (("base", base), ("arm", arm)):
        frame.write_parquet(work / f"{name}-answers.parquet")
    (work / "coverage.json").write_text(json.dumps(coverage))


def _warm_frozen_top(work: Path, workers: int) -> None:
    from casmi.cache import cached_values
    from casmi.eval.candidates import KEY_CACHE, _keys

    # The legacy cache writes only after its last key. Publish smaller parts so
    # a cold archive retry keeps its completed work, using the same key law.
    inputs = []
    for arm in ("base", "arm"):
        rows = pl.scan_parquet(work / f"{arm}-answers.parquet")
        inputs.append(rows.sort("qid", "score", "ik14", descending=[False, True, False], nulls_last=True)
                      .group_by("qid", maintain_order=True).head(100).select("smiles"))
    unique = pl.concat(inputs).unique().sort("smiles").collect()["smiles"]
    for start in range(0, len(unique), 4096):
        block = unique.slice(start, 4096)
        cached_values(KEY_CACHE, block.to_list(), _keys, {"key": pl.String}, workers, chunk=32)
        print(f"frozen NP500 keys {start + len(block)}/{len(unique)}", flush=True)


def _invoke(python: Path, frozen: Path, source: str, command: list[str], workers: int) -> None:
    src = str(frozen / source)
    env = {**os.environ, "PYTHONPATH": src, "CASMI_SRC": src, "PYTHONDONTWRITEBYTECODE": "1",
           "POLARS_MAX_THREADS": str(workers), "RAYON_NUM_THREADS": str(workers),
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    subprocess.run([str(python), "-P", *command], check=True, cwd=frozen, env=env)


def run_panel(data: Path, name: str, out: Path, scores: Path | None, registry: pl.DataFrame,
              worker: Path, workers: int) -> tuple[pl.DataFrame, dict]:
    panel = inputs(data, name)
    owners = truth_owners(data, name, panel, registry)
    raw = slot_rows(panel)
    pinned = raw.filter("library_head")["qid"]
    frozen = data / COMPOSITION / "frozen"
    bound(frozen / "src-writer/casmi/absent/slotfill.py", SLOT_SHA)
    bound(frozen / "src/casmi/submit.py", SUBMIT_SHA)
    weights = bound(data / WEIGHT_FILE, WEIGHTS_SHA)
    python = data / "tmp/lead/h1e2e/run/venv/bin/python"
    stock = archived_literals(panel.issued, name in LANES)
    with TemporaryDirectory(prefix=f".{name}-", dir=out) as scratch:
        work = Path(scratch)
        raw.write_parquet(work / "slots.parquet")
        if scores is None:
            truth_candidates(raw, owners, workers).write_parquet(work / "oracle.parquet")
        else:
            from casmi.specworld.data import check_unsealed

            pl.read_parquet(check_unsealed(scores)).write_parquet(work / "scores.parquet")
        del raw
        _invoke(python, frozen, "src-writer", [str(Path(__file__).resolve()), "_fill", str(work), str(weights),
                                              str(panel.answers or "-")], workers)
        if name == "np500":
            _invoke(python, frozen, "src", [str(Path(__file__).resolve()), "_warm_top", str(work), str(workers)], workers)
        lists = {}
        for arm in ("base", "arm"):
            target = work / f"{arm}-chosen.parquet"
            _invoke(python, frozen, "src", [str(worker), "top", str(work / f"{arm}-answers.parquet"),
                                          str(target), str(workers)], workers)
            lists[arm] = archived_literals(target, False)
        if name in LANES:
            # The v8 CPU writer grafts unchanged stock fallbacks onto the native writer lists.
            fallback = (pl.read_parquet(panel.issued).filter(origin="fallback").sort("qid", "pos")
                        .with_columns(pl.col("qid").cast(pl.Int64))
                        .group_by("qid", maintain_order=True).agg("smiles"))
            for arm, issued in lists.items():
                lists[arm] = pl.concat([issued, fallback]).sort("qid")
        if not lists["base"].equals(stock):
            raise ValueError(f"{name}: frozen CPU replay failed literal baseline parity")
        def issued_heads(table: pl.DataFrame) -> pl.DataFrame:
            return table.filter(pl.col("qid").is_in(pinned.implode())).select("qid", pl.col("smiles").list.first())

        if not issued_heads(lists["base"]).equals(issued_heads(lists["arm"])):
            raise ValueError(f"{name}: an original library head moved")
        results = issuance_ranks(owners, lists["base"], lists["arm"], workers)
        if "archive_rr" in results.columns and not np.allclose(
                results["base_rr"].to_numpy(), results["archive_rr"].to_numpy(), atol=1e-12, rtol=0.):
            raise ValueError(f"{name}: literal rank disagrees with archived RR")
        coverage = json.loads((work / "coverage.json").read_text())
        lists["arm"].write_parquet(out / f"{name}-issued.parquet")
    results.write_parquet(out / f"{name}-rr.parquet")
    return results, {"literal_baseline_parity": True, "nonmember_library_heads_pinned": len(pinned), **coverage}


def main() -> None:
    import sys

    if len(sys.argv) == 4 and sys.argv[1] == "_warm_top":
        _warm_frozen_top(Path(sys.argv[2]), int(sys.argv[3]))
        return
    if len(sys.argv) == 5 and sys.argv[1] == "_fill":
        work, weights, answers = sys.argv[2:]
        _frozen_fill(Path(work), Path(weights), None if answers == "-" else Path(answers))
        return

    from casmi import receipt, usage
    from casmi.specworld.data import check_unsealed

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("prepare", "oracle", "read"))
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scores", type=Path)
    ap.add_argument("--worker", type=Path)
    ap.add_argument("--panel", action="append", choices=PANELS)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if (args.mode == "read") != (args.scores is not None):
        ap.error("read requires --scores. Prepare and oracle take no scores")
    data, out = (check_unsealed(path).resolve() for path in (args.data, args.out))
    names = args.panel or PANELS
    if len(set(names)) != len(names) or not 1 <= args.workers <= min(8, len(os.sched_getaffinity(0))):
        ap.error("panels must be distinct and workers must fit admitted CPU affinity")
    out.mkdir(parents=True, exist_ok=False)
    with usage.Scope() as scope:
        if args.mode == "prepare":
            outputs = {}
            for name in names:
                raw = slot_rows(inputs(data, name))
                path = out / f"{name}.parquet"
                raw.filter(eligible()).select(*KEYS, "smiles", "formula", "q", "prior").write_parquet(path)
                outputs[path.name] = receipt.file_digest(path)
            receipt.write(out / "manifest.json", {"format": "casmi-c2-next-held-targets-v1", "outputs": outputs,
                                                  "source": receipt.file_digest(Path(__file__)), "usage": scope.report()})
            return
        worker = args.worker or data.parent / ".worktrees/kaggle-v8" / WORKER_REL
        if args.worker is None and not worker.exists():
            worker = out / "v8_writer_cpu_frozen.py"
            worker.write_bytes(subprocess.check_output(
                ["git", "show", f"{WORKER_COMMIT}:{WORKER_REL}"], cwd=Path(__file__).resolve().parents[2],
            ))
        worker = bound(worker, WORKER_SHA).resolve()
        score_root = check_unsealed(args.scores) if args.scores is not None else None
        score_manifest = score_root / "manifest.json" if score_root is not None else None
        score_spec = json.loads(score_manifest.read_text()) if score_manifest is not None else None
        if score_spec is not None and (score_spec.get("format") != "casmi-c2-next-held-q-v1"
                                       or set(names) - set(score_spec["panels"])):
            raise ValueError("learned issuance requires the sealed held scores for each requested panel")
        registry = panel_owners(data)
        sections, reports, w1 = {}, {}, []
        for name in names:
            scores = None if score_spec is None else bound(score_root / f"{name}.parquet",
                                                           score_spec["panels"][name]["output"])
            rows, reports[name] = run_panel(data, name, out, scores, registry, worker, args.workers)
            if name in LANES:
                w1.append(rows)
            sections[name] = cells(rows)
            print(name, sections[name]["all"], flush=True)
        if w1:
            pooled = pl.concat(w1)
            if pooled["qid"].is_duplicated().any():
                raise ValueError("one W1 owner appears in multiple lanes")
            sections["pooled_w1"] = cells(pooled)
        z = registry.filter(panel="z_np")
        sections["z_np"] = {
            "queries": z.height, "exact_issued_baseline": int(z["exact_incumbent"].sum()),
            "delta": None, "reason": "signed z_np has no frozen incumbent issuance",
        }
        ship = None
        if args.mode == "read" and set(names) == set(PANELS):
            main_cell = sections["pooled_w1"]["all"]
            ship = (main_cell["delta"] >= .01 and main_cell["ci95"][0] >= -.01 and
                    sections["np500"]["all"]["delta"] >= 0)
        receipt.write(out / "report.json", {
            "format": "casmi-c2-next-literal-slot-replay-v1", "mode": args.mode, "panels": sections,
            "support": reports, "offline_ship_gate": ship,
            "scores": receipt.file_digest(score_manifest) if score_manifest is not None else None,
            "frozen_cpu_writer": receipt.file_digest(worker), "driver": receipt.file_digest(Path(__file__)),
            "usage": scope.report(),
        })


if __name__ == "__main__":
    main()
