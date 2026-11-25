"""Adapt the frozen W1 masked-C3 miss cohort without opening its truth drawings."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from casmi import receipt
from casmi.aligned.feedback_contract import read_json, require_digest
from scripts.analog_ctx.eval_pack import W1 as SHORTLIST

UNIFIED = Path("tmp/iso_unified_20261124")
RECOVERY = UNIFIED / "w1-recovery"
W1_NATIVE = UNIFIED / "eval/w1"
W1_EVIDENCE = UNIFIED / "scorer-input-v2/w1/evidence.json"
W1_SOURCE = Path("splits/queries.parquet")
ISSUED = Path("eval_lists/v1")
SPEC = Path("tmp/spec2fp_20261124")
RAG = Path("tmp/iso_rag_20261124")
ANALOG_GUARD = Path("tmp/analog_ctx_20261124/coverage/coverage.json")
GUARD = Path("tmp/simdata_20261124/guard-v2")
C3 = Path("tmp/c3_search_20261124/inputs")
TARGET = "catalogue_same_formula_historical_pool_no_hit"
COUNTS = {"e180": 335, "pub": 134, "np": 1}
FIT_SHA256 = "d54b085699d0ca34bb43c69288ee37f49f42ee4a343d50b5cc7e49ffa0d955d2"
CAP = 8
DRAW = ["qid", "ik14"]
SEEDS = ["panel", "qid", "source", "rank", "mkey", "smiles", "formula", "score"]


def _digest(entry: dict) -> dict:
    return {k: entry[k] for k in ("bytes", "sha256")}


def _cohort(data: Path) -> tuple[pl.DataFrame, dict, dict]:
    freeze = data / RECOVERY / "report.json"
    signed = read_json(freeze)
    path = require_digest(data / RECOVERY / "queries.parquet", signed["output"])
    work = (pl.read_parquet(path, columns=["qid", "pool", "cls", "loss_stage"])
            .filter(loss_stage=TARGET).sort("qid"))
    if (work["qid"].is_duplicated().any() or not (work["cls"] == "C3").all()
            or dict(work.group_by("pool").len().iter_rows()) != COUNTS):
        raise ValueError("W1 masked-C3 miss denominator changed")
    historical = data / ISSUED / "queries.parquet"
    source = require_digest(historical, signed["binding"]["inputs"]["historical_manifest"])
    metadata = read_json(data / ISSUED / "build.json")
    if _digest(metadata["outputs"][source.name]) != receipt.file_digest(source):
        raise ValueError("W1 observed formula table is outside the frozen issue archive")
    base = work.select("qid", subset="pool").with_columns(panel=pl.lit("w1"), pool=pl.lit("w1_c3"))
    return base, signed, {"cohort": receipt.file_digest(freeze), "cohort_rows": signed["output"],
                          "issue_queries": receipt.file_digest(source),
                          "issue_manifest": receipt.file_digest(data / ISSUED / "build.json")}


def _native(data: Path, cohort: pl.DataFrame, freeze: dict) -> tuple[pl.DataFrame, pl.DataFrame, dict, dict]:
    evidence_path = data / W1_EVIDENCE
    evidence = read_json(evidence_path)
    held = require_digest(data / W1_NATIVE / "eval.json", evidence["slate"])
    authority = read_json(held)
    if authority["inputs"]["source_queries"] != freeze["binding"]["inputs"]["queries"]:
        raise ValueError("W1 native evidence uses another query release")
    bags_path = require_digest(data / W1_NATIVE / "bags.parquet", authority["outputs"]["bags.parquet"])
    packed_path = require_digest(evidence_path.with_name("bags.parquet"), evidence["outputs"]["bags.parquet"])
    bags = pl.read_parquet(bags_path, columns=["bag_id", "qid", "spectra"]).sort("bag_id")
    if (bags["qid"].is_duplicated().any() or bags["bag_id"].is_duplicated().any()
            or not pl.read_parquet(packed_path).sort("bag_id").equals(bags.select("bag_id", "spectra"))):
        raise ValueError("W1 packed acquisitions differ from the qid/bag crosswalk")
    impact_path = data / RAG / "fit-impact/manifest.json"
    impact = read_json(impact_path)
    facts = require_digest(impact_path.with_name("w1-query-flags.parquet"), impact["outputs"]["w1-query-flags.parquet"])
    if (impact["inputs"]["w1_bags"] != authority["outputs"]["bags.parquet"]
            or impact["inputs"]["native_w1"] != evidence["slate"]):
        raise ValueError("W1 copy quarantine uses another bag or score-evidence generation")
    flags = pl.read_parquet(facts, columns=["bag_id", "qid", "exclude_from_strict_w1"])
    observed = pl.read_parquet(data / ISSUED / "queries.parquet", columns=["qid", "pool", "w1_formula"]).select(
        "qid", subset="pool", formula="w1_formula")
    queries = (cohort.join(bags, on="qid", validate="1:1").join(flags, on=["qid", "bag_id"], validate="1:1")
               .join(observed, on=["qid", "subset"], validate="1:1").sort("qid"))
    if len(queries) != len(cohort):
        raise ValueError("a W1 query has no native acquisitions, observed formula metadata or quarantine flag")
    return queries, bags, authority, {"native_evidence": receipt.file_digest(evidence_path), "native_eval": evidence["slate"],
                                      "native_bags": authority["outputs"]["bags.parquet"],
                                      "copy_quarantine": receipt.file_digest(impact_path),
                                      "copy_flags": impact["outputs"]["w1-query-flags.parquet"],
                                      "quarantined_queries": int(queries["exclude_from_strict_w1"].sum())}


def _embargo(data: Path, freeze: dict) -> tuple[pl.Series, dict]:
    guard_path = data / GUARD / "manifest.json"
    guard = read_json(guard_path)
    raw = freeze["binding"]["inputs"]["queries"]
    if guard["inputs"][str(W1_SOURCE)] != raw:
        raise ValueError("the outer key embargo addresses another W1 query release")
    path = require_digest(guard_path.with_name("outer-keys.parquet"), guard["outputs"]["outer-keys.parquet"])
    c3_path = data / C3 / "panels.json"
    release = read_json(data / C3 / "manifest.json")
    require_digest(c3_path, release["inputs"][str(c3_path.resolve())])
    c3 = read_json(c3_path)
    keys = require_digest(c3_path.with_name("guard_keys.parquet"), _digest(c3["outputs"]["guard_keys.parquet"]))
    blocked = pl.concat([pl.read_parquet(path, columns=["metric_key"])["metric_key"],
                         pl.read_parquet(keys, columns=["mkey"])["mkey"]]).unique().sort()
    if not blocked.str.contains(r"^[A-Z]{14}$").fill_null(False).all():
        raise ValueError("the signed outer and clean-z reference embargo contains invalid metric keys")
    require_digest(data / W1_SOURCE, raw)
    return blocked, {"guard": receipt.file_digest(guard_path), "outer_keys": guard["outputs"]["outer-keys.parquet"],
                     "c3_panel": receipt.file_digest(c3_path), "c3_keys": receipt.file_digest(keys), "w1_queries": raw}


def _rank(rows: pl.DataFrame, source: str, tie_order: str | None = None, *, cap: int = CAP) -> pl.DataFrame:
    if tie_order is None:
        by, desc = ["qid", "score", "mkey", "smiles"], [False, True, False, False]
    else:
        by, desc = ["qid", tie_order, "mkey", "smiles"], [False] * 4
    selected = (rows.sort(by, descending=desc, nulls_last=True)
                .unique(["qid", "mkey"], keep="first", maintain_order=True)
                .group_by("qid", maintain_order=True).head(cap))
    return selected.with_columns(panel=pl.lit("w1"), source=pl.lit(source), qid=pl.col("qid").cast(pl.Int64),
                                 rank=pl.col("mkey").cum_count().over("qid").cast(pl.Int64),
                                 score=pl.col("score").cast(pl.Float64)).select(SEEDS)


def _issued_db(data: Path, qids: pl.LazyFrame, issue_queries: dict) -> tuple[pl.LazyFrame, dict]:
    build = read_json(data / ISSUED / "build.json")
    if _digest(build["outputs"]["queries.parquet"]) != issue_queries:
        raise ValueError("W1 DB drawings come from another issued query release")
    stamp = _digest(build["outputs"]["rows.parquet"])
    path = require_digest(data / ISSUED / "rows.parquet", stamp)
    rows = (pl.scan_parquet(path).filter((pl.col("source") == "listed") & pl.any_horizontal(
        pl.col("in_pubchem", "in_coconut", "in_lotus").fill_null(False)))
            .select(*DRAW, "formula", archive_key="metric_key", archive_smiles="issued_smiles",
                    historical="w1_score", archive_rank="w1_raw_rank")
            .join(qids, on="qid", how="semi"))
    return rows, stamp


def _served_db(data: Path, qids: pl.DataFrame, blocked: pl.Series, issue_queries: dict) -> tuple[pl.DataFrame, dict]:
    """Use the signed served DB order without opening any offline score roster."""
    rows, stamp = _issued_db(data, qids.select("qid").lazy(), issue_queries)
    eligible = (rows.rename({"archive_key": "mkey", "archive_smiles": "smiles", "historical": "score"})
                .filter(~pl.col("mkey").is_in(blocked.implode()) & pl.col("mkey").str.contains(r"^[A-Z]{14}$")
                        & pl.col("smiles").str.len_chars().gt(0) & pl.col("score").is_finite()
                        & (pl.col("archive_rank") > 0))
                .collect())
    selected = _rank(eligible, "db_w1_historical", "archive_rank")
    return selected, {"issue_manifest": receipt.file_digest(data / ISSUED / "build.json"),
                      "exact_issued_rows": stamp, "eligible_drawings": len(eligible),
                      "selection": "guarded listed DB drawings in plain W1 rank across served formulas"}


def _db(data: Path, qids: pl.DataFrame, blocked: pl.Series, freeze: dict, guards: dict, *,
        cap: int = CAP) -> tuple[pl.DataFrame, dict]:
    release = data / SPEC / "v2-scores/score.json"
    score = read_json(release)
    manifest = score["panels"]["w1"]
    if score["model"]["sha256"] != FIT_SHA256:
        raise ValueError("the W1 Spec2FP score does not come from the fixed v2 reader")
    pack = read_json(require_digest(data / SPEC / "eval/w1/pack.json", manifest["pack"]))["inputs"]
    signed = freeze["binding"]["inputs"]
    if (pack["queries"] != signed["queries"] or pack["label_keys"] != signed["rows"]
            or pack["guard"] != guards["guard"]):
        raise ValueError("Spec2FP W1 does not bind the registered shortlist key, query or outer guard")
    score_path = require_digest(release.with_name("w1.parquet"), manifest["output"])
    shortlist = require_digest(data / SHORTLIST, pack["roster"])
    q = qids.select("qid").lazy()
    rows = (pl.scan_parquet(shortlist).select(*DRAW, "formula", "smiles").join(q, on="qid", how="semi"))
    spec = (pl.scan_parquet(score_path).select(*DRAW, "formula", "mkey", spec="spec2fp")
            .join(q, on="qid", how="semi"))
    old, historical = _issued_db(data, q, signed["historical_manifest"])
    common = (old.join(rows, on=[*DRAW, "formula"], how="inner", validate="1:1")
              .join(spec, on=[*DRAW, "formula"], how="inner", validate="1:1").collect())
    exact = common.filter((pl.col("mkey") == pl.col("archive_key")) & (pl.col("smiles") == pl.col("archive_smiles"))
                          & pl.col("smiles").str.len_chars().gt(0)
                          & pl.col("mkey").str.contains(r"^[A-Z]{14}$"))
    eligible = exact.filter(~pl.col("mkey").is_in(blocked.implode()) & pl.col("spec").is_finite()
                            & pl.col("historical").is_finite() & (pl.col("archive_rank") > 0))
    arms = (_rank(eligible.with_columns(score=pl.col("spec")), "db_spec2fp", cap=cap),
            _rank(eligible.with_columns(score=pl.col("historical")), "db_w1_historical", "archive_rank", cap=cap))
    return pl.concat(arms), {"shortlist": pack["roster"], "exact_issued_rows": historical,
                            "spec2fp_receipt": receipt.file_digest(release), "spec2fp_pack": manifest["pack"],
                            "spec2fp_scores": manifest["output"], "model": score["model"],
                            "physical_join_rows": len(common), "exact_drawings": len(exact),
                            "eligible_common_drawings": len(eligible),
                            "selection": "same signed W1 DB drawings across all served hypotheses; historical plain-W1 order",
                            "historical_exposure": "original W1 reference and training ancestry outside the strict Spec2FP fit audit"}


def _analogs(data: Path, queries: pl.DataFrame, bags: pl.DataFrame, authority: dict, guards: dict,
             blocked: pl.Series) -> tuple[pl.DataFrame, dict]:
    location = data / RAG / "eval-w1-input"
    path = location / "input.json"
    meta = read_json(path)
    roles = meta["exact_library"]["copy_roles"]
    coverage = data / ANALOG_GUARD
    if (meta["format"] != "iso-rag-input-v1" or roles["source_queries"] != guards["w1_queries"]
            or roles["c3"] != guards["c3_panel"] or meta["native_evidence"] != receipt.file_digest(data / W1_EVIDENCE)
            or read_json(require_digest(coverage, meta["analog_guard"]))["guard"]["guard"] != guards["guard"]):
        raise ValueError("the historical W1 donor ledger differs from the guarded native W1 evidence")
    tables = meta["tables"]
    store = meta["stores"]
    for role, rel in (("query_store", "corpus/spectra_store"), ("reference_store", "library/spectra_store")):
        if Path(store[role]["path"]).resolve() != (data / rel).resolve():
            raise ValueError(f"W1 {role} physical row ordinals address another spectrum store")
    if store["query_store"]["files"]["meta.parquet"] != authority["inputs"]["spectrum_metadata"]:
        raise ValueError("W1 donor query metadata is outside the frozen acquisition namespace")
    source = require_digest(location / tables["donors"]["path"], tables["donors"]["digest"])
    donor = pl.read_parquet(source).join(queries.select("bag_id", "qid", "spectra"), on="bag_id", validate="m:1")
    if (donor.select("qid", "key").is_duplicated().any() or donor.select("qid", "rank").is_duplicated().any()
            or donor["rank"].null_count() or (donor["rank"] >= CAP).any() or (donor["lib_row"] < 0).any()
            or not donor.select(pl.col("spectra").list.contains(pl.col("query_row")).fill_null(False).all()).item()
            or not donor["sim"].is_finite().all()):
        raise ValueError("W1 donor key or acquisition does not address its registered query bag")
    eligible = donor.filter(~pl.col("key").is_in(blocked.implode()))
    active_scans = bags["spectra"].explode(empty_as_null=False).drop_nulls().unique()
    if eligible["lib_row"].is_in(active_scans.implode()).any():
        raise ValueError("W1 reference reuses an active native query acquisition")
    ref_meta = require_digest(data / "library/spectra_store/meta.parquet", store["reference_store"]["files"]["meta.parquet"])
    owners = (pl.scan_parquet(ref_meta, row_index_name="lib_row").select(pl.col("lib_row").cast(pl.Int64),
                 pl.col("mol_id").cast(pl.Int64)).filter(pl.col("lib_row").is_in(eligible["lib_row"].unique().implode())).collect())
    structures = tables["reference_structures"]
    atlas = pl.read_parquet(require_digest(location / structures["path"], structures["digest"])).rename({"metric_key": "key"})
    bound = (eligible.join(owners, on="lib_row", how="left", validate="m:1")
             .join(atlas, on=["mol_id", "key", "formula"], how="left", validate="m:1"))
    if bound["smiles"].null_count() or bound["mol_id"].null_count():
        raise ValueError("W1 donor drawings differ from their signed physical reference owners")
    result = bound.select(panel=pl.lit("w1"), qid=pl.col("qid").cast(pl.Int64), source=pl.lit("spectral"),
                          rank=pl.col("rank").cast(pl.Int64) + 1, mkey="key", smiles="smiles",
                          formula="formula", score=pl.col("sim").cast(pl.Float64))
    return result, {"iso_rag": receipt.file_digest(path), "donors": tables["donors"]["digest"],
                    "reference_structures": structures["digest"], "library_meta": receipt.file_digest(ref_meta),
                    "original_slots": len(donor), "exact_key_vetoes": len(donor) - len(eligible),
                    "eligible_slots": len(result), "covered_queries": result["qid"].n_unique(),
                    "selection": "candidate-blind W1 Iso-RAG spectra, signed copy replay and additional exact key veto",
                    "rank": "original zero-based spectral rank plus one; key vetoes do not renumber slots",
                    "scope": "same-series exclusion of every retained analogue was not established"}


def w1_inputs(data: Path, *, db_cap: int = CAP) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Return observed W1 hypotheses, eligible seed lanes and content bindings before labels."""
    if type(db_cap) is not int or db_cap < 1:
        raise ValueError("W1 DB cap must be a positive integer")
    cohort, freeze, binding = _cohort(data)
    queries, bags, authority, native = _native(data, cohort, freeze)
    blocked, guards = _embargo(data, freeze)
    active = queries.filter(~pl.col("exclude_from_strict_w1"))
    db, db_proof = _db(data, active.select("qid"), blocked, freeze, guards, cap=db_cap)
    analogs, analog_proof = _analogs(data, active, bags, authority, guards, blocked)
    rows = pl.concat([db, analogs]).sort("qid", "source", "rank")
    if rows["mkey"].is_in(blocked.implode()).any():
        raise ValueError("W1 seeds crossed the signed exact-key embargo")
    output = queries.select("panel", pl.col("qid").cast(pl.Int64), "pool", "subset", "formula", "spectra",
                            "exclude_from_strict_w1")
    return output, rows, binding | {"native": native, "guard": guards, "db": db_proof, "spectral": analog_proof,
                                    "db_cap": db_cap,
                                    "denominator": COUNTS, "observed_formula": "metadata only; no oracle formula choice"}


def w1_live_inputs(data: Path, requested: pl.Series, *, served_only: bool = False) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Project requested bags by qid from the entire frozen W1 slate without its loss strata or truths."""
    if requested.n_unique() != len(requested) or requested.null_count():
        raise ValueError("the live W1 gate must select distinct known query IDs")
    source = data / RECOVERY / "report.json"
    freeze = read_json(source)
    issued = require_digest(data / ISSUED / "queries.parquet", freeze["binding"]["inputs"]["historical_manifest"])
    roster = (pl.scan_parquet(issued).select("qid", subset="pool")
              .filter(pl.col("qid").is_in(requested.implode()))
              .with_columns(panel=pl.lit("w1"), pool=pl.lit("w1_all")).collect())
    if len(roster) != len(requested) or roster["qid"].is_duplicated().any():
        raise ValueError("live W1 query gate points outside the signed issue roster")
    queries, bags, authority, native = _native(data, roster, freeze)
    blocked, guards = _embargo(data, freeze)
    active = queries.filter(~pl.col("exclude_from_strict_w1"))
    db, db_proof = (_served_db(data, active.select("qid"), blocked, freeze["binding"]["inputs"]["historical_manifest"])
                    if served_only
                    else _db(data, active.select("qid"), blocked, freeze, guards))
    analogs, analog_proof = _analogs(data, active, bags, authority, guards, blocked)
    seeds = pl.concat([db, analogs])
    if seeds["mkey"].is_in(blocked.implode()).any():
        raise ValueError("live benchmark seeds crossed the registered metric-key holdout")
    chosen = queries.select("panel", pl.col("qid").cast(pl.Int64), "pool", "subset", "formula", "spectra",
                            "exclude_from_strict_w1")
    return chosen, seeds, {"authority": receipt.file_digest(source), "issue": receipt.file_digest(issued),
                           "native": native, "guard": guards, "db": db_proof, "spectral": analog_proof}


def w1_truths(data: Path, queries: pl.DataFrame, *, binding: dict) -> pl.DataFrame:
    """Open and bind evaluation labels after the W1 proposals are sealed."""
    cohort, _, label_authority = _cohort(data)
    if any(binding.get(k) != v for k, v in label_authority.items()):
        raise ValueError("W1 late labels use a different signed cohort or issue release than the proposals")
    identity = ["panel", "qid", "pool"]
    wanted = cohort.select("panel", pl.col("qid").cast(pl.Int64), "pool").sort("qid")
    if not wanted.equals(queries.select(identity).sort("qid")):
        raise ValueError("W1 proposals do not preserve the registered masked-C3 query denominator")
    path = data / ISSUED / "queries.parquet"
    labels = pl.read_parquet(path, columns=["qid", "pool", "key", "smiles", "formula"]).select(
        pl.col("qid").cast(pl.Int64), subset="pool", mkey="key", smiles="smiles", formula="formula")
    answer = wanted.join(cohort.select(pl.col("qid").cast(pl.Int64), "subset"), on="qid", validate="1:1").join(
        labels, on=["qid", "subset"], validate="1:1")
    verifier = (pl.read_parquet(data / RECOVERY / "queries.parquet", columns=["qid", "truth_key", "truth_formula"])
                .with_columns(pl.col("qid").cast(pl.Int64)).join(answer, on="qid", validate="1:1"))
    if (len(verifier) != len(wanted) or not verifier["mkey"].equals(verifier["truth_key"])
            or not verifier["formula"].equals(verifier["truth_formula"])
            or not answer["mkey"].str.contains(r"^[A-Z]{14}$").fill_null(False).all()
            or not (answer["smiles"].str.len_chars() > 0).fill_null(False).all()):
        raise ValueError("W1 truth identities differ from the sealed C3 cohort")
    return answer.select(*identity, "smiles", "mkey", "formula").sort("qid")
