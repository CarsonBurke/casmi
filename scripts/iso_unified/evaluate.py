"""Freeze Stage 3 evaluation slates and read paired standalone rankings on CPU."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from scipy.stats import rankdata

from casmi import receipt, usage
from casmi.chem import formula_mass, morgan_cache, pack_morgan, parse_formula
from casmi.compile_cache import grant
from casmi.fusion import fused
from casmi.metric import grouped_rr
from casmi.queries import read_queries

KEY = ("qid", "ik14")
CANDIDATE_ID = ("bag_id", *KEY, "key", "formula")
PHYSICAL = (*KEY, "key", "formula", "source", "row", "ok")
PANELS = ("w1", "np500", "h1")
MAIN_ADDUCTS = ("[M+H]+", "[M-H]-")
NP = Path("tmp/verifier_20261122/np500")
H1 = Path("tmp/lead/h1e2e")
SIM = Path("tmp/simdata_20261124")
RANKER = Path("tmp/ranker_20261121")
SET = Path("tmp/setrank_20261124")
OMNI = Path("tmp/omni_np_20261124/eval")


@dataclass
class Panel:
    queries: pl.DataFrame
    rows: pl.DataFrame
    inputs: dict[str, Path]
    baselines: tuple[str, ...]
    missing_baselines: dict[str, str]


def signed(path: Path, binding: dict) -> Path:
    if receipt.file_digest(path) != binding:
        raise ValueError(f"frozen input changed: {path}")
    return path


def attach(rows: pl.DataFrame, extra: pl.DataFrame, keys: tuple[str, ...] = KEY) -> pl.DataFrame:
    joined = rows.join(extra, on=keys, how="left", validate="1:1", maintain_order="left")
    if any(joined[c].null_count() for c in extra.columns if c not in keys):
        raise ValueError(f"incomplete frozen candidate alignment on {keys}")
    return joined


def apply_2q(rows: pl.DataFrame, score: str, writer: str, name: str) -> pl.Series:
    """Frozen within-formula +2q over the source scorer's entire finite support."""
    value = rows[score].cast(pl.Float64).to_numpy()
    use = np.flatnonzero(np.isfinite(value))
    out = np.full(len(rows), np.nan)
    if len(use):
        cols = rows[use].select("qid", "formula", score, pl.col(writer).fill_nan(None))
        out[use] = fused(cols, writer, 2.0, [score])[score].to_numpy()
    return pl.Series(name, out)


def read_oof(rows: pl.DataFrame, path: Path, name: str, out: str) -> pl.Series:
    info = json.loads((path / "fit.json").read_text())
    spec = info["spec"]
    target = "noprov" if "noprov" in name else "all"
    if (info["arm"] != name or info.get("release", False) or spec["folds"] != "family"
            or spec["learner"] != "gbdt" or spec["features"] != target or spec["variant"] != "mk"):
        raise ValueError(f"{path} is not the archived family-OOF {name} arm")
    native = np.load(path / "oof.npy", mmap_mode="r", allow_pickle=False)
    if native.shape != (len(info["ladder"]), len(rows)):
        raise ValueError(f"{path} OOF array is not aligned to the native W1 rows")
    return pl.Series(out, np.asarray(native[info["ladder"].index(300)], np.float64))


def load_w1(data: Path, nomination: tuple[Path, Path] | None = None) -> Panel:
    union = data / SET / "w1-union-top128-diagnostic.parquet"
    union_json = data / SET / "w1-union.json"
    if nomination is not None:
        alternate, alternate_json = nomination
        seal = json.loads(alternate_json.read_text())
        official = json.loads(union_json.read_text())
        if seal["four"] != official["slate"]:
            raise ValueError("the alternate W1 slate uses a different four-reader control")
        union, union_json = alternate, alternate_json
    q_path = data / SET / "w1-current-queries.parquet"
    current_json = data / SET / "w1-current.json"
    meta = data / RANKER / "queries.parquet"
    src_q = data / "splits/queries.parquet"
    native = data / RANKER / "rows_full.parquet"
    writer = data / "tmp/omnifull_20261120/readout/cands_base.parquet"
    rows = pl.read_parquet(signed(union, json.loads(union_json.read_text())["slate"])).rename({"mkey": "key"})
    current = json.loads(current_json.read_text())
    # The archived release keyed its outputs by stem, while later writers used the filename.
    q_binding = current["outputs"].get(q_path.name) or current["outputs"][q_path.stem]
    q = pl.read_parquet(signed(q_path, q_binding))
    if nomination is not None and seal["queries"] != q_binding:
        raise ValueError("the alternate W1 slate uses a different acquisition ledger")
    for role, path in (("queries", src_q), ("query_meta", meta), ("rows", native)):
        signed(path, current["binding"]["inputs"][role])
    meta_q = pl.read_parquet(meta, columns=["qid", "truth_formula", "truth_key", "family", "pool", "cls", "member",
                                              "smiles"]).rename({"smiles": "truth_smiles"})
    verify = attach(q, meta_q.rename({k: f"archive_{k}" for k in ("family", "pool", "cls")}), ("qid",))
    for a, b in (("metric_key", "truth_key"), *((k, f"archive_{k}") for k in ("family", "pool", "cls"))):
        if not verify[a].equals(verify[b]):
            raise ValueError(f"W1 query metadata mismatch for {a}")
    q = attach(q.drop("metric_key").rename({"scans": "spectra"}), meta_q.select("qid", "truth_key",
                 "truth_formula", "member", "truth_smiles"), ("qid",))
    q = attach(q, read_queries(src_q).select("qid", "mass"), ("qid",))
    baseline = pl.read_parquet(native, columns=[*KEY, "mkey", "formula"]).cast({"mkey": pl.String})
    q_scores = pl.read_parquet(writer, columns=[*KEY, "c2_q"])
    if not baseline.select(KEY).equals(q_scores.select(KEY)):
        raise ValueError("archived W1 writer q is out of native LightGBM row order")
    baseline = baseline.with_columns(q_scores["c2_q"])
    names = ("e-m1:mk", "e-m1-noprov:mk")
    inputs = {"union": union, "union_receipt": union_json, "queries": q_path, "current_receipt": current_json,
              "query_meta": meta, "source_queries": src_q, "oof_rows": native, "writer_q": writer}
    for name, out in zip(names, ("w1_e_m1", "w1_e_m1_noprov"), strict=True):
        path = data / RANKER / "arms" / name
        inputs[f"{out}_fit"], inputs[f"{out}_predictions"] = path / "fit.json", path / "oof.npy"
        baseline = baseline.with_columns(read_oof(baseline, path, name, out))
        baseline = baseline.with_columns(apply_2q(baseline, out, "c2_q", out + "_2q"))
    arms = ("w1_e_m1_2q", "w1_e_m1_noprov", "w1_e_m1_noprov_2q")
    rows = attach(rows, baseline.select(*KEY, *arms).with_columns(pl.lit(True).alias("archived")), KEY)
    identity = attach(rows.select(*KEY, "formula", "key"), baseline.select(
        *KEY, pl.col("mkey").alias("baseline_key"), pl.col("formula").alias("baseline_formula")))
    if not identity["formula"].equals(identity["baseline_formula"]) or not identity["key"].equals(identity["baseline_key"]):
        raise ValueError("W1 nominee identity differs from the archived LightGBM rows")
    drawings = data / "eval_v2g/shortlist_v3_frag_nosid_f.parquet"
    physical = pl.scan_parquet(drawings).select(*KEY, "smiles").join(rows.lazy().select(KEY), on=KEY, how="semi").collect()
    rows = attach(rows, physical)
    inputs["drawings"] = drawings
    return Panel(q, rows.drop("archived").with_columns(ok=pl.lit(True)), inputs, (*arms, "kin2"), {})


def signed_compact(data: Path, name: str) -> tuple[Path, Path]:
    root = data / SIM / name
    info = json.loads((root / "manifest.json").read_text())["inputs"]
    return tuple(signed(root / f, info[f]) for f in ("queries.parquet", "panel.parquet"))


def align_spectra(a: pl.DataFrame, b: pl.DataFrame) -> None:
    def binding(t):
        return t.select("qid", pl.col("spectra").cast(pl.List(pl.Int64)).list.sort()).sort("qid")
    if not binding(a).equals(binding(b)):
        raise ValueError("packed and registered panel acquisitions differ")


def load_np500(data: Path) -> Panel:
    root = data / OMNI / "np500-db/right"
    packed_q, packed_rows = root / "queries.parquet", root / "table.parquet"
    query_p, panel_p = signed_compact(data, "np500-native")
    truth_p = data / NP / "query_list.parquet"
    q = pl.read_parquet(packed_q)
    align_spectra(q, pl.read_parquet(query_p))
    q = attach(q, pl.read_parquet(truth_p).select("qid", truth_key="key", truth_formula="formula",
                                               truth_smiles="smiles"), ("qid",))
    rows = pl.read_parquet(packed_rows)
    panel = pl.read_parquet(panel_p, columns=[*KEY, "mkey", "is_true", "smiles"])
    coupled = rows.select(*KEY, "mkey", "is_true").sort(KEY)
    if not rows["pool"].eq("db").all() or not coupled.equals(panel.drop("smiles").sort(KEY)):
        raise ValueError("registered np500 panel is not the complete packed DB slate")
    rows = attach(rows, panel.select(*KEY, "smiles"))
    near = data / NP / "nn.parquet"
    q = q.join(pl.read_parquet(near).filter(pl.col("pool") == "db").select("qid", "nn_tanimoto"),
               on="qid", how="left", validate="1:1", maintain_order="left")
    q = q.with_columns(mass=pl.Series([formula_mass(parse_formula(f)) for f in q["truth_formula"]]))
    families = data / SET / "cv/np500.queries.parquet"
    groups = pl.read_parquet(families, columns=["qid", "metric_key", "family"]).rename({"metric_key": "truth_key"})
    q = attach(q, groups, ("qid", "truth_key")).with_columns(pool=pl.lit("np"))
    kin2 = data / NP / "table/scores/kin2_channels.parquet"
    frozen = pl.read_parquet(kin2, columns=[*KEY, "score"]).rename({"score": "kin2"})
    rows = rows.join(frozen, on=KEY, how="left", validate="1:1", maintain_order="left")
    inputs = {"packed_queries": packed_q, "packed_rows": packed_rows, "panel_receipt": panel_p.parent / "manifest.json",
              "registered_queries": query_p, "registered_rows": panel_p, "truth": truth_p, "nearest": near, "kin2": kin2, "family_witness": families}
    return Panel(q, rows.rename({"mkey": "key"}).with_columns(source=pl.lit("np500-db/right")), inputs, ("kin2",),
                 {"w1_e_m1_2q": "no frozen e-m1:mk feature-compatible implementation on this panel",
                  "w1_e_m1_noprov": "no frozen e-m1-noprov feature-compatible implementation on this panel"})


def load_h1(data: Path) -> Panel:
    root = data / OMNI / "h1"
    packed_q, packed_rows = root / "queries.parquet", root / "table.parquet"
    query_p, panel_p = signed_compact(data, "h1-compact")
    truth = data / H1 / "truth.parquet"
    chemistry = data / "splits/panel_policy_fresh.parquet"
    stage2 = data / H1 / "run/stage2/3308800-0.parquet"
    writer = data / H1 / "run/tree/writer/work/rows.parquet"
    q = pl.read_parquet(packed_q)
    align_spectra(q, pl.read_parquet(query_p))
    q = attach(q, pl.read_parquet(truth).rename({"key": "truth_key"}), ("molecule_id",))
    q = q.join(pl.read_parquet(chemistry, columns=["key", "formula", "drawing", "strict_family"]).unique().rename(
        {"key": "truth_key", "formula": "truth_formula", "drawing": "truth_smiles", "strict_family": "family"}), on="truth_key", how="left", validate="m:1",
        maintain_order="left")
    if len(q) != 154 or q["truth_formula"].null_count():
        raise ValueError("H1 truth formula archive does not cover all 154 acquisitions")
    q = q.with_columns(
        mass=pl.Series([formula_mass(parse_formula(f)) for f in q["truth_formula"]]),
        family=pl.when(pl.col("family").is_not_null()).then(pl.concat_str(pl.lit("family:"), pl.col("family")))
        .otherwise(pl.concat_str(pl.lit("qid:"), pl.col("qid"))),
    )
    p = pl.read_parquet(panel_p, columns=[*KEY, "mkey", "is_true", "smiles"])
    rows = attach(pl.read_parquet(packed_rows), p, (*KEY, "mkey", "is_true"))
    tb = pl.read_parquet(stage2, columns=[*KEY, "smiles", "formula", "stage2_score", "omni_total"])
    wl = pl.read_parquet(writer, columns=[*KEY, "writer"]).cast({"qid": tb.schema["qid"]})
    tb = tb.join(wl, on=KEY, how="left", validate="1:1", maintain_order="left")
    tb = tb.with_columns(apply_2q(tb, "stage2_score", "writer", "h1_release_stage2_2q"))
    matched = rows.join(tb, on=(*KEY, "smiles"), how="left", validate="1:1", maintain_order="left")
    if matched["formula"].null_count() or matched.height != p.height:
        raise ValueError("H1 packed hypotheses differ from the licensed archived shortlist")
    inputs = {"packed_queries": packed_q, "packed_rows": packed_rows, "panel_receipt": panel_p.parent / "manifest.json",
              "registered_queries": query_p, "registered_rows": panel_p, "truth": truth, "chemistry": chemistry,
              "stage2": stage2, "writer": writer}
    return Panel(q, matched.rename({"mkey": "key"}).with_columns(source=pl.lit("h1")), inputs,
                 ("h1_release_stage2_2q", "stage2_score", "omni_total"),
                 {"w1_e_m1_2q": "H1 read uses the archived deployed stage2 model, with exact writer +2q postprocess",
                  "w1_e_m1_noprov": "no frozen e-m1-noprov feature-compatible implementation on H1"})


def acquisition_adducts(q: pl.DataFrame, meta: Path) -> pl.DataFrame:
    rows = q.select("qid", pl.col("spectra").cast(pl.List(pl.Int64)).alias("scan")).explode("scan").drop_nulls()
    source = (pl.scan_parquet(meta).with_row_index("scan").select(pl.col("scan").cast(pl.Int64), "adduct")
              .join(rows.lazy(), on="scan", how="inner", validate="1:m").collect())
    if source.height != rows.height:
        raise ValueError("recorded query scans address a different physical acquisition store")
    grouped = source.group_by("qid").agg(
        adducts=pl.col("adduct").drop_nulls().unique().sort(),
        minor_adduct=(pl.col("adduct").is_not_null() & ~pl.col("adduct").is_in(MAIN_ADDUCTS)).any(),
    )
    return q.join(grouped, on="qid", how="left", validate="1:1", maintain_order="left")


def build_bags(panel: Panel, secondary: str | None) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build an immutable primary roster plus optional minimal truth-removal twins."""
    q = panel.queries.sort("qid").with_row_index("bag_id")
    if len(q) != q["qid"].n_unique() or q["truth_key"].null_count():
        raise ValueError("query identities are incomplete")
    rows = panel.rows.select(*PHYSICAL, *panel.baselines).join(q.select("qid", "bag_id", "truth_key"),
               on="qid", how="left", validate="m:1", maintain_order="left")
    if rows["bag_id"].null_count() or rows.select(*KEY).is_duplicated().any():
        raise ValueError("physical rows must bind uniquely to a frozen query")
    if not rows["key"].str.contains(r"^[A-Z]{14}$").fill_null(False).all():
        raise ValueError("candidate roster has unsigned metric keys")
    rows = rows.with_columns(is_true=pl.col("key") == pl.col("truth_key")).drop("truth_key")
    present = rows.group_by("bag_id").agg(bag_has_truth=pl.col("is_true").any(),
                                         n_keys=pl.col("key").n_unique())
    q = q.join(present, on="bag_id", how="left", validate="1:1", maintain_order="left").with_columns(
        pl.col("bag_has_truth").fill_null(False), pl.col("n_keys").fill_null(0), variant=pl.lit("primary"))
    if secondary == "truth_masked":
        candidates = q.filter(pl.col("bag_has_truth") & (pl.col("n_keys") > 1))
        masked = candidates.with_columns(bag_id=pl.col("bag_id") + len(q), bag_has_truth=pl.lit(False),
                                         variant=pl.lit("truth_masked"),
                                         n_keys=pl.col("n_keys") - 1)
        selection = masked.select("qid", "bag_id")
        extra = (rows.filter(~pl.col("is_true")).drop("bag_id")
                 .join(selection, on="qid", how="inner", validate="m:1", maintain_order="left"))
        rows = pl.concat([rows, extra.select(rows.columns)])
        q = pl.concat([q, masked])
    elif secondary == "same_formula":
        conditional = q.drop("bag_has_truth", "n_keys").with_columns(bag_id=pl.col("bag_id") + len(q),
                                                                   variant=pl.lit("same_formula"))
        same = rows.drop("bag_id").join(conditional.select("qid", "bag_id", pl.col("truth_formula").alias("formula")),
                                        on=("qid", "formula"), validate="m:1", maintain_order="left")
        measures = same.group_by("bag_id").agg(bag_has_truth=pl.col("is_true").any(), n_keys=pl.col("key").n_unique())
        conditional = conditional.join(measures, on="bag_id", how="left", validate="1:1", maintain_order="left")
        conditional = conditional.with_columns(pl.col("bag_has_truth").fill_null(False), pl.col("n_keys").fill_null(0))
        if "nn_same_formula" in conditional.columns:
            conditional = conditional.with_columns(pl.col("nn_same_formula").alias("nn_tanimoto"))
        rows = pl.concat([rows, same.select(rows.columns)])
        q = pl.concat([q, conditional.select(q.columns)])
    return q, rows.with_columns(rank=pl.col("bag_id").cum_count().over("bag_id") - 1)


def nearest_rivals(q: pl.DataFrame, rows: pl.DataFrame, *, cache_only: bool = False) -> pl.DataFrame:
    """Reuse cached Morgan r2 bits, scoring one truth-to-rival comparison per physical row."""
    anchor = q.select("qid", "truth_key", "truth_smiles").with_row_index("anchor")
    rivals = (rows.filter("ok").select("qid", "key", "smiles", "formula").join(
        anchor.join(q.select("qid", "truth_formula"), on="qid", validate="1:1"), on="qid", validate="m:1")
        .filter(pl.col("key") != pl.col("truth_key")))
    if not len(rivals):
        return q.with_columns(nn_tanimoto=pl.lit(None, pl.Float64), nn_same_formula=pl.lit(None, pl.Float64))
    cache = morgan_cache()
    drawings = pl.concat([anchor["truth_smiles"], rivals["smiles"]])
    if cache_only:
        locations = drawings.to_frame("smiles").join(cache.found(drawings), on="smiles", how="left",
                                                     validate="m:1", maintain_order="left")["row"]
        if locations.null_count():
            raise ValueError(f"{locations.null_count()} W1 fingerprint rows are absent from the read-only cache")
        fp_rows = locations.to_numpy()
    else:
        fp_rows = cache.rows(drawings, workers=grant())
    idx, _, off = cache.arrays()
    truth = pack_morgan(idx, off, fp_rows[:len(anchor)])
    n, output = len(anchor), np.empty(len(rivals), dtype=np.float64)
    for start in range(0, len(rivals), 8192):
        stop = min(start + 8192, len(rivals))
        r = pack_morgan(idx, off, fp_rows[n + start:n + stop])
        t = truth[rivals["anchor"].slice(start, stop - start).to_numpy()]
        denom = np.bitwise_count(r | t).sum(-1)
        support = r.any(-1) & t.any(-1)
        output[start:stop] = np.where(support, np.bitwise_count(r & t).sum(-1) / denom.clip(1), np.nan)
    geometry = rivals.select("qid", "formula", "truth_formula", pl.Series("sim", output).fill_nan(None))
    geometry = geometry.group_by("qid").agg(
        nn_tanimoto=pl.col("sim").max(),
        nn_same_formula=pl.col("sim").filter(pl.col("formula") == pl.col("truth_formula")).max(),
    )
    return q.join(geometry, on="qid", how="left", validate="1:1", maintain_order="left")


def nominate(rows: pl.DataFrame, reader: str, limit: int) -> pl.DataFrame:
    """Freeze candidate membership using a preexisting independent reader and stable physical ties."""
    return (rows.with_columns(_proposal=pl.when(pl.col(reader).is_finite()).then(pl.col(reader)))
            .sort(["qid", "_proposal", "ik14"], descending=[False, True, False], nulls_last=True)
            .unique(["qid", "key"], keep="first", maintain_order=True)
            .group_by("qid", maintain_order=True).head(limit).drop("_proposal"))


def primary_reach(queries: pl.DataFrame, rows: pl.DataFrame) -> dict:
    hits = (rows.select("qid", "key").join(queries.select("qid", pl.col("truth_key").alias("key")),
                                       on=("qid", "key"), how="semi")["qid"].n_unique())
    return {"queries": len(queries), "rows": len(rows), "truth_reachable": hits,
            "queries_with_rows": rows["qid"].n_unique(), "max_rows_per_query": rows.group_by("qid").len()["len"].max()}


def prepare(data: Path, name: str, out: Path, limit: int | None = None, *,
            w1_nomination: tuple[Path, Path] | None = None) -> dict:
    load, meta = {
        "w1": (load_w1, Path("corpus/spectra_store/meta.parquet")),
        "np500": (load_np500, Path("bench/np-series/input-v1/input/spectra_store/meta.parquet")),
        "h1": (load_h1, H1 / "run/tree/data/test/spectra_store/meta.parquet"),
    }[name]
    if w1_nomination is not None and name != "w1":
        raise ValueError("an alternate W1 slate requires the W1 panel")
    panel = load(data) if w1_nomination is None else load_w1(data, w1_nomination)
    panel.queries = acquisition_adducts(panel.queries, data / meta)
    panel.inputs["spectrum_metadata"] = data / meta
    source_rows = primary_reach(panel.queries, panel.rows)
    reader = None
    if limit is not None:
        if not 1 <= limit <= 128:
            raise ValueError("bounded Stage 3 nomination needs an integer limit from 1 to 128")
        # W1's archive is already a multi-reader union. Its negative nomination rank is the proposal order.
        reader = {"w1": "score", "np500": "kin2", "h1": "omni_total"}[name]
        panel.rows = nominate(panel.rows, reader, limit)
    selected_rows = primary_reach(panel.queries, panel.rows)
    if name != "np500" or limit is not None:
        panel.queries = nearest_rivals(panel.queries.drop("nn_tanimoto", strict=False), panel.rows,
                                        cache_only=w1_nomination is not None)
    secondary = {"w1": None, "np500": "truth_masked", "h1": "same_formula"}[name]
    bags, rows = build_bags(panel, secondary)
    out.mkdir(parents=True, exist_ok=False)
    candidates = rows.select(*CANDIDATE_ID, "rank", "source", "row", "ok", "is_true")
    baselines = rows.select("bag_id", *KEY, *panel.baselines)
    outputs = {}
    for file, table in (("bags.parquet", bags), ("lists_s3.parquet", candidates), ("baselines.parquet", baselines)):
        path = out / file
        table.write_parquet(path)
        outputs[file] = receipt.file_digest(path)
    return {"format": 1, "panel": name, "outputs": outputs,
            "baseline_rankings": baseline_summary(bags, rows, panel.baselines),
            "nomination": {"reader": reader, "limit": limit, "source": source_rows, "selected": selected_rows,
                           **({"archive": "five-reader K128"} if w1_nomination is not None else {})},
            "inputs": {k: receipt.file_digest(p) for k, p in panel.inputs.items()},
            "baselines": list(panel.baselines), "missing_baselines": panel.missing_baselines,
            "counts": {"bags": len(bags), "rows": len(rows), "queries": len(panel.queries)}}


def load_arm(directory: Path, arm: str, slate: dict, evidence: dict,
             bags: pl.DataFrame, candidates: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Require the scorer's physical input, fit protocol, checkpoint and explicit A/B flag."""
    info = json.loads((directory / "score.json").read_text())
    model = info.get("model", {})
    if (info.get("format") != 1 or info.get("arm") != arm or type(model.get("comparative")) is not bool
            or model["comparative"] != (arm == "comparative") or model.get("ablation") is not None
            or not model.get("matched_fit") or not model.get("checkpoint")):
        raise ValueError(f"{arm} requires an explicit matched trained-model receipt")
    if info.get("slate") != slate or info.get("evidence") != evidence:
        raise ValueError(f"{arm} receipt addresses a different slate or a different packed evidence manifest")
    outputs = info["outputs"]
    scored = pl.read_parquet(signed(directory / "candidates.parquet", outputs["candidates.parquet"]),
                             columns=[*CANDIDATE_ID, "score"])
    routed = pl.read_parquet(signed(directory / "bags.parquet", outputs["bags.parquet"]),
                             columns=["bag_id", "p_absent"])
    if routed["bag_id"].null_count() or not routed["bag_id"].sort().equals(bags["bag_id"].sort()):
        raise ValueError(f"{arm} bag probability rows do not cover the frozen bags")
    if len(scored) != len(candidates) or scored.select(CANDIDATE_ID).is_duplicated().any():
        raise ValueError(f"{arm} candidate score rows are incomplete or duplicated")
    # Validate full identities, including exact metric_key and formula, without relying on scorer row order.
    if not scored.select(CANDIDATE_ID).sort(CANDIDATE_ID).equals(candidates.select(CANDIDATE_ID).sort(CANDIDATE_ID)):
        raise ValueError(f"{arm} candidate identities differ from the frozen rows")
    scores = scored[["bag_id", "ik14", "score"]].rename({"score": arm})
    bad = candidates.filter(~pl.col("ok")).select("bag_id", "ik14").join(scores, on=("bag_id", "ik14"))
    if bad[arm].is_finite().fill_null(False).any():
        raise ValueError(f"{arm} scored a row with no packed evidence")
    p = routed["p_absent"].cast(pl.Float64)
    if (p.is_not_null() & (~p.is_finite() | ~p.is_between(0., 1.))).any():
        raise ValueError(f"{arm} contains invalid P(ABSENT)")
    return scores, routed.rename({"p_absent": arm}), info


def external_baseline(directory: Path, slate: dict, candidates: pl.DataFrame) -> tuple[str, pl.DataFrame, dict]:
    """Bind a separately produced frozen ranker read without substituting another panel or model."""
    info = json.loads((directory / "baseline.json").read_text())
    name = info.get("name")
    if (info.get("format") != 1 or not isinstance(name, str) or not name
            or info.get("slate") != slate or not info.get("model") or not info.get("score_protocol")):
        raise ValueError(f"{directory}: incomplete external baseline provenance")
    score = pl.read_parquet(signed(directory / "candidates.parquet", info["predictions"]),
                            columns=[*CANDIDATE_ID, "score"])
    if not score.select(CANDIDATE_ID).sort(CANDIDATE_ID).equals(candidates.select(CANDIDATE_ID).sort(CANDIDATE_ID)):
        raise ValueError(f"{name} candidate scores do not match the frozen slate")
    return name, score.select("bag_id", "ik14", pl.col("score").alias(name)), info


def check_match(comparative: dict, independent: dict) -> None:
    a, b = comparative["model"], independent["model"]
    if a["matched_fit"] != b["matched_fit"]:
        raise ValueError("comparative and independent fit protocols differ")
    if a["checkpoint"] == b["checkpoint"]:
        raise ValueError("independent arm needs its own trained checkpoint")
    if a.get("step") != b.get("step"):
        raise ValueError("comparative and independent checkpoints use different update counts")
    if a.get("backbone") != b.get("backbone") or a.get("config") != b.get("config"):
        raise ValueError("comparative and independent backbones or model protocols differ")
    if comparative.get("inference") != independent.get("inference"):
        raise ValueError("comparative and independent inference protocols differ")


def check_masked_twins(bags: pl.DataFrame, candidates: pl.DataFrame) -> None:
    masked = bags.filter(pl.col("variant") == "truth_masked")
    if masked.is_empty():
        return
    early = masked.select("qid", "truth_key", "spectra", "bag_has_truth", "n_keys").sort("qid")
    late = (bags.filter(pl.col("variant") == "primary").join(masked.select("qid"), on="qid", how="semi")
            .select(early.columns).sort("qid"))
    if (not early.select("qid", "truth_key", "spectra").equals(late.select("qid", "truth_key", "spectra"))
            or early["bag_has_truth"].any() or not late["bag_has_truth"].all()
            or not early["n_keys"].equals(late["n_keys"] - 1)):
        raise ValueError("truth-masked bags changed acquisitions or truth labels")
    ids = (bags.filter(pl.col("variant").is_in(("primary", "truth_masked")))
           .join(masked.select("qid"), on="qid", how="semi").select("bag_id", "variant", "truth_key"))
    resolved = candidates.join(ids, on="bag_id", validate="m:1")
    a = resolved.filter(pl.col("variant") == "truth_masked")
    b = resolved.filter((pl.col("variant") == "primary") & (pl.col("key") != pl.col("truth_key")))
    if ((a["key"] == a["truth_key"]).any()
            or not a.sort("qid", "rank").select(PHYSICAL).equals(b.sort("qid", "rank").select(PHYSICAL))):
        raise ValueError("truth-masked bags changed identities or their order apart from the truth")


def expected_rr(bags: pl.DataFrame, rows: pl.DataFrame, arms: tuple[str, ...]) -> pl.DataFrame:
    if rows.is_empty():
        return bags.with_columns(pl.lit(0.).alias(a) for a in arms)
    ordered = rows.sort("bag_id", "ik14", maintain_order=True)
    ids = ordered["bag_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    truth = ordered["is_true"].to_numpy()
    keys = ordered["key"].to_list()
    values = {}
    for name in arms:
        score = np.array(ordered[name].cast(pl.Float64).to_numpy(), copy=True)
        score[~np.isfinite(score)] = np.nan
        values[name] = np.nan_to_num(grouped_rr(starts, truth, score, keys=keys), nan=0.0)
    per = pl.DataFrame({"bag_id": pl.Series(ids[starts], dtype=bags.schema["bag_id"]), **values})
    return (bags.join(per, on="bag_id", validate="1:1", how="left", maintain_order="left")
            .with_columns(pl.col(*arms).fill_null(0.)))


def baseline_summary(bags: pl.DataFrame, rows: pl.DataFrame, arms: tuple[str, ...]) -> dict:
    """Archive baseline-only reads over the same query denominators used by the model report."""
    out = {}
    for variant in ("primary", "same_formula"):
        query = bags.filter(pl.col("variant") == variant)
        if query.is_empty():
            continue
        selected = rows.join(query.select("bag_id"), on="bag_id", how="semi")
        per = expected_rr(query, selected, arms)
        truth = selected.filter("is_true")
        reached = per.filter("bag_has_truth")
        out[variant] = {
            "queries": len(query), "truth_reachable": len(reached),
            "mrr_at_25_expected_ties": {a: per[a].mean() for a in arms},
            "mrr_at_25_reachable": {a: reached[a].mean() for a in arms},
            "scored_truth_queries": {a: truth.filter(pl.col(a).is_finite())["bag_id"].n_unique() for a in arms},
        }
    return out


def paired(delta: np.ndarray, families: np.ndarray, draws: int = 2000) -> dict:
    group, idx = np.unique(families, return_inverse=True)
    n = np.bincount(idx)
    result = {"delta": float(delta.mean()), "families": len(group), "ci95": None}
    if len(group) > 1:
        sums = np.bincount(idx, weights=delta)
        sample = np.random.default_rng(0).integers(len(group), size=(draws, len(group)), dtype=np.int32)
        sampled = sums[sample].sum(axis=1) / n[sample].sum(axis=1)
        result["ci95"] = np.quantile(sampled, (.025, .975)).tolist()
    return result


def rank_sections(bags: pl.DataFrame, rows: pl.DataFrame, arms: tuple[str, ...]) -> dict:
    per = expected_rr(bags, rows, arms)
    parts = {"all": pl.lit(True), "reachable": pl.col("bag_has_truth")}
    if "cls" in per.columns:
        parts.update({key: pl.col("cls") == key for key in ("C1", "C2", "C3")})
        for pool in per["pool"].drop_nulls().unique().sort().to_list():
            parts.update({f"{pool}/{key}": (pl.col("pool") == pool) & (pl.col("cls") == key)
                         for key in ("C1", "C2", "C3")})
    nearest = next((c for c in ("nn_same_formula", "nn_tanimoto") if c in per.columns), None)
    if nearest is not None:
        parts["tanimoto_ge_08"] = pl.col(nearest).is_finite() & (pl.col(nearest) >= .8)
    if "mass" in per.columns:
        parts["mass_ge_550"] = pl.col("mass") >= 550
    if "minor_adduct" in per.columns:
        parts["minor_adduct"] = pl.col("minor_adduct")
    out = {}
    for name, mask in parts.items():
        cohort = per.filter(mask)
        if cohort.is_empty():
            out[name] = {"queries": 0}
            continue
        v = rows.join(cohort.select("bag_id"), on="bag_id", how="semi").filter("is_true")
        families = cohort["family"].to_numpy() if "family" in cohort.columns else cohort["qid"].to_numpy()
        out[name] = {
            "queries": len(cohort), "reachable": int(cohort["bag_has_truth"].sum()),
            "mrr_at_25_expected_ties": {a: cohort[a].mean() for a in arms},
            "scored_truth_queries": {a: v.filter(pl.col(a).is_finite())["bag_id"].n_unique() for a in arms},
            "comparative_minus": {a: paired((cohort["comparative"] - cohort[a]).to_numpy(), families)
                                  for a in arms if a != "comparative"},
        }
    return out


def absence_metrics(target: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    """Fixed model probabilities, with equal-width ECE and strict coverage."""
    ok = np.isfinite(prob)
    result = {"bags": len(prob), "p_absent_covered": int(ok.sum())}
    if not len(prob) or not ok.all():
        return result | {"status": "incomplete score coverage"}
    pos = int(target.sum())
    neg = len(target) - pos
    bins = np.minimum((10 * prob).astype(np.int64), 9)
    p_sum = np.bincount(bins, weights=prob, minlength=10)
    t_sum = np.bincount(bins, weights=target, minlength=10)
    decision = prob >= threshold
    tp, fp = int((target & decision).sum()), int((~target & decision).sum())
    auroc = None
    if pos and neg:
        positive_rank_sum = rankdata(prob)[target].sum()
        auroc = float((positive_rank_sum - pos * (pos + 1) / 2) / (pos * neg))
    return result | {"positive": pos, "negative": neg, "auroc": auroc,
                     "ece_10": float(np.abs(p_sum - t_sum).sum() / len(prob)),
                     "brier": float(np.square(prob - target).mean()),
                     "route_threshold": threshold, "true_routes": tp, "false_routes": fp,
                     "route_recall": tp / pos if pos else None,
                     "route_precision": tp / (tp + fp) if tp + fp else None}


def absence_sections(bags: pl.DataFrame, p: pl.DataFrame, arms: tuple[str, ...], threshold: float) -> dict:
    table = bags.join(p, on="bag_id", validate="1:1", maintain_order="left")
    native = table.filter(pl.col("variant") == "primary")
    masked = table.filter(pl.col("variant") == "truth_masked")
    cohorts = {"native": native}
    if len(masked):
        present = native.join(masked.select("qid"), on="qid", how="semi").sort("qid")
        masked = masked.sort("qid")
        cohorts["matched_truth_removal"] = pl.concat([present, masked])
    status = {name: {arm: absence_metrics((~cohort["bag_has_truth"]).to_numpy(),
              cohort[arm].cast(pl.Float64).to_numpy(), threshold) for arm in arms}
              for name, cohort in cohorts.items()}
    if len(masked):
        for arm in arms:
            delta = (masked[arm] - present[arm]).to_numpy()
            if np.isfinite(delta).all():
                status["matched_truth_removal"][arm].update(
                        paired_prob_increase=float(delta.mean()),
                        paired_auroc=float((delta > 0).mean() + .5 * (delta == 0).mean()))
    return status


def report(directory: Path, evidence: Path, comparative: Path, independent: Path | None, threshold: float,
           baselines: tuple[Path, ...] = ()) -> dict:
    manifest = directory / "eval.json"
    info = json.loads(manifest.read_text())
    source = receipt.file_digest(manifest)
    common = receipt.file_digest(evidence)
    if info["format"] != 1:
        raise ValueError("unknown frozen evaluation manifest")
    bags, candidates, baseline = [pl.read_parquet(signed(directory / f, info["outputs"][f]))
                   for f in ("bags.parquet", "lists_s3.parquet", "baselines.parquet")]
    check_masked_twins(bags, candidates)
    modeled = ("comparative",) if independent is None else ("comparative", "independent")
    all_arms = (*modeled, *info["baselines"])
    model_receipts = {}
    additional = {}
    probs = bags.select("bag_id")
    rows = candidates.join(baseline.drop("qid"), on=("bag_id", "ik14"), validate="1:1", maintain_order="left")
    if len(rows) != len(candidates):
        raise ValueError("baseline archive dropped frozen candidate rows")
    for folder in baselines:
        name, scores, info_baseline = external_baseline(folder, source, candidates)
        if name in all_arms:
            raise ValueError(f"external score named {name} would replace a registered arm")
        all_arms += (name,)
        additional[name] = info_baseline
        rows = rows.join(scores, on=("bag_id", "ik14"), validate="1:1", maintain_order="left")
    for label, path in zip(modeled, (comparative,) if independent is None else (comparative, independent), strict=True):
        score, p, stored = load_arm(path, label, source, common, bags, candidates)
        model_receipts[label] = stored
        rows = rows.join(score, on=("bag_id", "ik14"), validate="1:1", maintain_order="left")
        probs = probs.join(p, on="bag_id", validate="1:1", maintain_order="left")
    if independent is not None:
        check_match(model_receipts["comparative"], model_receipts["independent"])
    rows = (rows.join(bags.select("bag_id", "truth_key", "truth_formula", "variant"), on="bag_id", validate="m:1")
            .with_columns(is_true=pl.col("key") == pl.col("truth_key")))
    rankings = {}
    for kind in ("primary", "same_formula"):
        q = bags.filter(pl.col("variant") == kind)
        if len(q):
            rankings[kind] = rank_sections(q, rows.filter(pl.col("variant") == kind), all_arms)
    coverage = {name: int(rows[name].is_finite().fill_null(False).sum()) for name in all_arms}
    return {"panel": info["panel"], "slate": source, "evidence": common, "arms": model_receipts,
            "candidate_scoring": {"total_rows": len(rows), "scored_rows": coverage},
            "nomination": info.get("nomination"),
            "external_baselines": additional,
            "missing_baselines": {k: v for k, v in info["missing_baselines"].items() if k not in additional},
            "rankings": rankings,
            "absence": absence_sections(bags, probs, modeled, threshold),
            "score_policy": "Expected metric-key MRR@25; unsupported truth and absent queries count as zero."}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    prep_opt = sub.add_parser("prepare", help="freeze physical eval bags, rows and archived baselines")
    prep_opt.add_argument("--data", type=Path, default=Path("data"))
    prep_opt.add_argument("--panel", choices=PANELS, required=True)
    prep_opt.add_argument("--out", type=Path, required=True)
    prep_opt.add_argument("--nomination-limit", type=int)
    read = sub.add_parser("read", help="verify frozen inference receipts and report paired gates")
    read.add_argument("--eval-pack", type=Path, required=True)
    read.add_argument("--evidence-manifest", type=Path, required=True)
    read.add_argument("--comparative", type=Path, required=True)
    read.add_argument("--independent", type=Path)
    read.add_argument("--baseline", action="append", type=Path, default=[])
    read.add_argument("--route-threshold", type=float, default=.5)
    read.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.command == "prepare":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if args.out.exists():
            raise FileExistsError(args.out)
        with TemporaryDirectory(dir=args.out.parent, prefix=".iso-eval-") as temp:
            staged = Path(temp) / "pack"
            with usage.Scope() as scope:
                result = prepare(args.data, args.panel, staged, args.nomination_limit)
            result["usage"] = scope.report()
            result["sources"] = receipt.source_digests()
            receipt.write(staged / "eval.json", result)
            staged.rename(args.out)
    else:
        if not 0 <= args.route_threshold <= 1:
            p.error("--route-threshold must be between zero and one")
        with usage.Scope() as scope:
            result = report(args.eval_pack, args.evidence_manifest, args.comparative, args.independent,
                            args.route_threshold, tuple(args.baseline))
        result["usage"] = scope.report()
        result["sources"] = receipt.source_digests()
        receipt.write(args.out, result)


if __name__ == "__main__":
    main()
