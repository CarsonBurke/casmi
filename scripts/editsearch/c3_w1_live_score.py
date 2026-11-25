"""Stage, score and read the actual top-20% W1 absence policy under the admitted V2 reader."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.compile_cache import grant
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_feedback_verify import snapshot
from scripts.editsearch.c3_w1_gate_replay import GATE, INJECTION, _baseline
from scripts.editsearch.c3_w1_inject import ID, NATIVE, K, inject, labels, open_stage
from scripts.editsearch.c3_w1_inject_score import FORMAT as PRIOR_FORMAT
from scripts.editsearch.c3_w1_inject_score import PRECISION, _count, admit, open_scores
from scripts.editsearch.c3_w1_live_profile import FORMAT as PROFILE_FORMAT
from scripts.iso_unified.evaluate import expected_rr, paired

FORMAT = "c3-w1-live-score-v1"
BUDGET = 550
ROW_CHECK = (*ID, "rank", "row", "formula", "ok", "key")


def _load_profile(profile: Path, gate: Path, stage: Path, predicted: pl.DataFrame, bags: pl.DataFrame,
                  control: pl.DataFrame, *, budget_pct: int = 20) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict]:
    budget = len(bags) * budget_pct // 100
    meta = read_json(profile / "profile.json")
    if (meta["config"]["format"] != PROFILE_FORMAT or budget_pct not in meta["config"]["budgets"]
            or meta["inputs"]["gate"] != receipt.file_digest(gate / "gate.json")
            or meta["inputs"]["stage"] != receipt.file_digest(stage / "injection.json")):
        raise ValueError("live branch does not bind the independent probability and replacement policy")
    sources = {name: require_digest(profile / name, meta["outputs"][name]) for name in
               ("cost.parquet", "raw.parquet", "novel.parquet")}
    source = pl.read_parquet(sources["cost.parquet"]).cast({"qid": pl.UInt32})
    roster = predicted.filter(pl.col("p_absent").is_finite()).sort("p_absent", "qid", descending=[True, False]).head(budget)
    cost = source.filter(pl.col("gate_rank") <= budget).sort("gate_rank")
    if (len(cost) != budget or cost["gate_rank"].to_list() != list(range(1, budget + 1))
            or not cost.select("qid", "p_absent").equals(roster)
            or not cost.select("qid", "spectra").equals(roster.select("qid").join(
                bags.select("qid", "spectra"), on="qid", validate="1:1", maintain_order="left"))):
        raise ValueError("profile omitted a gated request or changed its exact acquisition list")
    requested = cost.select("qid")
    raw, novel = (pl.read_parquet(sources[name]).cast({"qid": pl.UInt32}).join(
        requested, on="qid", how="semi").sort("qid", "rank")
        for name in ("raw.parquet", "novel.parquet"))
    valid = (raw.select("qid", "rank").is_duplicated().any() or raw.select("qid", "mkey").is_duplicated().any()
             or not raw["rank"].is_between(1, 25).fill_null(False).all()
             or not raw["mkey"].str.contains(r"^[A-Z]{14}$").fill_null(False).all()
             or not raw["proxy"].is_finite().fill_null(False).all()
             or raw.group_by("qid").agg(pl.len().alias("n"), pl.col("rank").max().alias("last"))
             .filter(pl.col("n") != pl.col("last")).height)
    expected = raw.join(control.select("qid", mkey="key"), on=["qid", "mkey"], how="anti", maintain_order="left")
    if valid or not novel.equals(expected):
        raise ValueError("profile live nominees differ from its raw K25 exact-key prefix after deduplication")
    draw = (novel.join(cost.select("qid", "formula"), on="qid", validate="m:1")
            .join(bags.select("qid", "bag_id"), on="qid", validate="m:1")
            .with_columns(ik14=pl.col("mkey"), key=pl.col("mkey"), rank=pl.col("rank").cast(pl.UInt32),
                          row=pl.lit(-1, pl.Int64), ok=pl.lit(True)))
    # Physical drawing IDs address geometry, whose formula and key govern candidate identity.
    # Leave the common alias unchanged so prior exact whole-bag renders can be reused.
    collision = control.select(*ID, registry_collision=pl.lit(True))
    draw = (draw.join(collision, on=ID, how="left", validate="1:1").with_columns(
        ik14=pl.when(pl.col("registry_collision").fill_null(False)).then(pl.lit("@live:") + pl.col("mkey"))
        .otherwise(pl.col("ik14"))).drop("registry_collision"))
    mixed, suffix, dropped = inject(control, draw.select(control.columns))
    counts = (control.group_by("qid").len().rename({"len": "base_count"})
              .join(raw.group_by("qid").len().rename({"len": "raw_count"}), on="qid", how="left", validate="1:1")
              .join(suffix.group_by("qid").len().rename({"len": "append_count"}), on="qid", how="left", validate="1:1")
              .join(dropped.group_by("qid").len().rename({"len": "drop_count"}), on="qid", how="left", validate="1:1")
              .with_columns(pl.col("raw_count", "append_count", "drop_count").fill_null(0)))
    check = cost.join(counts, on="qid", how="left", validate="1:1")
    if not check.select((
            (pl.col("raw") == pl.col("raw_count")) & (pl.col("new") == pl.col("append_count"))
            & (pl.col("evicted") == pl.col("drop_count"))
            & (pl.col("kept_incumbent") == pl.col("base_count") - pl.col("drop_count"))
            & (pl.col("eligible") | (pl.col("raw") == 0))
    ).fill_null(False).all()).item():
        raise ValueError("K128 injection disagrees with frozen live retention and eviction counts")
    new = suffix.join(draw.select(*ID, "smiles"), on=ID, validate="1:1")
    touched = mixed.join(new.select("bag_id").unique(), on="bag_id", how="semi")
    return cost, touched, new, sources


def _equal_bags(rows: pl.DataFrame, old: pl.DataFrame, scans: pl.DataFrame, prior: pl.DataFrame) -> pl.Series:
    """Prove entire ordered graph/formula/key/support context and acquisition sequence equality."""
    paired_scan = scans.join(prior.rename({"spectra": "prior_scans"}), on="bag_id", validate="1:1").filter(
        pl.col("spectra") == pl.col("prior_scans"))
    fields = [key for key in ROW_CHECK if key not in ("bag_id", "rank")]
    aligned = (rows.join(paired_scan.select("bag_id"), on="bag_id", how="semi")
               .join(old.select(*ROW_CHECK), on=["bag_id", "rank"], how="left", suffix="_prior", validate="1:1"))
    compared = (aligned.group_by("bag_id").agg(
        same=pl.all_horizontal(pl.col(f) == pl.col(f"{f}_prior") for f in fields).fill_null(False).all(),
        n=pl.len(),
    ).join(old.group_by("bag_id").len(), on="bag_id", validate="1:1"))
    return compared.filter(pl.col("same") & (pl.col("n") == pl.col("len")))["bag_id"]


def _previous(data: Path, source: dict, bags: pl.DataFrame, mixed: pl.DataFrame, added: pl.DataFrame,
              paths: dict) -> tuple[Path, pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame,
                                    pl.DataFrame, Path, Path, dict]:
    """Restore and verify the prior exact comparison's packed graph, adaptive count and score prefixes."""
    stem = data / INJECTION
    geometry = stem / "geometry"
    run = stem / "stage3-v2-score"
    manifests = {"prior_geometry": geometry / "geometry.json", "prior_scores": run / "scores.json"}
    proof, sc = (read_json(manifests[k]) for k in manifests)
    group, meta = proof["config"], sc["config"]
    if (group["format"] != PRIOR_FORMAT or sc["inputs"]["geometry"] != receipt.file_digest(manifests["prior_geometry"])
            or sc["inputs"]["stage"] != receipt.file_digest(stem / "stage/injection.json")
            or meta["read"] != PRECISION or meta["ctx_k"] != 32):
        raise ValueError("the previous physical prefix is from another Stage 3 V2 comparison")
    for r in ("checkpoint", "backbone", "approval", "gate"):
        require_digest(paths["perm_gate" if r == "gate" else r], sc["inputs"][r])
    table = geometry / "table"
    if (group["table_graph"] != snapshot(table / "packed") or group["table_spectra"] != snapshot(table / "spectra")):
        raise ValueError("an input graph or scan array changed after the old exact score")
    old = pl.read_parquet(require_digest(geometry / "injected/lists_s3.parquet", proof["outputs"]["injected/lists_s3.parquet"]))
    old_bags = pl.read_parquet(require_digest(geometry / "injected/bags.parquet", proof["outputs"]["injected/bags.parquet"]))
    score_file = open_scores(run, stem / "stage", bags, mixed, added)
    # Retain the original drawing strings before attempting any reuse of a prior graph row.
    draw_root = Path(source["config"]["paths"]["graph"]).parent
    draw_check = read_json(draw_root / "stage.json")
    if draw_check["stores"]["packed"] != snapshot(draw_root / "packed"):
        raise ValueError("the earlier beam cache lost its signed packed rows")
    raw_draws = (pl.read_parquet(require_digest(Path(source["config"]["paths"]["draw_rows"]), draw_check["inputs"]["candidates"]))
                 .with_columns(key=pl.col("mkey")))
    previous = (old.join(added.select(*ID, "key"), on=ID, validate="1:1")
                .join(raw_draws.filter(panel="w1").cast({"qid": pl.UInt32}).select("qid", "ik14", "smiles", "key", "formula"),
                      on=["qid", "ik14", "key", "formula"], validate="1:1"))
    if len(previous) != len(added):
        raise ValueError("the old scored beam lost its exact physical spelling crosswalk")
    old = old.join(mixed.select(*ID, "key"), on=ID, validate="1:1")
    qmap = pl.read_parquet(require_digest(draw_root / "query-map.parquet", draw_check["outputs"]["query-map.parquet"]))
    donor = pl.read_parquet(require_digest(draw_root / "table.parquet", draw_check["outputs"]["table.parquet"]))
    cached = (raw_draws.join(qmap, on=["panel", "qid"], validate="m:1")
              .join(donor.rename({"qid": "native_qid"}), on=["native_qid", "ik14"], validate="1:1"))
    if len(cached) != len(raw_draws):
        raise ValueError("older packed donor rows do not cover their entire signed drawing ledger")
    # The old GPU-issued count suffix has no embedded output digest. Use the signed
    # W1 count prefix from the CPU geometry and prepare any remaining pairs again.
    counts_file = "inherited.npz"
    counts = require_digest(geometry / counts_file, proof["outputs"][counts_file])
    with np.load(counts, allow_pickle=False) as c:
        if (len(c["keys"]) != group["reused_pairs"] or (c["keys"][1:] <= c["keys"][:-1]).any()
                or len(c["keys"]) != len(c["edges"])):
            raise ValueError("the signed kinetic archive changed its cached physical keys or count payload")
    manifests |= {"prior_counts": counts, "prior_donor": draw_root / "stage.json"}
    return table, old, old_bags, score_file, previous, cached, counts, draw_root, manifests


def _rows(donor: pl.DataFrame, name: str) -> pl.DataFrame:
    return (donor.select("smiles", "key", "formula", pl.col("row").alias(name)).unique()
            .sort(name).unique(["smiles", "key", "formula"], keep="first", maintain_order=True))


def _extend(out: Path, prefix: Path, donor: Path, new: pl.DataFrame, old: pl.DataFrame,
            cached: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Use shared old bits first, copy unseen known packed rows, and render only unprepared structures."""
    from casmi.e2s.kpack import PackedStore, append_store, rows_id
    from casmi.molstore import MolStore, mol_cache
    from casmi.omni.evaluate import UNSCORED
    from scripts.iso_unified.pack_w1 import gather_graphs

    key = ["smiles", "key", "formula"]
    store = PackedStore(prefix / "packed")
    donor_store = PackedStore(donor / "packed")
    row_lookup = (new.select(key).unique().sort(key)
                  .join(_rows(old, "old"), on=key, how="left", validate="1:1", maintain_order="left")
                  .join(_rows(cached.filter("ok"), "cached"), on=key, how="left", validate="1:1", maintain_order="left"))
    known = row_lookup.filter(pl.col("old").is_not_null()).select(*key, row="old")
    prior = row_lookup.filter(pl.col("old").is_null() & pl.col("cached").is_not_null())
    picked = np.unique(prior["cached"].to_numpy())
    copied = pl.DataFrame({"source": pl.Series(["beam"] * len(picked), dtype=pl.String), "source_row": picked})
    fresh = row_lookup.filter(pl.col("old").is_null() & pl.col("cached").is_null())
    parent_id = rows_id(prefix / "packed")
    id_bytes = receipt.file_digest(donor / "stage.json")["sha256"]
    row_id = hashlib.sha256((parent_id + id_bytes).encode() + picked.astype("<i8", copy=False).tobytes())
    payload = gather_graphs(out, copied, {"beam": donor_store}, parent_id, store)
    copied_rows = pl.DataFrame({"cached": picked, "row": np.arange(len(store), len(store) + len(picked))})
    prior = prior.join(copied_rows, on="cached", validate="m:1").select(*key, "row")
    appended = {}
    if len(fresh):
        cache = mol_cache()
        names = fresh["smiles"].to_list()
        raw = cache.rows(names, workers=min(4, grant()))
        wanted, back = np.unique(raw, return_inverse=True)
        actual = append_store(out, MolStore(cache), wanted, threads=min(4, grant()), log=appended.update)
        last = fresh.select(key).with_columns(pl.Series("row", actual[back]))
        row_id.update(wanted.astype("<i8", copy=False).tobytes())
        row_id.update(receipt.frame_digest(last.select("row")).encode())
        row_id.update(receipt.file_digest(out / "packed.json")["sha256"].encode())
    else:
        last = fresh.select(*key).with_columns(row=pl.Series([], dtype=pl.Int64))
    mapping = pl.concat([known, prior, last])
    meta = read_json(out / "packed.json")
    receipt.write(out / "packed.json", meta | {"rows_id": row_id.hexdigest()[:32]})
    status = PackedStore(out).status[mapping["row"].to_numpy()]
    stats = {"reused_prefix_drawings": len(known), "copied_packed_drawings": len(prior),
             "rendered_cache_drawings": len(last), "packed_old_bytes": payload, "cache_append": appended,
             "unscorable_drawings": int((status == UNSCORED).sum())}
    return mapping.with_columns(ok=pl.Series(status != UNSCORED)), stats


def _pairs(rows: pl.DataFrame, bags: pl.DataFrame) -> np.ndarray:
    from casmi.e2s.ktrain import keys_of

    term = (rows.filter("ok").select("bag_id", "row").unique().join(bags, on="bag_id", validate="m:1")
            .explode("spectra", empty_as_null=False).drop_nulls("spectra"))
    return np.unique(keys_of(term["row"].to_numpy(), term["spectra"].to_numpy()))


def stage(data: Path, profile: Path, out: Path) -> dict:
    from casmi.e2s.kpack import PackedSpectra, PackedStore, rows_id
    from casmi.e2s.ktrain import KConfig
    from casmi.omni.startup import file_identity
    from scripts.omni_np.edges import stage_missing

    gate = data / "tmp/c3_w1_absent_replay_20261125/gate"
    original = data / INJECTION / "stage"
    with usage.Scope() as measured:
        native_bags, native, _, predicted, paths = _baseline(data)
        gate_meta = read_json(gate / "gate.json")
        gate_queries = require_digest(gate / "queries.parquet", gate_meta["outputs"]["queries.parquet"])
        if (gate_meta["config"]["format"] != GATE or gate_meta["config"]["label_free"] is not True
                or gate_meta["inputs"] != {k: receipt.file_digest(p) for k, p in paths.items()}
                or not predicted.equals(pl.read_parquet(gate_queries))):
            raise ValueError("the live policy changed the signed original W1 gate")
        old_stage, old_paths = open_stage(original)
        bags, control, mixed, added = (pl.read_parquet(old_paths[k]) for k in ("bags", "control", "injected", "added"))
        if not bags.equals(native_bags) or not control.select(*NATIVE, "key").equals(native):
            raise ValueError("the live stage addresses different W1 control candidates or spectra")
        cost, touched, fresh, files = _load_profile(profile, gate, original, predicted, bags, control)
        prefix, previous, former, old_scores, prior, cached, count_file, donor, inputs = _previous(
            data, old_stage, bags, mixed, added, paths)
        out.parent.mkdir(parents=True, exist_ok=True)
        with _sealed_directory(out) as dest:
            table = dest / "table"
            table.mkdir()
            for name in ("spectra", "raw_peaks.npy"):
                (table / name).symlink_to((prefix / name).resolve())
            mapping, store_stats = _extend(table / "packed", prefix, donor, fresh, prior, cached)
            materialized = (fresh.drop("row", "ok").join(mapping, on=["smiles", "key", "formula"], how="left", validate="m:1")
                            .select(touched.columns))
            if materialized["row"].null_count():
                raise ValueError("a new candidate lacks its molecular graph row")
            retained = touched.join(fresh.select(ID), on=ID, how="anti")
            intervention = pl.concat([retained, materialized]).sort("bag_id", "rank")
            all_changed = bags.join(intervention.select("bag_id").unique(), on="bag_id", how="semi").select("bag_id", "spectra")
            available = _equal_bags(intervention, previous, all_changed, former)
            reused = old_scores.filter(pl.col("bag_id").is_in(available.implode()))
            render = intervention.filter(~pl.col("bag_id").is_in(available.implode()))
            to_score = all_changed.filter(~pl.col("bag_id").is_in(available.implode()))
            required = _pairs(render, to_score)
            with np.load(count_file, allow_pickle=False) as previous_count:
                have = previous_count["keys"]
                index = np.searchsorted(have, required).clip(max=len(have) - 1)
                reuse_count = have[index] == required
                np.savez(dest / "inherited.npz", keys=required[reuse_count], edges=previous_count["edges"][index[reuse_count]],
                         widest=previous_count["widest"], hits=previous_count["hits"])
            missing = required[~reuse_count]
            np.save(dest / "missing.npy", missing, allow_pickle=False)
            spectra = PackedSpectra.load(table / "spectra")
            specs = to_score["spectra"].explode(empty_as_null=False).unique().to_numpy()
            if len(specs):
                spectra.check(specs)
            plan = stage_missing(dest, missing, PackedStore(table / "packed"), spectra,
                                 KConfig(count_pairs=1_500_000))
            native_score = dest / "native"
            native_score.mkdir()
            render.select(NATIVE).write_parquet(native_score / "lists_s3.parquet")
            to_score.write_parquet(native_score / "bags.parquet")
            render.select("qid", "ik14", "row", "ok").write_parquet(table / "table.parquet")
            bags.select("qid", "spectra").join(render.select("qid").unique(), on="qid", how="semi").write_parquet(
                table / "queries.parquet")
            receipt.write(table / "build.json", {"rows_id": rows_id(table / "packed")})
            for name, f in (("cost", cost), ("issued", intervention), ("reused", reused), ("changed", all_changed)):
                f.write_parquet(dest / f"{name}.parquet")
            config = {
                "format": FORMAT, "budget": BUDGET, "width": K, "scopes": ["all w1 without oracle", "no-rag"],
                "table_graph": snapshot(table / "packed"), "table_spectra": snapshot(table / "spectra"),
                "raw_peaks": file_identity(table / "raw_peaks.npy"),
                "adducts": read_json(inputs["prior_geometry"])["config"]["adducts"],
                "counts": plan, "all_pairs": len(required), "missing_pairs": len(missing),
                "reused_pairs": int(reuse_count.sum()), "changed_queries": len(all_changed),
                "reused_queries": len(available), "new_score_queries": len(to_score), "new_score_rows": len(render),
                "model": PRECISION, "reused_reader_units": read_json(inputs["prior_scores"])["config"]["units"],
                "usage": measured.report(), **store_stats,
            }
            anchors = paths | {"gate": gate / "gate.json", "profile": profile / "profile.json",
                               "old_stage": original / "injection.json", "gate_queries": gate_queries} | inputs
            anchors |= {f"profile_{k}": p for k, p in files.items()}
            config["paths"] = {k: str(p.resolve()) for k, p in anchors.items()}
            meta = receipt.receipt(anchors, config)
            outputs = ("cost.parquet", "issued.parquet", "reused.parquet", "changed.parquet", "inherited.npz",
                       "missing.npy", "native/lists_s3.parquet", "native/bags.parquet", "table/table.parquet",
                       "table/queries.parquet", "table/build.json")
            meta["outputs"] = {k: receipt.file_digest(dest / k) for k in outputs}
            meta["file_identity"] = {k: file_identity(dest / k) for k in ("count-batches.npy", "count-ends.npy")
                                     if (dest / k).exists()}
            receipt.write(dest / "live.json", meta)
    return {k: v for k, v in config.items() if k not in ("paths", "table_graph", "table_spectra", "raw_peaks")}


def open_live(root: Path) -> tuple[dict, dict[str, Path]]:
    from casmi.omni.startup import file_identity

    meta = read_json(root / "live.json")
    cfg = meta["config"]
    if cfg["format"] != FORMAT or cfg["budget"] != BUDGET or cfg["width"] != K:
        raise ValueError("expected the signed full top-20% live W1 intervention")
    sources = {k: require_digest(Path(p), meta["inputs"][k]) for k, p in cfg["paths"].items()}
    for f, digest in meta["outputs"].items():
        require_digest(root / f, digest)
    table = root / "table"
    if (cfg["table_graph"] != snapshot(table / "packed") or cfg["table_spectra"] != snapshot(table / "spectra")
            or cfg["raw_peaks"] != file_identity(table / "raw_peaks.npy")):
        raise ValueError("the staged physical graph or spectrum columns changed")
    return meta, sources


def _score_exact(rows: pl.DataFrame, scores: pl.DataFrame, bags: pl.DataFrame) -> pl.DataFrame:
    score = scores.select(*ID, "score").cast(rows.select(ID).schema)
    if not rows.select(ID).sort(ID).equals(score.select(ID).sort(ID)):
        raise ValueError("live scores do not bind each exact candidate")
    seen = (rows.select(*ID, "ok").join(score, on=ID, validate="1:1")
            .join(bags.select("bag_id", "spectra"), on="bag_id", validate="m:1"))
    if not seen["score"].is_finite().fill_null(False).equals(
        seen.select(pl.col("ok") & (pl.col("spectra").list.len() > 0)).to_series()
    ):
        raise ValueError("finite live scores differ from exactly readable, supported candidates")
    return score


def score(root: Path, out: Path, units: int) -> dict:
    import torch

    from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
    from casmi.isoformer.checkpoints import load_checkpoint
    from casmi.isoformer.eval import score_bags

    proof, sources = open_live(root)
    meta = proof["config"]
    ckpt, backbone = sources["checkpoint"], sources["backbone"]
    disk_ckpt = admit(ckpt, sources["approval"], sources["perm_gate"])
    if meta["reused_queries"] and units != meta["reused_reader_units"]:
        raise ValueError("whole-bag score reuse requires the same compiled reader unit cap")
    if units < 1 or not os.environ.get("MLQ_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("live V2 scoring requires the queued CUDA scope")
    state = load_checkpoint(ckpt)
    cfg = state["model_config"]
    if (not cfg["comparative"] or not cfg["use_absent_head"] or cfg["use_cand_ev"] or cfg["ctx_k"] != 32
            or cfg["p_max"] != 160 or not 0 < cfg["ctx_k"] < K
            or list(torch.load(backbone, mmap=True, map_location="cpu", weights_only=True)["omni"]["adducts"]) != meta["adducts"]):
        raise ValueError("native Stage 3 V2 scoring parameters differ from the matched baseline")
    if receipt.file_digest(backbone) != read_json(sources["approval"])["backbone"]:
        raise ValueError("the live backbone is inconsistent with its corrected gate")
    del state
    use_expandable_segments()
    use_blocking_sync()
    out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as measured, _sealed_directory(out) as dest:
        table = dest / "table"
        table.mkdir()
        for f in (root / "table").iterdir():
            (table / f.name).symlink_to(f.resolve())
        _count(root, proof, table / "edges.npz")
        native = root / "native"
        scored = dest / "scored.parquet"
        score_bags(ckpt, native, {"default": table}, scored, cands=K, ctx_k=32, max_units=units,
                   backbone_ckpt=backbone, backbone_sha256=read_json(sources["approval"])["backbone"]["sha256"])
        _score_exact(pl.read_parquet(native / "lists_s3.parquet"), pl.read_parquet(scored),
                     pl.read_parquet(native / "bags.parquet"))
        require_digest(ckpt, disk_ckpt)
        stats = receipt.receipt({"stage": root / "live.json", "checkpoint": ckpt, "backbone": backbone},
                                {"format": FORMAT, "units": units, "ctx_k": 32, "cands": K, "no_rag": True,
                                 "usage": measured.report()})
        stats["outputs"] = {name: receipt.file_digest(dest / name)
                            for name in (scored.name, "table/edges.npz")}
        receipt.write(dest / "score.json", stats)
    return stats["config"]


def _splits() -> dict[str, pl.Expr]:
    return {
        "w1": pl.lit(True), "w1_470": pl.col("in_470"), "outside_470": ~pl.col("in_470"),
        "triggered": pl.col("triggered"), "triggered_control_present": pl.col("triggered") & pl.col("control_hit"),
        "triggered_control_absent": pl.col("triggered") & ~pl.col("control_hit"),
    }


def _support_summary(per: pl.DataFrame) -> dict:
    result = {}
    for name, mask in _splits().items():
        q = per.filter(mask)
        if not len(q):
            continue
        changed = q.filter("changed")
        before = changed["control_rr"].sum()
        new = (~q["control_hit"] & q["policy_hit"]).sum()
        dropped = q["control_hit"] & ~q["policy_hit"]
        ceiling = changed["policy_scorable"].sum()
        result[name] = {
            "queries": len(q), "requests": int(q["triggered"].sum()), "changed": len(changed),
            "baseline_support": int(q["control_hit"].sum()), "policy_support": int(q["policy_hit"].sum()),
            "support_gains": int(new), "support_losses": int(dropped.sum()),
            "scorable_policy_truths": int(q["policy_scorable"].sum()),
            "baseline_mrr25": q["control_rr"].mean(),
            "lost_baseline_rr_on_dropped_truth": q["control_rr"].filter(dropped).sum() / len(q),
            "possible_paired_mrr25_delta": [-before / len(q), (ceiling - before) / len(q)],
        }
        if "reused" in changed.columns:
            reused = changed.filter("reused")
            missing = changed.filter(~pl.col("reused"))
            known_delta = reused["reused_rr"].sum() - reused["control_rr"].sum()
            minimum = known_delta - missing["control_rr"].sum()
            result[name] |= {
                "reused_exact_bags": len(reused), "fresh_unknown_bags": len(missing),
                "known_paired_mrr25_delta": known_delta / len(q),
                "paired_mrr25_bounds_after_reuse": [minimum / len(q),
                                                     (minimum + missing["policy_scorable"].sum()) / len(q)],
            }
    return result


def _control(data: Path, paths: dict) -> tuple[dict, pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    origin = paths["old_stage"].parent
    stamp, files = open_stage(origin)
    bags, rows = (pl.read_parquet(files[name]) for name in ("bags", "control"))
    q = labels(data, stamp, bags)
    scores = _score_exact(rows, pl.read_parquet(paths["baseline"], columns=[*ID, "score"]), bags)
    return stamp, bags, rows, q, scores


def support(data: Path, root: Path, out: Path) -> dict:
    with usage.Scope() as measured:
        _, paths = open_live(root)
        stamp, bags, control, q, score = _control(data, paths)
        changes = pl.read_parquet(root / "issued.parquet")
        ids = pl.read_parquet(root / "changed.parquet")["bag_id"].implode()
        mixed = pl.concat([control.filter(~pl.col("bag_id").is_in(ids)), changes])
        request = pl.read_parquet(root / "cost.parquet", columns=["qid"])
        known = (control.join(q.select("bag_id", "truth_key"), on="bag_id", validate="m:1")
                 .with_columns(is_true=pl.col("key") == pl.col("truth_key"))
                 .join(score.rename({"score": "control_rr"}), on=ID, validate="1:1"))
        truth = mixed.join(q.select("bag_id", "truth_key"), on="bag_id", validate="m:1").filter(
            pl.col("key") == pl.col("truth_key"))
        readable = bags.filter(pl.col("spectra").list.len() > 0).select("bag_id")
        scorable = truth.filter("ok").join(readable, on="bag_id", how="semi")
        per = expected_rr(q, known, ("control_rr",)).with_columns(
            triggered=pl.col("qid").is_in(request["qid"].implode()), changed=pl.col("bag_id").is_in(ids),
            control_hit=pl.col("bag_id").is_in(known.filter("is_true")["bag_id"].implode()),
            policy_hit=pl.col("bag_id").is_in(truth["bag_id"].implode()),
            policy_scorable=pl.col("bag_id").is_in(scorable["bag_id"].implode()),
        )
        replay = pl.read_parquet(root / "reused.parquet")
        replay_q = replay["bag_id"].unique().implode()
        replay_bags = bags.filter(pl.col("bag_id").is_in(replay_q))
        replay_rows = changes.filter(pl.col("bag_id").is_in(replay_q))
        exact = _score_exact(replay_rows, replay, replay_bags)
        reusable = (replay_rows.join(q.select("bag_id", "truth_key"), on="bag_id", validate="m:1")
                    .with_columns(is_true=pl.col("key") == pl.col("truth_key"))
                    .join(exact.rename({"score": "reused_rr"}), on=ID, validate="1:1"))
        per = expected_rr(per, reusable, ("reused_rr",)).with_columns(
            reused=pl.col("bag_id").is_in(replay_q))
        summary = _support_summary(per)
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        target = dest / "per-query.parquet"
        per.drop("truth_key", "truth_formula").sort("qid").write_parquet(target)
        meta = receipt.receipt({"stage": root / "live.json", "label_bags": Path(stamp["config"]["paths"]["eval_bags"])},
                               {"format": FORMAT, "scope": "late-support", "usage": measured.report(), **summary})
        meta["outputs"] = {target.name: receipt.file_digest(target)}
        receipt.write(dest / "support.json", meta)
    return summary


def _summary(per: pl.DataFrame) -> dict:
    summary = {}
    for name, mask in _splits().items():
        q = per.filter(mask)
        if not len(q):
            continue
        delta = q["rr_delta"].to_numpy()
        summary[name] = {
            "queries": len(q), "requests": int(q["triggered"].sum()), "changed": int(q["changed"].sum()),
            "baseline_support": int(q["control_hit"].sum()), "policy_support": int(q["policy_hit"].sum()),
            "support_gains": int((~q["control_hit"] & q["policy_hit"]).sum()),
            "support_losses": int((q["control_hit"] & ~q["policy_hit"]).sum()),
            "rr_wins": int((delta > 1e-12).sum()), "rr_losses": int((delta < -1e-12).sum()),
            "rr_capture_top25": int(((q["control_rr"] == 0.) & (q["policy_rr"] > 0.)).sum()),
            "control_mrr25": q["control_rr"].mean(), "policy_mrr25": q["policy_rr"].mean(),
            "paired_mrr25": paired(delta, q["family"].to_numpy()),
        }
    return summary


def read(data: Path, root: Path, scores: Path, out: Path) -> dict:
    with usage.Scope() as measured:
        stage_meta, paths = open_live(root)
        score_meta = read_json(scores / "score.json")
        if (score_meta["config"]["format"] != FORMAT or score_meta["config"]["no_rag"] is not True
                or score_meta["inputs"]["stage"] != receipt.file_digest(root / "live.json")
                or any(score_meta["inputs"][k] != stage_meta["inputs"][k] for k in ("checkpoint", "backbone"))):
            raise ValueError("score output does not bind the frozen label-blind top-20% intervention")
        result_path = require_digest(scores / "scored.parquet", score_meta["outputs"]["scored.parquet"])
        require_digest(scores / "table/edges.npz", score_meta["outputs"]["table/edges.npz"])
        rows = pl.read_parquet(root / "issued.parquet")
        changed = pl.read_parquet(root / "changed.parquet")
        scored = _score_exact(pl.read_parquet(root / "native/lists_s3.parquet"), pl.read_parquet(result_path),
                              pl.read_parquet(root / "native/bags.parquet"))
        new = _score_exact(rows, pl.concat([scored, pl.read_parquet(root / "reused.parquet")]), changed)
        # Labels open only after the full issuance and both scorer outputs have been authenticated.
        stamp, _, control, q, base_score = _control(data, paths)
        request = pl.read_parquet(root / "cost.parquet", columns=["qid"])
        touched = changed["bag_id"].implode()
        replacements = pl.concat([control.filter(~pl.col("bag_id").is_in(touched)), rows])
        compare = pl.concat([base_score.filter(~pl.col("bag_id").is_in(touched)), new])
        for name, slate, value in (("control", control, base_score), ("policy", replacements, compare)):
            current = (slate.join(q.select("bag_id", "truth_key"), on="bag_id", validate="m:1")
                       .with_columns(is_true=pl.col("key") == pl.col("truth_key"))
                       .join(value.rename({"score": f"{name}_rr"}), on=ID, validate="1:1"))
            q = (expected_rr(q, current, (f"{name}_rr",)).with_columns(
                pl.col("bag_id").is_in(current.filter("is_true")["bag_id"].implode()).alias(f"{name}_hit")))
        per = q.with_columns(
            triggered=pl.col("qid").is_in(request["qid"].implode()),
            changed=pl.col("bag_id").is_in(touched), rr_delta=pl.col("policy_rr") - pl.col("control_rr"),
        )
        if per.filter(~pl.col("changed") & (pl.col("rr_delta") != 0.)).height:
            raise ValueError("an unchanged W1 query received a different expected RR")
        summary = _summary(per)
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        target = dest / "per-query.parquet"
        per.drop("truth_key", "truth_formula").sort("qid").write_parquet(target)
        meta = receipt.receipt({"stage": root / "live.json", "scores": scores / "score.json",
                                "label_bags": Path(stamp["config"]["paths"]["eval_bags"])},
                               {"format": FORMAT, "usage": measured.report(), "same_model": True, **summary})
        meta["outputs"] = {target.name: receipt.file_digest(target)}
        receipt.write(dest / "read.json", meta)
    return summary


def budget_curve(root: Path, late: Path, profile: Path, parity: Path, out: Path) -> list[dict]:
    """Read nested gates from fixed exact per-query scores and identical batched proposals."""
    stage_stamp, read_stamp, cost_stamp = (root / "live.json", late / "read.json", profile / "profile.json")
    stage_meta, exact, cost_meta, matched = map(read_json, (stage_stamp, read_stamp, cost_stamp, parity))
    if (exact["inputs"]["stage"] != receipt.file_digest(stage_stamp) or not exact["config"]["same_model"]
            or matched["format"] != "c3-live-batch-parity-v1"
            or matched["inputs"]["one_bag"] != stage_meta["inputs"]["profile"]
            or matched["inputs"]["batched"] != receipt.file_digest(cost_stamp)):
        raise ValueError("score and batched CPU work do not bind the same W1 policy")
    roster = ("gate_rank", "qid", "p_absent")
    issued = pl.read_parquet(require_digest(root / "cost.parquet", stage_meta["outputs"]["cost.parquet"]),
                             columns=roster).sort("gate_rank")
    costs = pl.read_parquet(require_digest(profile / "cost.parquet", cost_meta["outputs"]["cost.parquet"]),
                            columns=[*roster, "cpu_s"]).sort("gate_rank")
    per = pl.read_parquet(require_digest(late / "per-query.parquet", exact["outputs"]["per-query.parquet"]))
    if (len(issued) != BUDGET or not costs.select(roster).cast(issued.schema).equals(issued)
            or len(per) != exact["config"]["w1"]["queries"] or per["qid"].n_unique() != len(per)):
        raise ValueError("score and batched cost must cover the exact query roster")
    result = []
    for pct in (5, 10, 15, 20):
        use = costs.head(len(per) * pct // 100)
        applies = per["qid"].is_in(use["qid"].cast(per.schema["qid"]).implode())
        delta = np.where(applies.to_numpy(), per["rr_delta"].to_numpy(), 0.)
        result.append({"budget_pct": pct, "requests": len(use), "p_absent_min": use["p_absent"].min(),
                       "cpu_s": use["cpu_s"].sum(), "paired_mrr25": paired(delta, per["family"].to_numpy())})
    end, full = result[-1]["paired_mrr25"], exact["config"]["w1"]["paired_mrr25"]
    if (end["families"] != full["families"] or
            not np.allclose([end["delta"], *end["ci95"]], [full["delta"], *full["ci95"]], rtol=0., atol=1e-12)):
        raise ValueError("top-20% curve endpoint differs from the full W1 read")
    out.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(out, receipt.receipt({"stage": stage_stamp, "read": read_stamp, "batched": cost_stamp,
                                       "parity": parity}, {"format": FORMAT, "budget_curve": result}))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="phase", required=True)
    prep, run, support_only, late, curve = (cmd.add_parser(n) for n in ("stage", "score", "support", "read", "curve"))
    prep.add_argument("--profile", type=Path, required=True)
    run.add_argument("--units", type=int, required=True)
    late.add_argument("--scores", type=Path, required=True)
    for name in ("read", "profile", "parity"):
        curve.add_argument(f"--{name}", type=Path, required=True)
    for p in (run, support_only, late, curve):
        p.add_argument("--stage", type=Path, required=True)
    for p in (prep, support_only, late):
        p.add_argument("--data", type=Path, default=Path("data"))
    for p in (prep, run, support_only, late, curve):
        p.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if a.phase == "stage":
        reply = stage(a.data.resolve(), a.profile.resolve(), a.out.resolve())
    elif a.phase == "score":
        reply = score(a.stage.resolve(), a.out.resolve(), a.units)
    elif a.phase == "support":
        reply = support(a.data.resolve(), a.stage.resolve(), a.out.resolve())
    elif a.phase == "curve":
        reply = budget_curve(a.stage.resolve(), a.read.resolve(), a.profile.resolve(), a.parity.resolve(), a.out.resolve())
    else:
        reply = read(a.data.resolve(), a.stage.resolve(), a.scores.resolve(), a.out.resolve())
    print(reply, flush=True)


if __name__ == "__main__":
    main()
