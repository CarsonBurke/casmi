"""Seal native IsoFormer A/B inputs and read exact-key paired ranks."""

from __future__ import annotations

import argparse
import json
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.metric import place
from scripts.omni_np.evaluate import (
    CLEAN_Z_QIDS,
    H1,
    NP500,
    SIMDATA,
    acquisitions_match,
    clean_z_queries,
    frozen_panel,
    join_score,
    query_rr,
    score_path,
    spearman,
    summaries,
)
from scripts.setrank.current_w1 import SOURCES as W1_SOURCES

ID = ("qid", "ik14")
NATIVE = Path("tmp/omni_np_20261124/eval")
W1 = Path("tmp/setrank_20261124/cv")
W1_COPY_AUDIT = Path("tmp/iso_rag_20261124/fit-impact")
H1_LISTS = Path("tmp/iso_unified_20261124/eval/h1-full")
PANELS = ("np500", "h1", "clean_z", "w1")
ARMS = ("frozen", "unfrozen")
CAP = 128
SHARD_ROWS = 64_000
FIT_STEPS = 3423
TREATMENT = {"unfreeze_backbone_mode", "backbone_lr_scale", "backbone_l2_sp_weight", "backbone_grad_checkpoint"}


def _signed(path: Path, digest: dict) -> Path:
    if receipt.file_digest(path) != digest:
        raise ValueError(f"{path}: sealed file changed")
    return path


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _projection(native: Path, slate: pl.DataFrame) -> pl.DataFrame:
    """Select real physical rows and verify matching geometry row, formula and identity."""
    native_table = native / "table.parquet"
    metadata = [name for name in ("row", "formula", "mkey") if name in slate]
    prepared = pl.read_parquet(native_table).join(
        slate.select(*ID, *(pl.col(c).alias(f"_expected_{c}") for c in metadata)),
        on=list(ID), how="inner", validate="1:1",
    )
    if prepared.height != slate.height:
        raise ValueError(f"{native_table}: missing a nominated drawing")
    shared = [c for c in metadata if c in prepared]
    if shared and prepared.filter(
        pl.any_horizontal(~pl.col(c).eq_missing(pl.col(f"_expected_{c}")) for c in shared),
    ).height:
        raise ValueError(f"{native_table}: nominated drawing metadata changed")
    return (prepared.drop(*(f"_expected_{c}" for c in metadata))
            .join(slate.select(*ID, *(c for c in metadata if c not in prepared)), on=list(ID), validate="1:1"))


def _proposal(slate: pl.DataFrame) -> pl.DataFrame:
    return slate.select(*ID, score=-pl.col("nomination_rank").cast(pl.Float64))


def _publish(root: Path, name: str, native: Path, rows: pl.DataFrame, proposed: pl.DataFrame, mode: str,
             queries: pl.DataFrame | None = None) -> dict:
    if rows.is_empty() or rows.select(ID).is_duplicated().any():
        raise ValueError(f"{name}: expected a nonempty native table with unique physical candidates")
    if proposed.select(ID).is_duplicated().any() or rows.select(ID).join(proposed, on=list(ID), how="anti").height:
        raise ValueError(f"{name}: frozen proposal does not cover the candidate table")
    part = root / name
    part.mkdir()
    for entry in ("packed", "spectra", "build.json", "edges.npz", "count.json"):
        (part / entry).symlink_to((native / entry).resolve())
    if queries is None:
        (part / "queries.parquet").symlink_to((native / "queries.parquet").resolve())
    else:
        queries.sort("qid").write_parquet(part / "queries.parquet")
    if (native / "raw_peaks.npy").exists():
        (part / "raw_peaks.npy").symlink_to((native / "raw_peaks.npy").resolve())
    ordered = rows.sort(ID)
    ordered.select(*ID, "mkey", "is_true", *(["isomer_row"] if "isomer_row" in rows else [])).write_parquet(
        part / "labels.parquet",
    )
    ordered.select(*ID, "row", "ok", *(["formula"] if "formula" in rows else [])).write_parquet(
        part / "table.parquet",
    )
    proposed.sort(ID).write_parquet(part / "proposal.parquet")
    files = ("build.json", "queries.parquet", "packed/packed.json", "labels.parquet", "table.parquet", "proposal.parquet")
    return {"mode": mode, "rows": rows.height, "nomination_truth_reach": rows.filter("is_true")["qid"].n_unique(),
            "files": {f: receipt.file_digest(part / f) for f in files}}


def _with_truth(rows: pl.DataFrame, queries: pl.DataFrame) -> pl.DataFrame:
    labelled = (rows.join(queries.select("qid", "metric_key"), on="qid", validate="m:1")
                .with_columns(is_true=pl.col("mkey").eq(pl.col("metric_key")).fill_null(False))
                .drop("metric_key"))
    if labelled.height != rows.height:
        raise ValueError("candidate table addresses a query outside the signed denominator")
    return labelled


def _np500(data: Path, out: Path, checkpoint: Path) -> tuple[pl.DataFrame, dict, dict]:
    from casmi.setrank_nomination import nominate
    from scripts.setrank.prep_cv import np500

    q, candidates, inputs = np500(data)
    q = q.rename({"group": "family"})
    archive = data / NP500
    q = q.join(pl.read_parquet(archive / "query_list.parquet", columns=["qid", "heavy", "stratum"]),
               on="qid", validate="1:1")
    nn = archive / "nn.parquet"
    q = q.join(pl.read_parquet(nn).filter(pool="db").select("qid", "nn_tanimoto"), on="qid", how="left", validate="1:1")
    right, perm = (data / NATIVE / "np500-db" / view for view in ("right", "perm"))
    # NP500 truths are natural DB rows. An injected/non-DB structure must not enter nomination.
    db = (pl.scan_parquet(archive / "rows.parquet").filter(pl.col("pool") == "db").select(*ID, "isomer_row")
          .collect())
    candidates = candidates.join(db.filter(pl.col("isomer_row") >= 0).select(ID), on=list(ID), how="semi")
    if candidates.height != db.height or candidates.height != 303_162:
        raise ValueError("NP500 projection must reproduce the complete natural DB roster")
    new, new_meta = score_path(right, "omni-np", checkpoint)
    candidates = join_score(candidates, new, "omni_np")
    slate = nominate(candidates.select(*ID, "mkey", "formula", "omni_np", "cut_only", "analog_ctx"),
                     ("omni_np", "cut_only", "analog_ctx"), limit=CAP)
    physical = _with_truth(_projection(right, slate), q)
    control = _with_truth(_projection(perm, slate), q)
    if not physical.select(*ID, "mkey", "formula", "ok").sort(ID).equals(
        control.select(*ID, "mkey", "formula", "ok").sort(ID),
    ):
        raise ValueError("NP500 right and permutation do not share the same physical candidate identities")
    q_right = pl.read_parquet(right / "queries.parquet").select("qid", "spectra").sort("qid")
    recorded = q.select("qid", pl.col("scans").cast(pl.List(pl.Int64)).alias("spectra")).sort("qid")
    if not q_right.with_columns(pl.col("spectra").list.sort()).equals(
        recorded.with_columns(pl.col("spectra").list.sort()),
    ):
        raise ValueError("NP500 right spectrum bags changed")
    q_perm = pl.read_parquet(perm / "queries.parquet").select("qid", "spectra").sort("qid")
    if (not q_perm["qid"].equals(q_right["qid"])
            or q_perm.filter(pl.col("spectra").list.sort() == q_right["spectra"].list.sort()).height
            or not q_perm.equals(pl.read_parquet(archive / "table_perm/queries.parquet")
                                 .select("qid", "spectra").sort("qid"))):
        raise ValueError("NP500 permutation is not the matched acquisition control")
    parts = {"right": _publish(out, "right", right, physical, _proposal(slate), "union-topk"),
             "perm": _publish(out, "perm", perm, control, _proposal(slate), "union-topk")}
    return q, parts, inputs | {"nearest": nn, "omni_np": new, "omni_np_receipt": new_meta}


def _w1_copy_flags(queries: pl.DataFrame, audit: Path) -> tuple[pl.DataFrame, Path]:
    manifest = _json(audit / "manifest.json")
    name = "w1-query-flags.parquet"
    path = _signed(audit / name, manifest["outputs"][name])
    identity = ["qid", "pool", "cls", "metric_key"]
    flags = pl.read_parquet(path).rename({"truth_key": "metric_key"})
    if (not flags.select(identity).sort("qid").equals(queries.select(identity).sort("qid"))
            or flags["exclude_from_strict_w1"].null_count()
            or flags.filter("exclude_from_strict_w1").sort("qid")["qid"].to_list()
            != sorted(manifest["counts"]["w1_source_copy_qids"])):
        raise ValueError("W1 containment flags address a different signed query roster")
    return queries.join(flags.select("qid", "exclude_from_strict_w1"), on="qid", validate="1:1"), path


def _w1(data: Path, out: Path) -> tuple[pl.DataFrame, dict, dict]:
    base = data / W1
    sealed = base / "w1-read.json"
    inputs = _json(sealed)["binding"]["inputs"]
    slots = _signed(base / "w1.slots.parquet", inputs["w1.slots.parquet"])
    queries = _signed(base / "w1.queries.parquet", inputs["w1.queries.parquet"])
    q = pl.read_parquet(queries)
    rows = pl.read_parquet(slots, columns=[*ID, "mkey", "formula", "row", "source", "nomination_rank"])
    if (q.height != 2750 or rows.height != 351_632 or rows.select("qid", "mkey").is_duplicated().any()
            or rows["nomination_rank"].max() > CAP or set(rows["source"]) != set(W1_SOURCES)):
        raise ValueError("W1 does not match the signed 128-candidate nomination")
    if rows.group_by("qid", "formula").agg(pl.col("source").n_unique()).filter(pl.col("source") > 1).height:
        raise ValueError("W1 needs joint packing for a formula that crosses native sources")
    audit = data / W1_COPY_AUDIT
    q, flags = _w1_copy_flags(q, audit)
    rows = rows.join(q.filter("exclude_from_strict_w1").select("qid"), on="qid", how="anti")
    parts = {}
    for name in W1_SOURCES:
        native = data / "e2s/omni" / name
        slate = rows.filter(source=name)
        # Check exact source selection and spectra for every query with a nominated candidate.
        used = slate.select("qid").unique()
        native_q = (pl.read_parquet(native / "queries.parquet").select("qid", "spectra")
                    .join(used, on="qid", how="semi").sort("qid"))
        expected = (q.select("qid", pl.col("scans").alias("spectra")).join(used, on="qid", how="semi").sort("qid"))
        if not native_q.with_columns(pl.col("spectra").list.sort()).equals(expected):
            raise ValueError(f"{name}: stale W1 acquisition bag")
        parts[name] = _publish(out, name, native, _with_truth(_projection(native, slate), q),
                               _proposal(slate), "union-topk")
    return q, parts, {"slots": slots, "queries": queries, "slot_receipt": sealed,
                      "w1_copy_audit": audit / "manifest.json", "w1_copy_flags": flags}


def _full_proposal(native: Path, rows: pl.DataFrame, checkpoint: Path) -> tuple[pl.DataFrame, tuple[Path, Path]]:
    signed = score_path(native, "omni-np", checkpoint)
    proposal = join_score(rows.select(ID), signed[0], "score")
    if not proposal["score"].is_finite().fill_null(False).any():
        raise ValueError(f"{native}: guarded Omni-np proposal has no finite scores")
    return proposal, signed


def _cap_full(rows: pl.DataFrame, proposal: pl.DataFrame, limit: int = CAP) -> tuple[pl.DataFrame, pl.DataFrame]:
    ranked = (proposal.filter(pl.col("score").is_finite()).join(rows.filter("ok").select(ID), on=list(ID), how="semi")
              .sort(["qid", "score", "ik14"], descending=[False, True, False])
              .group_by("qid", maintain_order=True).head(limit))
    return rows.join(ranked.select(ID), on=list(ID), how="semi"), ranked


def _label_clean_aliases(rows: pl.DataFrame, queries: pl.DataFrame, store) -> pl.DataFrame:
    wanted = rows.join(queries.select("qid", "skeleton"), on="qid", validate="m:1")
    db = wanted["isomer_row"].to_numpy()
    known = wanted["skeleton"].to_numpy()
    catalogue = np.zeros(len(wanted), dtype=np.uint64)
    catalogue[db >= 0] = store.skel[db[db >= 0]]
    maybe = np.flatnonzero((db >= 0) & ((catalogue == known) | (catalogue == 0) | (known == 0)))
    if len(maybe):
        unique, inverse = np.unique(db[maybe], return_inverse=True)
        exact = store.metric_keys(unique, grant()).astype(str)
        if (np.char.str_len(exact) != 14).any():
            raise ValueError("conditional clean-z alias has no exact metric key")
        keys = wanted["mkey"].scatter(maybe, pl.Series(exact[inverse].tolist(), dtype=pl.String))
        wanted = wanted.with_columns(keys)
    return _with_truth(wanted.drop("skeleton"), queries)


def _h1(data: Path, out: Path, checkpoint: Path) -> tuple[pl.DataFrame, dict, dict]:
    from scripts.setrank.prep_cv import h1

    q, _, inputs = h1(data)
    q = q.rename({"group": "family"})
    frozen, _ = frozen_panel(data / SIMDATA / "h1-compact")
    native = data / NATIVE / "h1"
    source = pl.read_parquet(frozen, columns=[*ID, "mkey"])
    chemistry = data / H1_LISTS / "eval.json"
    lists = _signed(chemistry.with_name("lists_s3.parquet"), _json(chemistry)["outputs"]["lists_s3.parquet"])
    formulas = (pl.read_parquet(lists, columns=[*ID, "key", "formula", "source"]).filter(source="h1")
                .rename({"key": "mkey"}).drop("source").unique())
    source = source.join(formulas, on=[*ID, "mkey"], validate="1:1")
    rows = _with_truth(_projection(native, source), q)
    correct_formula = _h1_same_formula(rows, q)
    if (q.height != 154 or rows.height != 76_600 or rows["formula"].null_count()
            or correct_formula.height != 63_519 or correct_formula.filter("is_true")["qid"].n_unique() != 145
            or rows.filter("is_true").height != correct_formula.filter("is_true").height):
        raise ValueError("H1 candidate or truth reach changed")
    acquisitions_match(q.rename({"scans": "spectra"}), pl.read_parquet(native / "queries.parquet"),
                       data / H1 / "tree/data/test/spectra_store")
    proposed, signed = _full_proposal(native, rows, checkpoint)
    return q, {"h1": _publish(out, "h1", native, rows, proposed, "fixed-formula-ctx")}, inputs | {
        "panel": frozen, "omni_np": signed, "formula_receipt": chemistry, "formula_lists": lists,
    }


def _h1_same_formula(rows: pl.DataFrame, queries: pl.DataFrame) -> pl.DataFrame:
    return rows.join(queries.select("qid", "formula"), on=["qid", "formula"], how="semi")


def _clean_z(data: Path, out: Path, checkpoint: Path) -> tuple[pl.DataFrame, dict, dict]:
    from casmi.chem import skeletons
    from casmi.e2s.isomers import IsomerStore

    frozen, queries = frozen_panel(data / SIMDATA / "clean-z-compact")
    q = clean_z_queries(data, None).join(
        pl.read_parquet(frozen).select(pl.col("qid").cast(pl.UInt32), "smiles", metric_key="mkey"),
        on="qid", validate="1:1",
    )
    q = q.with_columns(pl.Series("skeleton", skeletons(q["smiles"], grant()))).drop("smiles")
    store = IsomerStore.open(data / "e2s/isomers", unmasked=True)
    composition = data / NATIVE / "clean-z-composed.json"
    sources = _json(composition)["inputs"]
    parts, q_parts, head_inputs, total = {}, [], [], 0
    for name in ("z-np", *(f"z-other-{i}" for i in range(6))):
        native = data / NATIVE / name
        for file, digest in sources[name].items():
            _signed(native / file, digest)
        _signed(store.path / "meta.json", _json(native / "build.json")["inputs"]["catalogue"])
        rows = _with_truth(pl.read_parquet(native / "table.parquet"), q)
        if rows.filter(pl.col("is_true") != (pl.col("isomer_row") < 0)).height:
            raise ValueError(f"{name}: the known-formula roster lost its fixed conditional truth")
        source_rows = rows.height
        inserted = rows.filter("is_true").height
        proposed, signed = _full_proposal(native, rows, checkpoint)
        rows, proposed = _cap_full(rows, proposed)
        labels = _label_clean_aliases(rows, q, store)
        parts[name] = _publish(out, name, native, labels, proposed, "topk") | {
            "source_rows": source_rows, "truth_inserted_upstream": inserted,
        }
        q_parts.append(pl.read_parquet(native / "queries.parquet").select("qid", "spectra"))
        head_inputs.extend(signed)
        total += source_rows
    if q.height != 688 or total != 1_842_040 or sum(p["truth_inserted_upstream"] for p in parts.values()) != q.height:
        raise ValueError("clean-z conditional roster changed")
    acquisitions_match(q, pl.concat(q_parts), data / "corpus/spectra_store")
    return q.drop("skeleton"), parts, {"panel": frozen, "queries": queries, "roster": data / CLEAN_Z_QIDS,
                                      "composition": composition, "proposal_scores": head_inputs}


def prepare(panel: str, data: Path, out: Path, backbone: Path) -> None:
    builds = {"np500": _np500, "h1": _h1, "clean_z": _clean_z}
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch, usage.Scope() as scope:
        work = Path(scratch) / "stage"
        work.mkdir()
        q, parts, sources = (_w1(data, work) if panel == "w1" else builds[panel](data, work, backbone))
        q.sort("qid").write_parquet(work / "queries.parquet")
        binding = receipt.receipt(sources | {"backbone": backbone}, {
            "panel": panel, "parts": parts, "data": str(data.resolve()),
            "truth_inserted_conditional": panel == "clean_z", "cap": CAP,
            "queries": receipt.file_digest(work / "queries.parquet"), "usage": scope.report(),
        })
        receipt.write(work / "manifest.json", binding)
        work.rename(out)


def _part(prepared: Path, name: str) -> tuple[Path, dict, dict]:
    binding = _json(prepared / "manifest.json")
    part = prepared / name
    config = binding["config"]["parts"][name]
    for file, digest in config["files"].items():
        _signed(part / file, digest)
    if binding["config"]["panel"] == "w1" and "w1_copy_flags" not in binding["inputs"]:
        raise ValueError("W1 held data must bind the inherited-backbone containment audit")
    if binding["config"]["panel"] == "h1" and "formula_lists" not in binding["inputs"]:
        raise ValueError("H1 held data must bind the exact candidate formulas")
    return part, config, binding


def _assign_queries(rows: pl.DataFrame, queries: pl.DataFrame, target: int) -> list[tuple[list[int], int]]:
    """Greedily balance candidate/acquisition instances under a soft per-shard drawing limit."""
    if target < 1:
        raise ValueError("shard row target must be positive")
    counts = (rows.group_by("qid").agg(drawings=pl.len(), live=pl.col("ok").sum())
              .join(queries.select("qid", scans=pl.col("spectra").list.len()), on="qid", how="left", validate="1:1")
              .with_columns(instances=pl.col("live").cast(pl.Int64) * pl.col("scans"))
              .sort(["instances", "drawings", "qid"], descending=[True, True, False]))
    if counts.is_empty() or counts["scans"].null_count():
        raise ValueError("candidate shards need a bound acquisition bag for every query")
    n_parts = min(ceil(len(rows) / target), counts.height)
    cap = max(target, counts["drawings"].max())
    assigned = [[] for _ in range(n_parts)]
    loads = [(0, 0) for _ in range(n_parts)]
    for qid, n, _, _, work in counts.iter_rows():
        eligible = (i for i, (_, size) in enumerate(loads) if size + n <= cap)
        i = min(eligible, key=loads.__getitem__, default=len(loads))
        if i == len(loads):
            loads.append((0, 0))
            assigned.append([])
        cost, size = loads[i]
        loads[i] = cost + work, size + n
        assigned[i].append(qid)
    return [(sorted(ids), load[0]) for ids, load in zip(assigned, loads, strict=True) if ids]


def shard(prepared: Path, out: Path, target: int = SHARD_ROWS) -> None:
    """Reproject a sealed W1 or H1 slate into query-intact native score parts."""
    manifest = prepared / "manifest.json"
    previous = _json(manifest)
    source = previous["config"]
    if source["panel"] not in ("w1", "h1"):
        raise ValueError("query sharding is available for W1 and H1")
    denominator = _signed(prepared / "queries.parquet", source["queries"])
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch, usage.Scope() as scope:
        work = Path(scratch) / "stage"
        work.mkdir()
        parts = {}
        for name in source["parts"]:
            native, config, _ = _part(prepared, name)
            rows = (pl.read_parquet(native / "table.parquet")
                    .join(pl.read_parquet(native / "labels.parquet"), on=list(ID), validate="1:1"))
            queries = pl.read_parquet(native / "queries.parquet")
            proposal = pl.read_parquet(native / "proposal.parquet")
            allocations = _assign_queries(rows, queries, target)
            for idx, (ids, instances) in enumerate(allocations):
                part_name = name if len(allocations) == 1 else f"{name}-{idx:02d}"
                parts[part_name] = _publish(
                    work, part_name, native, rows.filter(pl.col("qid").is_in(ids)),
                    proposal.filter(pl.col("qid").is_in(ids)), config["mode"],
                    queries=queries.filter(pl.col("qid").is_in(ids)),
                ) | {"shard_of": name, "queries": len(ids), "instances": instances}
            if sum(p["rows"] for p in parts.values() if p["shard_of"] == name) != config["rows"]:
                raise ValueError(f"{name}: sharding changed the sealed candidate count")
        (work / "queries.parquet").write_bytes(denominator.read_bytes())
        binding = receipt.receipt({"prepared": manifest}, source | {
            "parts": parts, "shard_row_target": target, "usage": scope.report(),
        })
        binding["inputs"] = previous["inputs"] | binding["inputs"]
        receipt.write(work / "manifest.json", binding)
        work.rename(out)


def _fit_contract(saved: dict) -> tuple[str, dict]:
    fit = saved.get("fit_binding", {})
    if not fit.get("plan", {}).get("strict_inputs"):
        raise ValueError("expected a strict Stage 3 checkpoint with a sealed fit roster")
    mode = saved["train_config"]["unfreeze_backbone_mode"]
    if mode not in ("none", "top-gnn"):
        raise ValueError("this paired read requires frozen and top-gnn arms")
    # The two arms use the same candidate list, batch plan, axial recipe and update count.
    shared_cfg = {name: value for name, value in fit["config"].items() if name not in TREATMENT}
    return mode, {**fit, "config": shared_cfg, "step": saved["step"], "axial": saved["model_config"]}


def _context_mode(part: Path) -> str:
    schema = pl.read_parquet_schema(part / "table.parquet")
    return "fixed-formula-ctx" if "formula" in schema else "fixed-ctx"


def _final_fit_contract(saved: dict) -> tuple[str, dict]:
    mode, fit = _fit_contract(saved)
    if saved["step"] != FIT_STEPS or not saved.get("val"):
        raise ValueError(f"held scoring requires the final {FIT_STEPS}-update EMA with development results")
    return mode, fit


def layout(prepared: Path, out: Path, max_units: int = 1) -> None:
    from casmi.isoformer.eval import _prepare_table_units, _select_fixed_context
    from casmi.omni.evaluate import CostTables, load_table

    manifest = prepared / "manifest.json"
    inputs: dict = {"prepared": manifest}
    parts = {}
    with usage.Scope() as scope:
        for name in _json(manifest)["config"]["parts"]:
            part, _, _ = _part(prepared, name)
            edges = part / "edges.npz"
            table, _, queries, store, spectra, _, _ = load_table(part)
            counts = CostTables(store, spectra, edges)
            anchors = pl.read_parquet(part / "proposal.parquet", columns=[*ID, "score"])
            selected = _select_fixed_context(table.with_row_index("orig_idx"), anchors,
                                             by_formula=_context_mode(part) == "fixed-formula-ctx")
            _, rs, shapes, bucket = _prepare_table_units(
                part, selected, queries, store, spectra, counts, 64, max_units,
            )
            exact_edges = counts.inst(rs.i_mol, rs.i_spec)[:, 4].sum(dtype=np.int64)
            work = []
            for idx, shape in enumerate(shapes):
                work.append({"batches": int((bucket == idx).sum()), "instances": shape.spectra,
                             "edges": shape.edges, "input_bytes": shape.layout()[1], "formulas": shape.item_rows,
                             "pairs": shape.pairs, "query_peaks": shape.upeaks})
            parts[name] = {"drawings": table.height, "primary": int(selected["is_primary"].sum()),
                           "instances": len(rs.i_mol), "edges": int(exact_edges), "buckets": work}
            inputs[name] = [edges, part / "count.json"]
            del counts, rs, spectra, store
    out.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(out, receipt.receipt(inputs, {"parts": parts, "max_units": max_units, "usage": scope.report()}))


def score(prepared: Path, name: str, checkpoint: Path, backbone: Path, out: Path, max_units: int = 1) -> None:
    import torch

    from casmi.isoformer.checkpoints import require_checkpoint
    from casmi.isoformer.eval import score_table
    from casmi.omni.evaluate import count_basis

    part, _, binding = _part(prepared, name)
    context_mode = _context_mode(part)
    base_hash = binding["inputs"]["backbone"]
    _signed(backbone, base_hash)
    saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    if saved.get("backbone_sha256") != base_hash["sha256"]:
        raise ValueError(f"{checkpoint}: expected the sealed Omni-np EMA")
    require_checkpoint(saved, checkpoint)
    mode, fit = _final_fit_contract(saved)
    del saved
    base = torch.load(backbone, map_location="cpu", mmap=True, weights_only=False)
    adducts = tuple(base["omni"]["adducts"])
    del base
    counts = _json(part / "count.json")
    if counts["basis"] != count_basis(part, adducts):
        raise ValueError(f"{name}: edge counts address a different graph/scan build")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as workspace, usage.Scope() as scope:
        temp = Path(workspace) / "scores.parquet"
        score_table(checkpoint, part, temp, mode=context_mode, proposal_path=part / "proposal.parquet",
                    max_units=max_units, backbone_ckpt=backbone)
        values = pl.read_parquet(temp)
        if (not values.select(ID).equals(pl.read_parquet(part / "table.parquet", columns=ID))
                or values.filter(pl.col("scored_by_iso") & ~pl.col("score").is_finite().fill_null(False)).height):
            raise ValueError(f"{name}: native score changed the physical roster or emitted a nonfinite score")
        temp.replace(out)
        digest = receipt.receipt({"prepared": prepared / "manifest.json", "checkpoint": checkpoint,
                                  "edges": part / "edges.npz", "count": part / "count.json", "scores": out},
                                 {"part": name, "mode": mode, "context_mode": context_mode, "max_units": max_units,
                                  "fit": fit, "usage": scope.report()})
        receipt.write(out.with_suffix(".json"), digest)


def _score_rows(path: Path, part: Path, name: str, prepared: Path, mode: str, score_col: str
                ) -> tuple[pl.DataFrame, dict]:
    result = _json(path.with_suffix(".json"))
    if (result["config"]["part"] != name or result["config"]["mode"] != mode
            or result["config"].get("context_mode") != _context_mode(part)):
        raise ValueError(f"{path}: score arm, native part or sealed context mode is different")
    expected = {"prepared": prepared / "manifest.json", "edges": part / "edges.npz",
                "count": part / "count.json", "scores": path}
    for role, file in expected.items():
        _signed(file, result["inputs"][role])
    scores = (pl.read_parquet(path, columns=[*ID, "score", "r_iso", "ll_weighted", "scored_by_iso"])
              .select(*ID, pl.when("scored_by_iso").then("score").alias(score_col),
                      pl.when("scored_by_iso").then("r_iso").alias(f"{score_col}_r_iso"),
                      pl.when("scored_by_iso").then("ll_weighted").alias(f"{score_col}_ll_weighted")))
    return scores, result


def _clean_keys(rows: pl.DataFrame, queries: pl.DataFrame, store) -> pl.DataFrame:
    """Resolve the union of both arms' rank-changing DB drawings once."""
    hit = np.zeros(len(rows), dtype=bool)
    for name in ARMS:
        values = rows[name].to_numpy()
        best = rows.select(pl.when(pl.col("is_true") & pl.col(name).is_finite())
                           .then(pl.col(name)).max().over("qid").fill_null(-np.inf)).to_series().to_numpy()
        above, tied = place(values, best)
        hit |= np.isfinite(values) & (above | tied)
    needed = np.flatnonzero(hit & rows["mkey"].is_null().to_numpy())
    if not len(needed):
        return _with_truth(rows, queries)
    unique, inverse = np.unique(rows["isomer_row"].to_numpy()[needed], return_inverse=True)
    if (unique < 0).any():
        raise ValueError("conditional clean-z truth lacks its sealed metric key")
    exact = store.metric_keys(unique, grant()).astype(str)
    if (np.char.str_len(exact) != 14).any():
        raise ValueError("a rank-relevant conditional clean-z drawing has no exact metric key")
    keys = rows["mkey"].scatter(needed, pl.Series(exact[inverse].tolist(), dtype=pl.String))
    return _with_truth(rows.with_columns(keys), queries)


def _paired_rows(prepared, part, name, scores) -> tuple[pl.DataFrame, list[dict]]:
    rows = pl.read_parquet(part / "labels.parquet")
    bindings = []
    for label, expected, directory in zip(ARMS, ("none", "top-gnn"), scores, strict=True):
        values, binding = _score_rows(directory / f"{name}.parquet", part, name, prepared, expected, label)
        if not values.select(ID).equals(rows.select(ID)):
            raise ValueError(f"{name}: score rows differ from the prepared physical roster")
        rows = rows.join(values, on=list(ID), validate="1:1")
        bindings.append(binding)
    return rows, bindings


def _channel_summaries(channels: dict[str, pl.DataFrame], groups: dict[str, pl.Expr]) -> dict:
    result = {}
    for channel, rows in channels.items():
        columns = tuple(f"{arm}_{channel}" for arm in ARMS)
        result[channel] = summaries(rows, groups, columns, ((columns[1], columns[0]),))
    return result


def _acquisition_effect(right: pl.DataFrame, perm: pl.DataFrame, groups: dict[str, pl.Expr]) -> dict:
    from scripts.analog_ctx.report import read_summary

    columns = tuple(f"{arm}_ll_weighted" for arm in ARMS)
    paired = right.join(perm.select("qid", *columns), on="qid", suffix="_wrong", validate="1:1")
    if paired.height != right.height or paired.height != perm.height:
        raise ValueError("the kinetic acquisition contrast changed query membership")
    gaps = paired.with_columns(*(pl.col(c) - pl.col(f"{c}_wrong") for c in columns))
    return {group: read_summary(gaps.filter(where), columns, ((columns[1], columns[0]),))
            for group, where in groups.items()}


def read(prepared: Path, frozen: Path, unfrozen: Path, out: Path) -> None:
    from casmi.e2s.isomers import IsomerStore

    bound = prepared / "manifest.json"
    config = _json(bound)["config"]
    panel = config["panel"]
    queries = _signed(prepared / "queries.parquet", config["queries"])
    q = pl.read_parquet(queries)
    store = IsomerStore.open(Path(config["data"]) / "e2s/isomers", unmasked=True) if panel == "clean_z" else None
    sources, seen, per_part, names, channels = [], None, {}, {}, {}
    with usage.Scope() as scope:
        for name in config["parts"]:
            part = prepared / name
            _signed(part / "labels.parquet", config["parts"][name]["files"]["labels.parquet"])
            rows, bindings = _paired_rows(prepared, part, name, (frozen, unfrozen))
            sources.extend(folder / f"{name}.json" for folder in (frozen, unfrozen))
            pair = [(b["inputs"]["checkpoint"], b["config"]["fit"]) for b in bindings]
            if ((seen is not None and pair != seen) or pair[0][1] != pair[1][1]
                    or bindings[0]["config"]["max_units"] != bindings[1]["config"]["max_units"]):
                raise ValueError("A/B read mixes checkpoints or differs in fit inputs, recipe, endpoint or packing")
            seen = pair
            if store is not None:
                _signed(store.path / "meta.json", _json(part / "build.json")["inputs"]["catalogue"])
                rows = _clean_keys(rows, q, store)
            if panel == "h1":
                table = _signed(part / "table.parquet", config["parts"][name]["files"]["table.parquet"])
                rows = rows.join(pl.read_parquet(table, columns=[*ID, "formula"]), on=list(ID), validate="1:1")
            if panel in ("w1", "h1"):
                per_part[name] = rows
            else:
                panel_q = (q if panel in ("np500", "h1") else
                           q.join(pl.read_parquet(part / "queries.parquet", columns=["qid"]), on="qid", how="semi"))
                per_part[name] = query_rr(panel_q, rows, ARMS)
            if panel == "np500":
                names[name] = rows.select(*ID, "mkey", *(f"{a}_r_iso" for a in ARMS), *ARMS)
                channels[name] = {
                    channel: query_rr(q, rows, tuple(f"{arm}_{channel}" for arm in ARMS))
                    for channel in ("ll_weighted", "r_iso")
                }
        h1_full = None
        if panel == "h1":
            issued = pl.concat(per_part.values(), how="diagonal_relaxed")
            per = query_rr(q, _h1_same_formula(issued, q), ARMS)
            h1_full = query_rr(q, issued, ARMS)
        elif panel == "w1":
            per = query_rr(q, pl.concat(per_part.values(), how="diagonal_relaxed"), ARMS)
        elif panel == "np500":
            per = per_part["right"]
        else:
            per = pl.concat(per_part.values())
        if per.height != q.height or per["qid"].n_unique() != q.height:
            raise ValueError("A/B read changed the signed query denominator")
        groups = {"all": pl.lit(True)}
        if panel == "np500":
            groups.update(tan_ge_08=pl.col("nn_tanimoto") >= .8, heavy_ge_40=pl.col("heavy") >= 40)
        if panel in ("w1", "clean_z"):
            groups.update({pool: pl.col("pool") == pool for pool in q["pool"].unique().sort()})
        if panel == "w1":
            if per.filter(pl.col("exclude_from_strict_w1") & pl.col("truth_present")).height:
                raise ValueError("W1 read received a withheld query")
            groups["without_linked_sources"] = ~pl.col("exclude_from_strict_w1")
            groups.update({f"{pool}/{cls}": (pl.col("pool") == pool) & (pl.col("cls") == cls)
                           for pool, cls in q.select("pool", "cls").unique().sort("pool", "cls").iter_rows()})
        primary = summaries(per, groups, ARMS, (("unfrozen", "frozen"),))
        if h1_full is not None:
            primary.update(summaries(h1_full, {"all_formulas": pl.lit(True)}, ARMS, (("unfrozen", "frozen"),)))
        permutation = {}
        if panel == "np500":
            p = names["right"].join(names["perm"], on=[*ID, "mkey"], validate="1:1", suffix="_perm")
            if p.height != names["right"].height or p.height != names["perm"].height:
                raise ValueError("permutation control candidate membership differs")
            permutation = {"groups": summaries(per_part["perm"], groups, ARMS, (("unfrozen", "frozen"),)),
                           "rho_r_iso": {a: spearman(p, (f"{a}_r_iso", f"{a}_r_iso_perm")) for a in ARMS},
                           "rho_score": {a: spearman(p, (a, f"{a}_perm")) for a in ARMS},
                           "channel_ranks": _channel_summaries(channels["perm"], groups),
                           "kinetic_right_minus_wrong": _acquisition_effect(
                               channels["right"]["ll_weighted"], channels["perm"]["ll_weighted"], groups,
                           )}
        channel_ranks = _channel_summaries(channels.get("right", {}), groups)
        out.parent.mkdir(parents=True, exist_ok=True)
        per.write_parquet(out.with_suffix(".parquet"))
        r = receipt.receipt({"prepared": bound, "scores": sources, "per_query": out.with_suffix(".parquet")},
                            {"panel": panel, "truth_inserted_conditional": config["truth_inserted_conditional"],
                             "nomination": {name: {k: v for k, v in part.items() if k != "files"}
                                            for name, part in config["parts"].items()},
                             "metrics": primary, "permutation": permutation, "channel_ranks": channel_ranks,
                             "usage": scope.report()})
        receipt.write(out, r)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--panel", choices=PANELS, required=True)
    p.add_argument("--data", type=Path, required=True)
    h = sub.add_parser("shard")
    h.add_argument("--shard-rows", type=int, default=SHARD_ROWS)
    batch_layout = sub.add_parser("layout")
    s = sub.add_parser("score")
    s.add_argument("--part", required=True)
    s.add_argument("--checkpoint", type=Path, required=True)
    for cmd in (batch_layout, s):
        cmd.add_argument("--max-units", type=int, choices=(1, 2, 4), default=1)
    r = sub.add_parser("read")
    for arm in ARMS:
        r.add_argument(f"--{arm}", type=Path, required=True)
    for cmd in (h, batch_layout, s, r):
        cmd.add_argument("--prepared", type=Path, required=True)
    for cmd in (p, s):
        cmd.add_argument("--backbone", type=Path, required=True)
    for cmd in (p, h, batch_layout, s, r):
        cmd.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if a.cmd == "prepare":
        prepare(a.panel, a.data, a.out, a.backbone)
    elif a.cmd == "shard":
        shard(a.prepared, a.out, a.shard_rows)
    elif a.cmd == "layout":
        layout(a.prepared, a.out, a.max_units)
    elif a.cmd == "score":
        score(a.prepared, a.part, a.checkpoint, a.backbone, a.out, a.max_units)
    else:
        read(a.prepared, a.frozen, a.unfrozen, a.out)


if __name__ == "__main__":
    main()
