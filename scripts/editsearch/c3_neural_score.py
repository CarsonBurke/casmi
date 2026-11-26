"""Native unchunked IsoFormer evaluation of the signed blind clean-z portfolio."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.compile_cache import grant
from casmi.metric import grouped_rr
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_feedback_verify import snapshot, validate_owners
from scripts.editsearch.c3_neural_portfolio import ARMS, C3, _late, open_stage
from scripts.editsearch.c3_neural_writer import FORMAT as WRITER_FORMAT

FORMAT = "c3-neural-formula-isoformer-v1"
K = 128
IDENTITY = ("qid", "ik14")
SCORE_ID = ("bag_id", *IDENTITY)


def _rank(rows: pl.DataFrame, score: str) -> pl.DataFrame:
    if not rows.height:
        return pl.DataFrame(schema={"qid": rows.schema["qid"], "rr": pl.Float64})
    rows = rows.sort("qid")
    ids = rows["qid"].to_numpy()
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    scores = rows[score].to_numpy().astype(np.float64)
    rr = grouped_rr(starts, rows["is_true"].to_numpy(), scores, rows["mkey"].to_numpy())
    return pl.DataFrame({"qid": ids[starts], "rr": np.nan_to_num(rr, nan=0.)})


def gate(data: Path, archive: Path, checkpoint: Path, out: Path) -> None:
    """Read the already completed gate and prove control nominations use permuted Kin2."""
    reference = data / "tmp/verifier_20261122/np500"
    labels_path = reference / "rows.parquet"
    labels = (pl.scan_parquet(labels_path).filter(pool="db")
              .select(*IDENTITY, "is_true", mkey=pl.col("ik14")).collect())
    if labels["qid"].n_unique() != 500 or labels.select(IDENTITY).is_duplicated().any():
        raise ValueError("the true permutation gate requires the complete NP500 denominator")
    w1 = archive / "w1-norag.receipt.json"
    require_digest(checkpoint, read_json(w1)["inputs"]["checkpoint"])
    files = {"checkpoint": checkpoint, "reference": labels_path, "recorded_model": w1, "launch": archive / "score.sh"}
    results = {}
    for name in ("table", "table_perm"):
        path = archive / f"np500-{name}-k64.parquet"
        table, proposal = (reference / name / suffix for suffix in ("table.parquet", "scores/kin2.parquet"))
        files.update({name: path, f"{name}_roster": table, f"{name}_kin2": proposal})
        base = pl.read_parquet(table)
        if "pool" in base.columns:
            base = base.filter(pool="db")
        allowed = (base.select(*IDENTITY, "ok")
                   .join(pl.read_parquet(proposal, columns=[*IDENTITY, "score"]), on=list(IDENTITY),
                         how="left", maintain_order="left", validate="1:1")
                   .with_columns(score=pl.col("score").fill_null(-1.e9).fill_nan(-1.e9))
                   .with_columns(rank=pl.col("score").rank(method="ordinal", descending=True).over("qid"))
                   .filter((pl.col("rank") <= 64) & pl.col("ok")).select(*IDENTITY).sort(*IDENTITY))
        scores = pl.read_parquet(path, columns=[*IDENTITY, "score", "scored_by_iso"])
        scored = scores.filter("scored_by_iso")
        if (not scored.select(*IDENTITY).sort(*IDENTITY).equals(allowed)
                or scores.join(labels.select(*IDENTITY), on=list(IDENTITY), how="anti").height):
            raise ValueError(f"{name}: score tape differs from its own matching Kin2 nomination or NP500 roster")
        measured = labels.join(scored.select(*IDENTITY, "score"), on=list(IDENTITY), how="left", validate="1:1")
        rr = _rank(measured, "score")
        results[name] = {"queries": len(rr), "mrr25": float(rr["rr"].mean()),
                         "scored": len(scored), "truth_coverage": measured.filter(
                             pl.col("is_true") & pl.col("score").is_finite()).height}
    value = results["table_perm"]["mrr25"]
    config = {"format": FORMAT, "true_perm": True, "cap": .11, "passed": value <= .11, "results": results}
    receipt.write(out, receipt.receipt(files, config))
    print(config, flush=True)


def _source(portfolio: Path, writer: Path | None) -> tuple[dict, pl.DataFrame, pl.DataFrame, dict]:
    meta, tables = open_stage(portfolio, ("queries", "slates"))
    arms = tables["slates"]
    inputs = {"portfolio": portfolio / "portfolio.json"}
    if writer is not None:
        seal = writer / "ledger.json"
        d = read_json(seal)
        if d["config"]["format"] != WRITER_FORMAT or d["inputs"]["portfolio"] != receipt.file_digest(inputs["portfolio"]):
            raise ValueError("writer ledger belongs to another label-free portfolio")
        path = require_digest(writer / "slates.parquet", d["outputs"]["slates.parquet"])
        arms = pl.concat([arms, pl.read_parquet(path)])
        inputs.update(writer=seal, writer_slates=path)
    return meta, tables["queries"], arms, inputs


def canonical_bags(bags: pl.DataFrame, rows: pl.DataFrame) -> pl.DataFrame:
    ordered = {bag: tuple(part["ik14"]) for (bag,), part in rows.group_by("bag_id", maintain_order=True)}
    seen = {}
    native = [seen.setdefault((qid, ordered.get(bag, ())), bag)
              for bag, qid in bags.select("bag_id", "qid").iter_rows()]
    return bags.with_columns(native_bag_id=pl.Series(native, dtype=bags.schema["bag_id"]))


def _reuse_inputs(geometry: Path, scored: Path, inputs: dict) -> tuple[dict, dict]:
    geom, source = read_json(geometry / "geometry.json"), read_json(scored / "native.json")
    if (geom["config"]["format"] != FORMAT or source["config"]["format"] != FORMAT
            or source["inputs"]["geometry"] != receipt.file_digest(geometry / "geometry.json")
            or any(geom["inputs"][role] != receipt.file_digest(inputs[role])
                   for role in ("portfolio", "c3", "panel", "physical"))):
        raise ValueError("cached counts and scores come from another portfolio or physical store")
    for root, meta in ((geometry, geom), (scored, source)):
        for name, digest in meta["outputs"].items():
            require_digest(root / name, digest)
    if geom["config"]["packed"] != snapshot(geometry / "packed") or geom["config"]["spectra"] != snapshot(geometry / "spectra"):
        raise ValueError("cached native input was replaced after its original score")
    return geom, source


def _extend_table(source: pl.DataFrame, q: pl.DataFrame, before: Path, dest: Path) -> tuple[pl.DataFrame, object]:
    from casmi.e2s.kgroups import records
    from casmi.e2s.kpack import PackedSpectra, PackedStore, pack_store
    from casmi.molstore import MolStore, mol_cache
    from casmi.omni.evaluate import UNSCORED
    from scripts.iso_unified.pack_w1 import gather_graphs

    q_old = pl.read_parquet(before / "queries.parquet")
    if not q_old.sort("qid").equals(q.sort("qid")):
        raise ValueError("cached comparison addressed another readable acquisition roster")
    base = PackedStore(before / "packed")
    known = pl.read_parquet(before / "table.parquet", columns=["ik14", "row"]).unique()
    if known["ik14"].is_duplicated().any():
        raise ValueError("cached drawing identity has multiple native graph rows")
    new = (source.select("ik14", "smiles").unique()
           .join(known.select("ik14"), on="ik14", how="anti").sort("ik14"))
    packed = dest / "packed"
    if new.height:
        if new["ik14"].is_duplicated().any():
            raise ValueError("multiple drawings share a native candidate identifier")
        located = new.join(records(new["smiles"], grant(), print), on="smiles", validate="1:1", maintain_order="left")
        rows = located["idx"].to_numpy()
        mols = MolStore(mol_cache())
        scratch = dest.parent / "added-graphs"
        pack_store([(mols, int(i)) for i in rows], scratch, chunk=1024, threads=min(grant(), 4))
        pieces = pl.DataFrame({"source": ["writer"] * len(rows), "source_row": np.arange(len(rows), dtype=np.int64)})
        prefix = receipt.file_digest(before / "geometry.json")["sha256"]
        suffix = "".join(new["ik14"])
        row_id = hashlib.sha256((prefix + suffix).encode()).hexdigest()[:32]
        gather_graphs(packed, pieces, {"writer": PackedStore(scratch)}, row_id, prefix=base)
        known = pl.concat([known, new.select("ik14").with_columns(row=pl.Series(len(base) + np.arange(len(rows))))])
    else:
        packed.symlink_to((before / "packed").resolve(), target_is_directory=True)
    for name in ("spectra", "raw_peaks.npy"):
        (dest / name).symlink_to((before / name).resolve())
    t = source.select(*IDENTITY).join(known, on="ik14", validate="m:1", maintain_order="left")
    statuses = PackedStore(packed).status[t["row"].to_numpy()]
    t = (t.join(q.select("qid", readable=pl.col("spectra").list.len() > 0), on="qid",
                validate="m:1", maintain_order="left")
         .with_columns(ok=pl.col("readable") & pl.Series(statuses != UNSCORED)).drop("readable"))
    return t, PackedSpectra.load(dest / "spectra")


def _bag_signatures(rows: pl.DataFrame) -> dict:
    columns = ("ik14", "formula", "row", "ok")
    return {(part["qid"][0], tuple(part.select(columns).iter_rows())): bag
            for (bag,), part in rows.sort("bag_id", "rank").group_by("bag_id", maintain_order=True)}


def reuse_bag_scores(rows: pl.DataFrame, old_rows: pl.DataFrame, scores: pl.DataFrame) -> pl.DataFrame:
    before = _bag_signatures(old_rows)
    after = _bag_signatures(rows)
    matches = [(native, before[ident]) for ident, native in after.items() if ident in before]
    pairs = pl.DataFrame(matches, schema={"bag_id": rows.schema["bag_id"], "prev_bag": old_rows.schema["bag_id"]}, orient="row")
    cached = (pairs.join(scores.rename({"bag_id": "prev_bag"}), on="prev_bag", validate="1:m", maintain_order="left")
              .drop("prev_bag").select(scores.columns))
    expected = rows.join(pairs.select("bag_id"), on="bag_id", how="semi").select(*SCORE_ID).sort(*SCORE_ID)
    if not cached.select(*SCORE_ID).sort(*SCORE_ID).equals(expected):
        raise ValueError("cached comparative results omit an ordered matched candidate")
    return cached


def prepare(data: Path, portfolio: Path, out: Path, writer: Path | None = None,
            reuse: tuple[Path, Path] | None = None) -> None:
    from casmi.e2s.kpack import PackedStore, pack_store, rows_id
    from casmi.e2s.ktrain import KConfig, keys_of
    from casmi.omni import evaluate as ev
    from casmi.omni.data import store_peak_counts
    from casmi.omni.serve import FWD_V2_PACKING, checked
    from casmi.omni.startup import file_identity
    from casmi.spectra import SpectrumStore
    from scripts.omni_np.edges import stage_missing

    meta, queries, arms, paths = _source(portfolio, writer)
    c3 = require_digest(data / C3 / "manifest.json", meta["inputs"]["c3"])
    roster = read_json(c3)
    panel = c3.with_name("panels.json")
    require_digest(panel, roster["inputs"][str(panel.resolve())])
    spectra_dir = data / "corpus/spectra_store"
    physical = spectra_dir / "meta.parquet"
    require_digest(physical, read_json(panel)["inputs"][str(physical.resolve())])
    paths.update(panel=panel, c3=c3, physical=physical)
    if (arms.select("arm", "qid", "mkey").is_duplicated().any()
            or arms.group_by("arm", "qid").len()["len"].max() > K
            or arms.filter(pl.col("rank") != pl.col("ik14").cum_count().over("arm", "qid")).height
            or not arms["mkey"].str.contains(r"^[A-Z]{14}$").fill_null(False).all()):
        raise ValueError("invalid exact key, rank or bag capacity in the comparative slate")
    drawing = arms.select(*IDENTITY, "smiles", "formula", "mkey").unique().sort(*IDENTITY)
    cfg = SimpleNamespace(**FWD_V2_PACKING)
    previous = None
    if reuse is not None:
        if writer is None:
            raise ValueError("reuse expects an augmented writer arm")
        previous, parent = reuse
        prior_geometry, reuse_binding = _reuse_inputs(previous, parent, paths)
        paths.update(previous=previous / "geometry.json", previous_scores=parent / "native.json")

    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest, usage.Scope() as scope:
        stores = snapshot(spectra_dir)
        validate_owners(queries.with_columns(mol_id=pl.col("qid")), physical)
        spectrum = SpectrumStore(spectra_dir)
        source, q = checked(drawing, queries, spectrum)
        packed = dest / "packed"
        if previous is None:
            prepared = ev.prepare(source, q, spectrum, cfg, min(grant(), 4))
            pack_store([(prepared.mols, int(idx)) for idx in prepared.rows], packed, chunk=1024, threads=min(grant(), 4))
            acquired = prepared.spectra
            acquired.save(dest / "spectra")
            np.save(dest / "raw_peaks.npy", store_peak_counts(acquired, spectra_dir), allow_pickle=False)
            table = prepared.t
            q = prepared.q
        else:
            table, acquired = _extend_table(source, q, previous, dest)
        table.write_parquet(dest / "table.parquet")
        q.write_parquet(dest / "queries.parquet")
        terms = (table.filter("ok").select("qid", "row").join(q, on="qid", validate="m:1")
                 .explode("spectra", empty_as_null=False))
        keys = np.unique(keys_of(terms["row"].to_numpy(), terms["spectra"].to_numpy()))
        if not len(keys):
            raise ValueError("no readable physical pairs in comparative score geometry")
        total = len(keys)
        if previous is not None:
            with np.load(parent / "table/edges.npz", allow_pickle=False) as old:
                keep = np.isin(old["keys"], keys, assume_unique=True)
                np.savez(dest / "inherited.npz", keys=old["keys"][keep], edges=old["edges"][keep],
                         widest=old["widest"], hits=old["hits"])
                keys = np.setdiff1d(keys, old["keys"], assume_unique=True)
        np.save(dest / "pair_keys.npy", keys, allow_pickle=False)
        count = stage_missing(dest, keys, PackedStore(packed), acquired, KConfig(count_pairs=1_500_000))
        if stores != snapshot(spectra_dir):
            raise ValueError("spectrum store changed during the build")

        bags = (queries.select("qid").join(pl.DataFrame({"arm": arms["arm"].unique().sort()}), how="cross")
                .sort("arm", "qid").with_row_index("bag_id").with_columns(pl.col("bag_id").cast(pl.Int64))
                .join(q, on="qid", how="left", validate="m:1", maintain_order="left"))
        rows = (arms.join(bags.select("qid", "arm", "bag_id"), on=["qid", "arm"], validate="m:1")
                .join(table.select(*IDENTITY, "row", "ok"), on=list(IDENTITY), how="left", validate="m:1")
                .sort("bag_id", "rank"))
        if rows.select("bag_id", "row", "ok").null_count().row(0) != (0, 0, 0):
            raise ValueError("comparative roster lost a graph or its native bag")
        bags = canonical_bags(bags, rows)
        native = bags.filter(pl.col("bag_id") == pl.col("native_bag_id"))
        native.select("bag_id", "spectra").write_parquet(dest / "bags.parquet")
        bags.select("bag_id", "qid", "arm", "native_bag_id").write_parquet(dest / "bag-map.parquet")
        rows = rows.join(native.select("bag_id"), on="bag_id", how="semi", maintain_order="left")
        rows = rows.select(*SCORE_ID, "row", "ok", "formula", "rank")
        n_reused = 0
        if previous is not None:
            rows.write_parquet(dest / "complete.parquet")
            name = "complete.parquet" if "complete.parquet" in prior_geometry["outputs"] else "lists_s3.parquet"
            old = pl.read_parquet(previous / name)
            prior = pl.read_parquet(parent / "scores.parquet")
            cached = reuse_bag_scores(rows, old, prior)
            cached.write_parquet(dest / "cached-scores.parquet")
            n_reused = len(cached)
            rows = rows.join(cached.select("bag_id").unique(), on="bag_id", how="anti", maintain_order="left")
        rows.write_parquet(dest / "lists_s3.parquet")
        receipt.write(dest / "build.json", {"rows_id": rows_id(packed), "store": str(spectra_dir.resolve()),
                                            "portfolio": receipt.file_digest(paths["portfolio"])})
        config = {"format": FORMAT, "adducts": spectrum.adducts.names, "count": count,
                  "packed": snapshot(packed), "spectra": snapshot(dest / "spectra"),
                                    "pairs": total, "missing_pairs": len(keys), "drawings": len(drawing), "rows": len(rows),
                  "reused_rows": n_reused, "scope": scope.report()}
        if previous is not None:
            config["reuse_model"] = {name: reuse_binding["inputs"][name] for name in ("checkpoint", "backbone", "gate")}
            config["reuse_units"] = reuse_binding["config"]["max_units"]
        seal = receipt.receipt(paths, config)
        buffers = ("count-batches.npy", "count-ends.npy")
        seal["file_identity"] = {n: file_identity(dest / n) for n in buffers if (dest / n).exists()}
        seal["outputs"] = {p.name: receipt.file_digest(p) for p in sorted(dest.iterdir())
                           if p.is_file() and p.name not in buffers}
        receipt.write(dest / "geometry.json", seal)
    print({k: config[k] for k in ("pairs", "missing_pairs", "drawings", "rows", "reused_rows", "count")}, flush=True)


def score(geometry: Path, checkpoint: Path, admission: Path, out: Path, units: int = 2) -> None:
    import torch

    from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
    from casmi.e2s.kpack import CountShape, RaggedShape
    from casmi.e2s.ktrain import count_pass
    from casmi.isoformer.checkpoints import load_checkpoint
    from casmi.isoformer.eval import _backbone_path, score_bags
    from casmi.omni.evaluate import COUNT_HITS
    from casmi.omni.train import isotope_counter
    from scripts.omni_np.edges import CountInputs

    if not os.environ.get("MLQ_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("IsoFormer scoring requires a scheduled CUDA lease")
    gate_doc = read_json(admission)
    g = gate_doc["config"]
    control = g["results"]["table_perm"]
    if (g["format"] != FORMAT or g["true_perm"] is not True or g["passed"] is not True
            or g["cap"] != .11 or control["queries"] != 500 or not 0 <= control["mrr25"] <= .11):
        raise ValueError("the exact E2E checkpoint must clear the true NP500 permutation gate")
    require_digest(checkpoint, gate_doc["inputs"]["checkpoint"])
    stamp = geometry / "geometry.json"
    meta = read_json(stamp)
    cfg = meta["config"]
    if (cfg["format"] != FORMAT or cfg["packed"] != snapshot(geometry / "packed")
            or cfg["spectra"] != snapshot(geometry / "spectra")):
        raise ValueError("cached native graph or physical scan geometry changed")
    for name, digest in meta["outputs"].items():
        require_digest(geometry / name, digest)
    state = load_checkpoint(checkpoint)
    mc = state["model_config"]
    bb = _backbone_path(state)
    adducts = tuple(torch.load(bb, map_location="cpu", mmap=True, weights_only=True)["omni"]["adducts"])
    if (not mc["comparative"] or not mc["use_absent_head"] or mc.get("use_cand_ev") or "backbone_state" not in state
            or adducts != tuple(cfg["adducts"])):
        raise ValueError("the comparative E2E scorer must use the matched physical adduct vocabulary")
    if "reuse_model" in cfg:
        current = {"checkpoint": receipt.file_digest(checkpoint), "backbone": receipt.file_digest(bb),
                   "gate": receipt.file_digest(admission)}
        if cfg["reuse_model"] != current or cfg["reuse_units"] != units:
            raise ValueError("cached bag scores require the same exact model, admission and batch policy")
    ctx_k = mc["ctx_k"]
    del state
    use_expandable_segments()
    use_blocking_sync()
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest, usage.Scope() as scope:
        keys = np.load(geometry / "pair_keys.npy", allow_pickle=False)
        edges, widest = np.empty(0, np.int32), 0
        if len(keys):
            loader = CountInputs(geometry, meta, workers=1)
            shape = CountShape(RaggedShape(**cfg["count"]["shape"]))
            if loader.ends[-1] != len(keys) or loader.buffers.shape[1] != shape.layout()[1]:
                raise ValueError("staged count batches describe different physical pairs")
            isotope = isotope_counter(torch.device("cuda"), adducts)
            edges, widest = count_pass(shape, loader, len(keys), print, "c3-portfolio", lambda _: isotope)
            del loader
        if "inherited.npz" in meta["outputs"]:
            with np.load(geometry / "inherited.npz", allow_pickle=False) as old:
                if int(old["hits"]) != COUNT_HITS:
                    raise ValueError("cached edge counts use a different hit cap")
                keys, edges = np.r_[keys, old["keys"]], np.r_[edges, old["edges"]]
                widest = max(int(old["widest"]), widest)
            order = np.argsort(keys)
            keys, edges = keys[order], edges[order]
        if len(keys) != cfg["pairs"] or (keys[1:] <= keys[:-1]).any():
            raise ValueError("native edge counts do not cover the exact physical pairs")
        if widest > COUNT_HITS:
            raise ValueError("counted windows exceed the registered edge cap")
        table = dest / "table"
        table.mkdir()
        for name in ("packed", "spectra", "table.parquet", "queries.parquet", "build.json", "raw_peaks.npy"):
            (table / name).symlink_to((geometry / name).resolve())
        np.savez(table / "edges.npz", keys=keys, edges=edges, widest=widest, hits=COUNT_HITS)
        score_file = dest / "scores.parquet"
        if "cached-scores.parquet" in meta["outputs"]:
            cached = pl.read_parquet(geometry / "cached-scores.parquet")
            expected = pl.read_parquet(geometry / "complete.parquet", columns=list(SCORE_ID))
            if cfg["rows"]:
                suffix = dest / "changed.parquet"
                score_bags(checkpoint, geometry, {"default": table}, suffix, cands=K, ctx_k=ctx_k, max_units=units)
                cached = pl.concat([cached, pl.read_parquet(suffix)])
            joined = expected.join(cached, on=list(SCORE_ID), how="left", validate="1:1", maintain_order="left")
            if joined.height != cached.height or cached.join(expected, on=list(SCORE_ID), how="anti").height:
                raise ValueError("combined scores differ from the exact complete native slate")
            joined.write_parquet(score_file)
        else:
            score_bags(checkpoint, geometry, {"default": table}, score_file, cands=K, ctx_k=ctx_k, max_units=units)
        values = receipt.receipt({"geometry": stamp, "checkpoint": checkpoint, "backbone": bb, "gate": admission},
                                 {"format": FORMAT, "max_candidates": K, "max_units": units, "scope": scope.report()})
        values["outputs"] = {name: receipt.file_digest(dest / name) for name in
                             ("scores.parquet", "scores.receipt.json", "changed.parquet", "changed.receipt.json",
                              "table/edges.npz") if (dest / name).is_file()}
        receipt.write(dest / "native.json", values)


def _route_summary(frame: pl.DataFrame) -> dict:
    """Budget diagnostics over pre-writer p_absent, keeping unscored queries in the denominator."""
    from sklearn.metrics import roc_auc_score

    n = len(frame)
    finite = frame.filter(pl.col("p_absent").is_finite()).sort("p_absent", "qid", descending=[True, False])
    target = (~finite["present"]).to_numpy()
    stats = {"queries": n, "scored": len(finite), "absent": int((~frame["present"]).sum()),
             "auc": float(roc_auc_score(target, finite["p_absent"])) if len(np.unique(target)) == 2 else None}
    for portion in (.05, .20):
        triggered = finite.head(math.floor(n * portion))
        stats[str(portion)] = {"triggered": len(triggered), "absent": int((~triggered["present"]).sum())}
        if "writer_increment" in triggered.columns:
            stats[str(portion)] |= {"raw_writer_captures": int(triggered["writer_increment"].sum()),
                                    "rank_gains": int(triggered["writer_rank_gain"].sum()),
                                    "rank_losses": int(triggered["writer_rank_loss"].sum()),
                                    "delta_mrr25": float(triggered["writer_delta_rr"].sum()) / n if n else None}
    return stats


def writer_funnel(population: pl.DataFrame, attempts: pl.DataFrame, raw: pl.DataFrame,
                  ranked: dict[str, pl.DataFrame]) -> tuple[pl.DataFrame, list[dict]]:
    """Attribute outside-direct structure conversion to each evaluated writer stage."""
    from scripts.editsearch.c3_neural_portfolio import BUDGET
    from scripts.editsearch.c3_neural_writer import MENUS

    counts = (attempts.join(population.select("qid", "truth_formula"), on="qid", validate="m:1")
              .group_by("qid", "lane").agg(
                  attempts=pl.len(), formula_issued=(pl.col("formula_request") == pl.col("truth_formula")).any()))
    paired = (counts.filter(pl.col("attempts") == BUDGET).group_by("qid").len()
              .filter(pl.col("len") == len(MENUS)).select("qid", paired=pl.lit(True)))
    base = (population.with_columns(
        precursor=pl.when(pl.col("guard_formula").is_null()).then(pl.lit("missing"))
        .when(pl.col("guard_formula") == pl.col("truth_formula")).then(pl.lit("correct"))
        .otherwise(pl.lit("wrong"))
    ).select("qid", "pool", "outside_direct", "precursor").join(paired, on="qid", how="left", validate="1:1")
            .with_columns(pl.col("paired").fill_null(False)))
    stages = ("formula_issued", "generated", "nominated", "scored", "top25")
    reports = []
    for lane in MENUS:
        arm = f"{lane}_writer"
        ranks = ranked[arm].select("qid", nominated="present", scored="truth_scored", top25="issued25")
        generated = raw.filter(lane=lane, outside_direct=True).select("qid", generated=pl.lit(True))
        rows = (base.join(counts.filter(lane=lane).drop("lane"), on="qid", how="left", validate="1:1")
                .join(generated, on="qid", how="left", validate="1:1")
                .join(ranks, on="qid", how="left", validate="1:1")
                .with_columns(pl.col("attempts").fill_null(0),
                              *((pl.col(name).fill_null(False) & pl.col("outside_direct")).alias(name) for name in stages)))
        if rows.filter(pl.any_horizontal(pl.col(after) & ~pl.col(before)
                                         for before, after in zip(stages, stages[1:], strict=False))).height:
            raise ValueError("outside-direct writer status skips an earlier conversion stage")
        reports.append(rows.with_columns(lane=pl.lit(lane)))
    per = pl.concat(reports).sort("lane", "qid")
    eligible = per.filter("outside_direct")
    aggregates = (pl.len().alias("queries"), (pl.col("attempts") > 0).sum().alias("decoded_queries"),
                  *(pl.col(stage).sum() for stage in stages))
    summary = pl.concat([
        eligible.group_by("pool", "lane").agg(*aggregates).with_columns(subset=pl.lit("all")),
        eligible.filter("paired").group_by("pool", "lane").agg(*aggregates).with_columns(subset=pl.lit("paired")),
        eligible.group_by("pool", "lane", "precursor").agg(*aggregates).rename({"precursor": "subset"})
        .select("pool", "lane", "queries", "decoded_queries", *stages, "subset"),
    ]).sort("pool", "lane", "subset")
    return per, summary.to_dicts()


def read(data: Path, portfolio: Path, geometry: Path, scores: Path, out: Path, writer: Path | None = None) -> None:
    from scripts.editsearch.c3_formula_rank import _families
    from scripts.editsearch.c3_neural_portfolio import DIRECT
    from scripts.iso_unified.evaluate import paired

    meta, queries, arms, inputs = _source(portfolio, writer)
    stamp = geometry / "geometry.json"
    native = scores / "native.json"
    g, s = (read_json(p) for p in (stamp, native))
    if (g["config"]["format"] != FORMAT or s["config"]["format"] != FORMAT
            or s["inputs"]["geometry"] != receipt.file_digest(stamp)
            or any(receipt.file_digest(path) != g["inputs"].get(k) for k, path in inputs.items())):
        raise ValueError("score and geometry receipts must bind the same candidate issuance")
    require_digest(data / C3 / "manifest.json", meta["inputs"]["c3"])
    with usage.Scope() as scope:
        truth, truth_path = _late(data, queries)
        lookup = pl.read_parquet(require_digest(geometry / "bag-map.parquet", g["outputs"]["bag-map.parquet"]))
        scored = pl.read_parquet(require_digest(scores / "scores.parquet", s["outputs"]["scores.parquet"]))
        name = "complete.parquet" if "complete.parquet" in g["outputs"] else "lists_s3.parquet"
        needed = pl.read_parquet(require_digest(geometry / name, g["outputs"][name]))
        if not scored.select(*SCORE_ID).equals(needed.select(*SCORE_ID)):
            raise ValueError("score tape does not cover the ordered native physical shortlist")
        if not scored["score"].is_finite().fill_null(False).equals(needed["ok"], check_names=False):
            raise ValueError("finite native scores differ from registered physical eligibility")
        repeats = (scored.filter(pl.col("p_absent").is_finite())
                   .group_by("bag_id").agg(n=pl.col("p_absent").n_unique()).filter(pl.col("n") != 1))
        if repeats.height or not scored["p_absent"].drop_nans().drop_nulls().is_between(0., 1.).all():
            raise ValueError("invalid pre-writer bag probability")
        joined = (arms.join(lookup, on=["qid", "arm"], validate="m:1")
                  .join(scored.select(pl.col("bag_id").alias("native_bag_id"), *IDENTITY, "score", "ll_weighted", "p_absent"),
                        on=["native_bag_id", *IDENTITY], how="left", validate="m:1")
                  .join(truth, on="qid", validate="m:1")
                  .with_columns(is_true=(pl.col("mkey") == pl.col("truth_key")) &
                                        (pl.col("formula") == pl.col("truth_formula"))))
        population = truth.select("qid", "pool")
        summaries, parts = [], []
        for (arm,), members in joined.group_by("arm", maintain_order=True):
            stable = (members.filter(pl.col("score").is_finite())
                      .sort("qid", "score", "mkey", descending=[False, True, False])
                      .with_columns(rank=pl.col("mkey").cum_count().over("qid"))
                      .filter("is_true").select("qid", issued25=pl.col("rank") <= 25))
            bag = members.group_by("qid").agg(
                present=pl.col("is_true").any(), candidates=pl.len(),
                truth_scored=(pl.col("is_true") & pl.col("score").is_finite()).any(),
                p_absent=pl.col("p_absent").first())
            rr = _rank(members, "score")
            kinetic = _rank(members, "ll_weighted").rename({"rr": "rr_kinetic"})
            value = (population.join(bag, on="qid", how="left", validate="1:1")
                     .join(rr, on="qid", how="left", validate="1:1")
                     .join(kinetic, on="qid", how="left", validate="1:1")
                     .join(stable, on="qid", how="left", validate="1:1")
                     .with_columns(pl.col("present", "issued25", "truth_scored").fill_null(False),
                                   pl.col("candidates").fill_null(0), pl.col("rr", "rr_kinetic").fill_null(0.), arm=pl.lit(arm)))
            parts.append(value)
            summaries.extend(value.group_by("pool", "arm").agg(
                queries=pl.len(), present=pl.col("present").sum(), mrr25=pl.col("rr").mean(),
                reach25=pl.col("issued25").sum(), mrr25_kinetic=pl.col("rr_kinetic").mean()).to_dicts())

        raw = None
        funnel = []
        funnel_rows = None
        ranked = {part["arm"][0]: part.drop("arm") for part in parts}
        baseline = ranked["fitted_msg"]
        family_path, families = _families(data / C3 / "panels.json", population)
        family = families.select("qid", family=pl.coalesce("scaffold", "key"))
        inputs["families"] = family_path

        def differences(treatment, control):
            return (ranked[treatment].join(ranked[control].select("qid", base_rr="rr", base_top="issued25"),
                                           on="qid", validate="1:1")
                    .with_columns(delta_rr=pl.col("rr") - pl.col("base_rr"),
                                  gains=pl.col("issued25") & ~pl.col("base_top"),
                                  losses=~pl.col("issued25") & pl.col("base_top")))

        comparisons = {}
        for t, b in (("fitted", "precursor"), ("fitted_msg", "fitted"),
                     ("fitted_writer", "fitted_msg"), ("fitted_writer", "precursor_writer")):
            if t not in ranked or b not in ranked:
                continue
            delta = differences(t, b).join(family, on="qid", validate="1:1")
            comparisons[f"{t}_vs_{b}"] = {
                pool: paired(frame["delta_rr"].to_numpy(), frame["family"].to_numpy()) |
                {"gains": int(frame["gains"].sum()), "losses": int(frame["losses"].sum())}
                for (pool,), frame in delta.group_by("pool")
            }
        routing = baseline
        if writer is not None:
            d = read_json(writer / "ledger.json")
            attempts = require_digest(writer / "attempts.parquet", d["outputs"]["attempts.parquet"])
            direct_seal = require_digest(data / DIRECT / "nomination.json", meta["inputs"]["direct"])
            direct = require_digest(direct_seal.with_name("direct.parquet"), meta["inputs"]["direct_rows"])
            admitted_keys = pl.concat([arms.filter(pl.col("arm").is_in(ARMS)).select("qid", "mkey", "formula"),
                                       pl.read_parquet(direct, columns=["qid", "mkey", "formula"])]).unique()
            valid = (pl.scan_parquet(attempts).select("qid", "lane", "mkey", "formula").drop_nulls("mkey")
                     .join(truth.lazy(), left_on=["qid", "formula", "mkey"],
                           right_on=["qid", "truth_formula", "truth_key"], how="semi").collect()
                     .join(admitted_keys.with_columns(direct=pl.lit(True)), on=["qid", "mkey", "formula"],
                           how="left", validate="m:1")
                     .with_columns(outside_direct=~pl.col("direct").fill_null(False)))
            raw = valid.select("qid", "lane", "outside_direct").unique()
            precursor_right = queries.join(truth.select("qid", "truth_formula"), on="qid", validate="1:1").select(
                "qid", precursor_right=(pl.col("guard_formula") == pl.col("truth_formula")).fill_null(False))
            raw = raw.join(precursor_right, on="qid", validate="m:1")
            routing = routing.join(raw.filter(lane="fitted").select("qid", writer_increment="outside_direct"),
                                   on="qid", how="left", validate="1:1").with_columns(
                                       pl.col("writer_increment").fill_null(False))
            routed = differences("fitted_writer", "fitted_msg").select(
                "qid", writer_rank_gain="gains", writer_rank_loss="losses", writer_delta_rr="delta_rr")
            routing = routing.join(routed, on="qid", validate="1:1")
            outside = truth.join(admitted_keys, left_on=["qid", "truth_formula", "truth_key"],
                                 right_on=["qid", "formula", "mkey"], how="anti").select("qid")
            disposition = (truth.select("qid", "pool", "truth_formula")
                           .join(queries.select("qid", "guard_formula"), on="qid", validate="1:1")
                           .with_columns(outside_direct=pl.col("qid").is_in(outside["qid"].implode())))
            allocations = pl.read_parquet(attempts, columns=["qid", "lane", "formula_request"])
            funnel_rows, funnel = writer_funnel(disposition, allocations, raw, ranked)
            inputs.update(writer_attempts=attempts, direct=direct)
        route = {}
        for (pool,), frame in routing.group_by("pool"):
            narrow = frame.filter(pl.col("candidates").is_between(1, 8))
            wide = frame.filter(pl.col("candidates") > 8)
            route[pool] = {"full": _route_summary(frame), "width_1_8": _route_summary(narrow),
                           "width_over_8": _route_summary(wide)}
        per_query = pl.concat(parts).sort("arm", "qid")

    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        per_query.write_parquet(dest / "per-query.parquet")
        if raw is not None:
            raw.write_parquet(dest / "raw-writer-hits.parquet")
            funnel_rows.write_parquet(dest / "writer-funnel.parquet")
        signed = receipt.receipt(inputs | {"native": native, "geometry": stamp, "truth": truth_path},
                                 {"format": FORMAT, "ranks": summaries, "comparisons": comparisons,
                                  "absent": route, "writer_funnel": funnel, "scope": scope.report()})
        signed["outputs"] = {p.name: receipt.file_digest(p) for p in sorted(dest.iterdir())}
        receipt.write(dest / "read.json", signed)
    print(summaries, route, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    fields = {
        "gate": ("data", "archive", "checkpoint", "out"),
        "prepare": ("data", "portfolio", "out"),
        "score": ("geometry", "checkpoint", "admission", "out"),
        "read": ("data", "portfolio", "geometry", "scores", "out"),
    }
    for action, names in fields.items():
        child = sub.add_parser(action)
        for name in names:
            child.add_argument(f"--{name}", type=Path, required=True)
        if action in ("prepare", "read"):
            child.add_argument("--writer", type=Path)
        if action == "prepare":
            child.add_argument("--reuse", nargs=2, type=Path)
        if action == "score":
            child.add_argument("--units", type=int, default=2)
    opts = parser.parse_args()
    action = opts.action
    del opts.action
    {"gate": gate, "prepare": prepare, "score": score, "read": read}[action](**vars(opts))


if __name__ == "__main__":
    main()
