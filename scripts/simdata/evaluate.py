"""Stage guarded NP and H1 panels on CPU, then replay matching forward scores on CUDA."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.config import apply_overrides
from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static, use_expandable_segments
from casmi.e2s.isomers import IsomerStore
from casmi.forward import predict
from casmi.forward.refit import PreparedFit, signed
from casmi.forward.score import candidate_store, load_model
from casmi.forward.train import TrainConfig
from casmi.metric import grouped_rr
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore
from scripts.bench.refit_forward_scores import stage_native
from scripts.bench.refit_inverse import AUDIT, CORPUS_KEYS_SHA, bound
from scripts.simdata.prepare import NOVEL, NOVEL_SHA, keyed

NP = Path("tmp/verifier_20261122/np500")
H1 = Path("tmp/lead/h1e2e")
CLEAN_Z = Path("tmp/aligned_20261116/agents/novel-read/join/truths.parquet")
DRAWINGS = ("qid", "ik14", "smiles")


@dataclass(frozen=True)
class Panel:
    candidates: pl.DataFrame
    queries: pl.DataFrame
    spectrum_path: Path

    def acquisitions(self, spectra: SpectrumStore) -> dict:
        rows = self.queries.explode("spectra", empty_as_null=False)
        at = rows["spectra"].to_numpy()
        if rows["spectra"].null_count() or (at < 0).any() or (at >= len(spectra)).any():
            raise ValueError("held spectrum addresses are outside the bound store")
        if "mol_id" in rows.columns and not np.array_equal(spectra.mol_id[at], rows["mol_id"].to_numpy()):
            raise ValueError("held spectrum IDs do not address their owners")
        return dict(self.queries.select("qid", "spectra").iter_rows())


def panel(data: Path, name: str, workers: int) -> Panel:
    if name == "np500":
        root = data / NP
        queries = read_queries(root / "queries.parquet")
        source = pl.scan_parquet(root / "rows.parquet")
        rows = (source.filter((pl.col("pool") == "db") | pl.col("is_true"))
                .select(*DRAWINGS, "isomer_row", "key_truth").collect())
        idx = rows["isomer_row"].to_numpy()
        store = IsomerStore.open(data / "e2s/isomers", unmasked=True)
        if (idx < 0).any() or not np.array_equal(store.ik14[idx], np.asarray(rows["ik14"], "S14")):
            raise ValueError("the frozen DB candidates index a different catalogue order")
        # The frozen DB rows already choose exact identity representatives per formula. Use the
        # literal audited truth drawing if the catalogue is missing its measured tautomer spelling.
        unique, mapping = np.unique(idx, return_inverse=True)
        candidate_identity = np.char.decode(store.metric_keys(unique, workers), "ascii")
        kin = pl.read_parquet(root / "table/scores/kin2_channels.parquet", columns=["qid", "ik14", "ll"])
        rows = rows.with_columns(mkey=pl.Series(candidate_identity[mapping])).join(
            kin.rename({"ll": "omni_ll"}), on=["qid", "ik14"], how="left", validate="1:1")
        rows = rows.with_columns(is_true=pl.col("mkey") == pl.col("key_truth")).drop("isomer_row", "key_truth")
        if rows.filter("is_true")["qid"].n_unique() != len(queries):
            raise ValueError("np500 DB roster lost an identified truth")
        spectra = data / "bench/np-series/input-v1/input/spectra_store"
    elif name == "h1":
        root = data / H1
        test = root / "run/tree/data/test"
        queries = read_queries(test / "queries.parquet")
        keys = pl.read_parquet(root / "truth.parquet", columns=["molecule_id", "key"])
        truth = queries.select("qid", "molecule_id").join(keys, on="molecule_id", validate="1:1")
        if len(truth) != 154:
            raise ValueError("the served H1 query set changed")
        raw = pl.read_parquet(root / "run/stage2/3308800-0.parquet", columns=[*DRAWINGS, "omni_ll", "fwd_ll"])
        drawings = raw["smiles"].unique()
        exact = drawings.to_frame().with_columns(mkey=keyed(drawings, workers))
        rows = (raw.join(exact, on="smiles", validate="m:1").filter(pl.col("mkey") != "")
                .join(truth.select("qid", "key"), on="qid", validate="m:1")
                .with_columns(is_true=pl.col("mkey") == pl.col("key")).drop("key"))
        spectra = test / "spectra_store"
    else:
        if name != "clean-z":
            raise ValueError(f"unknown held panel {name!r}")
        clean = pl.read_parquet(data / CLEAN_Z, columns=["qid", "t_ik14", "pool", "spectra"])
        if len(clean) != 688 or set(clean["pool"].unique()) != {"z_np", "z_other"}:
            raise ValueError("the registered clean-z query set changed")
        archive = bound(data / AUDIT / "corrected_corpus_metric_keys.parquet", CORPUS_KEYS_SHA)
        source = pl.read_parquet(archive, columns=["mol_id", "key", "metric_key", "smiles"])
        held = pl.read_parquet(bound(data / NOVEL, NOVEL_SHA)).filter(
            (pl.col("kind") == "structure") & (pl.col("cell") == "z") & ~pl.col("series_train"))
        protected = source.join(held.select("mol_id", "key"), on=["mol_id", "key"], validate="1:1")
        joined = clean.join(protected.with_columns(qid=pl.col("mol_id").cast(pl.Int64)), on="qid", validate="1:1")
        if len(joined) != len(clean):
            raise ValueError("a clean-z query has no audited measured owner in the outer split")
        scans = pl.read_parquet(data / "aligned/wpack2/spectra.parquet", columns=["spec_id"])["spec_id"].to_numpy()
        measured = [scans[bag.to_numpy()].tolist() for bag in joined["spectra"]]
        queries = joined.select("qid", "mol_id", "pool", ranking_key_differs=pl.col("metric_key") != pl.col("t_ik14"))
        queries = queries.with_columns(pl.Series("spectra", measured))
        rows = joined.select("qid", "smiles", ik14="key", mkey="metric_key", is_true=pl.lit(True))
        spectra = data / "corpus/spectra_store"
    if rows["mkey"].eq("").any() or rows.select("qid", "ik14").n_unique() != len(rows):
        raise ValueError("unresolved metric identities or repeated physical candidates in the panel")
    return Panel(rows.sort("qid"), queries, spectra)


def prepare(data: Path, name: str, fit_dir: Path, out: Path, max_bytes: int) -> dict:
    selected = panel(data, name, grant())
    fit = PreparedFit.open(fit_dir)
    fit.require_whole_source()
    cfg = TrainConfig()
    apply_overrides(cfg, fit.manifest["recipe"])
    spectra = SpectrumStore(selected.spectrum_path)
    if spectra.adducts.names != (data / "corpus/spectra_store/adducts.txt").read_text().splitlines():
        raise ValueError("held spectra and training have different adduct ordinals")
    records = candidate_store(selected.candidates["smiles"].to_list(), grant())
    selected.candidates.write_parquet(out / "panel.parquet")
    selected.queries.write_parquet(out / "queries.parquet")
    staged = stage_native(selected, spectra, cfg, records, out / "native", min(grant(), 2), max_bytes, shuffle_seed=0)
    return {"panel": name, "queries": len(selected.queries), "candidates": len(selected.candidates), "native": staged,
            "fit": receipt.file_digest(fit_dir / "manifest.json"), "inputs": {f: receipt.file_digest(out / f)
                       for f in ("panel.parquet", "queries.parquet", "native/manifest.json")}}


@torch.no_grad()
def score(stage: Path, fit_dir: Path, checkpoint: Path, out: Path, legacy: Path | None) -> dict:
    prep = json.loads((stage / "manifest.json").read_text())
    if prep["fit"] != receipt.file_digest(fit_dir / "manifest.json"):
        raise ValueError("held panel was prepared against another fit's batch recipe")
    fit = PreparedFit.open(fit_dir)
    model_state = torch.load(checkpoint, weights_only=False, mmap=True, map_location="cpu")
    fit.require_checkpoint(model_state, fit_dir)
    del model_state
    for name, expected in prep["inputs"].items():
        signed(stage / name, expected)
    candidates = pl.read_parquet(stage / "panel.parquet")
    queries = dict(pl.read_parquet(stage / "queries.parquet").select("qid", "spectra").iter_rows())
    staged = stage / "native"
    header = predict._staged_header(staged, candidates, queries)
    cfg = TrainConfig()
    apply_overrides(cfg, fit.manifest["recipe"])
    plan, loader = predict._staged_inputs(staged, out, header, len(candidates), cfg)
    if plan.shape is None:
        raise ValueError("empty forward read plan")
    use_expandable_segments()
    device = torch.device("cuda")
    shape = plan.shape
    static = StaticBatch(shape, device)

    def graphed(path, *, pool=lambda: None):
        model, _ = load_model(path, device)
        forward = compile_static(model, cfg.compile_mode)
        return GraphedForward(model, forward, static, torch.bfloat16, pool=pool)

    arms = {"cut_only": graphed(checkpoint)}
    if legacy is not None:
        arms["fwd_ll"] = graphed(legacy, pool=arms["cut_only"].graph_pool)
    offsets = np.r_[0, plan.acquisitions.cumsum()]
    values = {arm: np.full(offsets[-1], np.nan, np.float32) for arm in arms}
    written = np.zeros(offsets[-1], bool)
    for batch in loader:
        pos = batch["spectrum_position"].numpy()
        if written[pos].any():
            raise ValueError("a staged acquisition was replayed twice")
        written[pos] = True
        static.load(batch["buf"])
        for name, forward in arms.items():
            values[name][pos] = forward(None)["spec_ll"][:len(pos)].float().cpu().numpy()
    if not written.all() or any(not np.isfinite(x).all() for x in values.values()):
        raise ValueError("the forward read missed or failed an enumerated acquisition")
    for name, value in values.items():
        sums = predict._sum_acquisitions(value.astype(np.float64), offsets)
        sums[~plan.supported] = np.nan
        candidates = candidates.with_columns(pl.Series(name, sums, nan_to_null=True))
    candidates.write_parquet(out / "scores.parquet")
    return {"checkpoint": receipt.file_digest(checkpoint), "legacy": receipt.file_digest(legacy) if legacy else None,
            "prep": receipt.file_digest(stage / "manifest.json"), "acquisitions": len(written),
            "scores": receipt.file_digest(out / "scores.parquet")}


def report(stage: Path, read: Path) -> dict:
    manifest = json.loads((read / "manifest.json").read_text())
    if manifest["prep"] != receipt.file_digest(stage / "manifest.json"):
        raise ValueError("the score receipt belongs to another held roster")
    tables = pl.read_parquet(signed(read / "scores.parquet", manifest["scores"]))
    qids = pl.read_parquet(stage / "queries.parquet")["qid"].sort().to_numpy()
    return paired_read(tables, qids)


def paired_read(tables: pl.DataFrame, qids: np.ndarray) -> dict:
    tables = tables.sort("qid")
    observed, starts = np.unique(tables["qid"], return_index=True)
    at = np.searchsorted(qids, observed)
    if (at >= len(qids)).any() or not np.array_equal(qids[at], observed):
        raise ValueError("scores include an undeclared query")
    columns = [c for c in ("cut_only", "acquisition", "rearrangement", "fwd_ll", "omni_ll") if c in tables.columns]
    rrs = {}
    for name in columns:
        rr = grouped_rr(starts, tables["is_true"].to_numpy(), tables[name].to_numpy(), keys=tables["mkey"].to_numpy())
        rrs[name] = np.zeros(len(qids))
        rrs[name][at] = np.nan_to_num(rr, nan=0.0)
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(qids), size=(4000, len(qids)))
    deltas = {}
    active = next(name for name in ("rearrangement", "acquisition", "cut_only") if name in columns)
    for name in set(columns) - {active}:
        gap = rrs[active] - rrs[name]
        deltas[name] = {"mean": float(gap.mean()), "ci95": np.quantile(gap[draws].mean(axis=1), [.025, .975]).tolist()}
    return {"queries": len(qids), "mrr25": {k: float(v.mean()) for k, v in rrs.items()}, "primary": active, "delta": deltas}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("panel", choices=("np500",))
    prep.add_argument("data", type=Path)
    prep.add_argument("fit", type=Path)
    prep.add_argument("out", type=Path)
    prep.add_argument("--max-pack-gib", type=int, required=True)
    run = sub.add_parser("score")
    for label in ("stage", "fit", "checkpoint", "out"):
        run.add_argument(label, type=Path)
    run.add_argument("--legacy", type=Path)
    read = sub.add_parser("report")
    read.add_argument("stage", type=Path)
    read.add_argument("scores", type=Path)
    args = ap.parse_args()
    if args.action == "report":
        print(json.dumps(report(args.stage, args.scores), indent=2))
        return
    if args.out.exists():
        raise FileExistsError(args.out)
    with usage.Scope() as scope, tempfile.TemporaryDirectory(dir=args.out.parent, prefix=f".{args.out.name}-") as tmp:
        staged = Path(tmp)
        if args.action == "prepare":
            result = prepare(args.data, args.panel, args.fit, staged, args.max_pack_gib << 30)
        else:
            result = score(args.stage, args.fit, args.checkpoint, staged, args.legacy)
        result.update(usage=scope.report(), source=receipt.source_digests())
        receipt.write(staged / "manifest.json", result)
        staged.rename(args.out)


if __name__ == "__main__":
    main()
