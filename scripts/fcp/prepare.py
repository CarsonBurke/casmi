"""Freeze FCP development/outer identities and CPU replay through mlq.

    mlq submit --name fcp-prepare --max-parallel-runs 1 --cwd REPO -- \
        .venv/bin/python scripts/fcp/prepare.py

Never uses inserted-truth development candidates: those files supply IDs only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl
from torch.utils.data import DataLoader

from casmi.cache import locked
from casmi.chem import metric_key
from casmi.config import apply_overrides
from casmi.forward.data import BatchShape, Collator, item_costs
from casmi.forward.ranking import CELLS, ROOT, query_ranks, ranking_metrics, sha256
from casmi.forward.score import PackedItems
from casmi.forward.train import TrainConfig
from casmi.molstore import MolStore, build_store, mol_cache
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore

COLLATION_FIELDS = ("spectra_per_mol", "row_len", "chunk_len", "edges_per_peak", "max_peaks", "intensity_power")


def portable(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT))


def keyed(frame: pl.DataFrame, workers: int) -> pl.DataFrame:
    smiles = frame["smiles"].unique(maintain_order=True).to_list()
    with ProcessPoolExecutor(workers) as pool:
        keys = list(pool.map(metric_key, smiles, chunksize=128))
    lookup = dict(zip(smiles, keys, strict=True))
    return frame.with_columns(pl.Series("metric_key", [lookup[s] for s in frame["smiles"]]))


def standalone_store(smiles: list[str], root: Path, workers: int) -> Path:
    """An immutable standalone snapshot for protocols that bind every packed array's content.

    The shared cache's name supplies the RDKit and featuriser identity. Old unreceipted snapshots
    remain untouched; a new definition gets its own generation instead of rewriting live arrays.
    """
    shared = mol_cache().root
    definition = {"smiles": smiles, "producer": [shared.parent.name, shared.name]}
    key = hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()
    path = root / key
    with locked(root / f"{key}.lock"):
        if path.exists():
            manifest = json.loads((path / "manifest.json").read_text())
            if manifest["definition"] != definition:
                raise ValueError("standalone store definition changed")
            for name, digest in manifest["files"].items():
                if sha256(path / name) != digest:
                    raise ValueError(f"standalone store content changed: {name}")
            return path
        with tempfile.TemporaryDirectory(prefix=".building-", dir=root) as scratch:
            staging = Path(scratch)
            build_store(smiles, staging, workers)
            pl.DataFrame({"smiles": smiles}).write_parquet(staging / "smiles.parquet")
            files = {p.name: sha256(p) for p in staging.iterdir() if p.is_file()}
            (staging / "manifest.json").write_text(json.dumps({"definition": definition, "files": files}))
            staging.rename(path)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "data/tmp/fcp")
    parser.add_argument("--config", type=Path, default=ROOT / "runs/forward/v2/config.json")
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--eval-pair-budget", type=int, default=400_000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = TrainConfig()
    cfg_dict = json.loads(args.config.read_text())
    cfg_dict.pop("shape", None)
    apply_overrides(cfg, cfg_dict)
    paths = {
        "base_config": args.config,
        "queries": ROOT / "data/splits/queries.parquet",
        "np_dev_ids_source": ROOT / "data/eval_v2/val_np_f01.parquet",
        "pub_dev_ids_source": ROOT / "data/eval_v2/val_pub400.parquet",
        "w1_shortlist": ROOT / "data/eval_v2g/shortlist_v3_frag_nosid_f.parquet",
        "reference_scores": ROOT / "data/eval_v2g/scores/fwd_v2_pk.parquet",
        "corpus_structures": ROOT / "data/corpus/structures.parquet",
        "corpus_spectra": ROOT / "data/corpus/spectra.parquet",
        "train_excluded_mols": ROOT / cfg.splits / "train_excluded_mols.npy",
        "train_excluded_spectra": ROOT / cfg.splits / "train_excluded_spectra.npy",
        "val_spectra": ROOT / cfg.splits / "val_spectra.npy",
        "metric_implementation": ROOT / "src/casmi/chem.py",
        "ranking_implementation": ROOT / "src/casmi/forward/ranking.py",
        "preparation_implementation": Path(__file__).resolve(),
    }
    queries = keyed(read_queries(paths["queries"]), args.workers).with_columns(
        (pl.col("pool") + pl.col("cls")).alias("cell"))
    np_ids = pl.read_parquet(paths["np_dev_ids_source"], columns=["qid"]).unique()
    pub_ids = pl.read_parquet(paths["pub_dev_ids_source"], columns=["qid"]).unique()
    if np_ids.height != 102 or pub_ids.height != 400:
        raise ValueError("development identity source counts changed; amend protocol explicitly")
    ids = pl.concat([np_ids, pub_ids]).unique()
    if ids.height != 502:
        raise ValueError("development populations overlap")
    dev_all = queries.join(ids, on="qid").sort("qid")
    dev = dev_all.filter(pl.col("cls").is_in(["C2", "C3"]))
    outer = queries.filter(pl.col("pool").is_in(["np", "pub"])).join(ids, on="qid", how="anti").sort("qid")
    if set(dev["metric_key"]) & set(outer["metric_key"]):
        raise ValueError("development/outer metric-equivalent identity overlap")
    # Verify actual C2/C3 held-out identities and all acquisitions, including outer.
    held = queries.filter(pl.col("pool").is_in(["np", "pub"]) & pl.col("cls").is_in(["C2", "C3"]))
    excluded_mols = set(np.load(paths["train_excluded_mols"]).tolist())
    excluded_spectra = set(np.load(paths["train_excluded_spectra"]).tolist())
    if not set(held["mol_id"]).issubset(excluded_mols):
        raise ValueError("held-out query molecule is not training-excluded")
    spectra = SpectrumStore(ROOT / "data/corpus/spectra_store")
    held_acquisitions = held["spectra"].explode(empty_as_null=False).to_numpy()
    acquisition_excluded = np.isin(held_acquisitions, list(excluded_spectra)) | np.isin(
        spectra.mol_id[held_acquisitions], list(excluded_mols))
    if not acquisition_excluded.all():
        raise ValueError("held-out query acquisition is not excluded by molecule or spectrum mask")
    structures = keyed(pl.read_parquet(paths["corpus_structures"], columns=["mol_id", "smiles"]), args.workers)
    equivalents = structures.filter(pl.col("metric_key").is_in(held["metric_key"].to_list()))
    leaking = equivalents.filter(~pl.col("mol_id").is_in(excluded_mols))
    if leaking.height:
        leaking.write_parquet(args.out / "training_identity_conflicts.parquet")
        raise ValueError(f"{leaking.height} metric-equivalent corpus molecules not excluded; see conflicts parquet")
    candidates = pl.read_parquet(paths["w1_shortlist"]).with_row_index("w1_order").join(
        dev.select("qid", pl.col("formula").alias("truth_formula")), on="qid", maintain_order="left")
    candidates = keyed(candidates.filter(pl.col("formula") == pl.col("truth_formula")).drop("truth_formula").sort("w1_order").drop("w1_order"), args.workers)
    # Stable incoming W1 row order is the preregistered tie-break.
    for name, frame in (("dev_queries", dev), ("dev_queries_including_c1", dev_all), ("outer_queries", outer),
                        ("dev_candidates", candidates), ("excluded_equivalents", equivalents)):
        path = args.out / f"{name}.parquet"
        frame.write_parquet(path)
        paths[name] = path
    smiles = sorted(set(candidates["smiles"]))
    existing = ROOT / "data/molstore/eval_v2_shortlist"
    stored = pl.read_parquet(existing / "smiles.parquet")["smiles"].to_list()
    index = dict(zip(stored, range(len(stored)), strict=True))
    if set(smiles).issubset(index):
        store_path = existing
    else:
        store_path = standalone_store(smiles, ROOT / "data/molstore/fcp_dev", args.workers)
        index = dict(zip(smiles, range(len(smiles)), strict=True))
    store = MolStore(store_path)
    query_spectra = dict(dev.select("qid", "spectra").iter_rows())
    m = np.asarray([index[s] for s in candidates["smiles"]])
    supported = store.status[m] != 2
    indices = np.flatnonzero(supported)
    items = [(int(m[i]), query_spectra[candidates["qid"][int(i)]]) for i in indices]
    units = [(i, mol, specs[j:j + cfg.spectra_per_mol]) for i, (mol, specs) in enumerate(items)
             for j in range(0, len(specs), cfg.spectra_per_mol)]
    costs = item_costs(store, np.diff(spectra.peak_off), [(mol, specs) for _, mol, specs in units], cfg.max_peaks)
    shape = BatchShape.fit(costs, args.eval_pair_budget, cfg.shape_quantile, cfg.row_len,
                           cfg.chunk_len, cfg.edges_per_peak)
    collator = Collator(spectra, shape, max_peaks=cfg.max_peaks, intensity_power=cfg.intensity_power)
    dataset = PackedItems(store, collator, units, costs)
    loader = DataLoader(dataset, batch_size=None, num_workers=args.workers)
    batchdir = args.out / "batches"
    batchdir.mkdir(exist_ok=True)
    records = []
    for i, batch in enumerate(loader):
        buf, owner = batchdir / f"{i:06d}.npy", batchdir / f"{i:06d}_owner.npy"
        np.save(buf, batch["buf"].numpy())
        np.save(owner, batch["owner"].numpy())
        records.append({"buffer": portable(buf), "buffer_sha256": sha256(buf), "owner": portable(owner),
                        "owner_sha256": sha256(owner), "n_spectra": batch["n_spectra"]})
    paths["batches_index"] = args.out / "batches.json"
    paths["batches_index"].write_text(json.dumps({"shape": asdict(shape), "batches": records, "n_items": len(items),
                                               "candidate_indices": indices.tolist()}, indent=2) + "\n")
    reference = candidates.join(pl.read_parquet(paths["reference_scores"]), on=["qid", "ik14"], how="left", maintain_order="left", validate="1:1")
    reference_metrics = ranking_metrics(dev, candidates, reference["fwd_ll"].to_numpy())
    reference_ranks = query_ranks(dev, candidates, reference["fwd_ll"].to_numpy())
    paths["reference_query_ranks"] = args.out / "reference_query_ranks.parquet"
    reference_ranks.write_parquet(paths["reference_query_ranks"])
    rng = np.random.default_rng(0)
    bootstrap = np.zeros(10000)
    for cell in CELLS:
        rr = reference_ranks.filter(pl.col("cell") == cell)["rr25"].to_numpy()
        bootstrap += rr[rng.integers(0, len(rr), size=(10000, len(rr)))].mean(axis=1) / len(CELLS)
    precision = {"baseline_macro_mrr25_90pct_interval": np.quantile(bootstrap, [.05, .95]).tolist(),
                 "baseline_macro_sampling_sd": float(bootstrap.std()),
                 "unit": "query within fixed cells", "ranking_evaluation_is_deterministic": True,
                 "cull_min_delta_rationale": "0.003 is a deterministic progress tolerance, not a significance claim; 8 evaluations span 4 epochs."}
    manifest = {"version": 1, "status": "ready", "selection": "ranking_macro_mrr25",
                "metric": "stereo-stripped tautomer InChIKey14; same-formula real W1 shortlist; deduplicate metric keys; all-query MRR25; equal four-cell mean",
                "dev_ids": dev["qid"].to_list(), "dev_ids_including_c1": dev_all["qid"].to_list(),
                "outer_ids": outer["qid"].to_list(), "inputs": {}, "reference_metrics": reference_metrics, "precision": precision,
                "audit": {"held_out_queries": held.height, "excluded_metric_equivalents": equivalents.height,
                          "training_identity_conflicts": 0, "query_acquisition_conflicts": 0},
                "collation_config": {name: getattr(cfg, name) for name in COLLATION_FIELDS},
                "evaluation_pair_budget": args.eval_pair_budget, "molstore": portable(store_path),
                "candidate_count": candidates.height, "batch_count": len(records),
                "cull": {"warmup_evaluations": 6, "patience_evaluations": 8, "min_delta": 0.003},
                "limitations": ["Historical W1 stage-1 to guided-reference pool residual remains.",
                                "Existing dev identities were previously inspected; outer only means reserved for this new selection.",
                                "C1 independent reference acquisitions allowed, C1 excluded from checkpoint objective."]}
    for name, path in paths.items():
        manifest["inputs"][name] = {"path": portable(path), "sha256": sha256(path)}
    for directory_name, directory in (("fragment_cache", store_path), ("spectra_store", spectra.path)):
        manifest[directory_name] = [{"path": portable(path), "sha256": sha256(path)}
                                   for path in sorted(directory.glob("*")) if path.is_file()]
    (args.out / "protocol.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"candidate_count": candidates.height, "batch_count": len(records),
                      "reference_metrics": reference_metrics, "precision": precision, "audit": manifest["audit"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
