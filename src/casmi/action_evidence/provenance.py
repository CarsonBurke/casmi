"""Reconstruct the original FCP control's conservative supervision universe.

This is an eligible-identity reconstruction, not an invented historical batch log.
Run as a queued CPU publication: python -m casmi.action_evidence.provenance --root REPO --out NEW.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi.data.lineage import competition_lineage

PINS = {
    "runs/forward/fcp_ctl/best.pt": "f695715c16ffb4f4418a543413d385f737fd64a17d3dcd6786376e6451209dbb",
    "data/tmp/fcp/experiment.json": "22d1ee2d63ae3b4c6d543d6efe43da85f7dfe71ae91ab732e1f84c3a6aee1510",
    "data/tmp/fcp/protocol.json": "d76dc3fc40282d7e4b9b4c3b2555021ef3056ea6d0045b6d420d4ee6e5ecb525",
    "data/tmp/fcp/code_snapshot/configs/fcp_ctl.json": "483181b2d755a235d5ff6db3930e5e0da6a202d49612d12e8b731cb5e2eaeaf9",
    "data/tmp/fcp/code_snapshot/src/casmi/forward/train.py": "16178a96d9f4102259bd02e254538502fd3cdcba067d8953b85dfb7373354bf2",
    "data/tmp/fcp/code_snapshot/src/casmi/training.py": "f8b94c951d1b6dc7be747307f20e4b4fc7dbc0216000858634259d046c038939",
    "data/tmp/fcp/code_snapshot/src/casmi/forward/model.py": "b403a5f1f63868797856afbd113bf411bbea7b6cfcef54c936f935ec50a642cd",
    "data/corpus/structures.parquet": "487733202f37cf89ad7abd87a7c412099667f231774ea04e5d59abd653775aab",
    "data/corpus/spectra_store/meta.parquet": "c3c4efe11b37fd783266cbc938a57c30d4c829d1bd8497a46c7d2c20e17f6790",
    "data/molstore/corpus/status.npy": "7097bd1fce420727fcd2ec51375e9476997be794ad4640f0d2f41233291b112b",
    "data/splits/train_excluded_mols.npy": "38540b95c9c3c925299d83fa6fd76f9eb40acb23123f72a361c497f117e50b84",
    "data/splits/train_excluded_spectra.npy": "4bc387d97761d8dd06b356834b462d3cba9d3011cfbfaf1c0329f3685150911b",
    "data/splits/val_spectra.npy": "a90437a11ad212af28b505400f8341478e15ca608d0b8dfc0a41e27a708c863c",
    "data/splits/queries.parquet": "28d45e3df1e434f293e58b2c51777d6841a1dffe3e23f1822efa5a43cf876e6f",
    "data/tmp/fcp/dev_queries.parquet": "80b2f4d17334bf104c53614e9c35b869b2026ae4eb4781d3131c488cf87bf0ce",
    "data/raw/competition/train.parquet": "9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98",
    "data/tmp/inverse_architecture/corrected_corpus_metric_keys.parquet": "9e194dab95839da17b5dd011f35d22fc2cf996489b19d719cf7b31c77e0a5ca5",
    "data/tmp/inverse_architecture/protocol.json": "b40d9a763deb26f1cf9cc424d63298c32ab7e2fcdbaf03ee536775c8cc4fd546",
}
UNION_SHA256 = "54390bcd55bb986f9a88714fb1709cae1d2adbf9f35d480d4ef2592707b66672"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stamp(path: Path) -> tuple:
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def verify(root: Path, bindings: dict, stamps: dict) -> None:
    for relative, expected in bindings.items():
        path = root / relative
        if stamp(path) != stamps[relative] or digest(path) != expected or stamp(path) != stamps[relative]:
            raise ValueError(f"provenance input changed: {path}")


def supervision(meta, structures, status, excluded_mols, excluded_spectra, selection, cfg) -> dict:
    """Mirror pinned forward/train.py positional exclusions and training.py eligibility."""
    mol = meta["mol_id"].to_numpy()
    if not np.array_equal(structures["mol_id"].to_numpy(), np.arange(len(structures))):
        raise ValueError("structures must retain the original positional molecule index")
    if len(status) != len(structures) or np.any(mol >= len(status)):
        raise ValueError("invalid molecular support index")
    if np.any(excluded_spectra < 0) or np.any(excluded_spectra >= len(meta)):
        raise ValueError("invalid positional acquisition exclusion")
    eligible = meta.select(((pl.col("adduct_id") >= 0) & (pl.col("n_peaks") >= cfg["min_peaks"])
                            & (pl.col("ppm").abs() <= cfg["max_abs_ppm"])
                            & (pl.col("high_res") if cfg["high_res_only"] else pl.lit(True)))
                           .fill_null(False)).to_series().to_numpy().copy()
    eligible &= status[mol] != 2
    training = eligible & ~np.isin(mol, excluded_mols)
    training[excluded_spectra] = False
    ids = np.unique(mol[training])
    gradient = set(structures["key"].to_numpy()[ids])
    selected = set(selection["metric_key"])
    if not all(isinstance(k, str) and k for k in gradient | selected):
        raise ValueError("missing supervised metric identity")
    return {"gradient_metric_keys": sorted(gradient), "selection_metric_keys": sorted(selected),
            "supervised_metric_keys": sorted(gradient | selected),
            "counts": {"eligible_acquisitions": int(eligible.sum()),
                       "training_acquisitions": int(training.sum()), "training_molecules": len(ids),
                       "gradient_identities": len(gradient), "selection_identities": len(selected),
                       "gradient_selection_overlap": len(gradient & selected),
                       "supervised_identities": len(gradient | selected)},
            "training_libraries": sorted(set(meta.filter(pl.Series(training))["lib"]))}


def verify_metric_universe(structures, cache, queries, selection) -> None:
    """Require the audited normalization result for every exact consumed spelling."""
    columns = ["mol_id", "smiles", "key", "formula"]
    if (not cache.select(columns).equals(structures.select(columns))
            or cache["metric_key"].null_count()
            or cache.filter(pl.col("key") != pl.col("metric_key")).height):
        raise ValueError("full-corpus metric normalization cache differs")
    if cache["mol_id"].n_unique() != cache.height:
        raise ValueError("ambiguous metric normalization ownership")
    for frame, key_column in ((queries, "key"), (selection, "metric_key")):
        joined = frame.join(cache.select("mol_id", pl.col("smiles").alias("audited_smiles"),
                                        pl.col("metric_key").alias("audited_key")),
                            on="mol_id", how="left", validate="m:1")
        if (joined.height != frame.height or joined["audited_key"].null_count()
                or not joined.select(((pl.col("smiles") == pl.col("audited_smiles"))
                                      & (pl.col(key_column) == pl.col("audited_key")))
                                     .fill_null(False).all()).item()):
            raise ValueError("query or selection spelling lacks exact metric audit")


def publish(path: Path, value: dict, validation) -> None:
    """Publish complete bytes once, after final source verification, without replacing any receipt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        validation()
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def reconstruct(root: Path, out: Path) -> dict:
    root = root.resolve()
    if out.exists():
        raise FileExistsError(out)
    bindings = dict(PINS)
    # Bind the executing producer and lineage helper, including when run from a frozen snapshot.
    for path in (Path(__file__).resolve(), Path(competition_lineage.__code__.co_filename).resolve()):
        bindings[str(path)] = digest(path)
    stamps = {relative: stamp(root / relative) for relative in bindings}
    verify(root, bindings, stamps)
    experiment = json.loads((root / "data/tmp/fcp/experiment.json").read_text())
    for relative in ("src/casmi/forward/train.py", "src/casmi/training.py", "src/casmi/forward/model.py",
                     "configs/fcp_ctl.json"):
        if experiment["source_hashes"][relative] != bindings[f"data/tmp/fcp/code_snapshot/{relative}"]:
            raise ValueError("original frozen source attestation mismatch")
    for relative, entry in experiment["data_inputs"].items():
        if relative in bindings and entry["sha256"] != bindings[relative]:
            raise ValueError("original frozen training input attestation mismatch")
    import torch

    checkpoint = root / "runs/forward/fcp_ctl/best.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    frozen_cfg = json.loads((root / "data/tmp/fcp/code_snapshot/configs/fcp_ctl.json").read_text())
    if cfg != frozen_cfg or (state["step"], state["weights"], state["selection_metric"]) != (
            3552, "ema", "ranking_macro_mrr25"):
        raise ValueError("checkpoint recipe or selection metadata differs")
    meta = pl.read_parquet(root / "data/corpus/spectra_store/meta.parquet")
    structures = pl.read_parquet(root / "data/corpus/structures.parquet")
    queries = pl.read_parquet(root / "data/splits/queries.parquet")
    selection = pl.read_parquet(root / "data/tmp/fcp/dev_queries.parquet")
    cache_path = "data/tmp/inverse_architecture/corrected_corpus_metric_keys.parquet"
    audit = json.loads((root / "data/tmp/inverse_architecture/protocol.json").read_text())
    if (audit["artifacts"]["corrected_corpus_metric_keys.parquet"] != {
            "path": cache_path, "sha256": bindings[cache_path]}
            or audit["source_changed_during_audit"]
            or audit["executing_source_hashes"]["src/casmi/chem.py"] !=
            "993ca41c4332793f729bf1d0ac07206a3c6caab0cc40a05dbffccceea239287d"):
        raise ValueError("full-corpus metric audit attestation differs")
    verify_metric_universe(structures, pl.read_parquet(root / cache_path), queries, selection)
    raw = pl.read_parquet(root / "data/raw/competition/train.parquet", columns=["ingest_lib", "inchikey14"])
    allowed = competition_lineage(meta, structures, raw)
    if not allowed.all():
        raise ValueError("original encoder corpus contains prohibited origins")
    result = supervision(meta, structures, np.load(root / "data/molstore/corpus/status.npy"),
                         np.load(root / "data/splits/train_excluded_mols.npy"),
                         np.load(root / "data/splits/train_excluded_spectra.npy"),
                         selection, cfg)
    union_sha = hashlib.sha256(json.dumps(result["supervised_metric_keys"], separators=(",", ":")).encode()).hexdigest()
    if union_sha != UNION_SHA256:
        raise ValueError("independently audited supervision universe differs")
    gradient = set(result["gradient_metric_keys"])
    selected = set(result["selection_metric_keys"])
    exposure = (queries.with_columns(pl.col("key").is_in(list(gradient)).alias("gradient_eligible"),
                                    pl.col("key").is_in(list(selected)).alias("selection_exposed"))
                .group_by("pool", "cls").agg(pl.len().alias("queries"),
                                             pl.col("gradient_eligible").sum(),
                                             pl.col("selection_exposed").sum())
                .sort("pool", "cls").to_dicts())
    if any(row["gradient_eligible"] for row in exposure if row["cls"] in ("C2", "C3")):
        raise ValueError("original C2/C3 gradient exclusion contract failed")
    result.update({"status": "complete", "checkpoint": str(checkpoint),
                   "checkpoint_sha256": bindings["runs/forward/fcp_ctl/best.pt"],
                   "training_sources": ["competition train.parquet; checked raw-row/library/structure lineage"],
                   "source_bindings": bindings, "supervised_metric_keys_sha256": union_sha,
                   "lineage": {"checked_acquisitions": len(allowed), "prohibited_acquisitions": 0},
                   "query_gradient_exposure": exposure,
                   "checkpoint_selection": {"step": 3552, "weights": "ema",
                                             "metric": state["selection_metric"], "value": state["selection_value"]},
                   "initialization": "Original frozen trainer constructs fresh ForwardModel; resumes only this run's last.pt.",
                   "scope": "Original recipe eligible supervision universe plus checkpoint-selection identities; not an actual per-batch exposure log.",
                   "limitations": ["C1 reference identities overlap encoder gradient training.",
                                   "415 development identities influenced checkpoint selection.",
                                   "C1 and development comparisons are conditional; no universal clean encoder claim.",
                                   "Large original feature-store hashes are preserved in experiment.json; only reconstruction-consumed inputs are rehashed here."]})
    publish(out, result, lambda: verify(root, bindings, stamps))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = reconstruct(args.root, args.out)
    print(json.dumps({"output": str(args.out), "counts": result["counts"]}))


if __name__ == "__main__":
    main()
