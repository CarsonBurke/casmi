"""Construct the joint Morgan-neighbourhood guard and measure retained novelty."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
from numba import set_num_threads

from casmi import receipt, usage
from casmi.aligned.holdout import nearest_of
from casmi.aligned.novelty import nearest
from casmi.cache import locked
from casmi.data.mirrors import Mirrors, groups, is_copy
from scripts.bench.series import c2_fit_rows
from scripts.bench.series_guard import frozen

THRESHOLD = 0.70
MAX_SCAFFOLD_KEYS = 50
MIN_RING_COUNT = 2


def ring_count(scaffold: str) -> int:
    """Independent cycles from the paired ring closure labels in valid canonical SMILES."""
    unbracketed = re.sub(r"\[[^]]*\]", "", scaffold)
    return len(re.findall(r"%\(\d+\)|%\d{2}|\d", unbracketed)) // 2


def distribution(values: np.ndarray) -> dict:
    names = ("min", "p10", "p25", "median", "p75", "p90", "max")
    quantiles = np.quantile(values, (0, .1, .25, .5, .75, .9, 1))
    return dict(zip(names, quantiles.tolist(), strict=True))


def build(data: Path, panel_paths: list[Path], processed: list[Path], out: Path) -> dict:
    corpus_path = data / "corpus/structures.parquet"
    sig = receipt.file_digest(corpus_path)
    anchors = data / "e2s/isomers/anchors"
    scaffold_path = data / f"tmp/e2s_20261109/scaffolds_{sig['sha256'][:16]}.parquet"
    if json.loads((anchors / "manifest.json").read_text())["corpus"] != sig:
        raise ValueError("the anchor fingerprints index a different corpus")
    corpus = pl.read_parquet(scaffold_path).sort("mol_id")
    fp_path = anchors / "fp.npy"
    fps = np.load(fp_path, mmap_mode="r")
    if not np.array_equal(corpus["mol_id"].to_numpy(), np.arange(len(fps))) or fps.shape[1] != 32:
        raise ValueError("the scaffold and fingerprint stores index different structures")
    queries = pl.concat([frozen(p, "queries.parquet").select("qid", "mol_id", "key", "scaffold").with_columns(
        panel=pl.lit(p.parent.name)
    ) for p in panel_paths])
    target = queries["mol_id"].to_numpy()
    if not queries.select("mol_id", "key", "scaffold").equals(corpus[target]):
        raise ValueError("panel truths disagree with the bound measured structures")
    if queries["key"].is_duplicated().any():
        raise ValueError("development panels share a metric key")
    qfp = fps[target]
    if not np.any(qfp, axis=1).all():
        raise ValueError("a held target has no structure fingerprint")

    # A small margin below .70 avoids rounding an exact 7/10 overlap to
    # equality inside nearest_of's strict floor. The final decision is >= .70.
    sim = nearest_of(fps, qfp, THRESHOLD - 1e-12)
    near = sim >= THRESHOLD
    exact = np.zeros(len(corpus), bool)
    exact[target] = True
    measured = corpus.with_columns(near=pl.Series(near), exact=pl.Series(exact))

    specific = (
        measured.group_by("scaffold")
        .agg(measured_keys=pl.len(), outside_proximity=(~pl.col("near") & ~pl.col("exact")).sum())
        .join(queries.select("scaffold").unique(), on="scaffold", how="semi")
        .filter((pl.col("measured_keys") <= MAX_SCAFFOLD_KEYS) & (pl.col("outside_proximity") > 0))
        .with_columns(rings=pl.col("scaffold").map_elements(ring_count, return_dtype=pl.Int64))
        .filter(pl.col("rings") >= MIN_RING_COUNT)
        .sort("scaffold")
    )
    specific_match = corpus["scaffold"].is_in(specific["scaffold"].implode()).to_numpy()
    held = near | exact | specific_match
    members = measured.with_columns(specific_core=pl.Series(specific_match)).filter(pl.Series(held))

    store = data / "library/spectra_store"
    ref = (
        pl.read_parquet(store / "meta.parquet", columns=["spec_id", "mol_id"])
        .with_row_index("spectrum_row").cast({"spectrum_row": pl.Int64})
    )
    lib_mols = ref["mol_id"].to_numpy()
    direct = np.isin(lib_mols, members["mol_id"].to_numpy())
    mirror = Mirrors.open(store, data / "library/mirrors")
    pairs = mirror.pairs()
    keep = is_copy(pairs, n_min=1)
    component = groups(len(ref), pairs["a"][keep], pairs["b"][keep])
    seed = direct.copy()
    for directory in processed:
        more = frozen(directory, "extra-reference-scans.parquet")
        rows = more["spectrum_row"].to_numpy()
        if not more["spec_id"].equals(ref["spec_id"].gather(rows)):
            raise ValueError(f"processed witness uses different serving ordinals: {directory}")
        seed[rows] = True
    veto_mask = np.isin(component, component[seed])
    veto = ref.filter(pl.Series(veto_mask))

    pack = data / "aligned/wpack2"
    fit_path = pack / "spectra.parquet"
    fit = c2_fit_rows(data)
    corpus_fit = ref.join(fit, on="spectrum_row", how="semi")
    rejected = veto.join(fit, on="spectrum_row", how="semi")
    if len(corpus_fit) != len(fit):
        raise ValueError("the serving library lacks the aligned corpus prefix")
    fit_owner = corpus_fit["mol_id"].to_numpy()
    own_fit = np.isin(target, fit_owner)
    before = np.isin(np.arange(len(fps)), fit_owner) & ~exact
    retained = corpus_fit.filter(pl.Series(~veto_mask[corpus_fit["spectrum_row"].to_numpy()]))
    after = np.isin(np.arange(len(fps)), retained["mol_id"].to_numpy())
    nn_before = nearest(qfp, fps, before)
    nn_after = nearest(qfp, fps, after)
    if np.any(nn_after >= THRESHOLD) or np.any(nn_after > nn_before):
        raise ValueError("a retained measured training structure violates the held neighbourhood")
    novelty = queries.select("panel", "qid", "mol_id", "key").with_columns(
        direct_measured_exposure=pl.Series(own_fit),
        nn_before_excluding_all_held_keys=pl.Series(nn_before), nn_after=pl.Series(nn_after),
    )
    outputs = {
        "held-corpus": members, "held-scaffolds": specific,
        "held-reference-scans": veto, "novelty": novelty,
    }
    for name, frame in outputs.items():
        frame.write_parquet(out / f"{name}.parquet")
    scoped = {}
    for name in novelty["panel"].unique().sort():
        part = novelty.filter(pl.col("panel") == name)
        scoped[name] = {"owners": len(part), "direct_measured_exposure": int(part["direct_measured_exposure"].sum()),
                        "nearest_before": distribution(part["nn_before_excluding_all_held_keys"].to_numpy()),
                        "nearest_after": distribution(part["nn_after"].to_numpy())}
    direct_scans = int(direct[corpus_fit["spectrum_row"].to_numpy()].sum())
    return {
        "rule": {"fingerprint": "RDKit Morgan r2, 2048 bits, Tanimoto of on-bit sets",
                 "proximity_threshold": THRESHOLD, "specific_scaffold_max_keys": MAX_SCAFFOLD_KEYS,
                 "specific_scaffold_min_cycles": MIN_RING_COUNT, "formula_veto": False,
                 "reference": "all held keys, n>=1 equal-count registered components and known processed copies"},
        "panels": {str(p): receipt.file_digest(p / "manifest.json") for p in panel_paths},
        "processed": {str(p): receipt.file_digest(p / "manifest.json") for p in processed},
        "corpus": sig, "reference": receipt.file_digest(store / "meta.parquet"),
        "fingerprints": receipt.file_digest(fp_path), "scaffolds": receipt.file_digest(scaffold_path),
        "fit": receipt.file_digest(fit_path), "target_keys": int(exact.sum()),
        "proximity_non_target_keys": int((near & ~exact).sum()),
        "specific_scaffolds": len(specific), "specific_additional_keys": int((specific_match & ~near & ~exact).sum()),
        "measured_keys": len(members), "reference_scans": len(veto),
        "c2_fit": len(fit), "c2_direct_veto": direct_scans, "c2_total_veto": len(rejected),
        "c2_copy_additions": len(rejected) - direct_scans, "novelty": scoped,
        "outputs": {p.name: receipt.file_digest(p) for p in sorted(out.glob("*.parquet"))},
        "source": receipt.source_digests(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--panel", type=Path, action="append", required=True)
    parser.add_argument("--processed", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    set_num_threads(4)
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with locked(out.with_name(f".{out.name}.lock")):
        if out.exists():
            raise FileExistsError(out)
        with tempfile.TemporaryDirectory(prefix=f".{out.name}.", dir=out.parent) as stage:
            with usage.Scope(whole=True, interval=0.05) as scope:
                report = build(args.data.resolve(), [p.resolve() for p in args.panel],
                               [p.resolve() for p in args.processed], Path(stage))
            receipt.write(Path(stage) / "manifest.json", report | {"scope": scope.report()})
            Path(stage).rename(out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
