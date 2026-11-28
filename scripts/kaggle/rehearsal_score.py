"""Score issued lists on a fixed query roster with the competition metric.

Every visible test scan is an exact copy of an Enveda-180 training record (`data/tmp/hidden_20261120/copies.json`),
so each visible molecule's truth is that record's structure. This turns every archived commit-run `submission.csv`
into a scored, per-molecule read, keyed as the competition's scorer keys answers (`casmi.chem.scorer_key`): run-to-run nondeterminism of identical code, and which molecules a variant
touches, can be measured on the outputs Kaggle itself produced. The rehearsal molecules are training data, so absolute
RR here is not a forecast of the board; paired differences between runs are the use.

    python -m scripts.kaggle.rehearsal_score NAME=path/submission.csv ... --out DIR

Pass --roster for a pinned partial commit run or --truths for a labelled serving replay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from rdkit import rdBase

from casmi.chem import scorer_key
from casmi.compile_cache import pool_size
from casmi.metric import MAX_RANK
from casmi.receipt import file_digest

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
RELEASE = DATA / "raw/competition"
PEAKS = ["ms2_mzs", "ms2_normalized_intensities"]


def signature(adduct: str, precursor: float, mz, intensity) -> bytes:
    h = hashlib.sha256()
    h.update(adduct.encode())
    for arr in ([precursor], mz, intensity):
        h.update(np.asarray(arr, dtype="<f8").tobytes())
    return h.digest()


def rehearsal_truths() -> pl.DataFrame:
    """molecule_id -> the matched Enveda-180 record's normalized SMILES (one structure per molecule, checked)."""
    test = pq.read_table(RELEASE / "test.parquet", columns=["molecule_id", "adduct", "precursor_mz", *PEAKS]).to_pylist()
    by_sig = defaultdict(list)
    for r in test:
        by_sig[signature(r["adduct"], r["precursor_mz"], *(r[c] for c in PEAKS))].append(r["molecule_id"])
    pmz = np.unique([r["precursor_mz"] for r in test])
    src = pq.ParquetFile(RELEASE / "train.parquet")
    found: dict[str, set[str]] = defaultdict(set)
    cols = ["ingest_lib", "adduct", "precursor_mz", "normalized_smiles", *PEAKS]
    for batch in src.iter_batches(16384, columns=cols, use_threads=False):
        mz = batch.column("precursor_mz").to_numpy(zero_copy_only=False)
        for i in np.flatnonzero(np.isin(mz, pmz)):
            if batch.column("ingest_lib")[i].as_py() != "enveda-180":
                continue
            sig = signature(batch.column("adduct")[i].as_py(), mz[i], *(batch.column(c)[i].as_py() for c in PEAKS))
            for m in by_sig.get(sig, ()):
                found[m].add(batch.column("normalized_smiles")[i].as_py())
    owners = {r["molecule_id"] for r in test}
    assert set(found) == owners, f"{len(owners - set(found))} molecules unmatched"
    keys = {m: {scorer_key(s) for s in smi} for m, smi in found.items()}
    ambiguous = {m: k for m, k in keys.items() if len(k) != 1 or None in k}
    assert not ambiguous, f"molecules with no single truth key: {ambiguous}"
    return pl.DataFrame({"molecule_id": sorted(keys), "truth_key": [next(iter(keys[m])) for m in sorted(keys)]})


def _keys(chunk: list[str]) -> list[str | None]:
    return [scorer_key(s) for s in chunk]


def score(subs: dict[str, Path], truths: pl.DataFrame, workers: int) -> pl.DataFrame:
    check_ids(truths, "truths")
    if truths.is_empty() or truths["truth_key"].null_count():
        raise ValueError("the scoring roster needs at least one query and a truth key for each")
    ids = truths.select("molecule_id")
    lists = {}
    for name, path in subs.items():
        s = pl.read_csv(path, schema_overrides={"molecule_id": pl.String, "smiles": pl.String})
        check_ids(s, name)
        s = s.join(ids, on="molecule_id", how="semi")
        lists[name] = {
            molecule: [guess for token in (field or "").split(";") if (guess := token.strip())]
            for molecule, field in s.select("molecule_id", "smiles").iter_rows()
        }
        if any(len(guesses) > MAX_RANK for guesses in lists[name].values()):
            raise ValueError(f"{name} includes a row with more than {MAX_RANK} guesses")
    smiles = sorted({x for d in lists.values() for v in d.values() for x in v if x})
    chunks = [smiles[i:i + 2048] for i in range(0, len(smiles), 2048)]
    with ProcessPoolExecutor(pool_size(workers), mp_context=mp.get_context("forkserver")) as ex:
        keymap = dict(zip(smiles, (k for ks in ex.map(_keys, chunks) for k in ks), strict=True))
    cols = {}
    for name, d in lists.items():
        rr, sig = [], []
        for m, t in truths.select("molecule_id", "truth_key").iter_rows():
            guesses = d.get(m, [])
            gk = [keymap.get(x) for x in guesses]
            rank = next((i for i, k in enumerate(gk, 1) if k == t), None)
            rr.append(1 / rank if rank else 0.0)
            sig.append(hashlib.sha1(";".join(guesses).encode()).hexdigest()[:12])
        cols[f"rr_{name}"] = rr
        cols[f"list_{name}"] = sig
    return truths.with_columns(**{k: pl.Series(v) for k, v in cols.items()})


def check_ids(frame: pl.DataFrame, name: str) -> None:
    ids = frame["molecule_id"]
    if ids.null_count() or ids.n_unique() != len(ids):
        raise ValueError(f"{name} has missing or repeated molecule IDs")


def paired_summary(table: pl.DataFrame, names: list[str]) -> dict:
    # Reuse query draws across contrasts so intervals address the same roster.
    rng = np.random.default_rng(0)
    samples = rng.integers(table.height, size=(10_000, table.height), dtype=np.int32)
    pairs = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            delta = (table[f"rr_{b}"] - table[f"rr_{a}"]).to_numpy()
            pairs[f"{a}->{b}"] = {
                "lists_differ": int((table[f"list_{a}"] != table[f"list_{b}"]).sum()),
                "rr_differ": int((delta != 0).sum()),
                "rr_gains": int((delta > 0).sum()),
                "rr_losses": int((delta < 0).sum()),
                "delta": float(delta.mean()),
                "ci95": np.quantile(delta[samples].mean(axis=1), [0.025, 0.975]).tolist(),
                "abs_delta": float(np.abs(delta).mean()),
                "sd_on_133": float(delta.std() / np.sqrt(133)),
            }
    return {
        "n_queries": table.height,
        "metric": "issued-order competition MRR@25",
        "rdkit_version": rdBase.rdkitVersion,
        "mrr": {name: table[f"rr_{name}"].mean() for name in names},
        "pairs": pairs,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("subs", nargs="+", help="NAME=path/to/submission.csv")
    ap.add_argument("--out", type=Path, default=DATA / "tmp/kaggle_20261120/rehearsal")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--truths", type=Path, help="Parquet with molecule_id and competition truth_key")
    ap.add_argument("--roster", type=Path, help="CSV with the declared molecule_id roster")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tp = args.truths or (args.out / "truths.parquet")
    if args.truths is not None or tp.exists():
        truths = pl.read_parquet(tp)
    else:
        truths = rehearsal_truths()
        truths.write_parquet(tp)
    if args.roster is not None:
        roster = pl.read_csv(args.roster, columns=["molecule_id"], schema_overrides={"molecule_id": pl.String})
        check_ids(roster, "roster")
        check_ids(truths, "truths")
        truths = truths.join(roster, on="molecule_id", how="semi")
        if truths.height != roster.height:
            raise ValueError("the declared roster contains molecules without truth keys")
    subs = dict(s.split("=", 1) for s in args.subs)
    if len(subs) != len(args.subs):
        ap.error("submission names must be unique")
    table = score({k: Path(v) for k, v in subs.items()}, truths, args.workers)
    table.write_parquet(args.out / "per_molecule.parquet")
    summary = paired_summary(table, list(subs))
    summary["sources"] = subs
    summary["input_digests"] = {
        "truths": file_digest(tp),
        "roster": file_digest(args.roster) if args.roster else None,
        "submissions": {k: file_digest(Path(p)) for k, p in subs.items()},
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
