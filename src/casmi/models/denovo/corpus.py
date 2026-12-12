"""The generator's training corpus: database structures with an inverse-model embedding, as token sequences.

Rows come from the mined-decoy window structures (`casmi.data.mined`), structures inside some corpus
structure's mass window. Their v3_frag molecule embeddings g(M), the generator's condition in training, are
computed for these rows (`embed/`). Kept: every COCONUT/LOTUS structure there, and a uniform
sample of the PubChem-only ones (`--pubchem`). Left out entirely: every eval query's truth (by standard ik14
and metric key) and the time-split's recent natural products (`--recent`, ik14 and metric keys), which are held out to
measure generation of genuinely new structures. v13's hard-C3 pruning (`casmi.denovo.bench`, since retired)
marked further rows (`excluded`) without rebuilding.

Each row: `erow` (row of the mined window table), ik14, the stereo-free canonical SMILES, formula, `np` (in
COCONUT/LOTUS), its tokens, and its Morgan r2 bit fingerprint (`fps.npy`, row-aligned) for similarity caps
and pruning. Structures whose SMILES has a token outside the vocabulary (tokens seen in at least
`--min-token-count` rows), more than `--max-tokens` tokens, or an element outside `HEAVY` and H are dropped.

    python -m casmi.denovo.corpus --out data/denovo/corpus
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import re
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger

from casmi.chem import _morgan_chunk, metric_key, parse_formula
from casmi.denovo.tokens import HEAVY, Vocab, stereo_free, tokenize

ROOT = Path(__file__).resolve().parents[4]
MINED = ROOT / "data/tmp/mined"
DB = ROOT / "data/db/structures.parquet"


def _prepare(smiles: list[str]) -> tuple[list[str | None], list[list[str] | None], np.ndarray]:
    """Stereo-free canonical SMILES, its tokens and the packed Morgan fingerprint of each structure."""
    RDLogger.DisableLog("rdApp.*")
    can, toks = [], []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            can.append(None)
            toks.append(None)
            continue
        c = Chem.MolToSmiles(stereo_free(mol))
        can.append(c)
        toks.append(tokenize(c))
    return can, toks, _morgan_chunk(can)


def eval_truths(queries: Path) -> tuple[set[str], set[str]]:
    q = pl.read_parquet(queries, columns=["smiles", "key"])
    ik14 = {Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in q["smiles"].to_list()}
    keys = set(q["key"].to_list()) | {metric_key(s) for s in q["smiles"].to_list()}
    return ik14, keys - {None}


def holdouts(
    queries: Path, recent: Path, additional: Path | None = None
) -> tuple[set[str], set[str], set[str]]:
    """Evaluation and recent identities, including metric-equivalent tautomers/protonation states."""
    truth_ik14, truth_keys = eval_truths(queries)
    q = pl.read_parquet(queries, columns=["formula"])
    r = pl.read_parquet(recent).filter(pl.col("set") == "recent")
    keys = {metric_key(s) for s in r["smiles"].to_list()} - {None}
    formulas = set(q["formula"].to_list()) | set(r["formula"].to_list())
    ik14 = truth_ik14 | set(r["ik14"].to_list())
    if additional is not None:
        extra = pl.read_parquet(additional)
        ik14 |= {Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in extra["smiles"].to_list()}
        keys |= {metric_key(s) for s in extra["smiles"].to_list()} - {None}
        formulas |= set(extra["formula"].to_list())
    return ik14, truth_keys | keys, formulas


def heavy_formula(formula: str) -> str:
    # These tables use RDKit's Hill ordering. InChIKey14 also ignores protonation;
    # screening on the full formula would miss equivalent charged/neutral answers.
    return re.sub(r"H(?![a-z])\d*", "", re.sub(r"[+-]\d*$", "", formula))


def exclude_equivalents(
    rows: pl.DataFrame, ik14: set[str], keys: set[str], formulas: set[str], workers: int = 1
) -> pl.DataFrame:
    """Only add exclusions, preserving every row and all aligned artifact indices."""
    excluded = rows["excluded"].to_numpy().copy()
    excluded |= rows["ik14"].is_in(ik14).to_numpy()
    signature = pl.col("formula").str.replace(r"[+-]\d*$", "").str.replace_all(r"H(?:\d*)", "")
    candidates = np.flatnonzero(
        rows.select(signature.is_in({heavy_formula(f) for f in formulas})).to_series().to_numpy() & ~excluded
    )
    smiles = rows["smiles"].gather(candidates).to_list()
    if workers == 1:
        candidate_keys = list(map(metric_key, smiles))
    else:
        with mp.get_context("forkserver").Pool(workers) as pool:
            candidate_keys = pool.map(metric_key, smiles, chunksize=512)
    excluded[candidates] |= np.array([key in keys for key in candidate_keys], dtype=bool)
    return rows.with_columns(excluded=pl.Series(excluded))


def exclude_unsupported(rows: pl.DataFrame, fps: np.ndarray | None = None) -> pl.DataFrame:
    """Exclude global-only inverse embeddings and unusable targets without disturbing alignment."""
    from casmi.molgraph import MAX_ATOMS

    # Formula counts are constant for each formula, and far cheaper than reparsing 8M graphs.
    formulas = rows["formula"].unique().to_list()
    usable = {}
    for formula in formulas:
        counts = parse_formula(formula)
        atoms = sum(n for element, n in counts.items() if element != "H")
        usable[formula] = 0 < atoms <= MAX_ATOMS and set(counts) <= set(HEAVY) | {"H"}
    supported = rows["formula"].replace_strict(usable, return_dtype=pl.Boolean).to_numpy()
    supported &= rows["tokens"].list.len().fill_null(0).gt(0).to_numpy()
    supported &= rows["smiles"].is_not_null().to_numpy()
    if fps is not None:
        if fps.shape[0] != rows.height:
            raise ValueError("fingerprint rows do not align with the corpus")
        # Avoid expanding the mmap into a second full-size array.
        for start in range(0, rows.height, 65536):
            end = min(start + 65536, rows.height)
            supported[start:end] &= np.any(fps[start:end] != 0, axis=1)
    return rows.with_columns(excluded=pl.Series(rows["excluded"].to_numpy() | ~supported))


def file_provenance(path: Path) -> dict:
    info = {"path": str(path.resolve()), "exists": path.is_file()}
    if path.is_file():
        h = hashlib.sha256()
        with path.open("rb") as f:
            while block := f.read(8 * 1024 * 1024):
                h.update(block)
        info.update(bytes=path.stat().st_size, sha256=h.hexdigest())
    return info


def write_manifest(
    out: Path,
    rows: pl.DataFrame,
    queries: Path,
    recent: Path,
    checkpoint: Path,
    config: dict | None = None,
    additional: Path | None = None,
) -> dict:
    """Content provenance; an expected checkpoint does not certify unfinished embeddings."""
    path = out / "manifest.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    meta = out / "embed/emb.json"
    manifest = {
        "schema": 1,
        "identity": "casmi.chem.metric_key; all query and recent equivalents excluded",
        "rows": rows.height,
        "usable": int((~rows["excluded"]).sum()),
        "excluded": int(rows["excluded"].sum()),
        "natural_products": int(rows["np"].sum()),
        "config": config if config is not None else previous.get("config", {"build": "legacy; unknown"}),
        "sources": {
            name: file_provenance(p)
            for name, p in {
                "mined": MINED / "db.parquet",
                "structures": DB,
                "queries": queries,
                "recent": recent,
                "corpus_code": Path(__file__),
                **(
                    {
                        "additional_holdouts": additional,
                        "validation_spectra": ROOT / "data/splits/val_spectra.npy",
                        "spectrum_metadata": ROOT / "data/corpus/spectra_store/meta.parquet",
                        "corpus_structures": ROOT / "data/corpus/structures.parquet",
                    }
                    if additional is not None
                    else {}
                ),
            }.items()
        },
        "expected_checkpoint": file_provenance(checkpoint),
        "embedding_metadata": json.loads(meta.read_text()) if meta.exists() else None,
        "artifacts": {
            name: file_provenance(out / name)
            for name in (
                "corpus.parquet",
                "fps.npy",
                "vocab.json",
                "embed/db.parquet",
                "embed/emb.f16.npy",
                "embed/emb.json",
                "embed/emb.done",
            )
        },
    }
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(path)
    return manifest


def repair(
    out: Path,
    queries: Path,
    recent: Path,
    checkpoint: Path,
    workers: int = 1,
    additional_holdouts: Path | None = None,
) -> dict:
    """Repair a pre-existing corpus without resampling or changing fingerprints/embedding rows."""
    path = out / "corpus.parquet"
    rows = pl.read_parquet(path)
    original = int(rows["excluded"].sum())
    rows = exclude_equivalents(rows, *holdouts(queries, recent, additional_holdouts), workers=workers)
    fps = np.load(out / "fps.npy", mmap_mode="r")
    rows = exclude_unsupported(rows, fps)
    added = int(rows["excluded"].sum()) - original
    if added:
        temporary = path.with_suffix(".parquet.tmp")
        rows.write_parquet(temporary)
        temporary.replace(path)
    manifest = write_manifest(out, rows, queries, recent, checkpoint, additional=additional_holdouts)
    print(f"repaired {out}: added {added} exclusions; {manifest['usable']} usable rows", flush=True)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data/denovo/corpus")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument(
        "--recent",
        type=Path,
        default=ROOT / "data/tmp/v13/novelty/distance.parquet",
        help="a table whose rows with set == 'recent' are the held-out time-split structures (ik14)",
    )
    ap.add_argument(
        "--additional-holdouts", type=Path, help="additional held-out identity table (smiles, formula)"
    )
    ap.add_argument(
        "--repair", action="store_true", help="repair exclusions and manifest without rebuilding aligned rows"
    )
    ap.add_argument('--certify-embeddings', action='store_true',
                    help='bind completed embeddings without repeating exclusion preprocessing')
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "runs/inverse/v3_frag/best.pt")
    ap.add_argument("--pubchem", type=int, default=8_000_000)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--min-token-count", type=int, default=200)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.certify_embeddings:
        if args.repair:
            raise ValueError('certification and exclusion repair are separate stages')
        done = args.out / 'embed/emb.done'
        embeddings = np.load(args.out / 'embed/emb.f16.npy', mmap_mode='r')
        meta = json.loads((args.out / 'embed/emb.json').read_text())
        if not done.exists() or int(done.read_text()) != (len(embeddings) + meta['chunk'] - 1) // meta['chunk']:
            raise ValueError('cannot certify incomplete embeddings')
        rows = pl.read_parquet(args.out / 'corpus.parquet', columns=['excluded', 'np'])
        write_manifest(args.out, rows, args.queries, args.recent, args.checkpoint,
                       additional=args.additional_holdouts)
        return
    if args.repair:
        repair(args.out, args.queries, args.recent, args.checkpoint, args.workers, args.additional_holdouts)
        return

    flags = pl.scan_parquet(DB).select("ik14", np=pl.col("in_coconut") | pl.col("in_lotus"))
    db = (
        pl.scan_parquet(MINED / "db.parquet")
        .select("ik14")
        .with_row_index("erow")
        .join(flags, on="ik14", how="left", maintain_order="left")
        .with_columns(pl.col("np").fill_null(False))
        .collect()
    )
    print(f"{db.height} embedded structures, {db['np'].sum()} natural products", flush=True)
    held_ik14, held_keys, held_formulas = holdouts(args.queries, args.recent, args.additional_holdouts)
    recent = set(pl.read_parquet(args.recent).filter(pl.col("set") == "recent")["ik14"].to_list())
    db = db.filter(~pl.col("ik14").is_in(held_ik14))
    rng = np.random.default_rng(args.seed)
    pub = np.flatnonzero(~db["np"].to_numpy())
    keep = np.sort(
        np.concatenate([np.flatnonzero(db["np"].to_numpy()), rng.choice(pub, args.pubchem, replace=False)])
    )
    db = db[keep]
    # SMILES and formulas of the kept rows only (the full table's strings take tens of GB).
    strings = (
        pl.scan_parquet(MINED / "db.parquet")
        .select("smiles", "formula")
        .with_row_index("erow")
        .join(db.lazy().select("erow"), on="erow", how="semi")
        .collect()
    )
    assert strings["erow"].equals(db["erow"])
    db = db.hstack(strings.drop("erow"))
    del strings
    print(
        f"{db.height} sampled ({db['np'].sum()} natural products) after removing eval truths and "
        f"{len(recent)} recent structures",
        flush=True,
    )

    smiles = db["smiles"].to_list()
    chunks = [smiles[i : i + 4096] for i in range(0, len(smiles), 4096)]
    with mp.get_context("forkserver").Pool(args.workers) as pool:
        parts = pool.map(_prepare, chunks, chunksize=1)
    can = [c for p in parts for c in p[0]]
    toks = [t for p in parts for t in p[1]]
    fps = np.concatenate([p[2] for p in parts])
    del parts

    counts = Counter(t for ts in toks if ts is not None for t in set(ts))
    vocab = Vocab.build({t for t, n in counts.items() if n >= args.min_token_count})
    idx = vocab.index
    ok_elements = set(HEAVY) | {"H"}
    ids, valid = [], np.zeros(len(can), bool)
    for i, (ts, f) in enumerate(zip(toks, db["formula"].to_list(), strict=True)):
        if (
            ts is None
            or len(ts) > args.max_tokens
            or any(t not in idx for t in ts)
            or not set(parse_formula(f)) <= ok_elements
        ):
            ids.append(None)
            continue
        ids.append([idx[t] for t in ts])
        valid[i] = True
    out = db.select("erow", "ik14", "formula", "np").with_columns(
        smiles=pl.Series(can, dtype=pl.String), tokens=pl.Series(ids, dtype=pl.List(pl.Int16))
    )
    out = out.with_columns(excluded=pl.Series(~valid))
    out = exclude_equivalents(out, held_ik14, held_keys, held_formulas, args.workers)
    out = exclude_unsupported(out, fps)
    valid = ~out["excluded"].to_numpy()
    print(f"dropped: {int((~valid).sum())}; vocabulary {len(vocab.tokens)}", flush=True)
    out.write_parquet(args.out / "corpus.parquet")
    np.save(args.out / "fps.npy", fps)
    # The rows' SMILES for `python -m casmi.data.mined embed --work <out>/embed`: g(M), row-aligned (`emb.f16.npy`).
    (args.out / "embed").mkdir(exist_ok=True)
    out.select("smiles").with_columns(pl.col("smiles").fill_null("C")).write_parquet(
        args.out / "embed/db.parquet"
    )
    (args.out / "vocab.json").write_text(
        json.dumps({"tokens": list(vocab.tokens), "counts": dict(counts.most_common())})
    )
    write_manifest(
        args.out,
        out,
        args.queries,
        args.recent,
        args.checkpoint,
        {
            "pubchem": args.pubchem,
            "max_tokens": args.max_tokens,
            "min_token_count": args.min_token_count,
            "seed": args.seed,
        },
        additional=args.additional_holdouts,
    )
    lens = out.filter(~pl.col("excluded"))["tokens"].list.len()
    print(
        f"written {out.height} rows ({int(valid.sum())} usable); tokens median {lens.median()} p99 {lens.quantile(0.99)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
