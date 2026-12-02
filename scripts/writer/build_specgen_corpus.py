"""Stage 0: Assemble V4-Clean Open-NP + Bio Structure Corpus for `SpecGen v1`.

Unions ALL allowed open-NP + bio catalogues from `data/db/structures.parquet` + `data/db/curated_flags.parquet`:
  `COCONUT U LOTUS U NPAtlas U ChEBI U LIPID MAPS U HMDB`
  (ZERO NIST, ZERO pc_sids, NEVER touches sealed H2).

Applies:
  1. Strict V4 zero-exposure guard (plain `ik14` AND tautomer-canonical `casmi.metric` `ik14`
     against `forbidden_keys.npy`, `wpack2_p128_guarded` non-train, `W1/H1/NP500/z_np/z_other`,
     `casmi.holdout.held_out_keys()`, and `wfsr-tuebingen-v2/held-keys.parquet`).
  2. Stereo-free canonical SMILES encoding into `Writer`'s 52-token vocabulary (`max_len <= 162`).
  3. Deduplication by tautomer-canonical `casmi.metric` `ik14`.
  4. Compact memory-mapped output (`tok.npy`, `off.npy`, `formula.npy`, `mass.npy`, `len.npy`,
     `is_heavy.npy`, `source_bits.npy`, `meta.parquet`, `build.json`).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_ROOT = ROOT if (ROOT / "data/cache").exists() else ROOT.parents[1]

from casmi import compile_cache, usage  # noqa: E402
from casmi.aligned.pack import MAX_LEN, WriterPack  # noqa: E402
from casmi.chem import ELEMENT_MASSES, metric_key  # noqa: E402
from casmi.denovo.tokens import Vocab, stereo_free  # noqa: E402
from casmi.inverse.annotate import formula_counts  # noqa: E402
from casmi.writer.dpo import assert_zero_exposure  # noqa: E402
from casmi.writer.specgen import (  # noqa: E402
    DEFAULT_ANALOG_STORE,
    DEFAULT_WPACK,
    collect_specgen_forbidden_keys,
)

_W_VOCAB: Vocab | None = None
_W_FORBIDDEN: frozenset[str] = frozenset()
_W_FORBIDDEN_FORMULAS: frozenset[str] = frozenset()


def _init_worker(
    tokens: tuple[str, ...],
    forbidden: frozenset[str],
    forbidden_formulas: frozenset[str],
) -> None:
    global _W_VOCAB, _W_FORBIDDEN, _W_FORBIDDEN_FORMULAS
    RDLogger.DisableLog("rdApp.*")
    _W_VOCAB = Vocab(tokens)
    _W_FORBIDDEN = forbidden
    _W_FORBIDDEN_FORMULAS = forbidden_formulas


def _process_chunk(
    rows: list[tuple[str, str, str, float, int]],
) -> tuple[list[tuple[str, str, str, str, float, int, bytes]], dict[str, int]]:
    """Canonicalize stereo-free SMILES, run exact metric_key on formula-matching rows, filter vocab + max_len."""
    assert _W_VOCAB is not None
    vocab = _W_VOCAB
    forbidden = _W_FORBIDDEN
    fb_formulas = _W_FORBIDDEN_FORMULAS
    kept: list[tuple[str, str, str, str, float, int, bytes]] = []
    stats = {
        "in": len(rows),
        "bad_mol": 0,
        "bad_vocab_or_len": 0,
        "metric_checked": 0,
        "forbidden_metric": 0,
        "kept": 0,
    }
    for ik14, smi, form, mono, sbits in rows:
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            stats["bad_mol"] += 1
            continue
        sf = stereo_free(mol)
        can_smi = Chem.MolToSmiles(sf)
        ids = vocab.encode(can_smi)
        if ids is None or len(ids) > MAX_LEN or len(ids) < 3:
            stats["bad_vocab_or_len"] += 1
            continue
        # Tautomerism strictly preserves molecular formula: only rows sharing a formula with a
        # forbidden key can possibly alias a forbidden metric_key!
        if form in fb_formulas:
            stats["metric_checked"] += 1
            mk = metric_key(can_smi) or ik14
            if mk in forbidden or ik14 in forbidden:
                stats["forbidden_metric"] += 1
                continue
        else:
            mk = ik14
        kept.append((ik14, mk, can_smi, form, float(mono), int(sbits), ids.astype(np.uint8).tobytes()))
        stats["kept"] += 1
    return kept, stats


def _collect_forbidden_formulas(data_root: Path, pack: WriterPack, all_forbidden: frozenset[str]) -> frozenset[str]:
    """Collect the complete union of formulas of all forbidden keys (never touching sealed H2)."""
    fb_series = pl.Series(list(all_forbidden)).implode()
    formulas: set[str] = set()

    # 1. structures.parquet
    s_f = (
        pl.scan_parquet(data_root / "data/db/structures.parquet")
        .filter(pl.col("ik14").is_in(fb_series))
        .select("formula")
        .unique()
        .collect(engine="streaming")["formula"]
        .drop_nulls()
        .to_list()
    )
    formulas.update(s_f)

    # 2. wpack2 molecules.parquet
    m_f = (
        pl.scan_parquet(pack.path / "molecules.parquet")
        .filter(pl.col("key").is_in(fb_series) | (~pl.col("train")))
        .select("formula")
        .unique()
        .collect(engine="streaming")["formula"]
        .drop_nulls()
        .to_list()
    )
    formulas.update(m_f)

    # 3. splits queries, H1, NP500, z_np, WFSR/Tuebingen identity-formulas
    for rel, col in (
        ("data/splits/queries.parquet", "formula"),
        ("data/splits/panel_policy_fresh.parquet", "formula"),
        ("data/tmp/c3_writer_next_20261129/phase1_v2/z_np_meta.parquet", "formula"),
        ("data/tmp/c3_writer_next_20261129/phase1_v2/np500_meta.parquet", "formula"),
        ("data/bench/series-guard/wfsr-tuebingen-v2/identity-formulas.parquet", "formula"),
    ):
        p = data_root / rel
        if p.is_file():
            formulas.update(pl.read_parquet(p, columns=[col])[col].drop_nulls().to_list())

    return frozenset(formulas)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pack", type=Path, default=DATA_ROOT / DEFAULT_WPACK)
    ap.add_argument("--analog-store", type=Path, default=DATA_ROOT / DEFAULT_ANALOG_STORE)
    ap.add_argument("--workers", type=int, default=0, help="0 = use casmi.compile_cache.grant()")
    ap.add_argument("--chunk-size", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=0, help="Optional row limit for unit-test/smoke checks")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    n_workers = compile_cache.pool_size(args.workers if args.workers > 0 else compile_cache.grant())

    pack = WriterPack(args.pack)
    forbidden_map = collect_specgen_forbidden_keys(DATA_ROOT, pack, args.analog_store)
    all_forbidden = frozenset().union(*forbidden_map.values())
    fb_formulas = _collect_forbidden_formulas(DATA_ROOT, pack, all_forbidden)
    print(
        f"[Stage 0] Forbidden key sources: { {k: len(v) for k, v in forbidden_map.items()} } "
        f"| union={len(all_forbidden)} | fb_formulas={len(fb_formulas)} | workers={n_workers}",
        flush=True,
    )

    # Read open-NP + bio union from structures.parquet + curated_flags.parquet (ZERO pc_sids!)
    s = pl.scan_parquet(DATA_ROOT / "data/db/structures.parquet").select(
        "ik14", "smiles", "formula", "mono", "in_coconut", "in_lotus"
    )
    c = pl.scan_parquet(DATA_ROOT / "data/db/curated_flags.parquet").select(
        "ik14", "in_npatlas", "in_chebi", "in_lipidmaps", "in_hmdb"
    )
    df = (
        s.join(c, on="ik14", how="left")
        .with_columns(
            in_coconut=pl.col("in_coconut").fill_null(False),
            in_lotus=pl.col("in_lotus").fill_null(False),
            in_npatlas=pl.col("in_npatlas").fill_null(False),
            in_chebi=pl.col("in_chebi").fill_null(False),
            in_lipidmaps=pl.col("in_lipidmaps").fill_null(False),
            in_hmdb=pl.col("in_hmdb").fill_null(False),
        )
        .filter(
            pl.col("in_coconut")
            | pl.col("in_lotus")
            | pl.col("in_npatlas")
            | pl.col("in_chebi")
            | pl.col("in_lipidmaps")
            | pl.col("in_hmdb")
        )
        .with_columns(
            source_bits=(
                pl.col("in_coconut").cast(pl.UInt8) * 1
                + pl.col("in_lotus").cast(pl.UInt8) * 2
                + pl.col("in_npatlas").cast(pl.UInt8) * 4
                + pl.col("in_chebi").cast(pl.UInt8) * 8
                + pl.col("in_lipidmaps").cast(pl.UInt8) * 16
                + pl.col("in_hmdb").cast(pl.UInt8) * 32
            )
        )
        .select("ik14", "smiles", "formula", "mono", "source_bits")
        .drop_nulls(["ik14", "smiles", "formula"])
        .unique("ik14", keep="first", maintain_order=True)
        .collect(engine="streaming")
    )
    raw_total = df.height
    # Fast pre-filter on plain ik14 before RDKit
    df = df.filter(~pl.col("ik14").is_in(pl.Series(list(all_forbidden)).implode()))
    after_plain_fb = df.height
    if args.limit > 0:
        df = df.head(args.limit)

    print(
        f"[Stage 0] Union={raw_total:,} -> after plain forbidden filter={after_plain_fb:,} "
        f"(processing {df.height:,} rows)",
        flush=True,
    )

    rows_iter = list(df.iter_rows())
    chunks = [rows_iter[i : i + args.chunk_size] for i in range(0, len(rows_iter), args.chunk_size)]

    agg_stats = {"in": 0, "bad_mol": 0, "bad_vocab_or_len": 0, "metric_checked": 0, "forbidden_metric": 0, "kept": 0}
    dedup: dict[str, tuple[str, str, str, str, float, int, bytes]] = {}

    with usage.Scope() as scope:
        if n_workers <= 1 or len(chunks) <= 1:
            _init_worker(pack.vocab.tokens, all_forbidden, fb_formulas)
            for ch in chunks:
                kept, st = _process_chunk(ch)
                for k, v in st.items():
                    agg_stats[k] += v
                for item in kept:
                    mk = item[1]
                    if mk not in dedup:
                        dedup[mk] = item
                    else:
                        # Merge source provenance bits on duplicate metric_key
                        old = dedup[mk]
                        dedup[mk] = (old[0], old[1], old[2], old[3], old[4], old[5] | item[5], old[6])
        else:
            ctx = mp.get_context("forkserver")
            with ctx.Pool(
                processes=n_workers,
                initializer=_init_worker,
                initargs=(pack.vocab.tokens, all_forbidden, fb_formulas),
            ) as pool:
                for idx_c, (kept, st) in enumerate(pool.imap_unordered(_process_chunk, chunks, chunksize=1), 1):
                    for k, v in st.items():
                        agg_stats[k] += v
                    for item in kept:
                        mk = item[1]
                        if mk not in dedup:
                            dedup[mk] = item
                        else:
                            old = dedup[mk]
                            dedup[mk] = (old[0], old[1], old[2], old[3], old[4], old[5] | item[5], old[6])
                    if idx_c % 25 == 0 or idx_c == len(chunks):
                        print(
                            f"[Stage 0] {idx_c}/{len(chunks)} chunks | kept={len(dedup):,} "
                            f"| bad_vocab={agg_stats['bad_vocab_or_len']:,} "
                            f"| fb_metric={agg_stats['forbidden_metric']:,} | {time.monotonic() - t0:.1f}s",
                            flush=True,
                        )

        # Deterministic sort by metric_key
        items = sorted(dedup.values(), key=lambda x: x[1])
        n_final = len(items)
        ik14_list = [x[0] for x in items]
        mk_list = [x[1] for x in items]
        smi_list = [x[2] for x in items]
        form_list = [x[3] for x in items]
        sbits_arr = np.array([x[5] for x in items], dtype=np.uint8)
        tok_bytes = [x[6] for x in items]

        # Strict V4 zero-exposure assertion on BOTH ik14 and metric_key!
        ov_ik14 = assert_zero_exposure(ik14_list, forbidden_map)
        ov_mk = assert_zero_exposure(mk_list, forbidden_map)

        # Parse formulas into exact (N, 16) int16 counts and filter any unsupported elements
        fc = formula_counts(form_list)
        valid_f = fc.sum(axis=1) > 0
        if not bool(valid_f.all()):
            keep_idx = np.flatnonzero(valid_f)
            ik14_list = [ik14_list[i] for i in keep_idx]
            mk_list = [mk_list[i] for i in keep_idx]
            smi_list = [smi_list[i] for i in keep_idx]
            form_list = [form_list[i] for i in keep_idx]
            sbits_arr = sbits_arr[keep_idx]
            tok_bytes = [tok_bytes[i] for i in keep_idx]
            fc = fc[keep_idx]
            n_final = len(ik14_list)

        lens = np.array([len(b) for b in tok_bytes], dtype=np.uint16)
        off = np.zeros(n_final + 1, dtype=np.int64)
        off[1:] = np.cumsum(lens, dtype=np.int64)
        tok_flat = np.frombuffer(b"".join(tok_bytes), dtype=np.uint8).copy()
        masses = (fc.astype(np.float64) @ ELEMENT_MASSES).astype(np.float32)
        is_heavy = masses >= 450.0

        # Save compact mmap arrays + meta.parquet
        np.save(args.out / "tok.npy", tok_flat)
        np.save(args.out / "off.npy", off)
        np.save(args.out / "formula.npy", fc.astype(np.int16))
        np.save(args.out / "mass.npy", masses)
        np.save(args.out / "len.npy", lens)
        np.save(args.out / "is_heavy.npy", is_heavy)
        np.save(args.out / "source_bits.npy", sbits_arr)

        pl.DataFrame(
            {
                "ik14": ik14_list,
                "metric_key": mk_list,
                "smiles": smi_list,
                "formula": form_list,
                "mass": masses,
                "len": lens,
                "source_bits": sbits_arr,
            }
        ).write_parquet(args.out / "meta.parquet")

        # Count per-source and per-bucket breakdown
        src_counts = {
            "coconut": int(((sbits_arr & 1) != 0).sum()),
            "lotus": int(((sbits_arr & 2) != 0).sum()),
            "npatlas": int(((sbits_arr & 4) != 0).sum()),
            "chebi": int(((sbits_arr & 8) != 0).sum()),
            "lipidmaps": int(((sbits_arr & 16) != 0).sum()),
            "hmdb": int(((sbits_arr & 32) != 0).sum()),
        }
        bucket_counts = {
            "b56": int((lens <= 56).sum()),
            "b88": int(((lens > 56) & (lens <= 88)).sum()),
            "b162": int(((lens > 88) & (lens <= 162)).sum()),
        }

        report = {
            "format": "specgen-v1-open-np-corpus",
            "raw_union": int(raw_total),
            "after_plain_forbidden": int(after_plain_fb),
            "n_final": int(n_final),
            "n_heavy_450": int(is_heavy.sum()),
            "source_counts": src_counts,
            "bucket_counts": bucket_counts,
            "worker_stats": agg_stats,
            "forbidden_counts": {k: len(v) for k, v in forbidden_map.items()},
            "overlap_ik14": ov_ik14,
            "overlap_metric_key": ov_mk,
            "seconds": round(time.monotonic() - t0, 2),
            "scope": scope.report(),
        }
        (args.out / "build.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
