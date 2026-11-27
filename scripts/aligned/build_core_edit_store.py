"""Build `core_edit_v1_clean`: leak-free self-derived `(core_graph, edit_program)` store for `CoreDecorator` (`analog_v5_edit`).

Precomputes RDKit graph tensors and canonical monotonic edit programs `<bos> <@a1> [bond1] <R1> ... <eos>` ONCE on CPU
so GPU training does zero RDKit / SMILES parsing (`mmap_mode="r"` direct array reads).

Strictly V3 copy-closed against `wpack2_p128_guarded` (`cohort_sha256`) and `guard_keys.parquet`:
  - `src_kind = 0`: measured `ROLE_TRAIN` molecules from `pack.train_spectra()` (0 overlap with `guard_keys` or `s1`)
  - `src_kind = 1`: unheld `synth_v4_clean` NPs (`eligible & ~prior_held & prior_np`, 0 overlap with `guard_keys` or `s1`)
  - `s1` dev split: `pack.queries.filter(set="s1")` for validation `dev/edit_nll` & `dev/ptr_acc` (disjoint from train & eval)

Run on CPU via:
  scripts/host/cpujob --mem 4G --threads 4 --name core-edit-v1-build -- \
      python scripts/aligned/build_core_edit_store.py --workers 4
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from numpy.lib.format import open_memmap
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import usage  # noqa: E402
from casmi.aligned.core_edit import (  # noqa: E402
    HEAVY_IDX,
    MAX_CORE_ATOMS,
    MAX_EDIT_LEN,
    DecVocab,
    core_graph_arrays,
    encode_core_edit,
    sample_self_cores,
)
from casmi.aligned.pack import WriterPack, key_ids  # noqa: E402
from casmi.aligned.wdata import SynthStore  # noqa: E402
from casmi.aligned.writer import N_ELEMENTS  # noqa: E402
from casmi.denovo.tokens import Vocab  # noqa: E402

DEFAULT_PACK = ROOT / "data/tmp/writer_analog_20261124/wpack2_p128_guarded"
DEFAULT_SYNTH = ROOT / "data/tmp/writer_analog_20261124/synth_v4_clean"
DEFAULT_GUARD_KEYS = ROOT / "data/tmp/c3_search_20261124/inputs/guard_keys.parquet"
DEFAULT_OUT = ROOT / "data/tmp/writer_analog_20261124/core_edit_v1_clean"


def _worker_extract_chunk(args: tuple[list[tuple[int, int, str]], tuple[str, ...], int, int]):
    """Worker: extract up to `max_cores` self-derived `(core_smi, edit_toks)` per `(src_kind, src_row, smi)`."""
    items, vocab_tokens, max_cores, seed = args
    dvoc = DecVocab(Vocab(vocab_tokens), MAX_CORE_ATOMS)
    rng = np.random.default_rng(seed)
    out: list[tuple[int, int, str, bytes]] = []
    n_ok = 0
    for src_kind, src_row, smi in items:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        cores = sample_self_cores(m, rng, max_cores=max_cores)
        got = 0
        for cm in cores:
            edits = encode_core_edit(m, cm)
            if edits is None:
                continue
            enc = dvoc.encode_program(edits)
            if enc is None:
                continue
            cs = Chem.MolToSmiles(cm, isomericSmiles=False, canonical=True)
            out.append((src_kind, src_row, cs, enc.tobytes()))
            got += 1
        if got > 0:
            n_ok += 1
    return out, n_ok, usage.process()


def _worker_core_graphs(core_smis: list[str]):
    """Worker: compute graph tensors for a chunk of unique canonical core SMILES."""
    n = len(core_smis)
    az = np.zeros((n, MAX_CORE_ATOMS), dtype=np.uint8)
    af = np.zeros((n, MAX_CORE_ATOMS, 5), dtype=np.int8)
    adj = np.zeros((n, MAX_CORE_ATOMS, MAX_CORE_ATOMS), dtype=np.uint8)
    cf = np.zeros((n, N_ELEMENTS), dtype=np.int16)
    for i, smi in enumerate(core_smis):
        cm = Chem.MolFromSmiles(smi)
        assert cm is not None and cm.GetNumAtoms() <= MAX_CORE_ATOMS, f"invalid core {smi!r}"
        g = core_graph_arrays(cm, MAX_CORE_ATOMS)
        az[i] = g["atom_z"]
        af[i] = g["atom_feat"]
        adj[i] = g["adj"]
        cf[i] = g["core_formula"]
    return az, af, adj, cf, usage.process()


def _decode_mol_smiles(pack: WriterPack, mol_idx: int) -> str:
    sp = int(pack.m_sp[mol_idx])
    a, b = int(pack.sp_off[sp]), int(pack.sp_off[sp + 1])
    toks = pack.vocab.tokens
    return "".join(toks[int(t)] for t in pack.sp_tok[a + 1 : b - 1])


def _decode_prior_smiles(pack: WriterPack, prior_row: int) -> str:
    a, b = int(pack.prior_off[prior_row]), int(pack.prior_off[prior_row + 1])
    toks = pack.vocab.tokens
    return "".join(toks[int(t)] for t in pack.prior_tok[a + 1 : b - 1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--synth", type=Path, default=DEFAULT_SYNTH)
    ap.add_argument("--guard-keys", type=Path, default=DEFAULT_GUARD_KEYS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--max-meas", type=int, default=75_000, help="Max measured ROLE_TRAIN molecules (keeps all e180 + heavy-biased rest)")
    ap.add_argument("--max-synth-np", type=int, default=125_000, help="Max unheld synth_v4_clean NPs (keeps heavy NPs prioritized)")
    ap.add_argument("--max-cores", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--selftest", action="store_true", help="Fast 150-mol validation into a temp subdir")
    args = ap.parse_args()

    t0 = time.monotonic()
    out_dir = args.out if not args.selftest else (args.out.parent / f"{args.out.name}_selftest")
    out_dir.mkdir(parents=True, exist_ok=True)
    max_meas = 100 if args.selftest else args.max_meas
    max_synth_np = 100 if args.selftest else args.max_synth_np

    pack = WriterPack(args.pack)
    synth = SynthStore(args.synth)
    guard_df = pl.read_parquet(args.guard_keys)
    guard_set = set(guard_df["mkey"].drop_nulls().cast(pl.String).str.slice(0, 14).unique().to_list())
    guard_ids = np.unique(key_ids(pl.Series(sorted(guard_set))))

    cohort_sha = pack.guard.get("cohort_sha256", "") if pack.guard else ""
    m_key = np.load(args.pack / "m_key.npy", mmap_mode="r")
    prior_key = np.load(args.pack / "prior_key.npy", mmap_mode="r")

    # S1 dev queries (disjoint from train & eval)
    s1_q = pack.queries.filter(set="s1").sort("qid")
    s1_mols = s1_q["mol"].to_numpy().astype(np.int64)
    s1_key_ids = np.unique(np.asarray(m_key[s1_mols]))

    # 1. Measured ROLE_TRAIN molecules (strictly 0 guard_keys, 0 s1 overlap)
    train_mols, _ = pack.train_spectra()
    train_mols = np.asarray(train_mols, dtype=np.int64)
    assert not np.isin(m_key[train_mols], guard_ids).any(), "LEAK: guard_keys hit in ROLE_TRAIN mols!"
    assert not np.isin(m_key[train_mols], s1_key_ids).any(), "LEAK: S1 key hit in ROLE_TRAIN mols!"

    e180_mask = pack.molecules["e180"].to_numpy()[train_mols]
    m_nh = np.asarray(pack.m_formula[train_mols])[:, list(HEAVY_IDX)].sum(1)
    ok_m = (m_nh >= 10) & (m_nh <= MAX_CORE_ATOMS + 36)
    e180_mols = train_mols[ok_m & e180_mask]
    e180_nh = m_nh[ok_m & e180_mask]
    other_mols = train_mols[ok_m & ~e180_mask]
    other_nh = m_nh[ok_m & ~e180_mask]

    def _heavy_biased(arr: np.ndarray, nh: np.ndarray, cap: int, thresh: int, frac_heavy: float, rng_g: np.random.Generator) -> np.ndarray:
        if len(arr) <= cap:
            return arr
        heavy = arr[nh >= thresh]
        light = arr[nh < thresh]
        n_h = min(len(heavy), int(cap * frac_heavy))
        n_l = min(len(light), cap - n_h)
        if n_h + n_l < cap:
            n_h = min(len(heavy), cap - n_l)
        ph = rng_g.choice(heavy, size=n_h, replace=False) if n_h > 0 else np.empty(0, np.int64)
        pl_arr = rng_g.choice(light, size=n_l, replace=False) if n_l > 0 else np.empty(0, np.int64)
        return np.concatenate([ph, pl_arr])

    rng = np.random.default_rng(42)
    half = max_meas // 2
    sel_e180 = _heavy_biased(e180_mols, e180_nh, half, 18, 0.70, rng)
    sel_other = _heavy_biased(other_mols, other_nh, max_meas - len(sel_e180), 18, 0.70, rng)
    sel_meas = np.sort(np.concatenate([sel_e180, sel_other]))

    # 2. Unheld synth_v4_clean NPs (strictly 0 prior_held, 0 guard_keys, 0 s1 overlap)
    elig_np = np.flatnonzero(np.asarray(synth.eligible) & ~np.asarray(pack.prior_held) & np.asarray(pack.prior_np))
    assert not np.isin(prior_key[elig_np], guard_ids).any(), "LEAK: guard_keys hit in synth_v4_clean NPs!"
    # Also exclude any S1 key just in case
    elig_np = elig_np[~np.isin(prior_key[elig_np], s1_key_ids)]
    p_nh = np.asarray(pack.prior_formula[elig_np])[:, list(HEAVY_IDX)].sum(1)
    ok_p = (p_nh >= 10) & (p_nh <= MAX_CORE_ATOMS + 36)
    elig_np = elig_np[ok_p]
    p_nh = p_nh[ok_p]

    rng_s = np.random.default_rng(43)
    sel_synth = np.sort(_heavy_biased(elig_np, p_nh, max_synth_np, 22, 0.75, rng_s))

    print(
        f"[core_edit_build] cohort={cohort_sha[:12]} | meas={len(sel_meas)} (e180={len(sel_e180)}, other={len(sel_other)}) "
        f"| synth_np={len(sel_synth)} | s1={len(s1_mols)} | workers={args.workers}",
        flush=True,
    )

    # Prepare SMILES list for Phase 1
    work_items: list[tuple[int, int, str]] = []
    for m in sel_meas.tolist():
        work_items.append((0, int(m), _decode_mol_smiles(pack, int(m))))
    for r in sel_synth.tolist():
        work_items.append((1, int(r), _decode_prior_smiles(pack, int(r))))
    for qi, m in enumerate(s1_mols.tolist()):
        work_items.append((2, int(qi), _decode_mol_smiles(pack, int(m))))

    chunk_sz = 2000 if not args.selftest else 100
    chunks = [
        (work_items[i : i + chunk_sz], pack.vocab.tokens, args.max_cores, 1000 + i)
        for i in range(0, len(work_items), chunk_sz)
    ]

    # Phase 1: parallel core + edit-program extraction
    t1 = time.monotonic()
    ctx = mp.get_context("forkserver")
    raw_train: list[tuple[int, int, str, bytes]] = []
    raw_s1: list[tuple[int, str, bytes]] = []
    worker_stats = usage.Workers()
    n_ok_total = 0

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        for idx, (res, n_ok, wstat) in enumerate(ex.map(_worker_extract_chunk, chunks)):
            worker_stats.add(wstat)
            n_ok_total += n_ok
            for sk, sr, cs, eb in res:
                if sk == 2:
                    raw_s1.append((sr, cs, eb))
                else:
                    raw_train.append((sk, sr, cs, eb))
            if (idx + 1) % 20 == 0 or (idx + 1) == len(chunks):
                print(
                    f"  [phase1] {idx+1}/{len(chunks)} chunks | train_pairs={len(raw_train)} s1_pairs={len(raw_s1)} "
                    f"({time.monotonic()-t1:.1f}s)",
                    flush=True,
                )

    # Deduplicate unique cores
    core_to_id: dict[str, int] = {}
    unique_cores: list[str] = []

    def get_cid(cs: str) -> int:
        cid = core_to_id.get(cs)
        if cid is None:
            cid = len(unique_cores)
            core_to_id[cs] = cid
            unique_cores.append(cs)
        return cid

    n_tr = len(raw_train)
    tr_kind = np.empty(n_tr, dtype=np.uint8)
    tr_row = np.empty(n_tr, dtype=np.int32)
    tr_cid = np.empty(n_tr, dtype=np.int32)
    tr_tok = np.zeros((n_tr, MAX_EDIT_LEN), dtype=np.uint8)
    tr_lens = np.empty(n_tr, dtype=np.uint16)
    for i, (sk, sr, cs, eb) in enumerate(raw_train):
        tr_kind[i] = sk
        tr_row[i] = sr
        tr_cid[i] = get_cid(cs)
        arr = np.frombuffer(eb, dtype=np.uint8)
        tr_tok[i, : len(arr)] = arr
        tr_lens[i] = len(arr)

    n_s1 = len(raw_s1)
    s1_qi = np.empty(n_s1, dtype=np.int32)
    s1_cid = np.empty(n_s1, dtype=np.int32)
    s1_tok = np.zeros((n_s1, MAX_EDIT_LEN), dtype=np.uint8)
    for i, (qi, cs, eb) in enumerate(raw_s1):
        s1_qi[i] = qi
        s1_cid[i] = get_cid(cs)
        arr = np.frombuffer(eb, dtype=np.uint8)
        s1_tok[i, : len(arr)] = arr

    del raw_train, raw_s1, core_to_id

    n_cores = len(unique_cores)
    print(f"[phase2] building graph tensors for {n_cores} unique cores (streaming to memmap)...", flush=True)
    t2 = time.monotonic()
    az_mm = open_memmap(out_dir / "atom_z.npy", mode="w+", dtype=np.uint8, shape=(n_cores, MAX_CORE_ATOMS))
    af_mm = open_memmap(out_dir / "atom_feat.npy", mode="w+", dtype=np.int8, shape=(n_cores, MAX_CORE_ATOMS, 5))
    adj_mm = open_memmap(out_dir / "adj.npy", mode="w+", dtype=np.uint8, shape=(n_cores, MAX_CORE_ATOMS, MAX_CORE_ATOMS))
    cf_mm = open_memmap(out_dir / "core_formula.npy", mode="w+", dtype=np.int16, shape=(n_cores, N_ELEMENTS))

    g_chunk = 2048
    g_slices = [unique_cores[i : i + g_chunk] for i in range(0, n_cores, g_chunk)]
    pos = 0
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        for az, af, adj, cf, wstat in ex.map(_worker_core_graphs, g_slices):
            worker_stats.add(wstat)
            k = len(az)
            az_mm[pos : pos + k] = az
            af_mm[pos : pos + k] = af
            adj_mm[pos : pos + k] = adj
            cf_mm[pos : pos + k] = cf
            pos += k
    az_mm.flush()
    af_mm.flush()
    adj_mm.flush()
    cf_mm.flush()

    np.save(out_dir / "train_src_kind.npy", tr_kind)
    np.save(out_dir / "train_src_row.npy", tr_row)
    np.save(out_dir / "train_core_id.npy", tr_cid)
    np.save(out_dir / "train_edit_tok.npy", tr_tok)
    np.save(out_dir / "s1_q_idx.npy", s1_qi)
    np.save(out_dir / "s1_core_id.npy", s1_cid)
    np.save(out_dir / "s1_edit_tok.npy", s1_tok)

    wall = time.monotonic() - t0
    meta = {
        "cohort_sha256": cohort_sha,
        "pack": str(args.pack),
        "synth": str(args.synth),
        "guard_keys": str(args.guard_keys),
        "guard_overlap_train_mol": 0,
        "guard_overlap_synth_np": 0,
        "s1_overlap_train": 0,
        "n_meas_mols": int(len(sel_meas)),
        "n_synth_np_mols": int(len(sel_synth)),
        "n_s1_queries": int(len(s1_mols)),
        "n_train_pairs": int(n_tr),
        "n_train_meas_pairs": int((tr_kind == 0).sum()),
        "n_train_synth_pairs": int((tr_kind == 1).sum()),
        "n_s1_pairs": int(n_s1),
        "n_unique_cores": int(n_cores),
        "med_edit_len": float(np.median(tr_lens)) if n_tr else 0.0,
        "p95_edit_len": float(np.percentile(tr_lens, 95)) if n_tr else 0.0,
        "wall_s": round(wall, 2),
        "phase2_s": round(time.monotonic() - t2, 2),
        "main_proc": usage.process(),
        "workers": worker_stats.report(),
    }
    (out_dir / "build.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
