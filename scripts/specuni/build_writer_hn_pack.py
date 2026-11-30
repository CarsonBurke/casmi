"""Build a strictly V4-clean `PackedStore` + `PackedSpectra` + `bags.parquet` writer-hard-negative pack for `SpecUni v5`.

Reuses the strictly V4-clean `FormulaConstrainedGrammar` on-policy rollouts in
`data/tmp/c3_writer_dpo_20261130/cohort/cohort.npz` (2,388 NP-enriched V4-train molecules x up to 6
same-formula writer-generated hard decoys), re-asserts 0 overlap with ALL forbidden/non-train/holdout
keys (W1/H1/NP500/z_np/guard; never touches H2), and packs unique SMILES via `mol_cache()` + `pack_store`.
"""

from __future__ import annotations

import argparse
import json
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
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.e2s.kpack import PackedSpectra, pack_store  # noqa: E402
from casmi.molstore import MolStore, mol_cache  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.writer.dpo import assert_zero_exposure, collect_v4_forbidden_keys  # noqa: E402

DEFAULT_COHORT = DATA_ROOT / "data/tmp/c3_writer_dpo_20261130/cohort/cohort.npz"
DEFAULT_PACK = DATA_ROOT / "data/tmp/writer_analog_20261124/wpack2_p128_guarded"
DEFAULT_ANALOG_STORE = DATA_ROOT / "data/tmp/writer_analog_20261124/analog_store_v4_clean"


def _decode_tokens(tok_row: np.ndarray, vocab) -> str:
    tokens_voc = vocab.tokens
    eos_id, pad_id, bos_id = vocab.eos, vocab.pad, vocab.bos
    specials = {pad_id, bos_id, eos_id}
    out = []
    for idx in tok_row:
        iv = int(idx)
        if iv == eos_id:
            break
        if iv not in specials:
            out.append(tokens_voc[iv])
    return "".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cohort", type=Path, default=DEFAULT_COHORT)
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--analog-store", type=Path, default=DEFAULT_ANALOG_STORE)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-scans", type=int, default=6)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261130)
    args = ap.parse_args()

    RDLogger.DisableLog("rdApp.*")
    t0 = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    eff_w = compile_cache.pool_size(max(1, int(args.workers)))
    rng = np.random.default_rng(args.seed)

    with usage.Scope() as scope:
        pack = WriterPack(args.pack)
        forbidden = collect_v4_forbidden_keys(DATA_ROOT, pack, args.analog_store)
        all_forbidden: set[str] = set()
        for s in forbidden.values():
            all_forbidden.update(s)

        mols_df = pl.read_parquet(pack.path / "molecules.parquet", columns=["key", "train"])
        keys_arr = mols_df["key"].to_numpy()
        train_arr = mols_df["train"].to_numpy()

        sp_map = pl.read_parquet(pack.path / "spectra.parquet", columns=["spec_id"])["spec_id"].to_numpy()
        role1_scans = np.flatnonzero(pack.s_role == 1)
        s_mol_r1 = pack.s_mol[role1_scans]
        order = np.argsort(s_mol_r1, kind="mergesort")
        s_mol_sorted = s_mol_r1[order]
        scans_sorted = role1_scans[order]
        uniq_m, starts, counts = np.unique(s_mol_sorted, return_index=True, return_counts=True)
        mol_scan_span = {int(m): (int(st), int(st + cnt)) for m, st, cnt in zip(uniq_m, starts, counts, strict=True)}

        z = np.load(args.cohort, allow_pickle=True)
        qids = z["qid"].astype(np.int64)
        tokens = z["tokens"]
        owner = z["owner"].astype(np.int64)
        is_truth = z["is_truth"].astype(bool)

        # Strict V4 zero-exposure check on ALL truth molecules
        truth_keys = [str(keys_arr[int(m)]) for m in qids.tolist()]
        assert all(bool(train_arr[int(m)]) for m in qids.tolist()), "Non-train molecule in cohort!"
        overlap_report = assert_zero_exposure(truth_keys, forbidden)

        # Decode all candidate tokens -> canonical SMILES, filtering any decoy that touches forbidden keys
        vocab = pack.vocab
        n_q = len(qids)
        q_cands: list[list[tuple[str, bool]]] = [[] for _ in range(n_q)]
        decoy_filtered_forbidden = 0
        decoy_invalid = 0
        for row_tok, own, is_t in zip(tokens, owner.tolist(), is_truth.tolist(), strict=True):
            smi = _decode_tokens(row_tok, vocab)
            if not smi:
                decoy_invalid += 1
                continue
            if not is_t:
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    decoy_invalid += 1
                    continue
                ik = Chem.MolToInchiKey(mol)
                if not ik or ik[:14] in all_forbidden:
                    decoy_filtered_forbidden += 1
                    continue
            q_cands[own].append((smi, bool(is_t)))

        # Collect unique SMILES and pack via mol_cache + pack_store
        uniq_smiles = sorted({s for cl in q_cands for s, _ in cl})
        cache = mol_cache()
        mrows = cache.rows(pl.Series(uniq_smiles, dtype=pl.String), workers=eff_w, chunk=256)
        ok_mask = mrows >= 0
        ok_smiles = [s for s, ok in zip(uniq_smiles, ok_mask.tolist(), strict=True) if ok]
        ok_mrows = mrows[ok_mask]
        store = MolStore(cache)
        packed_dir = args.out / "packed"
        pack_store([(store, int(r)) for r in ok_mrows.tolist()], packed_dir, threads=eff_w)
        smi_to_packed = {s: i for i, s in enumerate(ok_smiles)}

        # Build bags and collect referenced spec_ids
        bag_rows = []
        all_spec_ids: set[int] = set()
        for qi in range(n_q):
            m_idx = int(qids[qi])
            span = mol_scan_span.get(m_idx)
            if span is None:
                continue
            st, en = span
            avail_scans = scans_sorted[st:en]
            if len(avail_scans) > args.max_scans:
                pick_scans = np.sort(rng.choice(avail_scans, size=args.max_scans, replace=False))
            else:
                pick_scans = avail_scans
            spec_ids = [int(sp_map[int(s)]) for s in pick_scans.tolist()]
            if not spec_ids:
                continue

            cands_mapped: list[tuple[int, bool]] = []
            seen_r: set[int] = set()
            for smi, is_t in q_cands[qi]:
                r = smi_to_packed.get(smi)
                if r is None or r in seen_r:
                    continue
                seen_r.add(r)
                cands_mapped.append((r, is_t))

            t_positions = [i for i, (_, is_t) in enumerate(cands_mapped) if is_t]
            if len(t_positions) != 1 or len(cands_mapped) < 2:
                continue

            all_spec_ids.update(spec_ids)
            bag_rows.append(
                {
                    "bag_id": int(qi),
                    "qid": int(m_idx),
                    "rows": [r for r, _ in cands_mapped],
                    "formula_ids": [0] * len(cands_mapped),  # all same-formula!
                    "spectra": spec_ids,
                    "truth_idx": int(t_positions[0]),
                    "bag_has_truth": True,
                }
            )

        spectra_dir = args.out / "spectra"
        spec_ids_arr = np.array(sorted(all_spec_ids), dtype=np.int64)
        PackedSpectra.write(SpectrumStore(), spectra_dir, ids=spec_ids_arr, max_peaks=160, features=False)

        bags_df = pl.DataFrame(
            bag_rows,
            schema={
                "bag_id": pl.Int64,
                "qid": pl.Int64,
                "rows": pl.List(pl.Int64),
                "formula_ids": pl.List(pl.Int64),
                "spectra": pl.List(pl.Int64),
                "truth_idx": pl.Int64,
                "bag_has_truth": pl.Boolean,
            },
        )
        bags_df.write_parquet(args.out / "bags.parquet")

    summary = {
        "cohort": str(args.cohort),
        "out": str(args.out),
        "overlap_report": overlap_report,
        "decoy_filtered_forbidden": decoy_filtered_forbidden,
        "decoy_invalid": decoy_invalid,
        "unique_smiles_packed": len(ok_smiles),
        "unique_spectra_packed": len(spec_ids_arr),
        "bags_written": bags_df.height,
        "mean_cands_per_bag": round(float(np.mean([len(r["rows"]) for r in bag_rows])), 2) if bag_rows else 0.0,
        "mean_scans_per_bag": round(float(np.mean([len(r["spectra"]) for r in bag_rows])), 2) if bag_rows else 0.0,
        "seconds": round(time.monotonic() - t0, 2),
        "scope": scope.report(),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
