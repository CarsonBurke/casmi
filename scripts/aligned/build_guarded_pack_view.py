"""Build a zero-copy, cryptographically signed `fit_guard.json` view of `wpack2_p128` enforcing the strict union of:
  1. `holdout_z_np500.parquet` (`structures`, `prior`, `synth`),
  2. `data/tmp/c3_search_20261124/inputs/guard_keys.parquet` (`mkey` union over series/C3/processed guards),
  3. `data/tmp/c3_search_20261124/inputs/guard_rows.npy` (embargoed corpus spectrum rows), and
  4. Full Omni V3 `registered_copy_components` physical-copy closure (`scripts.editsearch.c3_mixed_pack.copy_guard`)
     over W1 full lists, selection reserve, open-source bridge, `guard_rows.npy`, and `clean_z` spectra.
Removes BOTH every guarded/copy-closed `ROLE_TRAIN` scan AND marks every owner of such a scan non-training (and
excluded from `prior_held` and S1 selection) so zero tainted scans or donor owners can enter writer training, prior
training, S1 selection, or downstream analog stores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.aligned.holdout import Holdout
from casmi.aligned.pack import ROLE_TRAIN, WriterPack, key_ids

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.editsearch.c3_mixed_pack import copy_guard
DEFAULT_SRC = ROOT / "data/tmp/writer_lossless_20261123/wpack2_p128"
DEFAULT_HOLDOUT = ROOT / "data/tmp/writer_lossless_20261123/holdout_z_np500.parquet"
DEFAULT_GUARD_ROWS = ROOT / "data/tmp/c3_search_20261124/inputs/guard_rows.npy"
DEFAULT_GUARD_KEYS = ROOT / "data/tmp/c3_search_20261124/inputs/guard_keys.parquet"
DEFAULT_C3_PANELS = ROOT / "data/tmp/c3_search_20261124/inputs/panels.json"
DEFAULT_OUT = ROOT / "data/tmp/writer_analog_20261124/wpack2_p128_guarded"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--holdout", type=Path, default=DEFAULT_HOLDOUT)
    ap.add_argument("--guard-rows", type=Path, default=DEFAULT_GUARD_ROWS)
    ap.add_argument("--guard-keys", type=Path, default=DEFAULT_GUARD_KEYS)
    ap.add_argument("--c3-panels", type=Path, default=DEFAULT_C3_PANELS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    out = args.out
    if out.exists():
        # Clean stale files/symlinks before writing a fresh signed view
        sel_dir = out / "selection"
        if sel_dir.exists():
            for p in sel_dir.iterdir():
                if p.is_symlink() or p.is_file():
                    p.unlink()
            sel_dir.rmdir()
        for p in out.iterdir():
            if p.is_symlink() or p.is_file():
                p.unlink()
    out.mkdir(parents=True, exist_ok=True)

    # Symlink all immutable tensors/files from src
    overlay_names = {"s_role.npy", "prior_held.npy", "molecules.parquet", "queries.parquet", "fit_guard.json"}
    for p in args.src.iterdir():
        if p.is_file() and p.name not in overlay_names:
            (out / p.name).symlink_to(p.resolve())

    # Load source pack & guards
    h = Holdout.read(args.holdout)
    guard_rows = np.load(args.guard_rows)
    gk_df = pl.read_parquet(args.guard_keys)
    g_keys = key_ids(gk_df["mkey"].drop_nulls().unique())
    components, blocked_roots, copy_info = copy_guard(ROOT / "data", args.c3_panels)

    mols_df = pl.read_parquet(args.src / "molecules.parquet")
    mol_keys = key_ids(mols_df["key"])
    sp_df = pl.read_parquet(args.src / "spectra.parquet")
    spec_ids = sp_df["spec_id"].to_numpy()
    if spec_ids.min() < 0 or spec_ids.max() >= len(components):
        raise ValueError("wpack spec_id ordinal outside copy_guard components range")
    s_mol = np.load(args.src / "s_mol.npy")
    s_role = np.array(np.load(args.src / "s_role.npy"), copy=True)

    # 1. Structure-level holdout (holdout.structures U guard_keys)
    held_struct = np.isin(mol_keys, h.structures) | np.isin(mol_keys, g_keys)

    # 2. Scan-level embargo: union of guard_rows AND full V3 registered_copy_components closure!
    orig_train_mask = (s_role & ROLE_TRAIN) > 0
    guard_rows_mask = np.isin(spec_ids, guard_rows)
    copy_closed_mask = np.isin(components[spec_ids], blocked_roots)
    guarded_scan_mask = guard_rows_mask | copy_closed_mask

    guarded_train_scans = orig_train_mask & (~held_struct[s_mol]) & guarded_scan_mask
    extra_copy_closed_scans = orig_train_mask & (~held_struct[s_mol]) & (~guard_rows_mask) & copy_closed_mask
    embargo_owners = np.unique(s_mol[guarded_train_scans])
    embargo_owner_keys = np.unique(mol_keys[embargo_owners])
    held_owner = held_struct.copy()
    held_owner[embargo_owners] = True

    # Clear ROLE_TRAIN on every scan belonging to held_owner OR directly in guarded_scan_mask
    clear_mask = held_owner[s_mol] | guarded_scan_mask
    s_role[clear_mask] &= np.uint8(~ROLE_TRAIN & 0xFF)

    # Recompute molecules.train strictly from surviving ROLE_TRAIN scans & original train flag
    surv_train_mols = np.zeros(len(mols_df), dtype=bool)
    surv_train_mols[s_mol[(s_role & ROLE_TRAIN) > 0]] = True
    assert not (surv_train_mols & held_owner).any(), "blocked owner survived in molecules.train!"
    new_train = mols_df["train"].to_numpy() & surv_train_mols
    mols_out = mols_df.with_columns(train=pl.Series(new_train))

    # 3. Prior & synth holdout (union of holdout.prior, holdout.synth, guard_keys, and embargo_owner_keys!)
    prior_key = np.load(args.src / "prior_key.npy", mmap_mode="r")
    prior_held = (
        np.isin(prior_key, h.prior)
        | np.isin(prior_key, h.synth)
        | np.isin(prior_key, g_keys)
        | np.isin(prior_key, embargo_owner_keys)
    )

    # 4. S1 queries & selection/ candidate table (drop held_owner S1 queries AND any guarded candidate rows!)
    queries_df = pl.read_parquet(args.src / "queries.parquet")
    held_idx = np.flatnonzero(held_owner).tolist()
    queries_s1 = queries_df.filter((pl.col("set") == "s1") & ~pl.col("mol").is_in(held_idx))
    cands_s1 = ROOT / "data/aligned/cands_s1"
    sel_dir = out / "selection"
    sel_dir.mkdir(exist_ok=True)
    for name in ("cands.parquet", "c_sp.npy", "sp_off.npy", "sp_tok.npy", "vocab.json", "build.json"):
        (sel_dir / name).symlink_to((cands_s1 / name).resolve())
    s1_tbl = pl.read_parquet(cands_s1 / "table.parquet")
    s1_qids = queries_s1["qid"].cast(s1_tbl.schema["qid"])
    forbidden_cand_keys = np.union1d(np.union1d(np.union1d(h.structures, h.prior), g_keys), embargo_owner_keys)
    tbl_keep = s1_tbl.filter(
        pl.col("qid").is_in(s1_qids.implode())
        & ~pl.Series(np.isin(key_ids(s1_tbl["ik14"]), forbidden_cand_keys))
    )
    good_qids = (
        tbl_keep.group_by("qid")
        .agg(truths=pl.col("is_true").sum(), cands=pl.len())
        .filter((pl.col("truths") == 1) & (pl.col("cands") >= 2))["qid"]
    )
    tbl_out = tbl_keep.filter(pl.col("qid").is_in(good_qids.implode()))
    sel_table = sel_dir / "table.parquet"
    tbl_out.write_parquet(sel_table)
    queries_out = queries_df.filter(
        (pl.col("set") != "s1") | pl.col("qid").cast(s1_tbl.schema["qid"]).is_in(good_qids.implode())
    )

    # Write overlay files
    np.save(out / "s_role.npy", s_role)
    np.save(out / "prior_held.npy", prior_held)
    mols_out.write_parquet(out / "molecules.parquet")
    queries_out.write_parquet(out / "queries.parquet")

    # Compute cohort digest over all guard inputs including V3 copy closure proof
    h_dig = receipt.file_digest(args.holdout)
    gr_dig = receipt.file_digest(args.guard_rows)
    gk_dig = receipt.file_digest(args.guard_keys)
    v3_sha = copy_info["v3_proof"]["sha256"]
    cohort_sha = hashlib.sha256(
        f"{h_dig['sha256']}:{gr_dig['sha256']}:{gk_dig['sha256']}:{v3_sha}".encode()
    ).hexdigest()

    overlays = {
        name: receipt.file_digest(out / name)
        for name in ("s_role.npy", "prior_held.npy", "molecules.parquet", "queries.parquet")
    }
    guard = {
        "format": 1,
        "cohort_sha256": cohort_sha,
        "selection": receipt.file_digest(sel_table)["sha256"],
        "inputs": {
            "holdout": {"path": str(args.holdout), **h_dig},
            "guard_rows": {"path": str(args.guard_rows), **gr_dig},
            "guard_keys": {"path": str(args.guard_keys), **gk_dig},
            "v3_copy_closure": copy_info,
        },
        "counts": {
            "held_struct_mols": int(held_struct.sum()),
            "guarded_train_scans_purged": int(guarded_train_scans.sum()),
            "v3_copy_closed_extra_train_scans": int(extra_copy_closed_scans.sum()),
            "embargo_scan_owners_purged": int(len(embargo_owners)),
            "surviving_train_scans": int(((s_role & ROLE_TRAIN) > 0).sum()),
            "surviving_train_mols": int(new_train.sum()),
            "prior_held_rows": int(prior_held.sum()),
            "s1_queries_dropped": int(queries_df.height - queries_out.height),
            "s1_selection_queries": int(good_qids.len()),
            "s1_selection_rows": int(tbl_out.height),
        },
        "overlays": overlays,
    }
    receipt.write(out / "fit_guard.json", guard)

    # Hard self-verification via WriterPack loader & copy_guard closure!
    vp = WriterPack(out)
    vp.train_spectra()
    surv_spec_ids = spec_ids[vp.train_rows]
    assert not np.isin(surv_spec_ids, guard_rows).any(), "LEAK: guard_rows survived in WriterPack.train_rows!"
    assert not np.isin(components[surv_spec_ids], blocked_roots).any(), "LEAK: copy_guard root survived in WriterPack.train_rows!"
    flagged_ids = np.array([1177898, 1867068, 981324, 1574339, 1574341, 1574345, 1858784], dtype=np.int64)
    assert not np.isin(flagged_ids, surv_spec_ids).any(), "LEAK: flagged copy-graph scan survived in WriterPack.train_rows!"
    assert not np.isin(mol_keys[vp.s_mol[vp.train_rows]], g_keys).any(), "LEAK: guard_keys survived in WriterPack.train_rows!"
    assert not np.isin(prior_key[~vp.prior_held], g_keys).any(), "LEAK: guard_keys survived in WriterPack.prior_held!"
    assert not np.isin(prior_key[~vp.prior_held], embargo_owner_keys).any(), "LEAK: embargo owner key survived in prior_held!"
    assert not np.isin(prior_key[~vp.synth_held], g_keys).any(), "LEAK: guard_keys survived in WriterPack.synth_held!"
    print(json.dumps({"out": str(out), "cohort_sha256": cohort_sha, **guard["counts"]}, indent=1), flush=True)


if __name__ == "__main__":
    main()
