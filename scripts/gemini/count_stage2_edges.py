"""Incrementally count exact kinetic edges for `lists_s2.parquet` (extending `data/e2s/kmine2/edges_m2.npz`).

Counts ONLY the `(mol, spec)` pairs present in `lists_s2` (+ group members) that are missing from `edges_m2.npz`,
using `casmi.e2s.ktrain.count_universe` + `casmi.omni.train.isotope_counter`, then merges into `edges_s2.npz`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.data.held_panels import exclusion
from casmi.e2s import ktrain
from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.e2s.ktrain import Groups, KConfig, keys_of
from casmi.omni import data as odata
from casmi.omni.train import isotope_counter

ROOT = Path(__file__).resolve().parents[2]
KMINE2 = ROOT / "data/e2s/kmine2"
SEL = ROOT / "data/e2s/ksel"
STAGE2 = ROOT / "data/tmp/gemini_20261124/stage2"


def main() -> None:
    t0 = time.perf_counter()
    log = lambda m: print(f"[{time.perf_counter() - t0:6.1f}s] {m}", flush=True)  # noqa: E731

    lists_path = STAGE2 / "lists_s2.parquet"
    if not lists_path.exists():
        raise FileNotFoundError(f"Run build_stage2_lists.py first: missing {lists_path}")

    log("Loading kmine2 groups (series-guard-v2) & lists_s2...")
    exc = exclusion(("series-guard-v2",))
    g = Groups.load(ktrain.held_groups(SEL, KMINE2), KMINE2, exclude=exc)
    df = pl.read_parquet(lists_path)
    n_g = len(g.g_off) - 1

    # Enumerate all (cand_row, spec) pairs for every k>=2 group: every member's spectra x (group truths U lists_s2 rows)
    # Build group -> list rows (members + lists_s2)
    valid_mem = np.flatnonzero(g.trains)
    m_grp = g.group[valid_mem]
    grp_cnt = np.bincount(m_grp, minlength=n_g)
    ok_grp = np.flatnonzero(grp_cnt >= 2)
    ok_mask = np.zeros(n_g, dtype=bool)
    ok_mask[ok_grp] = True

    # Member spectra per group
    mem_ok = valid_mem[ok_mask[m_grp]]
    mem_g = g.group[mem_ok]
    mem_s_cnt = np.diff(g.spec_off)[mem_ok]
    all_specs = np.concatenate([g.spec[g.spec_off[m] : g.spec_off[m + 1]] for m in mem_ok])
    all_spec_g = np.repeat(mem_g, mem_s_cnt)

    # Group -> unique specs
    spec_df = pl.DataFrame({"group": all_spec_g.astype(np.int32), "spec": all_specs.astype(np.int32)}).unique()
    # Group -> candidate rows (members + lists_s2)
    mem_rows_df = pl.DataFrame({"group": mem_g.astype(np.int32), "row": g.row[mem_ok].astype(np.int32)})
    list_rows_df = df.filter(pl.col("group").is_in(ok_grp.tolist())).select(
        pl.col("group").cast(pl.Int32), pl.col("row").cast(pl.Int32)
    )
    cand_df = pl.concat([mem_rows_df, list_rows_df]).unique()

    # Cross-join per group on CPU to enumerate exact needed (row, spec) keys
    pairs = cand_df.join(spec_df, on="group", how="inner")
    needed_keys = np.unique(keys_of(pairs["row"].to_numpy(), pairs["spec"].to_numpy()))
    log(f"Stage 2 universe: {len(needed_keys):,} unique (row, spec) pairs")

    base_z = np.load(KMINE2 / "edges_m2.npz")
    base_keys = base_z["keys"]
    base_edges = base_z["edges"]
    base_widest = int(base_z["widest"])
    base_hits = int(base_z["hits"])

    missing_keys = np.setdiff1d(needed_keys, base_keys, assume_unique=True)
    log(f"Already in edges_m2: {len(needed_keys) - len(missing_keys):,}; missing to count on GPU: {len(missing_keys):,}")

    out_path = STAGE2 / "edges_s2.npz"
    if len(missing_keys) == 0:
        np.savez(out_path, keys=base_keys, edges=base_edges, widest=np.int64(base_widest), hits=np.int64(base_hits))
        log("Zero missing keys; copied base.")
        return

    store = PackedStore(KMINE2 / "packed")
    spectra = PackedSpectra(KMINE2 / "spectra")
    cfg = KConfig(workers=2, count_pairs=1_500_000)
    tmp_new = STAGE2 / "_edges_s2_new.npz"
    device = torch.device("cuda")
    info = ktrain.count_universe(
        store, spectra, missing_keys, cfg, tmp_new, log, rows=isotope_counter(device)
    )
    new_z = np.load(tmp_new)
    new_keys, new_edges = new_z["keys"], new_z["edges"]
    widest = max(base_widest, int(new_z["widest"]))
    hits = max(base_hits, int(new_z["hits"]))

    # Merge sorted arrays (disjoint by construction via setdiff1d)
    all_keys = np.concatenate([base_keys, new_keys])
    all_edges = np.concatenate([base_edges, new_edges])
    order = np.argsort(all_keys, kind="mergesort")
    all_keys = all_keys[order]
    all_edges = all_edges[order]
    np.savez(out_path, keys=all_keys, edges=all_edges, widest=np.int64(widest), hits=np.int64(hits))
    tmp_new.unlink(missing_ok=True)

    meta = {
        "base": str(KMINE2 / "edges_m2.npz"),
        "base_counted": int(len(base_keys)),
        "missing_counted": int(len(missing_keys)),
        "total_counted": int(len(all_keys)),
        "widest": widest,
        "hits": hits,
        "count": info,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    (STAGE2 / "edges_s2.json").write_text(json.dumps(meta, indent=2) + "\n")
    log(f"Wrote {out_path} ({len(all_keys):,} total keys, widest={widest}) in {meta['wall_s']}s")


if __name__ == "__main__":
    main()
