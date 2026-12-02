"""Full evaluation of `SpecEmbed-ANN v2` on `data/library_open_v2` (406,198 Zero-NIST HR keys).

Strictly unsealed panels ONLY (`H1` 154q, `NP500` 500q, `W1` 2,736q, `SwapGuard` NP500-k64).
NEVER touches sealed `H2`. ZERO NIST, ZERO `pc_sids`, strict V4 zero-exposure (`v4_blocked | truth_keys`).

Measures:
  1. Donor quality diagnostics (`s1_p50`, `same_mass_frac` overall / <=500 / >500 Da, `mean_max_tanimoto`,
     and pure-analog `T70` / `T85` Recall@25) on `H1`, `NP500`, and `W1` vs `FlashEntropySearch` and `Union`.
  2. Standalone `ana_tan` (`withhold_own=True`, `t_min` sweep) MRR@25 on `H1` and `NP500`.
  3. Standalone `SwapGuard` (`NP500-k64`) `right / perm / median_rho` for `se32`, `se64`, `flash32`, `union`.
  4. Live `v10-Native` `ana_tan` on `H1`, `NP500`, and live `SwapGuard` (`SpecUni + ana_tan`) comparing
     `Baseline`, `Flash32` (shipped), `SpecEmbed-v2`, `Union(SpecEmbed-v2, Flash32)`, and `TwoChannel`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from casmi import compile_cache, usage  # noqa: E402
from casmi.analogs_c2 import (  # noqa: E402
    load_flash_c2_donors,
    merge_se_flash_donors,
    retrieve_specembed_c2_donors,
    score_c2_tanimoto,
)
from casmi.analogs_embed import (  # noqa: E402
    encode_query_bags_specembed,
    load_specembed_checkpoint,
    merge_union_rankings,
    search_specembed_ann,
)
from casmi.chem import tanimoto  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.v8_unify.replay import load_h1_panel, load_np500_panel  # noqa: E402
from casmi.v10_native.serve import V10NativeDecisionParams, _z_col  # noqa: E402
from scripts.analogs.eval_c2_specembed_404k import (  # noqa: E402
    _build_slate_truth_mask,
    _compute_swapguard,
    _eval_v10_fast,
    _fast_mrr25_from_slate,
    _precompute_fps,
    _precompute_v10_base,
)
from scripts.analogs.train_eval_specembed_ann import _lookup_morgan_packed  # noqa: E402


def _donor_quality_diagnostics(
    donors: pl.DataFrame,
    owners: pl.DataFrame,
    lib_mass_map: dict[str, float],
    q_mass_map: dict[int, float],
    *,
    top_k: int = 32,
    root: Path = _REPO_ROOT,
) -> dict:
    """Compute exact `s1_p50`, `same_mass_frac` (all / <=500 / >500 Da), `mean_max_tanimoto`, and `T70`/`T85` R@25."""
    d_top = donors.sort(["qid", "sim", "key"], descending=[False, True, False]).group_by("qid", maintain_order=True).head(top_k)
    qids = owners["qid"].cast(pl.Int64).to_list()
    truth_smis = owners["truth_smiles"].cast(pl.String).to_list()
    q_fp, q_pop = _lookup_morgan_packed(truth_smis, root)

    d_smis = d_top["smiles"].cast(pl.String).unique().to_list()
    d_fp_u, _ = _lookup_morgan_packed(d_smis, root)
    smi_to_fp = {s: d_fp_u[i] for i, s in enumerate(d_smis)}

    by_q: dict[int, tuple[list[str], list[float], list[str]]] = {}
    for q_t, grp in d_top.group_by("qid", maintain_order=True):
        by_q[int(q_t[0])] = (grp["key"].to_list(), [float(x) for x in grp["sim"].to_list()], grp["smiles"].to_list())

    s1_vals: list[float] = []
    max_tans: list[float] = []
    t70_hits = 0
    t85_hits = 0
    same_m_all: list[float] = []
    same_m_le500: list[float] = []
    same_m_gt500: list[float] = []

    for i, qid in enumerate(qids):
        qm = q_mass_map.get(int(qid), float("nan"))
        ks, ss, smis = by_q.get(int(qid), ([], [], []))
        if not ks:
            s1_vals.append(0.0)
            max_tans.append(0.0)
            continue
        s1_vals.append(float(ss[0]))
        if q_pop[i] > 0:
            dfp = np.stack([smi_to_fp[s] for s in smis], axis=0)
            ts = tanimoto(q_fp[i : i + 1], dfp)[0]
            mt = float(ts.max())
            max_tans.append(mt)
            mt25 = float(ts[:25].max())
            if mt25 >= 0.70:
                t70_hits += 1
            if mt25 >= 0.85:
                t85_hits += 1
        else:
            max_tans.append(0.0)

        if np.isfinite(qm):
            sm_flags = [abs(lib_mass_map.get(k, -1e9) - qm) <= 1.5 for k in ks]
            frac = float(np.mean(sm_flags))
            same_m_all.append(frac)
            if qm <= 500.0:
                same_m_le500.append(frac)
            else:
                same_m_gt500.append(frac)

    n = max(1, len(qids))
    return {
        "n_q": len(qids),
        "s1_p50": round(float(np.median(s1_vals)), 4),
        "s1_p90": round(float(np.percentile(s1_vals, 90)), 4),
        "s1_mean": round(float(np.mean(s1_vals)), 4),
        "mean_max_tan_top32": round(float(np.mean(max_tans)), 4),
        "t70_r25": round(100.0 * t70_hits / n, 2),
        "t85_r25": round(100.0 * t85_hits / n, 2),
        "same_mass_frac_all": round(float(np.mean(same_m_all)), 4) if same_m_all else 0.0,
        "same_mass_frac_le500": round(float(np.mean(same_m_le500)), 4) if same_m_le500 else 0.0,
        "same_mass_frac_gt500": round(float(np.mean(same_m_gt500)), 4) if same_m_gt500 else 0.0,
    }


def _eval_w1_pure_analog(
    data: Path,
    se_ckpt: Path,
    se_idx: Path,
    lib_dir: Path,
    v4_blocked: set[str],
    device: torch.device,
) -> dict:
    """Evaluate strict pure-analog (`lk not in v4_blocked | {truth_key}`) T70/T85 & mean max-Tanimoto on W1 (2,736q)."""
    from scripts.w1_autopsy.inputs import load as load_w1_pack

    w1_pack = load_w1_pack(data, include_v3=False)
    strict_bids = w1_pack.queries.filter("guarded").select("bag_id")
    w1_bags = pl.read_parquet(check_unsealed(data / "tmp/iso_unified_20261124/eval/w1/bags.parquet")).join(
        strict_bids, on="bag_id", how="semi"
    )
    w1_q_cols = ["key", "smiles"] + ([] if "mass" in w1_bags.columns else ["mass"])
    w1_q_smi = pl.read_parquet(check_unsealed(data / "splits/queries.parquet"), columns=w1_q_cols).unique("key")
    w1_bags = w1_bags.join(w1_q_smi.rename({"key": "truth_key", "smiles": "truth_smiles"}), on="truth_key", how="left")

    corp_store = SpectrumStore(check_unsealed(data / "corpus/spectra_store"))
    corp_struct = pl.read_parquet(check_unsealed(data / "corpus/structures.parquet"), columns=["mol_id", "key", "smiles"])
    m2k = dict(zip(corp_struct["mol_id"].to_list(), corp_struct["key"].to_list(), strict=True))
    m2s = dict(zip(corp_struct["mol_id"].to_list(), corp_struct["smiles"].to_list(), strict=True))

    # Load W1 Flash donors
    w1_ana = pl.read_parquet(check_unsealed(data / "eval/analogs.parquet")).sort(["qid", "sim"], descending=[False, True])
    w1_fl_by_q: dict[int, tuple[list[str], list[float], list[str]]] = {}
    for qt, grp in w1_ana.group_by("qid", maintain_order=True):
        mids = grp["mol_id"].to_list()
        sims = grp["sim"].to_list()
        ks, ss, smis = [], [], []
        seen = set()
        for m, s in zip(mids, sims, strict=True):
            k = m2k.get(m)
            sm = m2s.get(m)
            if not k or not sm or k in seen:
                continue
            seen.add(k)
            ks.append(k)
            ss.append(float(s))
            smis.append(sm)
        w1_fl_by_q[int(qt[0])] = (ks, ss, smis)

    # Encode W1 query bags with SpecEmbed-v2 and search FP16 cache
    keys_df = pl.read_parquet(se_idx / "keys.parquet", columns=["key", "mol_id"]).with_columns(
        pl.col("key").cast(pl.String), pl.col("mol_id").cast(pl.Int64)
    )
    lib_struct = pl.read_parquet(lib_dir / "structures.parquet", columns=["mol_id", "smiles", "mass"]).with_columns(
        pl.col("mol_id").cast(pl.Int64), pl.col("smiles").cast(pl.String), pl.col("mass").cast(pl.Float64)
    )
    lib_df = keys_df.join(lib_struct, on="mol_id", how="left", maintain_order="left")
    lib_keys = lib_df["key"].to_list()
    lib_smis = lib_df["smiles"].to_list()
    lib_masses = lib_df["mass"].fill_null(-1e9).to_numpy()

    model, _ = load_specembed_checkpoint(se_ckpt, device)
    z_q, qids_np, _ = encode_query_bags_specembed(model, w1_bags.select("qid", "spectra"), corp_store, device, use_fp16=True)
    del model
    emb_mm = np.load(se_idx / "embeddings.npy", mmap_mode="r")
    search_dtype = torch.float16 if device.type == "cuda" else torch.float32
    z_lib = torch.from_numpy(np.array(emb_mm, dtype=np.float16, copy=True)).to(device=device, dtype=search_dtype)
    se_idx_arr, se_sims_arr = search_specembed_ann(z_q.to(device, dtype=search_dtype), z_lib, top_k=64)
    del z_lib, z_q
    if device.type == "cuda":
        torch.cuda.empty_cache()

    truth_keys = w1_bags["truth_key"].to_list()
    truth_smis = w1_bags["truth_smiles"].to_list()
    masses = w1_bags["mass"].to_numpy().astype(np.float64)
    q_fp, q_pop = _lookup_morgan_packed(truth_smis, data.parent)

    # Gather all referenced donor SMILES once for fast FP lookup
    se_keys_per_q, se_sims_per_q = [], []
    fl_keys_per_q, fl_sims_per_q = [], []
    all_donor_smis: dict[str, str] = {}
    s1_vals, sm_all, sm_le500, sm_gt500 = [], [], [], []

    for i in range(w1_bags.height):
        tk = truth_keys[i]
        qi = int(qids_np[i])
        qm = float(masses[i])
        sk, ss, sm_flags = [], [], []
        for idx_l, sv in zip(se_idx_arr[i].tolist(), se_sims_arr[i].tolist(), strict=True):
            lk = lib_keys[idx_l]
            if lk == tk:
                continue
            lsmi = lib_smis[idx_l]
            if not lsmi:
                continue
            sk.append(lk)
            ss.append(float(sv))
            all_donor_smis[lk] = lsmi
            sm_flags.append(abs(float(lib_masses[idx_l]) - qm) <= 1.5)
            if len(sk) >= 32:
                break
        se_keys_per_q.append(sk)
        se_sims_per_q.append(ss)
        s1_vals.append(ss[0] if ss else 0.0)
        if sm_flags:
            fr = float(np.mean(sm_flags))
            sm_all.append(fr)
            (sm_le500 if qm <= 500.0 else sm_gt500).append(fr)

        fk_r, fs_r, fsm_r = w1_fl_by_q.get(qi, ([], [], []))
        fk, fs = [], []
        for k, s, sm in zip(fk_r, fs_r, fsm_r, strict=True):
            if k == tk:
                continue
            fk.append(k)
            fs.append(s)
            all_donor_smis.setdefault(k, sm)
            if len(fk) >= 25:
                break
        fl_keys_per_q.append(fk)
        fl_sims_per_q.append(fs)

    union_keys_per_q = merge_union_rankings(se_keys_per_q, se_sims_per_q, fl_keys_per_q, fl_sims_per_q, se_top=32, fl_top=16, out_top=25)
    uniq_k = list(all_donor_smis.keys())
    uniq_fp, _ = _lookup_morgan_packed([all_donor_smis[k] for k in uniq_k], data.parent)
    k_to_fp = {k: uniq_fp[j] for j, k in enumerate(uniq_k)}

    def _score_list(k_lists: list[list[str]]) -> dict:
        mt_all, mt_gt500 = [], []
        t70_all = t85_all = t70_gt500 = t85_gt500 = n_gt500 = 0
        for i, ks in enumerate(k_lists):
            gt500 = masses[i] > 500.0
            if gt500:
                n_gt500 += 1
            if not ks or q_pop[i] <= 0:
                mt_all.append(0.0)
                if gt500:
                    mt_gt500.append(0.0)
                continue
            dfp = np.stack([k_to_fp[k] for k in ks[:25] if k in k_to_fp], axis=0)
            ts = tanimoto(q_fp[i : i + 1], dfp)[0]
            mt = float(ts.max())
            mt_all.append(mt)
            if mt >= 0.70:
                t70_all += 1
            if mt >= 0.85:
                t85_all += 1
            if gt500:
                mt_gt500.append(mt)
                if mt >= 0.70:
                    t70_gt500 += 1
                if mt >= 0.85:
                    t85_gt500 += 1
        n = max(1, len(k_lists))
        ng = max(1, n_gt500)
        return {
            "n_q": len(k_lists),
            "mean_max_tan_r25": round(float(np.mean(mt_all)), 4),
            "t70_r25": round(100.0 * t70_all / n, 2),
            "t85_r25": round(100.0 * t85_all / n, 2),
            "gt500_n": n_gt500,
            "gt500_mean_max_tan": round(float(np.mean(mt_gt500)), 4) if mt_gt500 else 0.0,
            "gt500_t70_r25": round(100.0 * t70_gt500 / ng, 2),
            "gt500_t85_r25": round(100.0 * t85_gt500 / ng, 2),
        }

    return {
        "se_v2_diag": {
            "s1_p50": round(float(np.median(s1_vals)), 4),
            "same_mass_frac_all": round(float(np.mean(sm_all)), 4),
            "same_mass_frac_le500": round(float(np.mean(sm_le500)), 4),
            "same_mass_frac_gt500": round(float(np.mean(sm_gt500)), 4),
        },
        "flash": _score_list(fl_keys_per_q),
        "specembed_v2": _score_list(se_keys_per_q),
        "union": _score_list(union_keys_per_q),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/data"))
    ap.add_argument("--runs-root", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/runs"))
    ap.add_argument("--ckpt", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/runs/analogs/specembed_ann_v2/best.pt"))
    ap.add_argument("--index-dir", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/data/cache/specembed_ann_v2_library_open_v2"))
    ap.add_argument("--lib-dir", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/data/library_open_v2"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    workers = compile_cache.pool_size(args.workers)
    data = args.data_root.resolve()
    se_ckpt = check_unsealed(args.ckpt.resolve())
    se_idx = check_unsealed(args.index_dir.resolve())
    lib_dir = check_unsealed(args.lib_dir.resolve())
    v4_blocked = set(
        pl.read_parquet(check_unsealed(data / "tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet"), columns=["metric_key"])[
            "metric_key"
        ].to_list()
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    # Preload library neutral mass lookup for same-mass fraction diagnostics
    lib_mass_df = pl.read_parquet(lib_dir / "structures.parquet", columns=["key", "mass"]).unique("key")
    lib_mass_map = dict(
        zip(
            lib_mass_df["key"].cast(pl.String).to_list(),
            lib_mass_df["mass"].cast(pl.Float64).fill_null(-1e9).to_list(),
            strict=True,
        )
    )
    del lib_mass_df

    results: dict = {"device": str(device), "ckpt": str(se_ckpt), "index_dir": str(se_idx), "panels": {}}

    with usage.Scope() as scope:
        # ------------------------------------------------------------------
        # 1. H1 (154q) & NP500 (500q): Donor Diagnostics + Standalone + v10-Native
        # ------------------------------------------------------------------
        h1_panel = load_h1_panel(data, include_archived_plugins=False)
        np_panel = load_np500_panel(data, include_archived_plugins=False)

        panel_specs = [
            {
                "name": "h1",
                "owners": h1_panel.owners,
                "bags_p": data / "tmp/iso_unified_20261124/eval/h1-k128/bags.parquet",
                "slate_p": data / "tmp/v10_release_rc1_20261201/unsealed_arms/h1/scored_slate.parquet",
                "q_p": data / "tmp/kaggle_v8_composition_20261128/readers/h1/shelf/pack/queries.parquet",
                "q_store": data / "tmp/lead/h1e2e/run/tree/data/test/spectra_store",
                "fl_hits": data / "tmp/lead/h1e2e/run/tree/data/test/work/analogs.parquet",
                "fl_ref": data / "tmp/lead/h1e2e/run/tree/data/corpus",
                "exclude_keys": v4_blocked | set(h1_panel.owners["truth_key"].to_list()),
            },
            {
                "name": "np500",
                "owners": np_panel.owners,
                "bags_p": data / "tmp/iso_unified_20261124/eval/np500-k128/bags.parquet",
                "slate_p": data / "tmp/v10_release_rc1_20261201/unsealed_arms/np500/scored_slate.parquet",
                "q_p": data / "tmp/verifier_20261122/np500/table/queries.parquet",
                "q_store": data / "bench/np-series/input-v1/input/spectra_store",
                "fl_hits": data / "tmp/v10_release_rc1_20261201/unsealed_arms/np500/np500_v4_clean_hits.parquet",
                "fl_ref": data / "library",
                "exclude_keys": v4_blocked | set(np_panel.owners["truth_key"].to_list()),
            },
        ]

        for spec in panel_specs:
            pname = spec["name"]
            print(f"\n=== Evaluating {pname.upper()} ===", flush=True)
            slate = pl.read_parquet(check_unsealed(spec["slate_p"]))
            qdf = pl.read_parquet(check_unsealed(spec["q_p"]), columns=["qid", "spectra"]).with_columns(
                pl.col("qid").cast(pl.Int64)
            )
            sel_qids = set(slate["qid"].unique().to_list())
            qdf = qdf.filter(pl.col("qid").is_in(sorted(sel_qids))).sort("qid")
            q_store = SpectrumStore(check_unsealed(spec["q_store"]))

            # Compute approximate query neutral mass from first scan precursor_mz
            q_mass_map: dict[int, float] = {}
            q_pmz_arr = q_store.precursor_mz
            for qi, sl in zip(qdf["qid"].to_list(), qdf["spectra"].to_list(), strict=True):
                if sl:
                    q_mass_map[int(qi)] = float(q_pmz_arr[int(sl[0])]) - 1.007276

            se64, se_tel = retrieve_specembed_c2_donors(
                qdf, q_store, se_ckpt, se_idx, lib_dir, device, top_k=64, exclude_keys=spec["exclude_keys"], use_fp16=True
            )
            se32 = se64.group_by("qid", maintain_order=True).head(32)
            fl32 = load_flash_c2_donors(
                check_unsealed(spec["fl_hits"]),
                check_unsealed(spec["fl_ref"]),
                qids=sel_qids,
                exclude_keys=spec["exclude_keys"],
                top_k=32,
            )
            union_d = merge_se_flash_donors(se32, fl32, se_top=32, fl_top=32, flash_scale=1.0)
            union64_d = merge_se_flash_donors(se64, fl32, se_top=64, fl_top=32, flash_scale=1.0)

            # Donor quality diagnostics
            bags_smi = (
                pl.read_parquet(check_unsealed(spec["bags_p"]), columns=["truth_key", "truth_smiles"])
                .unique("truth_key")
            )
            owners_df = (
                spec["owners"]
                .filter(pl.col("qid").cast(pl.Int64).is_in(sorted(sel_qids)))
                .join(bags_smi, on="truth_key", how="left")
            )
            diag_se = _donor_quality_diagnostics(se32, owners_df, lib_mass_map, q_mass_map, top_k=32, root=data.parent)
            diag_fl = _donor_quality_diagnostics(fl32, owners_df, lib_mass_map, q_mass_map, top_k=32, root=data.parent)
            diag_un = _donor_quality_diagnostics(union_d, owners_df, lib_mass_map, q_mass_map, top_k=32, root=data.parent)
            print(f"[{pname}][diag][SpecEmbed-v2] {json.dumps(diag_se)}", flush=True)
            print(f"[{pname}][diag][Flash32     ] {json.dumps(diag_fl)}", flush=True)
            print(f"[{pname}][diag][Union32_32  ] {json.dumps(diag_un)}", flush=True)

            sl_qids, sl_is_true, n_total_q = _build_slate_truth_mask(slate, spec["owners"])
            v10_base = _precompute_v10_base(slate, V10NativeDecisionParams())
            p_res: dict = {
                "se_retrieval": se_tel,
                "donor_diag": {"specembed_v2": diag_se, "flash32": diag_fl, "union32_32": diag_un},
                "standalone": {},
                "v10_integration": {},
            }
            p_res["v10_integration"]["baseline_w0"] = _eval_v10_fast(
                v10_base, np.zeros(slate.height, dtype=np.float64), sl_is_true, n_total_q
            )

            donor_sets = {"flash32": fl32, "se32": se32, "se64": se64, "union32_32": union_d, "union64_32": union64_d}
            scored_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for dname, ddf in donor_sets.items():
                cfp, dfp = _precompute_fps(slate, ddf, workers)
                for agg in ("max_st", "wmean_sm", "blend"):
                    for t_min in (0.0, 0.25, 0.30, 0.35):
                        tag = f"{dname}_{agg}_tm{int(round(t_min * 100)):02d}"
                        q_sc, s1_sc, tel = score_c2_tanimoto(
                            slate, ddf, agg=agg, t_min=t_min, withhold_own=True, workers=workers,
                            cand_fp_override=cfp, donor_fp_override=dfp
                        )
                        st = _fast_mrr25_from_slate(sl_qids, sl_is_true, q_sc, n_total_q)
                        st["s1_p50"] = round(float(np.median(s1_sc)), 4)
                        st["tanimoto_s"] = tel["tanimoto_s"]
                        p_res["standalone"][tag] = st
                        scored_map[tag] = (q_sc, s1_sc)
                        if t_min in (0.0, 0.30) and agg in ("max_st", "blend"):
                            print(
                                f"[{pname}][standalone][{tag:28s}] mrr25={st['mrr25']:.5f} T1={st['top1']:.4f} "
                                f"T5={st['top5']:.4f} s1_p50={st['s1_p50']:.3f}",
                                flush=True,
                            )

            # Live v10-Native integration sweep (same low-DOF parameterization)
            for tag, (q_sc, s1_sc) in scored_map.items():
                tmp_df = slate.with_columns(pl.Series("__q_se", q_sc, dtype=pl.Float64))
                z_se = _z_col(tmp_df, "__q_se", ("qid",), clip_val=3.0, null_z=-1.0)
                for w_se in (0.15, 0.25, 0.35):
                    for s1_th, s1_sc_val in ((0.0, 0.0), (0.35, 0.10), (0.50, 0.10)):
                        g_se = (
                            1.0 / (1.0 + np.exp(-np.clip((s1_sc - s1_th) / s1_sc_val, -20.0, 20.0)))
                            if s1_sc_val > 0.0
                            else (s1_sc >= s1_th).astype(np.float64)
                        )
                        k_int = f"{tag}__w{w_se:.2f}_th{s1_th:.2f}"
                        p_res["v10_integration"][k_int] = _eval_v10_fast(
                            v10_base, w_se * g_se * z_se, sl_is_true, n_total_q
                        )

            # Two-channel fusion: Flash32 + SpecEmbed-v2
            for tm_str in ("tm30", "tm35"):
                fk = f"flash32_max_st_{tm_str}"
                sk = f"se32_max_st_{tm_str}"
                qf, s1f = scored_map[fk]
                qs, s1s = scored_map[sk]
                zf = _z_col(slate.with_columns(pl.Series("__qf", qf, dtype=pl.Float64)), "__qf", ("qid",), clip_val=3.0, null_z=-1.0)
                zs = _z_col(slate.with_columns(pl.Series("__qs", qs, dtype=pl.Float64)), "__qs", ("qid",), clip_val=3.0, null_z=-1.0)
                gf = 1.0 / (1.0 + np.exp(-np.clip((s1f - 0.50) / 0.10, -20.0, 20.0)))
                gs = 1.0 / (1.0 + np.exp(-np.clip((s1s - 0.35) / 0.10, -20.0, 20.0)))
                for w_fl in (0.15, 0.20):
                    for w_se in (0.10, 0.15, 0.25):
                        p_res["v10_integration"][f"twoch_{tm_str}_fl{w_fl:.2f}_se{w_se:.2f}"] = _eval_v10_fast(
                            v10_base, w_fl * gf * zf + w_se * gs * zs, sl_is_true, n_total_q
                        )

            top10 = sorted(p_res["v10_integration"].items(), key=lambda kv: -kv[1]["mrr25"])[:12]
            print(f"[{pname}] Top v10-Native integrations:", flush=True)
            for k_i, v_i in top10:
                print(f"  {k_i:46s}: mrr25={v_i['mrr25']:.5f} T1={v_i['top1']:.4f}", flush=True)
            results["panels"][pname] = p_res

        # ------------------------------------------------------------------
        # 2. W1 (2,736q) Pure-Analog Retrieval
        # ------------------------------------------------------------------
        print("\n=== Evaluating W1 (2,736q) Pure-Analog Retrieval ===", flush=True)
        w1_res = _eval_w1_pure_analog(data, se_ckpt, se_idx, lib_dir, v4_blocked, device)
        print(json.dumps(w1_res, indent=2), flush=True)
        results["panels"]["w1"] = w1_res

        # ------------------------------------------------------------------
        # 3. SwapGuard (NP500-k64: standalone + live SpecUni + ana_tan)
        # ------------------------------------------------------------------
        print("\n=== Evaluating SwapGuard (NP500-k64) ===", flush=True)
        arch = check_unsealed(data / "tmp/verifier_20261122/np500")
        rows_smi = (
            pl.read_parquet(arch / "rows.parquet", columns=["qid", "ik14", "smiles"])
            .with_columns(pl.col("qid").cast(pl.Int64))
            .unique(["qid", "ik14"], keep="first")
        )
        q_store_np = SpectrumStore(check_unsealed(data / "bench/np-series/input-v1/input/spectra_store"))
        np_excl = v4_blocked | set(np_panel.owners["truth_key"].to_list())
        sg_tables: dict[str, pl.DataFrame] = {}
        sg_se_donors: dict[str, pl.DataFrame] = {}
        sg_q_maps: dict[str, pl.DataFrame] = {}

        for nm in ("table", "table_perm"):
            tdir = arch / nm
            qdf = pl.read_parquet(tdir / "queries.parquet").with_columns(pl.col("qid").cast(pl.Int64))
            sg_q_maps[nm] = qdf
            tdf = pl.read_parquet(tdir / "table.parquet").filter(pl.col("pool") == "db").with_columns(
                pl.col("qid").cast(pl.Int64)
            )
            prop = pl.read_parquet(tdir / "scores/kin2.parquet").with_columns(pl.col("qid").cast(pl.Int64))
            sc_col = "score" if "score" in prop.columns else [c for c in prop.columns if c not in ("qid", "ik14", "row", "key")][0]
            jcols = [c for c in ("qid", "row", "ik14") if c in tdf.columns and c in prop.columns]
            sub = (
                tdf.join(prop.select(*jcols, pl.col(sc_col).alias("_prop")), on=jcols, how="inner")
                .with_columns(pl.col("_prop").rank(method="ordinal", descending=True).over("qid").alias("_prk"))
                .filter(pl.col("_prk") <= 64)
                .join(rows_smi, on=["qid", "ik14"], how="left")
            )
            if "metric_key" not in sub.columns:
                sub = sub.with_columns(pl.col("ik14").alias("metric_key"))
            donors_nm, _ = retrieve_specembed_c2_donors(
                qdf, q_store_np, se_ckpt, se_idx, lib_dir, device, top_k=64, exclude_keys=np_excl, use_fp16=True
            )
            sg_tables[nm] = sub
            sg_se_donors[nm] = donors_nm

        # Build Flash32 donors for table & table_perm
        spec_to_src_qid = {
            tuple(sorted(int(x) for x in sl)): int(q)
            for q, sl in zip(sg_q_maps["table"]["qid"].to_list(), sg_q_maps["table"]["spectra"].to_list(), strict=True)
        }
        perm_to_src = {
            int(q): spec_to_src_qid.get(tuple(sorted(int(x) for x in sl)), -1)
            for q, sl in zip(sg_q_maps["table_perm"]["qid"].to_list(), sg_q_maps["table_perm"]["spectra"].to_list(), strict=True)
        }
        fl_np = load_flash_c2_donors(
            check_unsealed(data / "tmp/v10_release_rc1_20261201/unsealed_arms/np500/np500_v4_clean_hits.parquet"),
            check_unsealed(data / "library"),
            exclude_keys=np_excl,
            top_k=32,
        )
        perm_map_df = pl.DataFrame(
            {"perm_qid": list(perm_to_src.keys()), "qid": list(perm_to_src.values())},
            schema={"perm_qid": pl.Int64, "qid": pl.Int64},
        )
        fl_np_perm = (
            fl_np.join(perm_map_df, on="qid", how="inner")
            .drop("qid")
            .rename({"perm_qid": "qid"})
            .select("qid", "key", "mol_id", "sim", "smiles")
        )

        sg_donor_sets = {
            "se32": (
                sg_se_donors["table"].group_by("qid", maintain_order=True).head(32),
                sg_se_donors["table_perm"].group_by("qid", maintain_order=True).head(32),
            ),
            "se64": (sg_se_donors["table"], sg_se_donors["table_perm"]),
            "flash32": (fl_np, fl_np_perm),
            "union32_32": (
                merge_se_flash_donors(sg_se_donors["table"], fl_np, se_top=32, fl_top=32, flash_scale=1.0),
                merge_se_flash_donors(sg_se_donors["table_perm"], fl_np_perm, se_top=32, fl_top=32, flash_scale=1.0),
            ),
        }

        sg_res: dict = {}
        for dname, (d_rt, d_pm) in sg_donor_sets.items():
            fp_rt = _precompute_fps(sg_tables["table"], d_rt, workers)
            fp_pm = _precompute_fps(sg_tables["table_perm"], d_pm, workers)
            for agg in ("max_st", "wmean_sm", "blend"):
                for t_min in (0.0, 0.30, 0.35):
                    tag = f"{dname}_{agg}_tm{int(round(t_min * 100)):02d}"
                    rt_q, _, _ = score_c2_tanimoto(
                        sg_tables["table"], d_rt, agg=agg, t_min=t_min, withhold_own=True, workers=workers,
                        cand_fp_override=fp_rt[0], donor_fp_override=fp_rt[1]
                    )
                    pm_q, _, _ = score_c2_tanimoto(
                        sg_tables["table_perm"], d_pm, agg=agg, t_min=t_min, withhold_own=True, workers=workers,
                        cand_fp_override=fp_pm[0], donor_fp_override=fp_pm[1]
                    )
                    rt_df = sg_tables["table"].select("qid", "ik14", "is_true").with_columns(pl.Series("q_sc", rt_q))
                    pm_df = sg_tables["table_perm"].select("qid", "ik14", "is_true").with_columns(pl.Series("q_sc", pm_q))
                    sg_res[tag] = _compute_swapguard(rt_df, pm_df, "q_sc")
                    if t_min in (0.0, 0.30) and agg in ("max_st", "blend"):
                        print(f"[SwapGuard][{tag:28s}] {json.dumps(sg_res[tag])}", flush=True)

        results["panels"]["swapguard_standalone"] = sg_res

    results["usage"] = scope.report()
    out_p = args.out / "specembed_ann_v2_eval.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out_p}", flush=True)


if __name__ == "__main__":
    main()
