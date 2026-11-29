"""Check whether Forward-TTA gains add orthogonally on top of 50/50 Forward-v4.0 + Forward-v4.5 ensemble."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.e2s.kpack import PackedSpectra
from casmi.metric import grouped_rr
from scripts.forward_tta.eval_tta import _eval_swapguard, compute_tta_methods_for_panel
from scripts.forward_v3 import report as native
from scripts.fwd_gap import fit_eval
from scripts.iso_unified.evaluate import expected_rr, paired
from scripts.path_ion_fit import report as fixed


def main() -> None:
    data = Path("data")
    inputs = native.Inputs()
    _, stages, _, _ = fit_eval.registered_inputs(data, inputs)
    stage_by = {json.loads((s / "manifest.json").read_text())["panel"]: s for s in stages}
    v7_ckpt = receipt.file_digest(inputs.bind(data.resolve().parent / native.V7_CKPT, native.V7_SHA))

    out: dict = {}
    sg_cache: dict = {}

    for panel in ("h1-k128", "np500-k128", "np500-table", "np500-table_perm", "w1"):
        st = stage_by[panel]
        sp = PackedSpectra.load(Path(json.loads((st / "manifest.json").read_text())["spectra"]))
        rows = pl.read_parquet(st / "rows.parquet")
        cells = np.load(st / "cell_index.npy", mmap_mode="r")
        i_spec = np.load(st / "i_spec.npy", mmap_mode="r")
        a0 = np.load(f"data/tmp/forward_tta_20261129/v40/{panel}.npy", mmap_mode="r")
        a5 = np.load(f"data/tmp/forward_tta_20261129/v45/{panel}.npy", mmap_mode="r")
        m0 = compute_tta_methods_for_panel(a0, rows, cells, i_spec, sp)
        m5 = compute_tta_methods_for_panel(a5, rows, cells, i_spec, sp)
        blend = {
            "v40_stock": m0["stock"],
            "v40_tta_full": m0["forward_tta_v1_full"],
            "v40_tta_fast": m0["forward_tta_v1_fast"],
            "blend_stock": 0.5 * (m0["stock"] + m5["stock"]),
            "blend_tta_full": 0.5 * (m0["forward_tta_v1_full"] + m5["forward_tta_v1_full"]),
            "blend_tta_fast": 0.5 * (m0["forward_tta_v1_fast"] + m5["forward_tta_v1_fast"]),
        }
        if panel in ("np500-table", "np500-table_perm"):
            sg_cache[panel] = (rows, blend)
            continue
        if panel != "w1":
            arch_df = rows.select("panel", "bag_id", "qid", "row", "ik14").with_columns(
                pl.Series(native.LL, m0["stock"]),
                pl.Series("scan_count", np.bincount(cells, minlength=rows.height).astype(np.uint32)),
            )
            bags, rb = native.native_panel(data, panel, arch_df, inputs, v7_ckpt)
            phys = list(fixed.PHYSICAL)
            sdf = rows.select(
                *[pl.col(c).cast(rb.schema[c], strict=True) for c in phys],
                *[pl.Series(k, v) for k, v in blend.items()],
            )
            j = rb.join(sdf, on=phys, how="left", validate="1:1", maintain_order="left")
            rr = expected_rr(bags, j, list(blend.keys()))
            fam = rr["family"].to_numpy()
            out[panel] = {}
            print(f"\n=== {panel} (v4.0 + v4.5 blend) ===", flush=True)
            for k in blend:
                x = rr[k].to_numpy()
                d_bs = paired(x - rr["blend_stock"].to_numpy(), fam, draws=5000)
                d_v0 = paired(x - rr["v40_stock"].to_numpy(), fam, draws=5000)
                out[panel][k] = {"mrr25": float(x.mean()), "vs_blend_stock": d_bs, "vs_v40_stock": d_v0}
                print(
                    f"  {k:16s}: {x.mean():.5f} | vs blend_stock={d_bs['delta']:+.5f} [{d_bs['ci95'][0]:+.5f},{d_bs['ci95'][1]:+.5f}] | vs v40_stock={d_v0['delta']:+.5f}",
                    flush=True,
                )
        else:
            v5 = pl.read_parquet(
                data / "tmp/specworld_physics_v5_20261127/eval/w1.parquet",
                columns=["bag_id", "qid", "ik14", "row", "formula", "key", "scan_count"],
            )
            v6 = pl.read_parquet(
                data / "tmp/specworld_physics_v6_20261128/continuation-eval/w1.parquet",
                columns=["bag_id", "qid", "ik14", "row", "is_true"],
            )
            w1_rr_ref = pl.read_parquet(
                data / "tmp/codex_fwd_cascade_20261127/held-report/query_rr.parquet"
            ).filter(pl.col("panel") == "w1")
            sj = rows.select(
                pl.col("bag_id").cast(v5.schema["bag_id"]),
                pl.col("qid").cast(v5.schema["qid"]),
                pl.col("ik14").cast(v5.schema["ik14"]),
                pl.col("row").cast(v5.schema["row"]),
                *[pl.Series(k, v) for k, v in blend.items()],
            )
            sf = (
                v5.join(
                    w1_rr_ref.select("bag_id", "truth_formula", "pool", "family", "guarded", "any_candidate_identity_donor"),
                    on="bag_id",
                )
                .filter(pl.col("formula") == pl.col("truth_formula"))
                .join(v6, on=["bag_id", "qid", "ik14", "row"])
                .join(sj, on=["bag_id", "qid", "ik14", "row"], how="left")
            )
            for sname, sub in (
                (
                    "W1_Locked_1181",
                    sf.filter(
                        pl.col("guarded")
                        & ~pl.col("any_candidate_identity_donor")
                        & pl.col("is_true").any().over("bag_id")
                        & (~pl.col("is_true")).any().over("bag_id")
                    ),
                ),
                ("EnvNP_SF_237", sf.filter((pl.col("pool") == "np") & pl.col("is_true").any().over("bag_id"))),
            ):
                sub = sub.sort(["bag_id", "ik14"])
                starts = np.r_[0, np.flatnonzero(np.diff(sub["bag_id"].to_numpy())) + 1]
                tr, ks, fam = sub["is_true"].to_numpy(), sub["key"].to_numpy(), sub["family"].to_numpy()[starts]
                rrs = {k: grouped_rr(starts, tr, sub[k].to_numpy(), ks) for k in blend}
                out[sname] = {}
                print(f"\n=== {sname} (v4.0 + v4.5 blend) ===", flush=True)
                for k in blend:
                    d_bs = paired(rrs[k] - rrs["blend_stock"], fam, draws=5000)
                    d_v0 = paired(rrs[k] - rrs["v40_stock"], fam, draws=5000)
                    out[sname][k] = {"mrr25": float(rrs[k].mean()), "vs_blend_stock": d_bs, "vs_v40_stock": d_v0}
                    print(
                        f"  {k:16s}: {rrs[k].mean():.5f} | vs blend_stock={d_bs['delta']:+.5f} [{d_bs['ci95'][0]:+.5f},{d_bs['ci95'][1]:+.5f}] | vs v40_stock={d_v0['delta']:+.5f}",
                        flush=True,
                    )

    sg = _eval_swapguard(data, sg_cache["np500-table"][0], sg_cache["np500-table_perm"][0],
                         sg_cache["np500-table"][1], sg_cache["np500-table_perm"][1], inputs)
    out["swapguard_k64"] = sg
    print("\n=== SwapGuard K64 (v4.0 + v4.5 blend) ===", flush=True)
    for k, v in sg.items():
        print(f"  {k:16s}: right={v['right_mrr']:.5f}, perm={v['perm_mrr']:.5f}, rho={v['median_rho']:.4f}, PASS={v['pass_all']}", flush=True)

    out_path = Path("data/tmp/forward_tta_20261129/blend_report.json")
    receipt.write(out_path, out)


if __name__ == "__main__":
    main()
