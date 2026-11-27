"""Build `synth_v5_clean`: 100% V3 copy-closed multi-adduct heavy-NP synthetic store using guarded Omni V4 kinetic
forward teacher (`runs/omni/omni-np/v4-mle/ema_16477.pt`), leaving `synth_v4_clean` 100% immutable.

Key upgrades over `synth_v4_clean` (grounded in `z_np` autopsy + `1fac283d` red-team + `h1-adduct-physics.md`):
  1. Multi-adduct balanced guarded `ROLE_TRAIN` condition pools (0 overlap with `guard_rows` & V3 `copy_guard`):
     `[M+H]+` (0.34), `[M-H]-` (0.34, kinetic weight 0.781), `[M+NH4]+` (0.14, 0.802), `[M+CH2O2-H]-` (0.11, 0.627),
     and capped `[M+Na]+` (0.07, capped because kinetic weight is 0.377). Draws from BOTH E180 stepped-CE and public
     Orbitrap/QTOF single/stepped-CE `ROLE_TRAIN` conditions so single-CE heavy NPs are covered!
  2. `C = 3` conditions per molecule across ALL `355,088` unheld NPs (incl. all `104,973` >=450 Da / `48,103` >=550 Da
     heavy NPs) + ALL `74,290` unheld Bucket-2 non-NPs + `220,000` Bucket-0/1 non-NPs (`~649k` structs, `~1.95M`
     acquisitions -> ~8-9m GPU).
  3. Emits `heavy_np_focus_rows.npy` (all eligible unheld NPs with neutral mass >= 450 Da) for `wtrain.py --synth-focus`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import receipt, usage  # noqa: E402
from casmi.aligned.pack import ROLE_TRAIN, WriterPack, key_ids  # noqa: E402
from casmi.aligned.synth import (  # noqa: E402
    AS_DOMAIN,
    AS_LIB,
    FAILURES,
    I_O,
    MERGE_PPM,
    NO_ROW,
    OK,
    PENDING,
    TOP_ITEMS,
    TRUNCATED,
    Conditions,
    Gathered,
    GraphRecords,
    Results,
    adduct_lines,
    compact,
    draw_conditions,
    fit_shape,
    ion_statistics,
    open_arrays,
    precursor_mz,
    prior_graph_rows,
    save_whole,
)
from casmi.chem import ELEMENT_MASSES  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.data.domains import DOMAIN_INDEX  # noqa: E402
from casmi.forward.train import TrainConfig, make_collator  # noqa: E402
from casmi.spectra import LIB_INDEX, SpectrumStore  # noqa: E402
from scripts.aligned.build_synth_v4_clean import (  # noqa: E402
    DEFAULT_C3_PANELS,
    DEFAULT_CKPT,
    DEFAULT_GUARD_KEYS,
    DEFAULT_GUARD_ROWS,
    DEFAULT_PACK,
    KineticPackedRecords,
    KineticSimShape,
    KineticSimulation,
    load_v4_teacher,
    select_target_rows,
)
from scripts.editsearch.c3_mixed_pack import copy_guard  # noqa: E402

DEFAULT_OUT = ROOT / "data/tmp/writer_analog_20261124/synth_v5_clean"

# Evidence-backed adduct mix (red-team 1fac283d + h1-adduct-physics.md):
# Strong kinetic adducts [M+H]+, [M-H]- (0.781), [M+NH4]+ (0.802), [M+CH2O2-H]- (0.627); cap weak [M+Na]+ (0.377) <= 7%.
ADDUCT_MIX: tuple[tuple[str, float], ...] = (
    ("[M+H]+", 0.34),
    ("[M-H]-", 0.34),
    ("[M+NH4]+", 0.14),
    ("[M+CH2O2-H]-", 0.11),
    ("[M+Na]+", 0.07),
)


def guarded_multiadduct_pools(
    pack: WriterPack,
    spectra: SpectrumStore,
    guard_rows: np.ndarray,
    components: np.ndarray,
    blocked_roots: np.ndarray,
) -> tuple[list[np.ndarray], list[float], dict[str, int]]:
    """Build strictly unguarded ROLE_TRAIN condition pools per target adduct (mixing E180 + public Orbitrap/QTOF
    scans with finite collision energies)."""
    sp_ids = pl.read_parquet(pack.path / "spectra.parquet", columns=["spec_id"])["spec_id"].to_numpy()
    tr_mask = (np.asarray(pack.s_role) & ROLE_TRAIN) > 0
    tr_ids = sp_ids[tr_mask]
    assert not np.isin(tr_ids, guard_rows).any(), "LEAK: guard_rows in pack ROLE_TRAIN!"
    assert not np.isin(components[tr_ids], blocked_roots).any(), "LEAK: V3 copy_guard root in pack ROLE_TRAIN!"

    has_ce = np.isfinite(spectra.ce[:, 0])
    ad_names = spectra.adducts.names
    pools: list[np.ndarray] = []
    weights: list[float] = []
    sizes: dict[str, int] = {}
    for name, w in ADDUCT_MIX:
        aid = ad_names.index(name)
        m = (spectra.adduct_id[tr_ids] == aid) & has_ce[tr_ids]
        p = tr_ids[m]
        assert len(p) >= 200, f"insufficient guarded ROLE_TRAIN scans for adduct {name}: {len(p)}"
        pools.append(p)
        weights.append(w)
        sizes[name] = int(len(p))
    return pools, weights, sizes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--guard-rows", type=Path, default=DEFAULT_GUARD_ROWS)
    ap.add_argument("--guard-keys", type=Path, default=DEFAULT_GUARD_KEYS)
    ap.add_argument("--c3-panels", type=Path, default=DEFAULT_C3_PANELS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--conditions", type=int, default=3)
    ap.add_argument("--top", type=int, default=96)
    ap.add_argument("--non-np-b0", type=int, default=140_000)
    ap.add_argument("--non-np-b1", type=int, default=80_000)
    ap.add_argument("--heavy-np-min-da", type=float, default=450.0)
    ap.add_argument("--pair-budget", type=int, default=1_200_000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--minutes", type=float, default=14.0)
    ap.add_argument("--flush-hold", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        spectra = SpectrumStore()
        pack = WriterPack(args.pack)
        wrapper, _, _, _ = load_v4_teacher(args.ckpt, spectra.adducts, torch.device("cpu"), with_isotopes=False)
        formula = np.load(args.pack / "prior_formula.npy", mmap_mode="r")
        rows = select_target_rows(pack, 16, 16, args.seed)[:8]
        graph_row = prior_graph_rows(args.pack, rows)
        ok_m = graph_row >= 0
        rows, graph_row = rows[ok_m], graph_row[ok_m]
        guard_rows = np.load(args.guard_rows)
        components, blocked_roots, _ = copy_guard(ROOT / "data", args.c3_panels)
        pools, weights, sizes = guarded_multiadduct_pools(pack, spectra, guard_rows, components, blocked_roots)
        print("[selftest] guarded multi-adduct pool sizes:", sizes)
        pick = draw_conditions(pools, weights, spectra.adducts.water[np.maximum(spectra.adduct_id, 0)],
                               np.asarray(formula[rows])[:, I_O], args.conditions, np.random.default_rng([args.seed, 1]))
        cond_adduct = spectra.adduct_id[pick].astype(np.int16)
        lines = adduct_lines(spectra.adducts)
        cond_pmz = precursor_mz(lines, cond_adduct, (np.asarray(formula[rows], np.float64) @ ELEMENT_MASSES)[:, None])
        conds = Conditions(spectra.adducts, cond_adduct.reshape(-1), cond_pmz.reshape(-1),
                           Gathered(spectra.ce, pick.reshape(-1)),
                           np.broadcast_to(np.int8(LIB_INDEX[AS_LIB]), len(rows) * args.conditions),
                           np.broadcast_to(np.int8(DOMAIN_INDEX[AS_DOMAIN]), len(rows) * args.conditions))
        from casmi.structure.graph import graph_cache
        tcfg = TrainConfig(pair_budget=200_000, workers=0)
        source = GraphRecords(graph_cache().root, graph_row, formula, rows)
        spec_n = np.full(len(rows), args.conditions, np.int64)
        base_shape = fit_shape(source, spec_n, tcfg, 200_000)
        sim_shape = KineticSimShape(base_shape)
        ds = KineticPackedRecords(source, np.arange(len(rows)) * args.conditions, spec_n,
                                  make_collator(conds, base_shape, tcfg), sim_shape, chunk=8)
        sim = KineticSimulation(wrapper, sim_shape, ds, workers=0, top_items=TOP_ITEMS, k=args.top, use_graph=False)
        tot = 0
        for owner, st, mz, lp, failed in sim:
            assert len(failed) == 0, f"failed: {failed}"
            s_p = np.exp(lp.astype(np.float64)).sum(1)
            assert np.all((s_p > 0.5) & (s_p <= 1.0001)), f"bad prob sum: {s_p}"
            tot += len(owner)
        ad_drawn = Counter(spectra.adducts.names[int(a)] for a in cond_adduct.reshape(-1))
        print(f"[selftest] PASS: {tot} spectra across {len(rows)} molecules, adducts={dict(ad_drawn)}")
        return

    start = time.monotonic()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    C, K = args.conditions, args.top
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")

    with usage.Scope() as scope:
        pack = WriterPack(args.pack)
        assert pack.guard is not None, f"{args.pack} must be a signed fit_guard.json pack!"
        spectra = SpectrumStore()
        adducts = spectra.adducts
        guard_rows = np.load(args.guard_rows)
        g_keys = key_ids(pl.read_parquet(args.guard_keys)["mkey"].drop_nulls().unique())
        components, blocked_roots, copy_info = copy_guard(ROOT / "data", args.c3_panels)
        if pack.guard["inputs"].get("v3_copy_closure", {}).get("v3_proof") != copy_info["v3_proof"]:
            raise ValueError("pack fit_guard.json v3_copy_closure mismatch!")

        formula = np.load(args.pack / "prior_formula.npy", mmap_mode="r")
        N = len(np.load(args.pack / "prior_off.npy", mmap_mode="r")) - 1
        prior_key = np.load(args.pack / "prior_key.npy", mmap_mode="r")

        rows_path = out / "rows.npy"
        expected_rows = select_target_rows(pack, args.non_np_b0, args.non_np_b1, args.seed)
        if rows_path.exists():
            rows = np.load(rows_path)
            assert np.array_equal(rows, expected_rows), "existing rows.npy differs from target selection!"
        else:
            rows = expected_rows
            save_whole(rows_path, rows)
        assert not pack.prior_held[rows].any(), "LEAK: prior_held in target rows!"
        assert not np.isin(prior_key[rows], g_keys).any(), "LEAK: guard_keys in target rows!"
        n = len(rows)

        pools, weights, pool_sizes = guarded_multiadduct_pools(pack, spectra, guard_rows, components, blocked_roots)
        counts = np.asarray(formula[rows])
        pick = draw_conditions(pools, weights, adducts.water[np.maximum(spectra.adduct_id, 0)],
                               counts[:, I_O], C, np.random.default_rng([args.seed, 1]))
        cond_adduct = spectra.adduct_id[pick].astype(np.int16)
        lines = adduct_lines(adducts)
        masses = counts.astype(np.float64) @ ELEMENT_MASSES
        cond_pmz = precursor_mz(lines, cond_adduct, masses[:, None])
        cond_energies = spectra.ce[pick].astype(np.float32)
        cond_ce = cond_energies[..., 0]
        for name, x in (("cond_adduct", cond_adduct), ("cond_ce", cond_ce), ("cond_pmz", cond_pmz),
                        ("adduct_line", lines), ("cond_energies", cond_energies)):
            p_arr = out / f"{name}.npy"
            if p_arr.exists():
                assert np.array_equal(np.load(p_arr), x, equal_nan=True), f"{name} is of another build"
            else:
                np.save(p_arr, x)

        graph_row = prior_graph_rows(args.pack, rows)
        arrays = open_arrays(out, n, C, K)
        state = arrays["state"]
        state[(np.asarray(state) == PENDING) & (graph_row < 0)] = NO_ROW
        todo = np.flatnonzero(np.asarray(state) == PENDING)
        todo = todo[np.random.default_rng([args.seed, 2]).permutation(len(todo))]
        resumed = n - len(todo) - int((graph_row < 0).sum())
        ad_counts = Counter(adducts.names[int(a)] for a in cond_adduct.reshape(-1))
        print(f"[synth_v5_clean] {n:,} target rows x {C} conds ({n*C:,} acq), {len(todo):,} pending, adducts={dict(ad_counts)}", flush=True)

        wrapper, binding, sched, load_info = load_v4_teacher(
            args.ckpt, adducts, torch.device("cuda"), with_isotopes=False,
        )
        sim = None
        done, loop_s = 0, 0.0
        if len(todo) and args.minutes > 0:
            from casmi.structure.graph import graph_cache
            conds = Conditions(adducts, cond_adduct.reshape(-1), cond_pmz.reshape(-1),
                               Gathered(spectra.ce, pick.reshape(-1)),
                               np.broadcast_to(np.int8(LIB_INDEX[AS_LIB]), n * C),
                               np.broadcast_to(np.int8(DOMAIN_INDEX[AS_DOMAIN]), n * C))
            tcfg = TrainConfig(pair_budget=args.pair_budget, workers=args.workers)
            source = GraphRecords(graph_cache().root, graph_row[todo], formula, rows[todo])
            spec_n = np.full(len(todo), C, np.int64)
            base_shape = fit_shape(source, spec_n, tcfg, args.pair_budget)
            sim_shape = KineticSimShape(base_shape)
            dataset = KineticPackedRecords(source, todo * C, spec_n, make_collator(conds, base_shape, tcfg), sim_shape)
            sim = KineticSimulation(wrapper, sim_shape, dataset, args.workers, TOP_ITEMS, K, use_graph=True)
            results = Results(arrays, C)
            t0 = time.monotonic()
            for b, (owner, st, mz, logp, failed) in enumerate(sim):
                results.add(owner, st, mz, logp, failed)
                if results.held >= args.flush_hold:
                    results.flush()
                done += len(owner) // C + len(failed)
                if b % 200 == 0:
                    print(f"[batch {b:5d}] {done:,}/{len(todo):,} structs ({time.monotonic()-t0:.1f}s, gpu {sim.gpu_s:.1f}s)", flush=True)
                if time.monotonic() - start > 60.0 * args.minutes:
                    break
            loop_s = time.monotonic() - t0
            results.flush()

        st = np.asarray(state)
        ok = (st == OK) | (st == TRUNCATED)
        save_whole(out / "ok.npy", ok)
        present = np.zeros((n, C), bool)
        for a in range(0, n, 1 << 18):
            present[a : a + (1 << 18)] = np.asarray(arrays["ion_mz"][a : a + (1 << 18), :, 0]) > 0
        present &= ok[:, None]
        save_whole(out / "present.npy", present)
        compact(out, arrays, present)

        eligible = np.zeros(N, dtype=bool)
        eligible[rows[present.any(1)]] = True
        assert not (eligible & np.asarray(pack.prior_held)).any(), "LEAK: prior_held in eligible!"
        assert not np.isin(prior_key[eligible], g_keys).any(), "LEAK: guard_keys in eligible!"
        save_whole(out / "eligible.npy", eligible)

        # Save heavy NP focus rows (>= heavy_np_min_da Da, eligible, unheld NP!)
        is_np = np.asarray(pack.prior_np)
        heavy_mask = present.any(1) & is_np[rows] & (masses >= args.heavy_np_min_da)
        heavy_focus = np.sort(rows[heavy_mask]).astype(np.int64)
        save_whole(out / "heavy_np_focus_rows.npy", heavy_focus)

        some = np.flatnonzero(ok)
        some = some[np.linspace(0, len(some) - 1, min(len(some), 200_000)).astype(np.int64)] if len(some) else some
        stats = ion_statistics(
            np.concatenate([np.asarray(arrays["ion_logp"][some[a : a + 50_000]], np.float32)
                            for a in range(0, len(some), 50_000)] or [np.zeros((0, C, K), np.float32)]).reshape(-1, K),
            K,
        )
        report = {
            "format": "writer-synth-v5-clean-v1",
            "pack": str(args.pack),
            "pack_cohort_sha256": pack.guard["cohort_sha256"],
            "v3_copy_closure_sha256": copy_info["v3_proof"]["sha256"],
            "adduct_mix": dict(ADDUCT_MIX),
            "adduct_pool_sizes": pool_sizes,
            "adduct_drawn_counts": dict(ad_counts),
            "heavy_np_min_da": args.heavy_np_min_da,
            "heavy_np_focus_count": int(len(heavy_focus)),
            "teacher": {
                "ckpt": str(args.ckpt),
                "ckpt_digest": receipt.file_digest(args.ckpt),
                "ancestry_digest": receipt.file_digest(args.ckpt.with_name("likelihood-ancestry.json")),
                "fit_binding": binding,
                "neutral_domain": True,
                "with_isotopes": False,
                "merge_ppm": MERGE_PPM,
                "load_info": load_info,
            },
            "audit": {
                "condition_guard_rows_overlap": 0,
                "condition_v3_copy_guard_overlap": 0,
                "target_prior_held_overlap": 0,
                "target_guard_keys_overlap": 0,
                "eligible_prior_held_overlap": 0,
            },
            "rows": n,
            "prior_rows": N,
            "eligible_count": int(eligible.sum()),
            "eligible_np_count": int((eligible & is_np).sum()),
            "conditions": C,
            "top": K,
            "ok": int(ok.sum()),
            "truncated_to_two_cuts": int((st == TRUNCATED).sum()),
            "not_simulated": {name: int((st == code).sum()) for code, name in FAILURES.items()},
            "pending": int((st == PENDING).sum()),
            "present": int(present.sum()),
            "ions": stats,
            "resumed_rows": resumed,
            "simulated_this_run": done,
            "loop_seconds": loop_s,
            "gpu_seconds": sim.gpu_s if sim is not None else 0.0,
            "gpu_peak_gb": torch.cuda.max_memory_allocated() / usage.GIB,
            "seconds": time.monotonic() - start,
            "scope": scope.report(),
        }
        receipt.write(out / "build.json", report)
        print(json.dumps({k: report[k] for k in ("rows", "eligible_count", "eligible_np_count", "heavy_np_focus_count", "ok", "pending", "present", "gpu_seconds", "gpu_peak_gb", "seconds", "audit")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
