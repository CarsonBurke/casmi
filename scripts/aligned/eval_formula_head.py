"""Evaluate `analog_v5` autoregressive `FormulaHead` blind-formula recall on `clean_z` (`z_np`, `z_other`), `np500`, and `h1`.

Strictly 100% blind to the truth formula:
  - Neutral mass `M_0` comes ONLY from measured `s_pmz` + `model.adduct_line` (`neutral_mass_from_pmz`).
  - `hypothesis_rows` receives an all-zero dummy formula (zero peak subformula annotations).
  - `fill_analog_slots` uses `q_mass = M_0` (never truth mass) and `slot_kind = 0` measured `clean_lib` analogs only.
  - Exact-mass feasible formulas are pulled from `FormulaIndex` (`f_mass`, `f_formula`) within `±tol_ppm` (min `±0.005 Da`).
  - Reports Top-1 / Top-3 / Top-5 / Top-10 / MRR in BOTH `analog` (spectrum + clean_lib) and `blind` (spectrum-only)
    modes, stratified by mass (`<450`, `450-550`, `>=550 Da`) and adduct (`[M+H]+`, `[M-H]-`, other).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import usage  # noqa: E402
from casmi.aligned.analog_store import AnalogStore  # noqa: E402
from casmi.aligned.pack import PEAKS_LOSSLESS, FormulaIndex, WriterPack  # noqa: E402
from casmi.aligned.score import Candidates  # noqa: E402
from casmi.aligned.wdata import fill_analog_slots, hypothesis_rows  # noqa: E402
from casmi.aligned.writer import N_ELEMENTS, Writer, c_feat_dim, config_of, context_len, evidence_fields  # noqa: E402
from casmi.chem import ELEMENT_MASSES  # noqa: E402
from casmi.denovo.tokens import Vocab  # noqa: E402
from casmi.device import cuda_autocast, inference_autocast_dtype  # noqa: E402
from casmi.queries import read_queries  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from scripts.aligned.stage1_guided_decode import (  # noqa: E402
    _external_acquired,
    _load_analog_list,
    _load_clean_z,
    _load_np500,
)

DEFAULT_PACK = ROOT / "data/tmp/writer_analog_20261124/wpack2_p128_guarded"
DEFAULT_ANALOG = ROOT / "data/tmp/writer_analog_20261124/analog_store_v4_clean"
DEFAULT_CANDS = ROOT / "data/tmp/writer_lossless_20261123/cands"
H1_DIR = ROOT / "data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/h1"


def _load_h1(vocab, peaks_cap: int, max_spectra: int):
    store = Candidates(DEFAULT_CANDS / "h1")
    tdf = pl.read_parquet(DEFAULT_CANDS / "h1/table.parquet").filter(pl.col("is_true").cast(pl.Boolean)).unique("qid").sort("qid")
    qdf = read_queries(H1_DIR / "input/test/queries.parquet")
    df = qdf.select("qid", "spectra").join(tdf.select("qid", "ik14"), on="qid", how="inner").sort("qid")
    sp_store = SpectrumStore(H1_DIR / "input/test/spectra_store")
    raw = [np.asarray(x, np.int64)[:max_spectra] for x in df["spectra"].to_list()]
    acq, spectra = _external_acquired(sp_store, raw, vocab, peaks=peaks_cap)
    qids = df["qid"].to_numpy().astype(np.int64)
    formula = np.asarray(store.formula[store.rows(df["ik14"])], dtype=np.int16)
    meta = df.select("qid").with_columns(pool=pl.lit("h1"))
    return acq, qids, formula, spectra, meta


def _summarize(ranks: np.ndarray, in_win: np.ndarray, n_cands: np.ndarray, mask: np.ndarray) -> dict:
    idx = np.flatnonzero(mask)
    n = len(idx)
    if n == 0:
        return {"n": 0}
    r = ranks[idx]
    iw = in_win[idx]
    nc = n_cands[idx]
    valid = r > 0
    rr = np.where(valid, 1.0 / np.maximum(r, 1), 0.0)
    return {
        "n": n,
        "in_window": int(iw.sum()),
        "in_window_rate": float(iw.mean()),
        "med_cands": float(np.median(nc)),
        "top1": float((valid & (r <= 1)).mean()),
        "top3": float((valid & (r <= 3)).mean()),
        "top5": float((valid & (r <= 5)).mean()),
        "top10": float((valid & (r <= 10)).mean()),
        "mrr": float(rr.mean()),
        "top1_given_in_win": float((valid & (r <= 1)).sum() / max(int(iw.sum()), 1)),
        "top3_given_in_win": float((valid & (r <= 3)).sum() / max(int(iw.sum()), 1)),
    }


def eval_panel(
    model,
    ref_pack: WriterPack,
    source_pack,
    fidx: FormulaIndex,
    adduct_names: list[str],
    qids: np.ndarray,
    truth_f: np.ndarray,
    spectra: list[np.ndarray],
    pools: list[str],
    an_store: AnalogStore | None,
    an_list: list[tuple[np.ndarray, np.ndarray]] | None,
    *,
    tol_ppm: float = 15.0,
    tol_min_da: float = 0.005,
    max_cands: int = 512,
    device: torch.device,
) -> tuple[dict, pl.DataFrame]:
    dtype = inference_autocast_dtype(device, fp32=False)
    cfg = model.config
    fields = evidence_fields(cfg)
    el_mass = np.asarray(ELEMENT_MASSES, np.float64)
    truth_mass = truth_f.astype(np.float64) @ el_mass
    n = len(qids)
    dummy_f = np.zeros((1, N_ELEMENTS), dtype=np.int16)

    ref_m_sp = np.asarray(ref_pack.m_sp)
    ref_sp_off = np.asarray(ref_pack.sp_off)
    ref_sp_tok = ref_pack.sp_tok
    ref_m_f = np.asarray(ref_pack.m_formula)
    K = cfg.context
    la = context_len(cfg.max_len)

    f_mass = np.asarray(fidx.mass, dtype=np.float64)
    f_formula = np.asarray(fidx.formula, dtype=np.int16)

    ad_pos_h = adduct_names.index("[M+H]+") if "[M+H]+" in adduct_names else -1
    ad_neg_h = adduct_names.index("[M-H]-") if "[M-H]-" in adduct_names else -1

    ranks_analog = np.zeros(n, dtype=np.int32)
    ranks_blind = np.zeros(n, dtype=np.int32)
    in_win = np.zeros(n, dtype=bool)
    n_cands_arr = np.zeros(n, dtype=np.int32)
    m0_arr = np.zeros(n, dtype=np.float64)
    adduct_grp = []

    for i in range(n):
        rows = hypothesis_rows(source_pack, cfg, [spectra[i]], dummy_f)
        ev_t = {k: torch.as_tensor(rows[k], device=device) for k in fields}
        s_ad = rows["s_adduct"][0]
        valid_ad = s_ad[s_ad >= 0]
        if len(valid_ad) == 0:
            adduct_grp.append("none")
            continue
        if ad_pos_h in valid_ad:
            adduct_grp.append("[M+H]+")
        elif ad_neg_h in valid_ad:
            adduct_grp.append("[M-H]-")
        else:
            adduct_grp.append("other")

        m0_t = model.neutral_mass_from_pmz(ev_t["s_adduct"], ev_t["s_pmz"])
        m0 = float(m0_t.item())
        m0_arr[i] = m0
        tol = max(m0 * tol_ppm * 1e-6, tol_min_da)
        lo = int(np.searchsorted(f_mass, m0 - tol, side="left"))
        hi = int(np.searchsorted(f_mass, m0 + tol, side="right"))
        if hi <= lo:
            continue
        cands = f_formula[lo:hi]
        if len(cands) > max_cands:
            # Keep nearest-mass `max_cands` candidates strictly by |f_mass - m0| (100% blind)
            order = np.argsort(np.abs(f_mass[lo:hi] - m0))[:max_cands]
            cands = cands[order]
        n_cands_arr[i] = len(cands)
        matches = np.flatnonzero((cands == truth_f[i]).all(axis=1))
        if len(matches) == 0:
            continue
        t_idx = int(matches[0])
        in_win[i] = True
        cands_t = torch.as_tensor(cands, device=device)

        # 1. Blind (spectrum-only) scoring
        ev_blind = dict(ev_t)
        if K > 0:
            ev_blind |= {
                "c_tok": torch.full((1, K, la), cfg.pad, dtype=torch.uint8, device=device),
                "c_formula": torch.zeros((1, K, N_ELEMENTS), dtype=torch.int16, device=device),
                "c_feat": torch.zeros((1, K, c_feat_dim(cfg)), dtype=torch.float32, device=device),
                "p_analog": torch.zeros((1, cfg.peaks, K, 4), dtype=torch.float32, device=device),
            }
        with cuda_autocast(device, dtype):
            lp_b = model.score_formulas(cands_t, ev_blind, blind_mass=m0_t).float().cpu().numpy()
        ranks_blind[i] = int((lp_b > lp_b[t_idx]).sum()) + 1

        # 2. Analog-conditioned (spectrum + clean_lib slot_kind=0 using blind M_0)
        if K > 0 and an_store is not None and an_list is not None:
            ctx = {
                "c_tok": np.full((1, K, la), cfg.pad, dtype=np.uint8),
                "c_formula": np.zeros((1, K, N_ELEMENTS), dtype=np.int16),
                "c_feat": np.zeros((1, K, c_feat_dim(cfg)), dtype=np.float32),
                "p_analog": np.zeros((1, cfg.peaks, K, 4), dtype=np.float32),
            }
            v = {**rows, **ctx}
            nb_m, nb_s = an_list[i]
            fill_analog_slots(v, 0, 0, m0, nb_m, nb_s, ref_m_sp, ref_sp_off, ref_sp_tok, ref_m_f, an_store)
            ev_an = dict(ev_t) | {k: torch.as_tensor(ctx[k], device=device) for k in ctx}
            with cuda_autocast(device, dtype):
                lp_a = model.score_formulas(cands_t, ev_an, blind_mass=m0_t).float().cpu().numpy()
            ranks_analog[i] = int((lp_a > lp_a[t_idx]).sum()) + 1
        else:
            ranks_analog[i] = ranks_blind[i]

    ad_arr = np.asarray(adduct_grp)
    pool_arr = np.asarray(pools)
    out = {}
    for sub in sorted(set(pools)):
        pm = pool_arr == sub
        out[sub] = {
            "analog_all": _summarize(ranks_analog, in_win, n_cands_arr, pm),
            "blind_all": _summarize(ranks_blind, in_win, n_cands_arr, pm),
            "analog_lt450": _summarize(ranks_analog, in_win, n_cands_arr, pm & (truth_mass < 450.0)),
            "analog_450_550": _summarize(ranks_analog, in_win, n_cands_arr, pm & (truth_mass >= 450.0) & (truth_mass < 550.0)),
            "analog_ge550": _summarize(ranks_analog, in_win, n_cands_arr, pm & (truth_mass >= 550.0)),
            "analog_posH": _summarize(ranks_analog, in_win, n_cands_arr, pm & (ad_arr == "[M+H]+")),
            "analog_negH": _summarize(ranks_analog, in_win, n_cands_arr, pm & (ad_arr == "[M-H]-")),
            "analog_other_adduct": _summarize(ranks_analog, in_win, n_cands_arr, pm & (ad_arr == "other")),
        }
    per_q = pl.DataFrame({
        "qid": qids,
        "pool": pools,
        "truth_mass": truth_mass,
        "blind_m0": m0_arr,
        "adduct_grp": adduct_grp,
        "in_window": in_win,
        "n_cands": n_cands_arr,
        "rank_analog": ranks_analog,
        "rank_blind": ranks_blind,
    })
    return out, per_q


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--analog-store", type=Path, default=DEFAULT_ANALOG)
    ap.add_argument("--panels", nargs="+", default=["clean_z", "np500", "h1"])
    ap.add_argument("--tol-ppm", type=float, default=15.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    with usage.Scope() as scope:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pack = WriterPack(args.pack)
        fidx = FormulaIndex(args.pack)
        ckpt_path = args.ckpt / "best.pt" if args.ckpt.is_dir() else args.ckpt
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = Writer(config_of(state["config"]), Vocab(tuple(state["vocab"]))).to(device).eval()
        model.load_state_dict(state["model"])
        assert model.config.formula_head, f"checkpoint {ckpt_path} does not have formula_head=True!"
        adduct_names = SpectrumStore().adducts.names
        an_store = AnalogStore(args.analog_store) if args.analog_store.exists() else None
        cap = PEAKS_LOSSLESS if model.config.lossless else 118

        args.out.mkdir(parents=True, exist_ok=True)
        summary: dict = {"ckpt": str(args.ckpt), "tol_ppm": args.tol_ppm, "panels": {}}
        for panel in args.panels:
            tp = time.monotonic()
            if panel == "clean_z":
                qids, tf, spectra, meta = _load_clean_z(pack, model.config.spectra)
                src = pack
                an_list = _load_analog_list(args.analog_store, "clean_z", "mixed", qids)
            elif panel == "np500":
                src, qids, tf, spectra, meta = _load_np500(pack.vocab, cap, model.config.spectra)
                an_list = _load_analog_list(args.analog_store, "np500", "mixed", qids)
            elif panel == "h1":
                src, qids, tf, spectra, meta = _load_h1(pack.vocab, cap, model.config.spectra)
                an_list = _load_analog_list(args.analog_store, "h1", "mixed", qids)
            else:
                raise ValueError(f"unknown panel {panel}")
            res, per_q = eval_panel(
                model, pack, src, fidx, adduct_names, qids, tf, spectra, meta["pool"].to_list(),
                an_store, an_list, tol_ppm=args.tol_ppm, device=device,
            )
            per_q.write_parquet(args.out / f"{panel}_formula_eval.parquet")
            summary["panels"][panel] = res | {"seconds": time.monotonic() - tp}
            print(f"[{panel}] ({time.monotonic()-tp:.1f}s):", flush=True)
            for sub, d in res.items():
                a, b = d["analog_all"], d["blind_all"]
                print(
                    f"  {sub:8s} n={a['n']:3d} win={a['in_window']:3d} (med_c={a['med_cands']:.0f}) | "
                    f"analog: top1={a['top1']:.3f} top3={a['top3']:.3f} top5={a['top5']:.3f} mrr={a['mrr']:.3f} | "
                    f"blind: top1={b['top1']:.3f} top3={b['top3']:.3f} mrr={b['mrr']:.3f}",
                    flush=True,
                )
        summary["seconds"] = time.monotonic() - t0
        summary["scope"] = scope.report()
        (args.out / "formula_eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
