from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.core.chem import ELEMENT_INDEX, ELEMENTS, formula_vector, parse_formula
from casmi.core.isotopes import (
    DEFAULT_TOL_DA,
    MIN_M0_REL,
    SIDECAR_PATH,
    _data_root,
    build_sidecar,
    extract_from_parquet,
    load_sidecar,
    score_candidate_isotopes,
    theoretical_precursor_isotopes,
)


def _finite_or_none(val: float) -> float | None:
    return float(val) if np.isfinite(val) else None


def _corr_or_none(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) <= 2 or float(np.std(a)) == 0.0 or float(np.std(b)) == 0.0:
        return None
    return _finite_or_none(float(np.corrcoef(a, b)[0, 1]))


def _coverage_stats(arr: np.ndarray) -> dict[str, int | float]:
    n = max(len(arr), 1)
    return {
        "rows": int(len(arr)),
        "frac_m0": float((arr[:, 0] >= MIN_M0_REL).sum() / n),
        "frac_m1": float((arr[:, 1] > 0).sum() / n),
        "frac_m2_heavy": float((arr[:, 2] > 0).sum() / n),
        "frac_m2_c13": float((arr[:, 3] > 0).sum() / n),
        "frac_m3": float((arr[:, 4] > 0).sum() / n),
        "frac_has_iso": float((arr[:, 5] > 0.5).sum() / n),
    }


def _correlation_stats(sidecar: np.ndarray, corpus_meta: Path, corpus_structures: Path) -> dict[str, int | float | None]:
    meta_schema = pl.read_parquet_schema(corpus_meta)
    cols = ["mol_id", "adduct"] if "adduct" in meta_schema else ["mol_id"]
    meta = pl.read_parquet(corpus_meta, columns=cols)
    structs = pl.read_parquet(corpus_structures, columns=["mol_id", "formula"])
    max_mol = int(structs["mol_id"].max()) + 1
    elem_table = np.zeros((max_mol, len(ELEMENTS)), dtype=np.int16)
    valid_mol = np.zeros(max_mol, dtype=bool)
    for mid, form in zip(structs["mol_id"].to_list(), structs["formula"].to_list(), strict=True):
        if not form:
            continue
        try:
            elem_table[mid] = formula_vector(parse_formula(form))
            valid_mol[mid] = True
        except (ValueError, KeyError):
            continue
    mids = meta["mol_id"].to_numpy()
    counts = elem_table[mids]
    ok_mol = valid_mol[mids]
    adducts = meta["adduct"].to_list() if "adduct" in meta.columns else None
    n_c = counts[:, ELEMENT_INDEX["C"]].astype(np.float64)
    n_cl_br_s = (
        counts[:, ELEMENT_INDEX["Cl"]].astype(np.float64)
        + counts[:, ELEMENT_INDEX["Br"]].astype(np.float64)
        + counts[:, ELEMENT_INDEX["S"]].astype(np.float64)
    )
    theo_m1, _, theo_m2_heavy = theoretical_precursor_isotopes(counts, adduct=adducts)

    m0 = sidecar[:, 0].astype(np.float64)
    m1 = sidecar[:, 1].astype(np.float64)
    m2h = sidecar[:, 2].astype(np.float64)

    m1_mask = ok_mol & (m0 >= MIN_M0_REL) & (m1 > 0.0) & (m1 < 2.0) & (n_c > 0.0)
    m2h_mask = ok_mol & (m0 >= MIN_M0_REL) & (m2h > 0.0) & (m2h < 3.0) & (n_c > 0.0)
    m0_mask = ok_mol & (m0 >= 0.05) & (n_c > 0.0)
    has_heavy = (n_cl_br_s > 0.0) | (theo_m2_heavy > 0.01)

    out: dict[str, int | float | None] = {
        "n_m1_obs": int(m1_mask.sum()),
        "corr_m1_nC": _corr_or_none(m1[m1_mask], n_c[m1_mask]),
        "corr_m1_theo": _corr_or_none(m1[m1_mask], theo_m1[m1_mask]),
        "n_m2_heavy_obs": int(m2h_mask.sum()),
        "corr_m2_heavy_nClBrS": _corr_or_none(m2h[m2h_mask], n_cl_br_s[m2h_mask]),
        "corr_m2_heavy_theo": _corr_or_none(m2h[m2h_mask], theo_m2_heavy[m2h_mask]),
        "corr_m2_heavy_all_m0_theo": _corr_or_none(np.minimum(m2h[m0_mask], 3.0), theo_m2_heavy[m0_mask]),
        "mean_m2_heavy_with_ClBrS": (
            float(m2h[m0_mask & has_heavy].mean()) if (m0_mask & has_heavy).any() else 0.0
        ),
        "mean_m2_heavy_no_ClBrS": (
            float(m2h[m0_mask & ~has_heavy].mean()) if (m0_mask & ~has_heavy).any() else 0.0
        ),
    }
    if adducts is not None:
        mk_idx = np.flatnonzero(
            ok_mol & (sidecar[:, 5] > 0.5) & (meta["adduct"] == "[M+K]+").fill_null(False).to_numpy()
        )
        if len(mk_idx):
            sc_naive = score_candidate_isotopes(sidecar[mk_idx], counts[mk_idx])
            sc_adduct = score_candidate_isotopes(sidecar[mk_idx], counts[mk_idx], adduct="[M+K]+")
            out["n_m_plus_k_active"] = int(len(mk_idx))
            out["m_plus_k_ll_m2_heavy_naive"] = _finite_or_none(float(sc_naive[:, 5].mean()))
            out["m_plus_k_ll_m2_heavy_adduct"] = _finite_or_none(float(sc_adduct[:, 5].mean()))
    return out


def main() -> None:
    data = _data_root()
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-train", type=Path, default=data / "raw/competition/train.parquet")
    ap.add_argument("--raw-test", type=Path, default=data / "raw/competition/test.parquet")
    ap.add_argument("--corpus-meta", type=Path, default=data / "corpus/spectra_store/meta.parquet")
    ap.add_argument("--corpus-structures", type=Path, default=data / "corpus/structures.parquet")
    ap.add_argument("--out", type=Path, default=SIDECAR_PATH)
    ap.add_argument("--tol-da", type=float, default=DEFAULT_TOL_DA)
    args = ap.parse_args()

    t0 = time.monotonic()
    built = build_sidecar(args.raw_train, args.corpus_meta, args.out, tol_da=args.tol_da)
    elapsed = time.monotonic() - t0
    sidecar = load_sidecar(args.out)
    report: dict[str, object] = {
        "build": built,
        "elapsed_sec": round(elapsed, 2),
        "corpus": _coverage_stats(sidecar),
        "correlations": _correlation_stats(sidecar, args.corpus_meta, args.corpus_structures),
    }
    if args.raw_test.is_file():
        test_arr = extract_from_parquet(args.raw_test, tol_da=args.tol_da)
        report["test"] = _coverage_stats(test_arr)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
