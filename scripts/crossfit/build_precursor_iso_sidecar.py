from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.core.chem import ELEMENT_INDEX, formula_vector, parse_formula
from casmi.core.isotopes import (
    DEFAULT_TOL_DA,
    SIDECAR_PATH,
    _data_root,
    build_sidecar,
    extract_from_parquet,
    load_sidecar,
    theoretical_precursor_isotopes,
)


def _coverage_stats(arr: np.ndarray) -> dict[str, float]:
    n = max(len(arr), 1)
    return {
        "rows": int(len(arr)),
        "frac_m0": float((arr[:, 0] > 0).sum() / n),
        "frac_m1": float((arr[:, 1] > 0).sum() / n),
        "frac_m2_heavy": float((arr[:, 2] > 0).sum() / n),
        "frac_m2_c13": float((arr[:, 3] > 0).sum() / n),
        "frac_m3": float((arr[:, 4] > 0).sum() / n),
        "frac_has_iso": float((arr[:, 5] > 0.5).sum() / n),
    }


def _correlation_stats(sidecar: np.ndarray, corpus_meta: Path, corpus_structures: Path) -> dict[str, float]:
    meta = pl.read_parquet(corpus_meta, columns=["mol_id"])
    structs = pl.read_parquet(corpus_structures, columns=["mol_id", "formula"])
    max_mol = int(structs["mol_id"].max()) + 1
    elem_table = np.zeros((max_mol, 16), dtype=np.int16)
    for mid, form in zip(structs["mol_id"].to_list(), structs["formula"].to_list(), strict=True):
        if form:
            elem_table[mid] = formula_vector(parse_formula(form))
    mids = meta["mol_id"].to_numpy()
    counts = elem_table[mids]
    n_c = counts[:, ELEMENT_INDEX["C"]].astype(np.float64)
    n_cl_br_s = (
        counts[:, ELEMENT_INDEX["Cl"]].astype(np.float64)
        + counts[:, ELEMENT_INDEX["Br"]].astype(np.float64)
        + counts[:, ELEMENT_INDEX["S"]].astype(np.float64)
    )
    theo_m1, _, theo_m2_heavy = theoretical_precursor_isotopes(counts)

    m0 = sidecar[:, 0].astype(np.float64)
    m1 = sidecar[:, 1].astype(np.float64)
    m2h = sidecar[:, 2].astype(np.float64)

    m1_mask = (m0 > 0.0) & (m1 > 0.0) & (m1 < 2.0) & (n_c > 0.0)
    m2h_mask = (m0 > 0.0) & (m2h > 0.0) & (m2h < 3.0) & (n_c > 0.0)
    m0_mask = (m0 > 0.05) & (n_c > 0.0)
    has_heavy = n_cl_br_s > 0.0

    return {
        "n_m1_obs": int(m1_mask.sum()),
        "corr_m1_nC": float(np.corrcoef(m1[m1_mask], n_c[m1_mask])[0, 1]) if m1_mask.sum() > 2 else float("nan"),
        "corr_m1_theo": float(np.corrcoef(m1[m1_mask], theo_m1[m1_mask])[0, 1]) if m1_mask.sum() > 2 else float("nan"),
        "n_m2_heavy_obs": int(m2h_mask.sum()),
        "corr_m2_heavy_nClBrS": (
            float(np.corrcoef(m2h[m2h_mask], n_cl_br_s[m2h_mask])[0, 1]) if m2h_mask.sum() > 2 else float("nan")
        ),
        "corr_m2_heavy_theo": (
            float(np.corrcoef(m2h[m2h_mask], theo_m2_heavy[m2h_mask])[0, 1]) if m2h_mask.sum() > 2 else float("nan")
        ),
        "corr_m2_heavy_all_m0_theo": (
            float(np.corrcoef(np.minimum(m2h[m0_mask], 3.0), theo_m2_heavy[m0_mask])[0, 1])
            if m0_mask.sum() > 2
            else float("nan")
        ),
        "mean_m2_heavy_with_ClBrS": float(m2h[m0_mask & has_heavy].mean()) if (m0_mask & has_heavy).any() else 0.0,
        "mean_m2_heavy_no_ClBrS": float(m2h[m0_mask & ~has_heavy].mean()) if (m0_mask & ~has_heavy).any() else 0.0,
    }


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
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
