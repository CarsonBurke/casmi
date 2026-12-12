"""Build the strict V4 zero-exposure within-molecule ionization, BPI-ratio, CE-decay, and precursor-survival sidecar.

Strict zero-leak & zero-exposure guarantees:
- NEVER saves or exposes raw `base_peak_intensity`; only scale-invariant within-molecule ratios & presence bits.
- Strict V4 closure: uses ONLY `mol_id` in `data/tmp/omni_np_v4_20261125/corpus/members.parquet` minus
  `blocked-keys.parquet`, `blocked-owners.npy`, `blocked-copy-scans.npy`, `enveda-np-examples`, and
  `data/splits/h2_frozen_20261127/queries.parquet` (0 overlap with W1, NP500, H1, enveda-np-examples, H2).
- Filters out GNPS sentinel/normalized BPI values (`{1, 100, 999, 1000, 10000}` or `<= 100`).
- Pre-extracts zero-RDKit graph PhysChem (54) and WL r0-r3 count-FP (4096) arrays from `data/molstore/corpus/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt, usage
from casmi.ionize.features import PackedGraphs, WL_DIM, extract_physchem_and_wl
from casmi.ionize.model import TRAIN_LIB_TO_IDX
from casmi.ionize.score import ScanInput, extract_bag_observation
from casmi.spectra import SpectrumStore

V4_CORPUS = Path("data/tmp/omni_np_v4_20261125/corpus")
H2_QUERIES = Path("data/splits/h2_frozen_20261127/queries.parquet")
CORPUS_SPECTRA = Path("data/corpus/spectra.parquet")
CORPUS_STRUCTURES = Path("data/corpus/structures.parquet")
CORPUS_MOLSTORE = Path("data/molstore/corpus")
# All dual-polarity libraries (excluding pos-only drug_plus & masaryk); each gets its own learned library logit offset!
SYSTEMATIC_PRESENCE_LIBS = frozenset(
    ("enveda-180", "pluskal_ms2", "riken", "massbank", "mona", "msdial", "spectraverse", "gnps")
)


@njit(cache=True, nogil=True)
def compute_prec_tic_numba(
    mz: np.ndarray,
    intensity: np.ndarray,
    peak_off: np.ndarray,
    precursor_mz: np.ndarray,
    rows: np.ndarray,
) -> np.ndarray:
    """Compute `I_precursor / sum(I)` (within max(0.01 Da, 20 ppm)) for each spectrum row."""
    n = len(rows)
    out = np.full(n, np.nan, np.float32)
    for k in range(n):
        s = int(rows[k])
        p0 = int(peak_off[s])
        p1 = int(peak_off[s + 1])
        if p1 <= p0:
            continue
        pmz = float(precursor_mz[s])
        if not (pmz > 0.0):
            continue
        tol = 0.01 if pmz * 20e-6 < 0.01 else pmz * 20e-6
        tot = 0.0
        pi = 0.0
        for p in range(p0, p1):
            it = float(intensity[p])
            if it > 0.0:
                tot += it
                if abs(float(mz[p]) - pmz) <= tol:
                    pi += it
        if tot > 0.0:
            out[k] = np.float32(min(1.0, pi / tot))
    return out


def _formula_is_val(formula: str, val_frac: float = 0.05) -> bool:
    """Deterministic formula-disjoint 5% internal validation hash."""
    h = int.from_bytes(hashlib.blake2b(formula.encode("utf-8"), digest_size=8).digest(), "little")
    return (h % 10000) < int(round(val_frac * 10000))


def _extract_group_records(
    df: pl.DataFrame,
    mol_to_idx: dict[int, int],
    require_systematic_pres: bool = True,
) -> dict[str, list]:
    """Run `extract_bag_observation` over every `(mol_id, lib)` group in `df`."""
    pol_rows = []
    add_rows = []
    ce_rows = []
    step_rows = []
    prec_rows = []
    pbpi_rows = []
    pres_rows = []

    # Sort by (mol_id, lib) so contiguous slicing is fast in Python
    df_s = df.sort(["mol_id", "lib"])
    mols = df_s["mol_id"].to_numpy()
    libs = df_s["lib"].to_list()
    adducts = df_s["adduct"].to_list()
    modes = df_s["mode"].to_list()
    bpis = df_s["base_peak_intensity"].to_numpy()
    ces = df_s["ce"].to_list()
    ptics = df_s["prec_tic"].to_numpy()

    n = len(mols)
    i = 0
    while i < n:
        m = int(mols[i])
        lb = libs[i]
        j = i + 1
        while j < n and int(mols[j]) == m and libs[j] == lb:
            j += 1

        is_gnps = lb == "gnps"
        scans = [
            ScanInput(
                adduct=adducts[k],
                mode=modes[k],
                bpi=float(bpis[k]) if bpis[k] is not None else float("nan"),
                ce=tuple(ces[k]) if ces[k] is not None else (),
                prec_tic=float(ptics[k]),
                is_gnps=is_gnps,
            )
            for k in range(i, j)
        ]
        obs = extract_bag_observation(scans)
        midx = mol_to_idx[m]
        lidx = TRAIN_LIB_TO_IDX.get(lb, TRAIN_LIB_TO_IDX["other"])

        if obs.pol_obs is not None:
            po = obs.pol_obs
            pol_rows.append((midx, m, lidx, po.add_pos, po.ce_pos, int(po.step_pos), po.add_neg, po.ce_neg, int(po.step_neg), po.y_pol))
        for ao in obs.adduct_obs:
            add_rows.append((midx, m, lidx, ao.add_a, ao.ce_a, int(ao.step_a), ao.add_b, ao.ce_b, int(ao.step_b), ao.y_ratio))
        for co in obs.ce_bpi_obs:
            ce_rows.append((midx, m, lidx, co.pol, co.ce_lo, co.ce_hi, co.y_ce))
        for so in obs.step_bpi_obs:
            step_rows.append((midx, m, lidx, so.pol, so.ce_sgl, so.y_step))
        for pr in obs.prec_obs:
            prec_rows.append((midx, m, lidx, pr.pol, pr.ce, pr.y_logit))
        for pb in obs.prec_bpi_obs:
            pbpi_rows.append((midx, m, lidx, pb.pol, pb.ce_lo, pb.ce_hi, pb.y_pbpi))
        if (not require_systematic_pres) or (lb in SYSTEMATIC_PRESENCE_LIBS):
            b = obs.presence_bits
            pres_rows.append((midx, m, lidx, b[0], b[1], b[2], b[3], b[4], b[5]))

        i = j

    return {
        "pol": pol_rows,
        "adduct": add_rows,
        "ce": ce_rows,
        "step": step_rows,
        "prec": prec_rows,
        "pbpi": pbpi_rows,
        "pres": pres_rows,
    }


def _to_df(rows: list, schema: dict[str, pl.DataType]) -> pl.DataFrame:
    if not rows:
        return pl.DataFrame(schema=schema)
    cols = list(schema.keys())
    return pl.DataFrame({c: [r[idx] for r in rows] for idx, c in enumerate(cols)}, schema=schema)


def build_sidecar(out_dir: Path, val_frac: float = 0.05) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Strict V4 zero-exposure closure + explicit H2 + enveda-np-examples veto
    members = pl.read_parquet(V4_CORPUS / "members.parquet", columns=["mol_id", "formula", "split", "e180"])
    blocked_scans = set(np.load(V4_CORPUS / "blocked-copy-scans.npy").tolist())
    blocked_owners = set(np.load(V4_CORPUS / "blocked-owners.npy").tolist())
    blocked_keys = set(pl.read_parquet(V4_CORPUS / "blocked-keys.parquet")["metric_key"].to_list())
    h2_keys = set(pl.read_parquet(H2_QUERIES, columns=["key"])["key"].to_list())

    structures = pl.read_parquet(CORPUS_STRUCTURES, columns=["mol_id", "key", "formula", "mass", "n_heavy"])
    meta = pl.read_parquet(
        CORPUS_SPECTRA,
        columns=["spec_id", "mol_id", "lib", "adduct", "mode", "precursor_mz", "base_peak_intensity", "ce"],
    ).with_row_index("row_idx")

    enp_mols = set(meta.filter(pl.col("lib") == "enveda-np-examples")["mol_id"].unique().to_list())
    enp_keys = set(structures.filter(pl.col("mol_id").is_in(list(enp_mols)))["key"].to_list())

    veto_keys = blocked_keys | h2_keys | enp_keys
    allowed = (
        structures.join(members.select("mol_id", "split", "e180"), on="mol_id", how="inner")
        .filter(~pl.col("key").is_in(list(veto_keys)) & ~pl.col("mol_id").is_in(list(blocked_owners)))
        .sort("mol_id")
    )
    # Hard leakage assertion
    allowed_keys = set(allowed["key"].to_list())
    assert len(allowed_keys & h2_keys) == 0, "H2 key leak detected!"
    assert len(allowed_keys & enp_keys) == 0, "enveda-np-examples key leak detected!"
    assert len(allowed_keys & blocked_keys) == 0, "V4 blocked key leak detected!"

    # Deterministic formula-disjoint internal validation split (5%)
    is_val = [_formula_is_val(f, val_frac) for f in allowed["formula"].to_list()]
    allowed = allowed.with_columns(
        pl.Series("is_val", is_val, dtype=pl.Boolean),
        pl.arange(0, len(allowed), dtype=pl.Int32).alias("idx"),
    )

    # 2. Compute prec_tic in Numba over SpectrumStore for allowed spectra + enveda-np-examples spectra
    clean_spec = meta.join(allowed.select("mol_id"), on="mol_id", how="inner").filter(
        ~pl.col("row_idx").is_in(list(blocked_scans))
    )
    enp_spec = meta.filter(pl.col("lib") == "enveda-np-examples")

    store = SpectrumStore()
    clean_rows = clean_spec["row_idx"].to_numpy().astype(np.int64)
    clean_prec = compute_prec_tic_numba(store.mz, store.intensity, store.peak_off, store.precursor_mz, clean_rows)
    clean_spec = clean_spec.with_columns(pl.Series("prec_tic", clean_prec, dtype=pl.Float32))

    enp_rows = enp_spec["row_idx"].to_numpy().astype(np.int64)
    enp_prec = compute_prec_tic_numba(store.mz, store.intensity, store.peak_off, store.precursor_mz, enp_rows)
    enp_spec = enp_spec.with_columns(pl.Series("prec_tic", enp_prec, dtype=pl.Float32))

    # 3. Extract strictly within-molecule observations for V4-clean set
    mol_to_idx = dict(zip(allowed["mol_id"].to_list(), allowed["idx"].to_list()))
    recs = _extract_group_records(clean_spec, mol_to_idx, require_systematic_pres=True)

    pol_schema = {
        "idx": pl.Int32, "mol_id": pl.UInt32, "lib_idx": pl.Int8,
        "add_pos": pl.Int8, "ce_pos": pl.Float32, "step_pos": pl.Int8,
        "add_neg": pl.Int8, "ce_neg": pl.Float32, "step_neg": pl.Int8,
        "y_pol": pl.Float32,
    }
    add_schema = {
        "idx": pl.Int32, "mol_id": pl.UInt32, "lib_idx": pl.Int8,
        "add_a": pl.Int8, "ce_a": pl.Float32, "step_a": pl.Int8,
        "add_b": pl.Int8, "ce_b": pl.Float32, "step_b": pl.Int8,
        "y_ratio": pl.Float32,
    }
    ce_schema = {
        "idx": pl.Int32, "mol_id": pl.UInt32, "lib_idx": pl.Int8,
        "pol": pl.Int8, "ce_lo": pl.Float32, "ce_hi": pl.Float32, "y_ce": pl.Float32,
    }
    step_schema = {
        "idx": pl.Int32, "mol_id": pl.UInt32, "lib_idx": pl.Int8,
        "pol": pl.Int8, "ce_sgl": pl.Float32, "y_step": pl.Float32,
    }
    prec_schema = {
        "idx": pl.Int32, "mol_id": pl.UInt32, "lib_idx": pl.Int8,
        "pol": pl.Int8, "ce": pl.Float32, "y_logit": pl.Float32,
    }
    pbpi_schema = {
        "idx": pl.Int32, "mol_id": pl.UInt32, "lib_idx": pl.Int8,
        "pol": pl.Int8, "ce_lo": pl.Float32, "ce_hi": pl.Float32, "y_pbpi": pl.Float32,
    }
    pres_schema = {
        "idx": pl.Int32, "mol_id": pl.UInt32, "lib_idx": pl.Int8,
        "has_pos": pl.Int8, "has_neg": pl.Int8, "has_Na": pl.Int8,
        "has_NH4": pl.Int8, "has_Form": pl.Int8, "has_Cl": pl.Int8,
    }

    tables = {
        "pol_obs": _to_df(recs["pol"], pol_schema),
        "adduct_obs": _to_df(recs["adduct"], add_schema),
        "ce_obs": _to_df(recs["ce"], ce_schema),
        "step_obs": _to_df(recs["step"], step_schema),
        "prec_obs": _to_df(recs["prec"], prec_schema),
        "prec_bpi_obs": _to_df(recs["pbpi"], pbpi_schema),
        "presence": _to_df(recs["pres"], pres_schema),
    }

    allowed.write_parquet(out_dir / "molecules.parquet")
    for name, df in tables.items():
        df.write_parquet(out_dir / f"{name}.parquet")

    # 4. Also extract held-out `enveda-np-examples` (250 mols) for zero-shot calibration evaluation
    enp_mols_df = structures.filter(pl.col("mol_id").is_in(list(enp_mols))).sort("mol_id").with_columns(
        pl.arange(0, len(enp_mols), dtype=pl.Int32).alias("idx")
    )
    enp_mol_to_idx = dict(zip(enp_mols_df["mol_id"].to_list(), enp_mols_df["idx"].to_list()))
    enp_recs = _extract_group_records(enp_spec, enp_mol_to_idx, require_systematic_pres=False)
    enp_dir = out_dir / "enveda_np_held"
    enp_dir.mkdir(exist_ok=True)
    enp_mols_df.write_parquet(enp_dir / "molecules.parquet")
    for name, key, schema in [
        ("pol_obs", "pol", pol_schema),
        ("adduct_obs", "adduct", add_schema),
        ("ce_obs", "ce", ce_schema),
        ("step_obs", "step", step_schema),
        ("prec_obs", "prec", prec_schema),
        ("prec_bpi_obs", "pbpi", pbpi_schema),
        ("presence", "pres", pres_schema),
    ]:
        _to_df(enp_recs[key], schema).write_parquet(enp_dir / f"{name}.parquet")

    # 5. Pre-extract zero-RDKit graph PhysChem (54) & WL r0-r3 count-FP (4096) for allowed & enveda-np-examples
    graphs = PackedGraphs.open(CORPUS_MOLSTORE)
    mol_ids_arr = allowed["mol_id"].to_numpy().astype(np.int64)
    phys, wl_off, wl_idx, wl_val = extract_physchem_and_wl(graphs, mol_ids_arr, wl_dim=WL_DIM)
    np.save(out_dir / "physchem.npy", phys)
    np.save(out_dir / "wl_off.npy", wl_off)
    np.save(out_dir / "wl_idx.npy", wl_idx)
    np.save(out_dir / "wl_val.npy", wl_val)

    enp_ids_arr = enp_mols_df["mol_id"].to_numpy().astype(np.int64)
    ephys, ewo, ewi, ewv = extract_physchem_and_wl(graphs, enp_ids_arr, wl_dim=WL_DIM)
    np.save(enp_dir / "physchem.npy", ephys)
    np.save(enp_dir / "wl_off.npy", ewo)
    np.save(enp_dir / "wl_idx.npy", ewi)
    np.save(enp_dir / "wl_val.npy", ewv)

    summary = {
        "n_allowed_mols": int(len(allowed)),
        "n_train_mols": int((~allowed["is_val"]).sum()),
        "n_val_mols": int(allowed["is_val"].sum()),
        "h2_overlap": 0,
        "enveda_np_overlap": 0,
        "v4_blocked_overlap": 0,
        "counts": {name: int(len(df)) for name, df in tables.items()},
        "enveda_np_counts": {k: int(len(v)) for k, v in enp_recs.items()},
        "wl_entries_allowed": int(len(wl_idx)),
    }
    receipt.write(out_dir / "manifest.json", summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build V4-clean IonizeBayes sidecar.")
    ap.add_argument("--out", type=Path, default=Path("data/tmp/ionize_bayes_20261129/sidecar"))
    ap.add_argument("--val-frac", type=float, default=0.05)
    args = ap.parse_args()
    with usage.Scope() as scope:
        summary = build_sidecar(args.out, val_frac=args.val_frac)
    summary["usage"] = scope.report()
    receipt.write(args.out / "manifest.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
