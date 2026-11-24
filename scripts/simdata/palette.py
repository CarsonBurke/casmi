"""Discover recurring residual ion and loss formulas from strictly admitted measured NP scans."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from numba import njit, prange
import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import ELEMENT_MASSES, adduct_carrier
from casmi.e2s.isomers import COCONUT, LOTUS
from casmi.forward.data import H_SHIFTS, I_H, I_O, M_H, M_H2O, N_LOSS
from casmi.forward.refit import PreparedFit

PPM = 3e-6
ABS = 0.001
N_IONS = 512
N_LOSSES = 128


@njit(cache=True)
def sorted_formulas(mass, formulas, off):
    sorted_mass, sorted_formulas = np.empty_like(mass), np.empty_like(formulas)
    for lo, hi in zip(off[:-1], off[1:]):
        order = lo + np.argsort(mass[lo:hi])
        sorted_mass[lo:hi], sorted_formulas[lo:hi] = mass[order], formulas[order]
    return sorted_mass, sorted_formulas


@njit(cache=True, parallel=True)
def annotated_residual(rows, owners, adduct, charge, carrier_h, deltas, peak_off, mz, p_n, p_alt,
                       p_kind, molecule, m_formula, mass, formulas, formula_off):
    """Return a selected neutral product for uniquely annotated peaks outside the K3 mass support."""
    off = np.empty(len(rows) + 1, np.int64)
    off[0] = 0
    for i, r in enumerate(rows):
        off[i + 1] = off[i] + peak_off[r + 1] - peak_off[r]
    alt = np.full(off[-1], -1, np.int8)
    for j in prange(len(rows)):
        r, own, ad = rows[j], owners[j], adduct[rows[j]]
        first, end = formula_off[own], formula_off[own + 1]
        masses = mass[first:end]
        parts = formulas[first:end]
        precursor = m_formula[molecule[r]]
        if not len(masses) or abs(charge[r]) != 1:
            continue
        for p in range(peak_off[r], peak_off[r + 1]):
            tol = max(ABS, PPM * mz[p])
            found = -1
            for a in range(min(p_n[p], p_alt.shape[1])):
                f = p_alt[p, a]
                if not f.any() or np.any(f > precursor):
                    continue
                target = deltas[ad, p_kind[p, a]]
                for e in range(len(f)):
                    target += f[e] * ELEMENT_MASSES[e]
                if abs(target - mz[p]) <= tol:
                    if found >= 0:
                        found = -1
                        break
                    found = a
            if found < 0:
                continue
            reached = False
            for k in range(2):
                delta = deltas[ad, k]
                if np.isnan(delta):
                    continue
                add_h = np.sign(charge[r]) if k == 0 else carrier_h[ad]
                for water in range(N_LOSS):
                    for shift in H_SHIFTS:
                        q = mz[p] - delta - shift * M_H + water * M_H2O
                        left = np.searchsorted(masses, q - tol)
                        right = np.searchsorted(masses, q + tol, side="right")
                        for i in range(left, right):
                            if parts[i, I_O] >= water and parts[i, I_H] + shift + add_h >= 2 * water:
                                reached = True
                                break
                        if reached:
                            break
                    if reached:
                        break
                if reached:
                    break
            if not reached:
                alt[off[j] + p - peak_off[r]] = found
    return off, alt


def palette_counts(formulas: np.ndarray, owners: np.ndarray, weight: np.ndarray, limit: int) -> tuple[np.ndarray, np.ndarray]:
    """Prefer recurring residuals seen across multiple distinct structures."""
    unique, inverse = np.unique(formulas, axis=0, return_inverse=True)
    owner_formula = np.unique(np.stack((owners, inverse), axis=1), axis=0)
    counts = np.bincount(owner_formula[:, 1], minlength=len(unique))
    strength = np.bincount(inverse, weights=weight)
    order = np.lexsort((-strength, -counts))
    top = order[(counts[order] >= 3) & unique[order].any(axis=1)][:limit]
    return unique[top], counts[top]


def read(physical, spec_to_pack, peak_off, meta, key_arrays, store_arrays):
    rows = spec_to_pack[physical]
    present = rows >= 0
    rows, owners = rows[present], meta["mol_id"][physical[present]].to_numpy()
    owner_positions = np.searchsorted(store_arrays["owners"], owners)
    if not np.array_equal(store_arrays["owners"][owner_positions], owners):
        raise ValueError("an annotated record addresses an owner missing from the compact fit")
    ad = key_arrays["s_adduct"]
    if not np.array_equal(ad[rows], meta["adduct_id"][physical[present]].to_numpy()):
        raise ValueError("WPack2 uses a different adduct ID assignment")
    off, a = annotated_residual(rows, owner_positions, ad, key_arrays["s_charge"], key_arrays["carrier_h"],
                                key_arrays["adduct_deltas"], peak_off, key_arrays["p_mz"], key_arrays["p_n"],
                                key_arrays["p_alt"], key_arrays["p_kind"], key_arrays["s_mol"], key_arrays["m_formula"],
                                store_arrays["mass"], store_arrays["formulas"], store_arrays["off"])
    kept = np.flatnonzero(a >= 0)
    s = np.searchsorted(off, kept, side="right") - 1
    p = peak_off[rows[s]] + kept - off[s]
    ion = key_arrays["p_alt"][p, a[kept]]
    loss = key_arrays["m_formula"][key_arrays["s_mol"][rows[s]]] - ion
    if loss.min(initial=0) < 0 or loss.max(initial=0) > 255:
        raise ValueError("a recorded alternate does not fit the molecule's formula")
    return ion, loss.astype(np.uint8), owners[s], key_arrays["p_w"][p], len(rows)


def build(fit_dir: Path, resident: Path, out: Path) -> dict:
    from casmi.spectra import AdductVocab

    fit = PreparedFit.open(fit_dir)
    fit.require_whole_source()
    pack = fit.data / "aligned/wpack2"
    spectra = fit.data / "corpus/spectra_store"
    meta = pl.read_parquet(spectra / "meta.parquet", columns=["mol_id", "adduct_id"])
    spec = pl.read_parquet(pack / "spectra.parquet", columns=["spec_id", "mol"])
    pack_owners = pl.read_parquet(pack / "molecules.parquet", columns=["mol_id"])["mol_id"].to_numpy()
    spec_ids = spec["spec_id"].to_numpy()
    if (len(np.unique(spec_ids)) != len(spec_ids) or spec_ids.min() < 0 or spec_ids.max() >= len(meta)
            or not np.array_equal(pack_owners[spec["mol"]], meta["mol_id"][spec_ids].to_numpy())):
        raise ValueError("WPack2 annotations do not address the measured corpus scan order")
    spec_to_pack = np.full(len(meta), -1, np.int32)
    spec_to_pack[spec_ids] = np.arange(len(spec_ids), dtype=np.int32)
    vocab = AdductVocab((spectra / "adducts.txt").read_text().splitlines())
    keys = ("s_adduct", "s_charge", "adduct_deltas", "p_mz", "p_n", "p_alt", "p_kind", "p_w", "s_mol", "m_formula")
    load = lambda p: np.load(p, mmap_mode="r", allow_pickle=False)
    carriers = [adduct_carrier(name)[1] for name in vocab.names]
    arrays = {key: load(pack / f"{key}.npy") for key in keys}
    arrays["carrier_h"] = np.array([(carrier or {}).get("H", 0) for carrier in carriers], dtype=np.int64)
    np_store = fit.data / "e2s/isomers"
    anchors = load(np_store / "anchors/own.npy")
    flags = load(np_store / "flags.npy")
    is_np = (anchors >= 0) & ((flags[anchors] & (COCONUT | LOTUS)) != 0)
    offsets = load(resident / "molecules/formula_off.npy")
    mol_path = resident / "molecules"
    mass, formulas = sorted_formulas(load(mol_path / "formula_mass.npy"), load(mol_path / "formulas.npy"), offsets)
    physical = [s[is_np[meta["mol_id"].to_numpy()[s]]] for s in (fit.train, fit.selection)]
    args = (spec_to_pack, load(pack / "peak_off.npy"), meta, arrays,
            {"mass": mass, "formulas": formulas, "off": offsets, "owners": load(resident / "owner_rows.npy")})
    ion, loss, owner, weight, n = read(physical[0], *args)
    ions, ion_n = palette_counts(ion, owner, weight, N_IONS)
    losses, loss_n = palette_counts(loss, owner, weight, N_LOSSES)
    if not len(ions) or not len(losses):
        raise ValueError("the strict NP fit annotations have no recurring residual formulas")
    np.savez(out / "palette.npz", ions=ions, losses=losses, ion_owners=ion_n, loss_owners=loss_n)

    dev_ions, dev_losses, _, w, n_dev = read(physical[1], *args)
    def matches(draw, bank):
        dtype = f"V{draw.shape[1]}"
        return np.isin(np.ascontiguousarray(draw).view(dtype).ravel(), bank.view(dtype).ravel())

    rescued = matches(dev_ions, ions) | matches(dev_losses, losses)
    return {"fit_np_scans": len(physical[0]), "fit_annotated_scans": n, "fit_residual_peaks": len(ion),
            "selection_np_scans": len(physical[1]), "selection_annotated_scans": n_dev,
            "selection_residual_peaks": len(w), "selection_palette_peaks": int(rescued.sum()),
            "selection_residual_weight": float(w.sum()), "selection_palette_weight": float(w[rescued].sum()),
            "ions": len(ions), "losses": len(losses), "fit": receipt.file_digest(fit_dir / "manifest.json"),
            "resident": receipt.file_digest(resident / "manifest.json"),
            "pack": {f.name: [f.stat().st_size, f.stat().st_mtime_ns] for f in
                     (pack / "spectra.parquet", pack / "molecules.parquet", pack / "peak_off.npy",
                      *(pack / f"{key}.npy" for key in keys))}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "resident", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with usage.Scope() as scope, tempfile.TemporaryDirectory(dir=args.out.parent, prefix=f".{args.out.name}-") as tmp:
        staged = Path(tmp)
        result = build(args.fit, args.resident, staged)
        result.update(usage=scope.report(), source=receipt.source_digests(),
                      output=receipt.file_digest(staged / "palette.npz"))
        receipt.write(staged / "manifest.json", result)
        staged.rename(args.out)
    print(json.dumps({k: v for k, v in result.items() if k not in {"pack", "source"}}, indent=2))


if __name__ == "__main__":
    main()
