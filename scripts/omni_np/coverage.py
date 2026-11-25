"""Publish the physical mass/adduct policy for the sealed Omni continuation."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.e2s.isomers import COCONUT, LOTUS
from casmi.omni.train import corpus_adducts, fit_binding
from scripts.omni_np.assemble import recipe

# Rows are ordinary public, public ≥550 Da, and public NP ≥550 Da.
CUMULATIVE = [[.60, .83, .94], [.34, .55, .78], [.24, .48, .75]]


def build(source: Path, out: Path, *, epochs: float = 5.) -> None:
    base = recipe(source)
    fit = fit_binding(base)
    structures = Path("data/corpus/structures.parquet")
    masses = pl.read_parquet(structures, columns=["mol_id", "mass"]).sort("mol_id")
    anchor_path, flag_path = Path("data/e2s/isomers/anchors/own.npy"), Path("data/e2s/isomers/flags.npy")
    own = np.load(anchor_path, mmap_mode="r")
    flags = np.load(flag_path, mmap_mode="r")
    if not np.array_equal(masses["mol_id"].to_numpy(), np.arange(len(own))):
        raise ValueError("the mass and NP stores index different owners")
    heavy = masses["mass"].to_numpy() >= 550
    np_member = (own >= 0) & ((flags[np.maximum(own, 0)] & (COCONUT | LOTUS)) != 0)
    tier = heavy.astype(np.int8) + (heavy & np_member)
    ions = Path(base.groups) / "spectra/adduct_id.npy"
    adduct = np.load(ions, mmap_mode="r")
    vocab = corpus_adducts()
    if adduct.min() < 0 or adduct.max() >= len(vocab):
        raise ValueError("packed spectra do not match the native adduct vocabulary")
    minor = [name not in ("[M+H]+", "[M-H]-") for name in vocab]
    out.mkdir(parents=True, exist_ok=False)
    policy = out / "coverage.npz"
    np.savez(policy, tier=tier, adduct=adduct, minor=minor, cumulative=CUMULATIVE)
    manifest = json.loads(Path(base.sealed_fit).read_text())
    edge_base = base.edges_base if "likelihood_parent" in manifest else str(base.edges_path())
    cfg = replace(base, unit_coverage=str(policy), unit_epochs=epochs, edges=str(out / "edges.npz"), edges_base=edge_base)
    receipt.write(out / "recipe.json", asdict(cfg))
    receipt.write(out / "coverage.json", {"fit_binding": fit, "policy": receipt.file_digest(policy),
                                          "inputs": {str(p): receipt.file_digest(p) for p in (source, structures, anchor_path, flag_path, ions)},
                                          "heavy_mass_cut": 550, "adducts": list(vocab), "cumulative": CUMULATIVE})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recipe", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=float, default=5.)
    args = ap.parse_args()
    with usage.Scope() as scope:
        build(args.recipe, args.out, epochs=args.epochs)
    receipt.write(args.out / "coverage-usage.json", scope.report())


if __name__ == "__main__":
    main()
