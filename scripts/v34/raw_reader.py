"""Standalone V34 physical scores for a supplied full roster, one row per original slot.

Run the staged copy with python -I -B and a separately stored manifest digest.
Only an observation table and a molecule_id/smiles roster are read at inference.
Higher is better within each owner's supplied slate. Values are centered on each
acquisition, then averaged across accepted scans. No candidate generation or ranker.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np

BASE = "12ab76b29783da0bf16b4e15280fb2db465aa060"
MANIFEST = "manifest.json"
SCHEMA = "casmi.v34.raw-reader.v1"
PINS = {
    "assets/forward.pt": "be0e1c8a9b0a58de0ed3f034be82b719be4074365afb7b87b069c2c030103bee",
    "assets/config.json": "545185cdbf6deda6c6d452c8158ea4e3bf5ff2cd8647760eafb338e459d33a3c",
    "assets/conditional.json": "8d2e6058e087109b12288aee2828f25e2f21108cc7d82df99022190f010eb2a7",
    "scripts/v33/physical_grid.py": "57e7028ec5c7c51c2fbd2f1bbbd47c02d1dbf8f06b144625122bf677895868b3",
    "scripts/v33/issue_physical.py": "2cd4d2e33557b34489200b027e5bc2e21cf15769b75855883eae1cf81caba4a4",
    "scripts/v34/slate_model.py": "204cb10326a5fd092a7b2026e73b586ee417b0359c645ba586461a0e5b6a3c38",
    "casmi/v34/physical_grid.py": "3bce61c2d94917aff37328fdae785dc4a605e1ff0960d414388e3c59c5fbedd5",
}
SCORES = ("raw", "conditional", "shared")
OBSERVATIONS = (
    "molecule_id",
    "precursor_mz",
    "ms2_mzs",
    "ms2_normalized_intensities",
    "instrument_type",
    "adduct",
    "ionization_mode",
    "collision_energy_ev",
    "collision_energy_orig",
    "base_peak_intensity",
)


def require(valid, why):
    if not valid:
        raise ValueError(why)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(root):
    files = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), f"Symlink in package: {path}")
        if path.is_file() and path != root / MANIFEST:
            files[path.relative_to(root).as_posix()] = digest(path)
    return files


def verify(root, identity):
    raw = (root / MANIFEST).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == identity, "Changed raw-reader manifest")
    manifest = json.loads(raw)
    require(manifest["schema"] == SCHEMA and manifest["projection_base"] == BASE, "Wrong raw-reader version")
    files = manifest["files"]
    for name, pin in PINS.items():
        require(files.get(name) == pin, f"Wrong physical asset: {name}")
    require(inventory(root) == files, "Package contents differ from manifest")


def _load_forward(root, device):
    import torch

    from casmi.forward.physics_v5 import ForwardPhysicsV5, PhysicsV5Config

    config = json.loads((root / "config.json").read_bytes())
    ckpt = torch.load(root / "forward.pt", map_location="cpu", weights_only=True)
    exclusion = config["oof_exclusion"]
    require(
        json.loads(json.dumps(ckpt["config"])) == config
        and ckpt["step"] == config["fixed_steps"] == 11988
        and not config.get("init_ckpt")
        and exclusion["split_mode"] == "skeleton_disjoint_v1"
        and exclusion["excluded_folds"] == [0, 1]
        and exclusion["n_skeleton_folds"] == 4
        and exclusion["kept_vs_excluded_ik14_overlap"] == exclusion["kept_vs_excluded_skel_overlap"] == 0,
        "Forward FoldA provenance mismatch",
    )
    options = dict(config["model"])
    options["adducts"] = tuple(
        options.get("adducts") or (config["adducts"] if options.get("use_isotope_envelope") else ())
    )
    model = ForwardPhysicsV5(
        PhysicsV5Config(**{f.name: options[f.name] for f in fields(PhysicsV5Config) if f.name in options})
    )
    weights = ckpt["weights"]
    state = {name.removeprefix("_orig_mod."): tensor for name, tensor in weights.items()}
    require(len(state) == len(weights), "Forward parameter collision")
    model.load_state_dict(state, strict=True)
    require(all(torch.isfinite(p).all() for p in model.parameters()), "Nonfinite Forward parameters")
    return model.requires_grad_(False).eval().to(device), config["adducts"]


# Compatibility for callers of the original packed-axis helpers. Keep all
# local imports lazy so the standalone entry verifies its package first.
def _indices(values, upper):
    from casmi.v34.serving import indices

    return indices(values, upper)


def _blocks(groups, owners, rows, limit):
    from casmi.v34.serving import blocks

    return blocks(groups, owners, rows, limit)


def _restore(grid, ids, rows, stride):
    from casmi.v34.serving import restore

    return restore(grid, ids, rows, stride)


class RawReader:
    """Load the authenticated, isolated package once and reuse across full slates."""

    def __init__(self, identity, *, device="cpu"):
        root = Path(__file__).resolve().parent
        verify(root, identity)
        sys.path.insert(0, str(root))
        from casmi.v34 import serving
        from scripts.v33.issue_physical import PhysicalIssuer
        from scripts.v33.physical_grid import score_unique
        from scripts.v34 import slate_model

        for name, module in list(sys.modules.items()):
            if name.split(".")[0] in ("casmi", "scripts") and getattr(module, "__file__", None):
                require(Path(module.__file__).resolve().is_relative_to(root), f"Mixed source tree: {name}")
        require(serving.SCORES == SCORES, "Unexpected physical score columns")
        self.model, self.adducts = _load_forward(root / "assets", device)
        self.device = device
        self.issuer = PhysicalIssuer.load(root / "assets/conditional.json")
        self._score_unique = score_unique
        self._projection = slate_model

    def score_packed(self, store, spectra, scan_groups, slot_owner, slot_rows):
        """Take PackedSpectra scan ids per query and one owner and MolStore row per roster slot."""
        from casmi.v34.serving import plan

        out, schedule = plan(store, spectra, scan_groups, slot_owner, slot_rows)
        for block in schedule:
            if not len(block.ids):
                continue
            grid = self._score_unique(
                self.model,
                store,
                spectra,
                block.ids,
                block.rows,
                self.device,
                graph_first=True,
                fragments=131071,
                instances=511,
            )
            block.write(out, grid, len(spectra.kept), self.issuer, self._projection)
            del grid
        return out

    def pack(self, observations):
        """Apply the serving scan and domain rules with no additional scan count cap."""
        from casmi.v32.input import bag_to_serve_scans, group_rows_to_bags
        from casmi.v33.serve_pipeline import ServeSpectraPacker

        columns = [k for k in OBSERVATIONS if k in observations.columns]
        bags = group_rows_to_bags(observations.select(columns).to_dicts())
        scans = [bag_to_serve_scans(bag) for bag in bags]
        packed, groups, _, _ = ServeSpectraPacker(adduct_vocab=self.adducts).pack_chunk(
            scans, max_scans_per_bag=max(map(len, scans), default=1)
        )
        return packed, groups, {bag.molecule_id: i for i, bag in enumerate(bags)}

    def score(self, spectra_path, roster_path, cache):
        import polars as pl

        from casmi.v33.serve_pipeline import ServeMolCache

        schema = pl.read_parquet_schema(spectra_path)
        require(set(OBSERVATIONS[:4]) <= schema.keys(), "Missing required acquisition columns")
        obs = pl.read_parquet(spectra_path, columns=[k for k in OBSERVATIONS if k in schema])
        roster = pl.read_parquet(roster_path, columns=["molecule_id", "smiles"])
        for frame, col in ((obs, "molecule_id"), (roster, "molecule_id"), (roster, "smiles")):
            require(
                frame.height
                and frame[col].null_count() == 0
                and (frame[col].cast(pl.String).str.strip_chars() != "").all(),
                f"Missing {col}",
            )
        obs = obs.with_columns(pl.col("molecule_id").cast(pl.String))
        spectra, groups, owners = self.pack(obs)
        owner = (
            roster["molecule_id"]
            .cast(pl.String)
            .str.strip_chars()
            .replace_strict(owners, default=-1)
            .to_numpy()
        )
        require(np.all(owner >= 0), "Candidate for unknown query")
        smiles = roster["smiles"].str.strip_chars().to_list()
        mols = ServeMolCache(store_root=cache, workers=1, use_heavy_3cut=False)
        try:
            mols.ensure_smiles(smiles)
            rows = np.fromiter(map(mols.smi_to_row.__getitem__, smiles), dtype=np.int64)
            scores = self.score_packed(mols.view(), spectra, groups, owner, rows)
        finally:
            mols.close()
        return roster.with_row_index("slot").hstack(pl.DataFrame(scores, nan_to_null=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-sha256", required=True)
    for name in ("spectra", "roster", "cache", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    require(not args.output.exists(), "Output already exists")
    require(not args.cache.resolve().is_relative_to(root), "Use an external cache")
    require(not args.output.resolve().is_relative_to(root), "Use an external output")
    os.environ["CASMI_CACHE_ROOT"] = str(args.cache.resolve())
    os.environ["NUMBA_CACHE_DIR"] = str(args.cache.resolve() / "numba")
    reader = RawReader(args.manifest_sha256, device=args.device)
    scores = reader.score(args.spectra, args.roster, args.cache / "graphs")
    scores.write_parquet(args.output)
    print(json.dumps({"slots": len(scores), "unsupported": int((scores["n_scans"] == 0).sum())}))


if __name__ == "__main__":
    main()
