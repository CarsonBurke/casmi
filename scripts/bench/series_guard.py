"""Publish the joint key, scaffold and acquisition guard for both development panels."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.cache import locked
from casmi.data.mirrors import Mirrors, groups, is_copy
from scripts.bench.series import c2_fit_rows


def frozen(path: Path, name: str) -> pl.DataFrame:
    manifest = json.loads((path / "manifest.json").read_text())
    table = path / name
    if receipt.file_digest(table) != manifest["outputs"][name]:
        raise ValueError(f"frozen input changed: {table}")
    return pl.read_parquet(table)


def build(data: Path, panels: list[Path], processed: list[Path], out: Path) -> dict:
    roots = data / "corpus/structures.parquet"
    sig = receipt.file_digest(roots)
    scaffold_path = data / f"tmp/e2s_20261109/scaffolds_{sig['sha256'][:16]}.parquet"
    corpus = pl.read_parquet(scaffold_path)
    owners = pl.concat([frozen(p, "queries.parquet").select("key", "scaffold").with_columns(
        panel=pl.lit(p.parent.name)
    ) for p in panels])
    if owners["key"].is_duplicated().any() or owners["scaffold"].is_duplicated().any():
        raise ValueError("the two development arms overlap by owner or scaffold")
    members = corpus.join(owners.select("scaffold", "panel"), on="scaffold", validate="m:1").sort("mol_id")
    if not owners["key"].is_in(members["key"].implode()).all():
        raise ValueError("a target key is absent from its held scaffold family")
    scaffold = owners.select("scaffold", "panel").sort("scaffold")
    store = data / "library/spectra_store"
    reference = (
        pl.read_parquet(store / "meta.parquet", columns=["spec_id", "mol_id"])
        .with_row_index("spectrum_row").cast({"spectrum_row": pl.Int64})
    )
    direct = reference["mol_id"].is_in(members["mol_id"].implode()).to_numpy()
    mirror = Mirrors.open(store, data / "library/mirrors")
    pairs = mirror.pairs()
    keep = is_copy(pairs, n_min=1)
    component = groups(len(reference), pairs["a"][keep], pairs["b"][keep])
    recorded = np.isin(component, component[direct])
    extra = np.zeros(len(reference), bool)
    for directory in processed:
        more = frozen(directory, "extra-reference-scans.parquet")
        rows = more["spectrum_row"].to_numpy()
        if not more["spec_id"].equals(reference["spec_id"].gather(rows)):
            raise ValueError(f"processed veto ordinals disagree with {store}")
        extra |= np.isin(component, component[rows])
    veto = reference.filter(pl.Series(recorded | extra))

    fit = c2_fit_rows(data)
    total = fit.join(veto.select("spectrum_row"), on="spectrum_row", how="semi").height
    direct_ref = reference.filter(pl.Series(direct))
    measured = direct_ref.join(fit, on="spectrum_row", how="semi").join(
        members, on="mol_id", validate="m:1"
    )
    direct_counts = (
        members.group_by("scaffold", "panel").agg(corpus_keys=pl.len())
        .join(measured.group_by("scaffold").len(name="direct_c2_scans"), on="scaffold", how="left", validate="1:1")
        .with_columns(pl.col("direct_c2_scans").fill_null(0))
        .sort(["direct_c2_scans", "scaffold"], descending=[True, False])
    )
    frames = {"held-scaffolds": scaffold, "held-corpus": members, "held-reference-scans": veto,
              "scaffold-counts": direct_counts}
    for name, frame in frames.items():
        frame.write_parquet(out / f"{name}.parquet")
    return {
        "guards": ["metric key", "exact stereo-free typed Murcko scaffold", "reference scan"],
        "panels": {str(p): receipt.file_digest(p / "manifest.json") for p in panels},
        "processed": {str(p): receipt.file_digest(p / "manifest.json") for p in processed},
        "corpus": sig, "scaffold_cache": receipt.file_digest(scaffold_path),
        "reference": receipt.file_digest(store / "meta.parquet"),
        "scaffolds": len(scaffold), "measured_keys": len(members), "reference_scans": len(veto),
        "c2_fit": len(fit), "c2_direct_veto": len(measured), "c2_total_veto": total,
        "c2_copy_additions": total - len(measured),
        "top_scaffolds": direct_counts.head(10).to_dicts(),
        "outputs": {p.name: receipt.file_digest(p) for p in sorted(out.glob("*.parquet"))},
        "source": receipt.source_digests(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--panel", type=Path, action="append", required=True)
    parser.add_argument("--processed", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with locked(out.with_name(f".{out.name}.lock")):
        if out.exists():
            raise FileExistsError(out)
        with tempfile.TemporaryDirectory(prefix=f".{out.name}.", dir=out.parent) as stage:
            with usage.Scope(whole=True, interval=0.05) as scope:
                report = build(args.data.resolve(), [p.resolve() for p in args.panel],
                               [p.resolve() for p in args.processed], Path(stage))
            receipt.write(Path(stage) / "manifest.json", report | {"scope": scope.report()})
            Path(stage).rename(out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
