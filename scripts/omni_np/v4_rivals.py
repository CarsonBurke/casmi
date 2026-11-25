"""Expand V4's signed donor candidate slate using the archived V3 physical-drawing proofs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from casmi import receipt, usage
from casmi.cache import CACHE
from casmi.compile_cache import grant
from casmi.e2s.kpack import rows_id
from casmi.forward.refit import signed
from scripts.omni_np import fitrows, rivals
from scripts.omni_np.v4_corpus import V4_SCOPE

PRIOR = Path("tmp/omni_np_20261124/rivals-v1")
PRIOR_SHA256 = "38d1ccf9673e45527bdc7e508c3c669d9ccef2e1dbfa0bbfe39fb0b0306a6352"
PRIOR_ENGINE = "c95c56f8c926b114508c3090a8e768c78105eb18c1e94b41aaf1bd30d2592173"
WIDTH = 64
CHEMISTRY = ("casmi.chem", "casmi.e2s.kpack", "casmi.generate.cuts", "casmi.generate.products")


def previous_drawings(data: Path, previous: Path, fit: dict) -> tuple[pl.DataFrame, list[Path]]:
    """Bind prior structural passes to identical physical rows and the unchanged guard definition."""
    proof_path = previous / "manifest.json"
    proof = json.loads(proof_path.read_text())
    packed = rows_id(data / rivals.SUPPORT / "packed")
    if (receipt.file_digest(proof_path)["sha256"] != PRIOR_SHA256
            or proof["source"]["scripts.omni_np.rivals"] != PRIOR_ENGINE
            or proof["packed_rows"] != packed
            or fit["layout"]["kmine_rows_id"] != packed or CACHE.name != "rdkit-2026.03.3"
            or not proof["overlap"] or any(proof["overlap"].values())):
        raise ValueError("the archived zero-overlap rival proof does not bind the V4 packed drawings")
    source = Path(__file__).resolve().parents[2] / "src"
    for module in CHEMISTRY:
        path = source.joinpath(*module.split(".")).with_suffix(".py")
        if receipt.file_digest(path)["sha256"] != proof["source"][module]:
            raise ValueError(f"{module} changed since the archived drawing decisions")
    previous_inputs = {Path(p).resolve(): stamp for p, stamp in proof["inputs"].items()}

    scaffold_path, _ = rivals.PANELS[rivals.SERIES].scaffolds[0]
    scaffold = data / "bench" / scaffold_path.relative_to(rivals.BENCH)
    cuts = sorted((data / fitrows.CORE_STORE).glob("cuts_*.parquet"))
    old_cut_count = sum(p.name.startswith("cuts_") and p.suffix == ".parquet" for p in previous_inputs)
    if not cuts or len(cuts) != old_cut_count:
        raise ValueError("the registered cut shard population changed since V3")
    structural_paths = [data / fitrows.CORE_FEATURES, data / fitrows.NOVEL, scaffold, *cuts]
    roles = [data / rivals.GROUPS / name for name in ("members.parquet", "smiles.parquet", "cands.parquet")]
    roles += [data / rivals.SUPPORT / name for name in ("order.npy", "store.json", "pool.parquet")]
    for path in (*roles, *structural_paths):
        signature = receipt.file_digest(path)
        if previous_inputs.get(path.resolve()) != signature:
            raise ValueError(f"the archived drawing certificate no longer binds {path}")
        if (path in structural_paths and path != data / fitrows.NOVEL
                and fit["inputs"].get(str(path.relative_to(data))) != signature):
            raise ValueError(f"V4's structural guard no longer binds {path}")
    table = signed(previous / "lists.parquet", proof["outputs"]["lists.parquet"])
    groups = signed(previous / "composition.parquet", proof["outputs"]["composition.parquet"])
    certified = (pl.read_parquet(table, columns=["group", "row", "key"])
                 .rename({"key": "metric_key"})
                 .join(pl.read_parquet(groups, columns=["group", "formula"]), on="group", how="left", validate="m:1"))
    if (certified["formula"].null_count() or not len(certified)
            or certified.select(pl.struct("group", "row").n_unique()).item() != len(certified)
            or certified.select(pl.struct("group", "metric_key").n_unique()).item() != len(certified)):
        raise ValueError("the archived candidate certificate has unresolved physical roles")
    return certified, [proof_path, table, groups]


def build(data: Path, corpus: Path, previous: Path, out: Path, workers: int) -> None:
    fit_manifest = corpus / "manifest.json"
    fit = json.loads(fit_manifest.read_text())
    if (fit["scope"] != V4_SCOPE or not fit["report"]["overlap"] or any(fit["report"]["overlap"].values())
            or not fit["layout"]["kmine_prefix_identity"]):
        raise ValueError("V4 rival selection requires the copy-closed donor corpus")
    prior, archive = previous_drawings(data, previous, fit)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with usage.Scope() as scope, TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as tmp:
        staged = Path(tmp)
        summary, paths = rivals.build(data, corpus, staged, workers, WIDTH, prior=prior)
        paths.extend(archive)
        donor_stamp = fit["outputs"]["donor-members.parquet"]
        fit_stamp = receipt.file_digest(fit_manifest)
        sources = receipt.source_digests() | {
            "scripts.omni_np.rivals": receipt.file_digest(Path(rivals.__file__))["sha256"],
            "scripts.omni_np.fitrows": receipt.file_digest(Path(fitrows.__file__))["sha256"],
        }
        report = {
            "format": rivals.FORMAT,
            "scope": "omni-np-v4-rivals",
            "summary": summary,
            "limit": WIDTH,
            "packed_rows": summary["packed_rows"],
            "overlap": summary["overlap"],
            "fitrows": fit_stamp,
            "donor_members": donor_stamp,
            "previous_rivals": receipt.file_digest(archive[0]),
            "inputs": {str(p): receipt.file_digest(p) for p in dict.fromkeys(paths)},
            "outputs": {p.name: receipt.file_digest(p) for p in staged.iterdir()},
            "usage": scope.report(),
            "source": sources,
        }
        receipt.write(staged / "manifest.json", report)
        staged.rename(out)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.data, args.corpus, args.previous or args.data / PRIOR, args.out, grant())


if __name__ == "__main__":
    main()
