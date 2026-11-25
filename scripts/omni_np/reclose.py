"""Project signed Omni coverage onto the newly certified copy components."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.forward.refit import signed
from casmi.omni.train import fit_binding
from scripts.iso_rag import c1_census as census
from scripts.iso_rag.reference_guard import copy_components
from scripts.omni_np.assemble import recipe

RAG = Path("tmp/iso_rag_20261124")


def project(data: Path, source: Path, v1_plan: Path, out: Path) -> dict:
    prior = recipe(source)
    parent = fit_binding(prior)
    fit_file = Path(prior.sealed_fit)
    old = json.loads(fit_file.read_text())
    root = data / RAG / "fit-input"
    published = root / "input.json"
    info = census.read(published)
    impact_path = data / RAG / "fit-impact/manifest.json"
    impact = census.read(impact_path)
    if impact["inputs"]["fit"] != receipt.file_digest(published) or impact["format"] != "iso-rag-fit-impact-v1":
        raise ValueError("the exposure report does not bind the supplied copy replay")
    witness = signed(root / "held-copy-witnesses.parquet", info["outputs"]["held-copy-witnesses.parquet"])
    contained = signed(root / "fit-copy-witnesses.parquet", info["outputs"]["fit-copy-witnesses.parquet"])
    old_fit = data / RAG / "c1-fit/census.json"
    signed(old_fit, info["inputs"]["fit_copy_receipt"])
    previous = census.output(old_fit.parent, census.read(old_fit), "contained-copy-witnesses.parquet")
    mirror_path = signed(data / census.ANALOG, info["inputs"]["analog_guard"])
    mirror = census.read(mirror_path)["guard"]["mirrors"]
    library = signed(data / census.LIBRARY / "meta.parquet", info["stores"]["reference_store"]["files"]["meta.parquet"])
    members_input = signed(Path(prior.groups) / "members.parquet", info["inputs"]["fit_members"])
    lib = pl.read_parquet(library, columns=["spec_id", "mol_id"])
    exact, series, registered = census.source_snapshots(data, lib, mirror)
    if registered != info["inputs"]["registered_processed"]:
        raise ValueError("series copy witnesses differ from those used by the exposure audit")
    pairs = [pl.read_parquet(path, columns=["query_row", "reference_row"]).to_numpy() for path in (previous, contained)]
    components = copy_components(exact, np.concatenate([series, *pairs]))

    members = pl.read_parquet(members_input)
    fit_scans = members["spectra"].explode(empty_as_null=False).to_numpy()
    found = pl.read_parquet(witness, columns=["panel", "fit_row"])
    expected = {row["panel"]: row["all_sealed_backbone_fit_scans"] for row in info["new_held_copy_exposures"]}
    blocked = {}
    for panel, part in found.group_by("panel"):
        roots = np.unique(components[part["fit_row"].to_numpy()])
        blocked[panel[0]] = np.sort(fit_scans[np.isin(components[fit_scans], roots)])
    if {k: len(v) for k, v in blocked.items()} != expected:
        raise ValueError("independent component projection disagrees with the signed exposure report")
    veto = np.unique(np.concatenate(list(blocked.values())))
    revised = members.with_columns(pl.col("spectra").list.eval(
        pl.element().filter(~pl.element().is_in(pl.Series(veto).implode()))))
    retained = revised["spectra"].explode(empty_as_null=False).to_numpy()
    if len(fit_scans) - len(retained) != len(veto) or np.isin(retained, veto).any():
        raise ValueError("the copy projection is not an exact scan-only subtraction")
    with np.load(v1_plan, allow_pickle=False) as plan:
        used = np.r_[plan["rank.spec"], plan["nll.spec"]]
    counts = {"fit_before": len(fit_scans), "fit_after": len(retained),
              "owners_with_scans_after": int((revised["spectra"].list.len() > 0).sum()), "veto": len(veto),
              "v1_plan_draws_on_veto": int(np.isin(used, veto).sum()),
              "v1_plan_distinct_veto_scans": int(np.isin(veto, used).sum()),
              "by_panel": {k: v.tolist() for k, v in blocked.items()},
              "w1_source_qids": impact["counts"]["w1_source_copy_qids"],
              "w1_scored_qids": impact["counts"]["w1_scored_copy_qids"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".copy-closed-") as tmp:
        stage = Path(tmp) / out.name
        groups = stage / "groups"
        groups.mkdir(parents=True)
        revised.write_parquet(groups / "members.parquet")
        for name in ("packed", "spectra", "cands.parquet"):
            (groups / name).symlink_to((Path(prior.groups) / name).resolve(strict=True))
        np.save(stage / "blocked-copy-scans.npy", veto, allow_pickle=False)
        proof = {"parent_fit": parent, "counts": counts,
                 "inputs": {str(p): receipt.file_digest(p) for p in (published, impact_path, witness, contained,
                                                                      old_fit, previous, mirror_path, members_input, v1_plan)},
                 "blocked": receipt.file_digest(stage / "blocked-copy-scans.npy")}
        receipt.write(stage / "copy-closure.json", proof)
        receipt.write(stage / "manifest.json", old | {
            "training": old["training"] | {"members": receipt.file_digest(groups / "members.parquet")},
            "new_acquisition_components": receipt.file_digest(stage / "copy-closure.json"),
        })
        policy = Path(prior.unit_coverage)
        (stage / "coverage.npz").symlink_to(policy.resolve(strict=True))
        receipt.write(stage / "coverage.json", census.read(policy.with_suffix(".json")) |
                      {"fit_binding": receipt.file_digest(stage / "manifest.json")})
        cfg = replace(prior, groups=str(out / "groups"), sealed_fit=str(out / "manifest.json"),
                      edges=str(out / "edges.npz"), edges_base=str(prior.edges_path()), unit_coverage=str(out / "coverage.npz"))
        receipt.write(stage / "recipe.json", asdict(cfg))
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--recipe", type=Path, required=True)
    ap.add_argument("--v1-plan", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    with usage.Scope() as scope:
        counts = project(args.data, args.recipe, args.v1_plan, args.out)
    receipt.write(args.out / "copy-usage.json", scope.report())
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()
