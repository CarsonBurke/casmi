"""Seal the Omni fit against the later W1 containment and reserve copy witnesses."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.omni.train import fit_binding
from scripts.iso_rag import c1_census as census
from scripts.iso_rag.reference_guard import copy_components
from scripts.omni_np.assemble import recipe
from scripts.omni_np.reclose import RAG


def registered_copy_components(data: Path) -> tuple[np.ndarray, pl.DataFrame, pl.DataFrame, np.ndarray, np.ndarray, list[Path]]:
    """Reconstruct full physical-library roots from the signed V3 witnesses."""
    root = data / RAG
    issued = root / "fit-input/input.json"
    meta = census.read(issued)
    first = census.checked(root / "c1-fit/census.json", meta["inputs"]["fit_copy_receipt"])
    lib_path = census.checked(data / census.LIBRARY / "meta.parquet", meta["stores"]["reference_store"]["files"]["meta.parquet"])
    mirror_path = census.checked(data / census.ANALOG, meta["inputs"]["analog_guard"])
    library = pl.read_parquet(lib_path, columns=["spec_id", "mol_id", "adduct", "lib", "high_res"])
    exact, registered, registry = census.source_snapshots(data, library, census.read(mirror_path)["guard"]["mirrors"])
    guard = census.checked(data / census.GUARD / "manifest.json", meta["inputs"]["guard"])
    w1_path = census.checked(data / census.W1, census.read(guard)["inputs"][str(census.W1)])
    queries = census.read_queries(w1_path)
    full = census.full_lists(queries, library)
    active = queries.select("qid", "spectra").explode("spectra", empty_as_null=False).rename({"spectra": "spectrum"})
    if full.height != 21_870 or active.height != 6_759 or registry != meta["inputs"]["registered_processed"]:
        raise ValueError("the W1 query scope or processed copy registry changed")
    inputs = [issued, first, lib_path, mirror_path, guard, w1_path]

    w1_stage, cross, selection = (root / p for p in ("eval-w1-input/stage.json", "c1-w1-cross-adduct/census.json",
                                                    "selection/manifest.json"))
    stage_info = census.read(w1_stage)["exact_lane"]
    cross_info, selection_info = (census.read(p)["inputs"] for p in (cross, selection))
    lib_signature = receipt.file_digest(lib_path)
    w1_signature = receipt.file_digest(w1_path)
    for declared, processed, raw in (
            (stage_info["copy_roles"]["source_queries"], stage_info["registered_processed"], stage_info["replay_binding"]["raw_arrays"]),
            (cross_info["source_queries"], cross_info["registered_processed"], cross_info["replay"]["raw_arrays"]),
            (w1_signature, selection_info["registry"], selection_info["replay"]["raw_arrays"])):
        if declared != w1_signature or processed != registry or raw["meta.parquet"] != lib_signature:
            raise ValueError("later containment witnesses do not bind the registered acquisitions")
    if selection_info["guard"] != receipt.file_digest(guard):
        raise ValueError("selection reserve used another exact holdout")

    def table(header: Path, name: str) -> Path:
        path = census.output(header.parent, census.read(header), name)
        inputs.append(path)
        return path

    edges = [
        table(first, "contained-copy-witnesses.parquet"), table(issued, "fit-copy-witnesses.parquet"),
        table(w1_stage, "contained-copy-witnesses.parquet"), table(cross, "contained-copy-witnesses.parquet"),
        table(selection, "copy-witnesses.parquet"),
    ]
    inputs.extend((w1_stage, cross, selection))
    pairs = [pl.read_parquet(path, columns=["query_row", "reference_row"]).to_numpy() for path in edges]
    if any(not np.isin(part[:, 0], full["spectrum"]).all() for part in pairs[2:4]):
        raise ValueError("new W1 containment query endpoints address another roster")
    bridge = root / "open-source-c3-refcheck/manifest.json"
    bridge_info = census.read(bridge)["inputs"]
    inputs.extend((bridge, census.checked(data / "library/library.json", bridge_info["library"])))
    if bridge_info["served_arrays"]["meta.parquet"] != lib_signature:
        raise ValueError("the open-source bridge addresses a different library")
    copies = pl.read_parquet(table(bridge, "copies.parquet")).filter(pl.col("left") < len(library))
    if not copies.select(spec_id="served_spec_id", mol_id="served_mol_id").equals(
            library[copies["left"].to_numpy()].select("spec_id", "mol_id")):
        raise ValueError("the open-source copy bridge has stale physical identities")
    bridged = (pl.read_parquet(table(bridge, "groups.parquet")).filter(pl.col("node_id") < len(library))
               .filter(pl.col("acquisition_group") != pl.col("node_id")).select("acquisition_group", "node_id"))
    relation = np.concatenate([registered, *pairs, bridged.to_numpy()])
    if relation.min() < 0 or relation.max() >= len(library):
        raise ValueError("copy witness rows address a different physical store")
    components = copy_components(exact, relation)

    reserve = np.load(table(selection, "reserved-copy-rows.npy"), allow_pickle=False)
    reserve_source = np.load(table(guard, "selection-scans.npy"), allow_pickle=False)
    return components, full, active, reserve, reserve_source, inputs


def projected(data: Path, parent: Path, archive: Path, terminal: Path, out: Path) -> dict:
    prior = recipe(parent)
    binding = fit_binding(prior)
    manifest_path = Path(prior.sealed_fit)
    old = census.read(manifest_path)
    earlier = census.checked(manifest_path.with_name("copy-closure.json"), old["new_acquisition_components"])
    previous_veto = census.checked(earlier.with_name("blocked-copy-scans.npy"), census.read(earlier)["blocked"])
    inputs = [parent, manifest_path, earlier, previous_veto, archive, terminal]
    components, full, active, reserve, reserve_source, copy_inputs = registered_copy_components(data)
    members_path = Path(prior.groups) / "members.parquet"
    inputs.extend((*copy_inputs, members_path))
    members = pl.read_parquet(members_path)
    live = members["spectra"].explode(empty_as_null=False).to_numpy()

    def overlap(rows: np.ndarray) -> np.ndarray:
        return np.sort(live[np.isin(components[live], np.unique(components[rows]))])

    w1, scored, reserved = overlap(full["spectrum"].to_numpy()), overlap(active["spectrum"].to_numpy()), overlap(reserve)
    if tuple(map(len, (w1, scored, reserved))) != (33, 8, 235) or not np.array_equal(overlap(reserve_source), reserved):
        raise ValueError("copy projections disagree with the independently reviewed counts")
    latest = np.union1d(w1, reserved)
    if len(latest) != 268:
        raise ValueError("the two new embargo populations should be disjoint")
    veto = np.union1d(latest, np.load(previous_veto, allow_pickle=False))
    revised = members.with_columns(pl.col("spectra").list.eval(pl.element().filter(
        ~pl.element().is_in(pl.Series(veto).implode()))))
    retained = revised["spectra"].explode(empty_as_null=False).to_numpy()
    nonempty = members["spectra"].list.len() > 0
    if (len(retained) != len(live) - len(latest) or np.isin(retained, veto).any()
            or not (revised["spectra"].list.len() > 0).equals(nonempty)):
        raise ValueError("the closure must remove only flagged scans and preserve each owner")

    fit_result = census.read(terminal)
    if (fit_result["status"] != "done" or fit_result["archive"] != receipt.file_digest(archive)
            or fit_result["fit_binding"] != binding):
        raise ValueError("V2 trajectory does not bind this archive and fit")
    plan_path = census.checked(archive.with_name("plan.npz"), census.read(archive)["plan"])
    inputs.append(plan_path)
    repeats, tail = divmod(fit_result["step"], fit_result["cycle_steps"])
    with np.load(plan_path, allow_pickle=False) as plan:
        rank, solo = plan["rank.spec"], plan["nll.spec"]
        prefix_rank = plan["rank.spec_off"][plan["rank.m_off"][plan["rank.ends"][tail - 1]]] if tail else 0
        prefix_solo = plan["nll.spec_off"][plan["nll.ends"][tail - 1]] if tail else 0
        impacts = {}
        for label, population in (("w1_scored", scored), ("w1_source", w1), ("reserve", reserved), ("combined", latest)):
            r, n = np.isin(rank, population), np.isin(solo, population)
            impacts[label] = {"eligible": len(population), "used": len(np.union1d(rank[r], solo[n])),
                              "rank_draws": int(repeats * r.sum() + r[:prefix_rank].sum()),
                              "solo_likelihood_draws": int(repeats * n.sum() + n[:prefix_solo].sum())}
    linked = full.filter(pl.Series(np.isin(components[full["spectrum"].to_numpy()], components[w1])))
    counts = {"fit_before": len(live), "fit_after": len(retained), "owners": int(nonempty.sum()),
              "additional_veto": len(latest), "cumulative_veto": len(veto), "v2": impacts,
              "w1_source_qids": linked["qid"].unique().sort().to_list()}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".v3-closure-") as temp:
        stage = Path(temp) / out.name
        groups = stage / "groups"
        groups.mkdir(parents=True)
        revised.write_parquet(groups / "members.parquet")
        for name in ("packed", "spectra", "cands.parquet"):
            (groups / name).symlink_to((Path(prior.groups) / name).resolve(strict=True))
        np.save(stage / "blocked-copy-scans.npy", veto, allow_pickle=False)
        np.savez(stage / "copy-components.npz", scan=retained, root=components[retained])
        proof = {"parent_fit": binding, "counts": counts,
                 "inputs": {str(path): receipt.file_digest(path) for path in inputs},
                 "blocked": receipt.file_digest(stage / "blocked-copy-scans.npy"),
                 "components": receipt.file_digest(stage / "copy-components.npz")}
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
    for name in ("recipe", "archive", "terminal", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    args = ap.parse_args()
    with usage.Scope() as scope:
        counts = projected(Path("data"), args.recipe, args.archive, args.terminal, args.out)
    receipt.write(args.out / "copy-usage.json", scope.report())
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
