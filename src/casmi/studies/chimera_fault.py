"""Frozen physical fault-isolation protocol and truth-blind resource inventory.

This module does not rank candidates, read target labels, or change either
frozen 299-candidate policy. A later additive scorer must consume this protocol
and the full, policy-filtered route tables. Empirical transfer requires measured
seed ownership or a separately verified correspondence; generic analog mass
coincidence is never called verified transfer.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger

from casmi.chem import ELECTRON, MONOISOTOPIC, parse_adduct
from casmi.molstore import MolStore, mol_cache
from casmi.studies.chimera_fresh_scores import FRESH, POLICIES, ROOT, core_digest, physical_union, receipt
from casmi.studies.chimera_reach import Substituent, capped_submol, combine
from casmi.studies.chimera_readout import atomic_json, atomic_parquet, bind, verify

PROTOCOL = {
    "version": "one-site-physical-fault-v1",
    "scope": "separate pre-ranking diagnostic; no frozen-policy replacement or new-only route-free PoE extra",
    "target_access": "none; queries projected to qid/spectra only; no truth/rank selection",
    "routes": "admitted qid/SMILES, c3_all, seed_rank1..20, policy-permitted M0 or M0/M1",
    "fragmentation": "complete connected atom sets with one or two boundary cuts; no partial truncation",
    "masses": "sum actual parent isotope masses and explicit+implicit H counts; never cap a cut fragment",
    "isotopes": "canonicalization removes stereo explicitly but preserves isotope labels; source isotope loss is an invariant failure",
    "neutral_H_mass": MONOISOTOPIC["H"],
    "mass_tolerance_Da": .02,
    "gaussian_sigma_Da": .01,
    "conserved_atom_set_mass_tolerance_Da": .01,
    "neutral_H_offsets": [-2, -1, 0, 1, 2],
    "adduct": "parsed monomer |charge|1 ion_mz with electron correction once; identical adduct/polarity for transfer",
    "peak_cleaning": {"precursor_exclusion_Da": 1.6, "relative_noise": .01, "centroid_distance_Da": .05},
    "peak_weights": "sqrt cleaned intensity, normalize within acquisition; equal acquisition mean",
    "unshifted": "seed atoms disjoint removed group; exact mapped candidate physical fragment and mass required",
    "shifted_transfer": "all old group plus retained anchor -> same retained atoms plus all new group; actual delta mass verified",
    "H_replacement": "empty new group is explicit; retained attachment anchor still required",
    "new_channel": "actual candidate physical fragment contains retained attachment and >=1 new atom; query weight unexplained by all seed fragments",
    "primary_score": "0.5 core query coverage + 0.5 new unexplained query coverage",
    "aggregation": "per-query-peak maximum over assignments/H offsets; max permitted physical route; deterministic route_id tie",
    "empirical_transfer": "independent diagnostic; exact measured-seed ownership or explicit verified analog correspondence only",
    "analog_rows": "bound top8 sim>=.35, order qid/sim-desc/mol_id/lib_row; sim-squared source weights; no global seed-spectrum shift",
    "metadata": "donor rank scores, seed percentiles, local/common flags, counts and source availability diagnostic only",
    "unsupported": "record acquisition/structure failures; no favorable default or removal from evaluation",
    "old_new_pool": "all admitted candidates, including zero-spectrum/unsupported cases; no rank truncation",
    "known_limit": "same actual fragment masses can leave positional isomers tied; no tie-free claim",
}


def atom_signature(atom) -> tuple:
    return atom.GetAtomicNum(), atom.GetIsotope(), atom.GetFormalCharge(), atom.GetIsAromatic(), atom.GetTotalNumHs()


def physical_smiles(mol) -> str:
    Chem.RemoveStereochemistry(mol)
    # isomericSmiles=False would also suppress isotope labels.
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def parent_atom_masses(mol) -> np.ndarray:
    table = Chem.GetPeriodicTable()
    values = []
    for atom in mol.GetAtoms():
        mass = (table.GetMassForIsotope(atom.GetAtomicNum(), atom.GetIsotope()) if atom.GetIsotope()
                else MONOISOTOPIC[atom.GetSymbol()])
        values.append(mass + atom.GetTotalNumHs() * MONOISOTOPIC["H"])
    return np.asarray(values, np.float64)


def adduct_eligible(name: str) -> bool:
    adduct = parse_adduct(name)
    return bool(adduct and adduct.n_mol == 1 and abs(adduct.charge) == 1)


def transfer_adducts_match(left: str, right: str) -> bool:
    return left == right and adduct_eligible(left)


def adduct_id_eligible(ident: int, allowed: list[bool]) -> bool:
    return 0 <= ident < len(allowed) and allowed[ident]


def bonds(mol, labels: list[int] | None = None) -> dict:
    labels = list(range(mol.GetNumAtoms())) if labels is None else labels
    return {tuple(sorted((labels[b.GetBeginAtomIdx()], labels[b.GetEndAtomIdx()]))): str(b.GetBondType())
            for b in mol.GetBonds()}


def route_atom_map(route: dict) -> dict:
    """Validate the generator's full map against exact parent/product chemistry.

    Capped core reconstruction validates provenance only. Fragment masses always
    come from the untouched parent molecules, with their own isotope/H counts.
    Returned labels follow the EXACT canonical SMILES parser order used by cache.
    """
    seed = Chem.MolFromSmiles(route["seed_smiles"])
    mapped = Chem.MolFromSmiles(route["product_mapped_smiles"])
    if seed is None or mapped is None:
        raise ValueError("unparseable routed molecule")
    keep, old = set(route["core_parent_atoms"]), set(route["removed_parent_atoms"])
    if keep & old or keep | old != set(range(seed.GetNumAtoms())) or not old or not keep:
        raise ValueError("routed parent atom partition is incomplete")
    anchor, attach, root = (route[c] for c in ("cut_anchor_parent", "attachment_parent", "cut_root_parent"))
    if anchor not in keep or attach not in keep or root not in old:
        raise ValueError("routed root/attachment is outside its declared partition")
    boundary = [(a, b) for a, b in bonds(seed) if (a in keep) != (b in keep)]
    if len(boundary) != 1 or set(boundary[0]) != {root, anchor} or bonds(seed)[boundary[0]] != "SINGLE":
        raise ValueError("route is not the declared one-site single-bond substitution")
    labels = [a.GetAtomMapNum() for a in mapped.GetAtoms()]
    if len(set(labels)) != len(labels) or any(x <= 0 for x in labels):
        raise ValueError("product atom labels are missing or repeated")
    lookup = {x: a for x, a in zip(labels, mapped.GetAtoms(), strict=True)}
    new_group = Chem.MolFromSmiles(route["new_group_smiles"]) if route["new_group_smiles"] else None
    new_labels = set(range(10000, 10000 + (new_group.GetNumAtoms() if new_group else 0)))
    if set(labels) != {i + 1 for i in keep} | new_labels:
        raise ValueError("product atom labels do not exactly cover retained and new atoms")
    for i in keep:
        before = atom_signature(seed.GetAtomWithIdx(i))
        after = atom_signature(lookup[i + 1])
        expected_h = before[-1] + int(i == anchor) - int(new_group is not None and i == attach)
        if before[:-1] != after[:-1] or after[-1] != expected_h:
            raise ValueError("retained atom element/isotope/charge/H changed outside the declared weld")
    if new_group:
        for i, atom in enumerate(new_group.GetAtoms()):
            before, after = atom_signature(atom), atom_signature(lookup[10000 + i])
            if before[:-1] != after[:-1] or after[-1] != before[-1] - int(i == 0):
                raise ValueError("new-group atom element/isotope/charge/H differs")
    expected_bonds = {tuple(sorted((a + 1, b + 1))): kind for (a, b), kind in bonds(seed).items()
                      if a in keep and b in keep}
    if new_group:
        expected_bonds |= {tuple(sorted((a + 10000, b + 10000))): kind
                           for (a, b), kind in bonds(new_group).items()}
        expected_bonds[tuple(sorted((attach + 1, 10000)))] = "SINGLE"
    if bonds(mapped, labels) != expected_bonds:
        raise ValueError("mapped product bonds differ from the retained core and declared weld")
    core, remap = capped_submol(seed, keep, (anchor,))
    if remap[attach] != route["attachment_core"]:
        raise ValueError("attachment core index differs from parent atom map")
    marker = Chem.Mol(core)
    marker.GetAtomWithIdx(remap[attach]).SetAtomMapNum(1)
    if physical_smiles(marker) != route["core_smiles"]:
        raise ValueError("stored core differs from the authoritative parent isotope/H graph")
    group = (Substituent.from_mol(new_group) if new_group else Substituent("", (), 0., False, True))
    reconstructed = combine(core, (remap[attach],), (group,))
    if reconstructed is None or physical_smiles(reconstructed) != route["smiles"]:
        raise ValueError("routed core and group do not reconstruct the admitted physical product")
    plain = Chem.Mol(mapped)
    for atom in plain.GetAtoms():
        atom.SetAtomMapNum(0)
    canonical = physical_smiles(plain)
    if canonical != route["smiles"]:
        raise ValueError("mapped product is not the exact admitted SMILES")
    order = json.loads(plain.GetProp("_smilesAtomOutputOrder"))
    parsed = Chem.MolFromSmiles(canonical)
    if sorted(order) != list(range(plain.GetNumAtoms())) or len(order) != parsed.GetNumAtoms():
        raise ValueError("canonical product atom order is not bijective")
    if any(atom_signature(parsed.GetAtomWithIdx(i)) != atom_signature(plain.GetAtomWithIdx(j))
           for i, j in enumerate(order)):
        raise ValueError("canonical product isotope/H multiset changed")
    canonical_labels = [labels[i] for i in order]
    if bonds(parsed, canonical_labels) != expected_bonds:
        raise ValueError("canonical product bond map changed")
    seed_mass = float(parent_atom_masses(seed).sum() - Chem.GetFormalCharge(seed) * ELECTRON)
    product_mass = float(parent_atom_masses(parsed).sum() - Chem.GetFormalCharge(parsed) * ELECTRON)
    # Source mass tables and isotope masses may differ below the ppm resolution.
    if not math.isclose(seed_mass, route["seed_mass"], abs_tol=1e-5, rel_tol=0.) \
            or not math.isclose(product_mass - seed_mass, route["product_mass_shift"], abs_tol=1e-5, rel_tol=0.):
        raise ValueError("authoritative parent isotope/H masses differ from route masses")
    return {"canonical_labels": canonical_labels, "seed_atom_mass": parent_atom_masses(seed),
            "product_atom_mass": parent_atom_masses(parsed), "new_labels": sorted(new_labels)}


def permitted_routes(rows: pl.DataFrame, routes: pl.LazyFrame, policy: str) -> pl.DataFrame:
    selected = routes.filter((pl.col("scope") == "c3_all") & pl.col("mechanism").is_in(POLICIES[policy])
                             & pl.col("seed_rank").is_between(1, 20)).join(
                                 rows.select("qid", "smiles").lazy(), on=["qid", "smiles"], how="semi")
    result = selected.collect(engine="streaming").sort("qid", "smiles", "route_id")
    if result.select("qid", "route_id").is_duplicated().any():
        raise ValueError("duplicate physical route ID; do not add its intensity twice")
    covered = result.select("qid", "smiles").unique()
    if rows.select("qid", "smiles").join(covered, on=["qid", "smiles"], how="anti").height:
        raise ValueError(f"{policy}: an admitted candidate has no permitted physical route")
    return result


@lru_cache(maxsize=4096)
def molecule_size(smiles: str) -> tuple[int, int]:
    mol = Chem.MolFromSmiles(smiles)
    return (mol.GetNumAtoms(), mol.GetNumBonds()) if mol else (0, 0)


def sizes_chunk(smiles: list[str]) -> list[tuple[int, int]]:
    RDLogger.DisableLog("rdApp.*")
    return [molecule_size(s) for s in smiles]


def query_inventory(args) -> pl.DataFrame:
    manifest = json.loads((args.source / "manifest.json").read_text())
    qids = sorted(int(k.rsplit("_", 1)[1]) for k in manifest["task_bindings"])
    queries = pl.scan_parquet(args.queries)
    if "qid" not in queries.collect_schema().names():
        queries = queries.with_row_index("qid")
    queries = queries.select("qid", "spectra").filter(pl.col("qid").is_in(qids)).collect()
    if len(queries) != 1146 or queries["qid"].n_unique() != len(queries):
        raise ValueError("full eligible query acquisition projection is missing")
    meta = pl.read_parquet(args.spectra / "meta.parquet", columns=["adduct_id", "precursor_mz"])
    offsets = np.load(args.spectra / "peak_off.npy", mmap_mode="r")
    adducts = (args.spectra / "adducts.txt").read_text().split("\n")
    eligible = [adduct_eligible(name) for name in adducts]
    rows = []
    for qid, specs in queries.iter_rows():
        if len(offsets) != len(meta) + 1 or any(s < 0 or s >= len(meta) for s in specs):
            raise ValueError("query acquisition row is outside the bound spectrum store")
        ok = [s for s in specs if adduct_id_eligible(int(meta["adduct_id"][s]), eligible)]
        rows.append({"qid": qid, "acquisitions": len(specs), "eligible_acquisitions": len(ok),
                     "empty_raw_acquisitions": sum(offsets[s + 1] == offsets[s] for s in specs),
                     "raw_peaks": sum(int(offsets[s + 1] - offsets[s]) for s in specs),
                     "eligible_raw_peaks": sum(int(offsets[s + 1] - offsets[s]) for s in ok)})
    return pl.DataFrame(rows).cast({"qid": pl.UInt32}).sort("qid")


def cache_prefix(cache) -> tuple[dict, pl.LazyFrame]:
    paths = sorted((cache.root / "index").glob("*.parquet"))
    index = pl.scan_parquet(paths) if paths else pl.DataFrame(schema=cache.INDEX_SCHEMA).lazy()
    snapshot = {"root": str(cache.root.resolve()), "generation": cache.generation(),
                "index_parts": bind(paths), "committed_rows": index.select(pl.len()).collect().item()}
    return snapshot, index


def verify_cache_prefix(cache, snapshot: dict) -> None:
    if str(cache.root.resolve()) != snapshot["root"]:
        raise ValueError("molecule cache root changed during inventory")
    verify(snapshot["index_parts"])
    if snapshot["generation"] is not None and cache.generation() != snapshot["generation"]:
        raise ValueError("molecule cache lineage/reset changed during inventory")


def inventory(args) -> dict:
    generation = receipt(args.source / "report.json")
    if generation["queries"] != 1146:
        raise ValueError("inventory requires complete all-C3 generation")
    policies = {p: pl.read_parquet(args.source / p / "new_rows.parquet") for p in POLICIES}
    union = physical_union(policies)
    seeds, group_ids, summaries = set(), set(), {}
    raw_routes = pl.scan_parquet(args.source / "routes.parquet")
    for policy, rows in policies.items():
        routes = permitted_routes(rows, raw_routes, policy)
        # Preserve every map/group field, rather than rebuilding a lossy route sketch.
        atomic_parquet(args.out / f"{policy}_routes.parquet", routes)
        seeds.update(routes["seed_smiles"])
        group_ids.update(routes["group_id"])
        counts = routes.group_by("qid", "smiles").len()["len"]
        summaries[policy] = {"rows": rows.height, "core_sha256": core_digest(rows), "routes": routes.height,
                             "routes_per_candidate_median": counts.median(), "routes_per_candidate_max": counts.max(),
                             "nonzero_product_shift_routes": routes.filter(pl.col("product_mass_shift").abs() > .01).height,
                             "H_replacement_routes": routes.filter(pl.col("new_group_smiles") == "").height,
                             "isotope_seed_routes": routes.filter(pl.col("seed_smiles").str.contains(r"\[\d+[A-Z]")).height,
                             "isotope_mapped_product_routes": routes.filter(pl.col("product_mapped_smiles").str.contains(r"\[\d+[A-Z]")).height}
    groups = pl.scan_parquet(args.source / "groups.parquet").filter(pl.col("group_id").is_in(sorted(group_ids)))
    groups = groups.collect(engine="streaming")
    atomic_parquet(args.out / "groups.parquet", groups)
    query_resources = query_inventory(args)
    atomic_parquet(args.out / "query_resources.parquet", query_resources)
    analogs = (pl.read_parquet(args.analogs).filter(pl.col("sim") >= .35)
               .sort(["qid", "sim", "mol_id", "lib_row"], descending=[False, True, False, False])
               .group_by("qid", maintain_order=True).head(8))
    analogs = analogs.join(query_resources.select("qid"), on="qid", how="semi")
    atomic_parquet(args.out / "analog_rows.parquet", analogs)
    smiles = sorted(seeds | set(union["smiles"]))
    chunks = [smiles[i:i + 256] for i in range(0, len(smiles), 256)]
    with mp.get_context("forkserver").Pool(args.workers) as pool:
        sizes = [x for chunk in pool.imap(sizes_chunk, chunks) for x in chunk]
    molecules = pl.DataFrame({"smiles": smiles, "atoms": [x[0] for x in sizes], "bonds": [x[1] for x in sizes]})
    cache = mol_cache()
    snapshot, index = cache_prefix(cache)
    found = index.join(molecules.select("smiles").lazy(), on="smiles", how="semi").collect()
    molecules = molecules.join(found, on="smiles", how="left", validate="1:1")
    fragments, statuses = [], []
    store = MolStore(cache) if len(found) else None
    for row in molecules["row"]:
        if row is None:
            fragments.append(None)
            statuses.append(None)
        else:
            lo, hi = store.frag_off[row:row + 2]
            fragments.append(int(((store.frag_cuts[lo:hi] >= 1) & (store.frag_cuts[lo:hi] <= 2)).sum()))
            statuses.append(int(store.status[row]))
    molecules = molecules.with_columns(pl.Series("existing_fragments_1to2", fragments, dtype=pl.UInt32),
                                       pl.Series("existing_status", statuses, dtype=pl.Int8))
    verify_cache_prefix(cache, snapshot)
    atomic_parquet(args.out / "molecules.parquet", molecules)
    return {"policies": summaries, "physical_rows": union.height, "unique_seed_smiles": len(seeds),
            "unique_product_smiles": union["smiles"].n_unique(), "unique_total_smiles": len(smiles),
            "existing_cache_hits": found.height, "uncached_smiles": len(smiles) - found.height,
            "unparseable_smiles": molecules.filter(pl.col("atoms") == 0).height,
            "over128_atoms": molecules.filter(pl.col("atoms") > 128).height,
            "cached_unusable": molecules.filter(pl.col("existing_status") == 2).height,
            "cached_fragments_1to2": molecules["existing_fragments_1to2"].sum(),
            "query_acquisitions": query_resources["acquisitions"].sum(),
            "eligible_acquisitions": query_resources["eligible_acquisitions"].sum(),
            "unsupported_query_acquisitions": query_resources["acquisitions"].sum() - query_resources["eligible_acquisitions"].sum(),
            "eligible_query_raw_peaks": query_resources["eligible_raw_peaks"].sum(), "analog_rows": analogs.height,
            "cache_snapshot": snapshot, "cache_scope": "dated observed committed prefix; later appends allowed, not current-cache coverage",
            "route_maps_validated": False,
            "route_map_requirement": "all used routes must pass authoritative isotope/H/bond/atom-map checks before scoring",
            "next_stage": "review inventory before additive scorer/cold <=2-cut generation; no measured full-score cost yet"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["inventory"])
    ap.add_argument("--source", type=Path, default=FRESH / "c3")
    ap.add_argument("--out", type=Path, default=FRESH / "fault/inventory")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--spectra", type=Path, default=ROOT / "data/corpus/spectra_store")
    ap.add_argument("--analogs", type=Path, default=ROOT / "data/eval_v2/analogs_rows.parquet")
    args = ap.parse_args()
    if args.workers < 1 or args.out.resolve().is_relative_to(args.source.resolve()) \
            or args.source.resolve().is_relative_to(args.out.resolve()) \
            or args.out.resolve().is_relative_to((ROOT / "data/tmp/refactor_20261106").resolve()):
        ap.error("positive workers and isolated fresh output namespace required")
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    sources = [Path(__file__), Path(__file__).with_name("chimera_fresh_scores.py"),
               Path(__file__).with_name("chimera_reach.py"), Path(__file__).with_name("chimera_one_site.py"),
               Path(__file__).parents[1] / "chem.py", Path(__file__).parents[1] / "molstore.py",
               Path(__file__).parents[1] / "fragments.py", args.source / "report.json", args.source / "manifest.json",
               args.source / "routes.parquet", args.source / "groups.parquet", args.queries, args.analogs,
               args.spectra / "meta.parquet", args.spectra / "peak_off.npy", args.spectra / "adducts.txt",
               *(args.source / p / f for p in POLICIES for f in ("new_rows.parquet", "provenance.parquet"))]
    bindings = bind(sources)
    target = args.out / "inventory.json"
    if target.exists():
        prior = receipt(target)
        if prior["bindings"] != bindings or prior["workers"] != args.workers or prior["protocol"] != PROTOCOL:
            raise ValueError("completed inventory belongs to different frozen inputs/protocol")
        verify_cache_prefix(mol_cache(), prior["cache_snapshot"])
        print("reuse complete inventory", flush=True)
        return
    atomic_json(args.out / "protocol.json", PROTOCOL)
    result = inventory(args)
    verify(bindings)
    outputs = [args.out / f for f in ("protocol.json", "m0_299_routes.parquet", "m01_299_routes.parquet",
                                     "groups.parquet", "molecules.parquet", "query_resources.parquet", "analog_rows.parquet")]
    record = {"complete": True, "protocol": PROTOCOL, "bindings": bindings, "outputs": bind(outputs),
              "workers": args.workers, "seconds": time.monotonic() - started, **result}
    atomic_json(target, record)
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
