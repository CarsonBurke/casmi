"""Count candidate-side donor coverage on the signed competitive W1 bags."""

from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
from numba import set_num_threads

from casmi import compile_cache, receipt, usage
from casmi.analog_ctx.alignment import FragmentIndex
from casmi.chem import morgan_cache, pack_morgan
from casmi.e2s.kpack import PackedStore
from casmi.forward.refit import require_reference_prefix
from casmi.queries import read_queries
from casmi.specworld.analog_neighbors import NeighbourIndex, condition_scans
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_library import CE_GAP, acquisition_conditions
from scripts.ceiling_audit.identifiability import versioned_ce
from scripts.diffspec_align.geometry import GraphStore
from scripts.diffspec_align.peaks import PeakStore, reference_peaks, soft_observed
from scripts.frag_physics.roster import Inputs, read
from scripts.iso_unified.evaluate import paired
from scripts.neuralms.fitdata import open_signed_fit
from scripts.specworld.analog_delta_geometry import project_shifts
from scripts.specworld.lattice_structure_spread import CHECKPOINT
from scripts.specworld.union_family_routes import FORMAT as ROUTE_FORMAT
from scripts.specworld.union_family_routes import SCAFFOLDS
from scripts.specworld.union_reference_roles import ROUTE

REPLAY = Path("tmp/specworld_physics_v6_20261128/continuation-eval")
WIDE = Path("tmp/iso_rag_20261125/wide-donors/w1-input")
UNION = Path("tmp/ranker_union_20261128")
RESIDENT = Path("tmp/specworld_substructure_v2_20261127/resident")
THRESHOLDS = (.50, .65, .80)


def roster(data, inputs):
    root = data / REPLAY
    release = read(inputs.bind(root / "report.json"))
    if (release["format"] != "casmi-specworld-physics-v6-held"
            or release["checkpoint"]["sha256"] != CHECKPOINT):
        raise ValueError("expected the frozen physics-v6 W1 same-formula replay")
    bags, rows = (pl.read_parquet(inputs.bind(root / name, release["outputs"][name]))
                  for name in ("w1-rr.parquet", "w1.parquet"))
    bags = bags.filter("disjoint_1713")
    rows = (rows.join(bags.select("bag_id", "truth_formula"), on="bag_id", validate="m:1")
            .filter(pl.col("formula") == pl.col("truth_formula"))
            .sort(["bag_id", "is_true", "forward_v4", "key", "row"],
                  descending=[False, False, True, False, False])
            .unique(["bag_id", "is_true"], maintain_order=True)
            .filter(pl.len().over("bag_id") == 2))
    if (len(rows), len(bags)) != (2362, 1713):
        raise ValueError("the registered competitive W1 bag count changed")
    options = read(inputs.bind(data / WIDE / "input.json"))
    tables = {}
    for name in ("drawings", "candidates"):
        spec = options["tables"][name]
        tables[name] = pl.read_parquet(inputs.bind(data / WIDE / spec["path"], spec["digest"]))
    ids = ["bag_id", "qid", "row", "key"]
    pairs = (rows.select(*ids, "is_true").join(tables["candidates"].select(ids).cast(rows.select(ids).schema),
                                             on=ids, how="semi")
             .join(tables["drawings"].select("row", "smiles").cast({"row": rows.schema["row"]}),
                   on="row", validate="m:1"))
    if len(pairs) != len(rows) or pairs["smiles"].null_count():
        raise ValueError("signed W1 candidate and drawing coordinates disagree")
    return pairs, bags


def donor_bank(data, inputs):
    path = data / UNION / "family-routes"
    routes = read(inputs.bind(path / "manifest.json", ROUTE))
    if (routes["format"] != ROUTE_FORMAT or any(routes["overlap"].values())
            or any(routes["inherited_v4_overlap"].values())):
        raise ValueError("V4 family and copy closure was not certified")
    owners, scans = (pl.read_parquet(inputs.bind(path / name, routes["outputs"][name]))
                     for name in ("keys.parquet", "routes.parquet"))
    owners = (owners.sort("qid").with_row_index("owner")
              .with_columns(component=pl.col("component_key").rank("dense").cast(pl.Int32)))
    resident = read(inputs.bind(data / RESIDENT / "pack.json"))
    v7 = read(inputs.bind(data / UNION / "v7-fold-roles/manifest.json"))
    if (v7["pack"] != receipt.file_digest(data / RESIDENT / "pack.json")
            or routes["outputs"]["keys.parquet"] not in v7["inputs"].values()):
        raise ValueError("V4 fingerprints lack the signed owner binding")
    fp = np.load(inputs.bind(data / RESIDENT / "target.npy", resident["files"]["target"]),
                 mmap_mode="r", allow_pickle=False).view(np.uint64)
    if fp.shape != (len(owners), 32):
        raise ValueError("fingerprint rows differ from V4 owners")
    bank = NeighbourIndex(fp, np.bitwise_count(fp).sum(-1, dtype=np.int32),
                          owners["component"].to_numpy(), owners["fold"].to_numpy())
    scans = scans.join(owners.select(mol_id="qid", owner="owner"), on="mol_id", validate="m:1")
    return bank, owners, scans, routes


def projection_coverage(selected, owners, pairs, bags, inputs):
    """Count where an admitted donor has a locally shifted measured-fragment witness."""
    source = open_signed_fit()
    members = source.members.join(owners.select("owner", mol_id="qid", key="metric_key"),
                                  on=["mol_id", "key"], validate="1:1")
    if len(members) != len(owners):
        raise ValueError("signed graph rows differ from the V4 donor owners")
    # The owner fingerprint uses the corpus representative. The fragment
    # mask bits use the packed drawing's SMILES and may index a different
    # atom order even when the metric key is identical.
    draws = pl.scan_parquet(inputs.bind(source.packed.parent / "smiles.parquet")).select(
        "row", donor_smiles="smiles",
    )
    owners_used = selected["owner"].unique().implode()
    members = (members.filter(pl.col("owner").is_in(owners_used)).select("owner", "row").lazy()
               .join(draws, on="row", validate="m:1", how="left")
               .rename({"row": "packed_row"}).collect())
    if members["donor_smiles"].null_count():
        raise ValueError("the signed donor roster has no native packed drawing")
    selected = (selected.join(members, on="owner", validate="m:1")
                .join(pairs.select("bag_id", "is_true", "smiles"),
                      on=["bag_id", "is_true"], validate="m:1"))
    graphs = GraphStore()
    names = pl.concat((selected["donor_smiles"], selected["smiles"])).unique()
    mapping = dict(zip(names, graphs.rows(names), strict=True))
    packed = PackedStore(source.packed)
    peaks = PeakStore(source.raw)

    @lru_cache(maxsize=256)
    def fragment_index(drawing):
        return FragmentIndex.from_store(packed, drawing)

    @lru_cache(maxsize=4096)
    def native_peaks(drawing, scan, graph_row):
        if not graphs.donor_order(graph_row, packed, drawing):
            return None, "donor_atom_order"
        ref = peaks.read(scan)
        if not ref.polarity:
            return None, "donor_charge"
        p = reference_peaks(ref, fragment_index(drawing), graphs.atom_count(graph_row))
        return (p, None) if p.supported else (None, "donor_fragment_match")

    @lru_cache(maxsize=4096)
    def charge(scan):
        return peaks.read(scan).polarity

    usable, direction = [], []
    counts = Counter()
    for chunk in selected.iter_slices(1024):
        valid, context, mz, low, high, crows, drows, charges = [], [], [], [], [], [], [], []
        contexts = {}
        for row in chunk.iter_rows(named=True):
            c, d = mapping[row["smiles"]], mapping[row["donor_smiles"]]
            if c < 0 or d < 0:
                counts["candidate_graph" if c < 0 else "donor_graph"] += 1
                continue
            if max(graphs.atom_count(c), graphs.atom_count(d)) > 128:
                counts["native_atom_limit"] += 1
                continue
            if not charge(row["scan"]):
                counts["query_charge"] += 1
                continue
            key = (row["packed_row"], row["donor_scan"], int(d))
            p, reason = native_peaks(*key)
            if reason is not None:
                counts[reason] += 1
                continue
            lane = contexts.get(key)
            if lane is None:
                lane = contexts[key] = len(mz)
                mz.append(p.mz)
                low.append(p.low)
                high.append(p.high)
            context.append(lane)
            crows.append(c)
            drows.append(d)
            charges.append(charge(row["scan"]))
            valid.append(row)
        if not valid:
            continue
        # A zero whole shift here isolates local projections in the support assay.
        plan = project_shifts(graphs, np.asarray(crows), np.asarray(drows), np.asarray(context),
                              np.stack(mz), np.stack(low), np.stack(high), np.zeros(len(valid)),
                              np.asarray(charges))
        counts["projectable"] += len(valid)
        counts["mapped"] += int((plan.mapped_fraction > 0.).sum())
        for row, lane, centres, active in zip(valid, context, plan.centres[..., 2], plan.allowed[..., 2],
                                              strict=True):
            if not active.any():
                continue
            counts["local_shift"] += 1
            query = peaks.read(row["scan"])
            observed = soft_observed(query, centres[active])
            if np.any(observed > 0.):
                counts["observed_local_shift"] += 1
                usable.append((row["bag_id"], row["is_true"]))
            original = mz[lane][active]
            prediction = centres[active]
            reversed_shift = 2. * original - prediction
            informative = ((np.abs(prediction - original) > .09) & (reversed_shift > 1.)
                           & (prediction < query.precursor) & (reversed_shift < query.precursor))
            if not informative.any():
                continue
            p = native_peaks(row["packed_row"], row["donor_scan"], int(mapping[row["donor_smiles"]]))[0]
            weight = p.weight[active][informative]
            opposite = soft_observed(query, reversed_shift[informative])
            gap = float(np.average(observed[informative] - opposite, weights=weight))
            direction.append((row["bag_id"], row["is_true"], gap))
    witnesses = pl.DataFrame(usable, schema={"bag_id": pl.UInt32, "is_true": pl.Boolean}, orient="row").unique()
    truth = witnesses.filter("is_true")
    rival = witnesses.filter(~pl.col("is_true"))
    gaps = (pl.DataFrame(direction, schema={"bag_id": pl.UInt32, "is_true": pl.Boolean, "gap": pl.Float64},
                         orient="row")
            .group_by("bag_id", "is_true").agg(pl.col("gap").mean())
            .join(bags.select("bag_id", "truth_formula"), on="bag_id", validate="m:1"))
    truth_gap = gaps.filter("is_true")
    rival_gap = gaps.filter(~pl.col("is_true"))
    joint = truth_gap.join(rival_gap.select("bag_id", rival="gap"), on="bag_id", validate="1:1")
    direction_control = {
        name: paired(values.to_numpy(), part["truth_formula"].to_numpy())
        for name, part, values in (("truth", truth_gap, truth_gap["gap"]), ("rival", rival_gap, rival_gap["gap"]),
                                   ("truth_minus_rival", joint, joint["gap"] - joint["rival"]))
        if len(part)
    }
    return {"candidate_scan_donor_pairs": len(selected), "pair_counts": dict(counts),
            "truth_bags_with_observed_local_shift": len(truth),
            "rival_bags_with_observed_local_shift": len(rival),
            "both_bags_with_observed_local_shift": len(truth.join(rival, on="bag_id", how="semi")),
            "direction_control": direction_control, "graph_cache": graphs.binding, "v4": source.binding}


def coverage(data, inputs, *, project=False):
    pairs, bags = roster(data, inputs)
    bank, owners, scans, routes = donor_bank(data, inputs)
    stock = read(inputs.bind(data / WIDE / "input.json"))
    spec = stock["stores"]["query_store"]
    raw = Path(spec["path"])
    library = data / "library/spectra_store"
    columns = ["spec_id", "mol_id", "adduct", "mode", "precursor_mz"]
    meta = pl.read_parquet(inputs.bind(library / "meta.parquet"), columns=columns)
    raw_meta = pl.read_parquet(inputs.bind(raw / "meta.parquet", spec["files"]["meta.parquet"]),
                              columns=["spec_id", "mol_id"])
    require_reference_prefix(raw_meta, meta.select("spec_id", "mol_id"))
    meta = meta.with_row_index("spec_row").cast({"spec_row": pl.Int64})
    energy = versioned_ce(library, data, inputs)
    scans = acquisition_conditions(meta, scans.select("scan", "owner"), "scan", energy)
    official = read_queries(inputs.bind(data / "splits/queries.parquet"))
    witness = bags.select("qid", "spectra").join(official.select("qid", "mol_id", "spectra"),
                                               on=["qid", "spectra"], validate="1:1")
    scaffolds = pl.read_parquet(inputs.bind(data / SCAFFOLDS, routes["inputs"]["scaffolds"]),
                                columns=["mol_id", "scaffold"])
    families = witness.join(scaffolds.cast({"mol_id": witness.schema["mol_id"]}), on="mol_id", validate="m:1")
    if len(witness) != len(bags) or len(families) != len(witness) or families["scaffold"].null_count():
        raise ValueError("W1 acquisition and family witnesses must cover the same queries")
    families = families.filter(pl.col("scaffold") != "").select(
        "qid", family=pl.concat_str(pl.lit("murcko:"), "scaffold"),
    )
    family_components = owners.select("family", "component").unique()
    geometry = pairs.join(families, on="qid", how="left", validate="m:1").join(
        family_components, on="family", how="left", validate="m:1",
    ).join(owners.select("owner", key="metric_key"), on="key", how="left", validate="m:1")
    geometry = geometry.with_columns(pl.col("component", "owner").cast(pl.Int32).fill_null(-1))

    cache = morgan_cache()
    mapping = cache.found(geometry["smiles"].unique())
    idx, values, offsets = cache.arrays()
    if values is not None:
        raise ValueError("expected binary cached Morgan rows")
    geometry = geometry.join(mapping.rename({"row": "fp_row"}), on="smiles", how="left", validate="m:1")
    if geometry["fp_row"].null_count():
        raise ValueError(f"registered Morgan cache misses {geometry['fp_row'].null_count()} drawings")

    query = bags.select("qid", scan="spectra").explode("scan", empty_as_null=False)
    condition = acquisition_conditions(meta, query, "scan", energy)
    if len(condition) != len(query):
        raise ValueError("W1 acquisition conditions omitted an official scan")
    lanes = ("adduct", "mode", "unit")
    views = (geometry.join(condition, on="qid", validate="m:m").rename({"owner": "exact_owner"})
             .select("bag_id", "scan", "is_true", "fp_row", "component", "exact_owner", *lanes, "energy"))
    donor_lanes = scans.partition_by(lanes, as_dict=True)
    output, projection = [], []
    searches = 0
    for lane, group in views.partition_by(lanes, as_dict=True).items():
        donors = donor_lanes.get(lane)
        if donors is None or lane[0] is None:
            continue
        donor_owner, donor_scan, donor_ce = (donors[k].to_numpy() for k in ("owner", "scan", "energy"))
        dummy_adduct = np.zeros(len(donors), dtype=np.int8)  # already split by the actual adduct
        for (ce,), part in group.partition_by("energy", as_dict=True).items():
            ce = float(ce) if ce is not None else float("nan")
            chosen = condition_scans(donor_owner, donor_scan, dummy_adduct, donor_ce, len(owners), 0, ce, CE_GAP)
            coordinates = ["fp_row", "component", "exact_owner"]
            todo = part.select(coordinates).unique()
            fp = pack_morgan(idx, offsets, todo["fp_row"].to_numpy())
            near, physical, similarity = bank.query(
                fp, chosen, todo["component"].to_numpy(), np.full(len(todo), -1, dtype=np.int16),
                todo["exact_owner"].to_numpy(), k=4, minimum=THRESHOLDS[0],
            )
            searches += len(todo)
            results = todo.with_columns(pl.Series("best", similarity[:, 0]),
                                       pl.Series("n_donors", (similarity > 0.).sum(-1)))
            output.append(part.join(results, on=coordinates, validate="m:1")
                          .select("bag_id", "is_true", "best", "n_donors"))
            if project:
                row, rank = np.nonzero(near >= 0)
                index = todo[row].with_columns(pl.Series("owner", near[row, rank], dtype=pl.UInt32),
                                               pl.Series("donor_scan", physical[row, rank]))
                projection.append(part.select("bag_id", "scan", "is_true", *coordinates)
                                  .join(index, on=coordinates)
                                  .select("bag_id", "scan", "is_true", "owner", "donor_scan"))
    if not output:
        raise ValueError("no W1 acquisitions share any V4 measurement conditions")
    maxima = pl.concat(output).group_by("bag_id", "is_true").agg(pl.col("best", "n_donors").max())
    maxima = (geometry.select("bag_id", "is_true").join(maxima, on=["bag_id", "is_true"], validate="1:1",
                                                       how="left")
              .fill_null(0))
    by_bag = maxima.group_by("bag_id").agg(
        truth=pl.col("best").filter(pl.col("is_true")).first(),
        rival=pl.col("best").filter(~pl.col("is_true")).first(),
        truth_donors=pl.col("n_donors").filter(pl.col("is_true")).first(),
    )
    counts = {str(t): by_bag.select(
        truth=(pl.col("truth") >= t).sum(), rival=(pl.col("rival") >= t).sum(),
        both=((pl.col("truth") >= t) & (pl.col("rival") >= t)).sum(),
    ).row(0, named=True) for t in THRESHOLDS}
    report = {"bags": len(by_bag), "candidate_views": len(views), "distinct_searches_within_lanes": searches,
            "fit_donor_owners": len(owners), "fit_donor_acquisitions": len(scans), "coverage": counts,
            "truth_with_four_donors_for_one_acquisition": by_bag["truth_donors"].eq(4).sum(),
            "fingerprint_cache": {"root": str(cache.root), "generation": cache.generation()},
            "inputs": inputs.digests, "source": receipt.source_digests()}
    if project:
        report["projection"] = projection_coverage(pl.concat(projection), owners, pairs, bags, inputs)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--project", action="store_true")
    args = parser.parse_args()
    out = check_unsealed(args.out)
    if out.exists():
        raise FileExistsError(out)
    set_num_threads(compile_cache.grant())
    with usage.Scope() as scope:
        result = coverage(check_unsealed(args.data), Inputs(), project=args.project)
    out.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(out, result | {"usage": scope.report()})


if __name__ == "__main__":
    main()
