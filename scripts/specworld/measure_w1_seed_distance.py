"""Measure certified graph-edit distance bounds on the frozen historical W1 C3 misses."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import ELEMENTS
from casmi.compile_cache import grant
from casmi.e2s.coupling import _padded, align, couple_across, exact
from casmi.e2s.graphs import MolTensors
from casmi.forward.refit import signed
from casmi.specworld.data import check_unsealed
from casmi.structure.graph import CHARGE, HS, graph_cache

AUDIT = Path("data/tmp/ceiling_audit_20261128")
LOSS_SHA = "0b8ac8fb399f452913461e0eb5a7bcead91070f54653b1e1f9191add84e55c99"
TRUTHS = Path("data/tmp/lead_ideas_20261126/error_budget_w1.parquet")
TRUTH_SHA = "c33ec6a1ae824c054a0ccee927d26b609953c8798b51fc7664fa06668e9cced5"
GRAFT = Path("data/tmp/specworld_generator_20261127/prepared")
V4_K4 = "v4_spectral_k4"
NEAR = 6
EXACT_MAX_NODES = 30_000
EXPECTED = 220
HISTOGRAM = ((0, "0"), (2, "1–2"), (4, "3–4"), (6, "5–6"), (8, "7–8"), (12, "9–12"), (20, "13–20"))
PAIR_SCHEMA = {"qid": pl.Int64, "source": pl.String, "rank": pl.Int64, "admitted": pl.Boolean,
               "key": pl.String, "smiles": pl.String}


def cohort_rows(inputs):
    path = check_unsealed(AUDIT / "w1-loss-attribution.parquet")
    truths = check_unsealed(TRUTHS)
    for role, source, expected in (("loss", path, LOSS_SHA), ("truth_drawings", truths, TRUTH_SHA)):
        if receipt.file_digest(source)["sha256"] != expected:
            raise ValueError(f"changed frozen W1 {role}: {source}")
        inputs[role] = source
    missing = pl.read_parquet(path).filter(loss="missing_ranked_key")
    cohort = missing.filter(cls="C3").select("qid", "family", "truth_key", "truth_formula", "c3_copy_exposed")
    labels = (pl.scan_parquet(truths).select(pl.col("qid").cast(pl.Int64), "truth_key", "truth_formula", "truth_smiles")
              .join(cohort.lazy(), on=["qid", "truth_key", "truth_formula"], how="semi").collect())
    members = cohort.join(labels, on=["qid", "truth_key", "truth_formula"], validate="1:1").sort("qid")
    if (missing.height != 233 or members.height != EXPECTED or members["qid"].n_unique() != EXPECTED
            or members["truth_smiles"].null_count() or members["c3_copy_exposed"].sum() != 15):
        raise ValueError("W1 loss and truth drawing ledgers disagree on the frozen historical C3 cohort")
    return members


def analog_sources(cohort, inputs):
    manifest = check_unsealed(GRAFT / "prepare.json")
    preparation = json.loads(manifest.read_text())
    menu_ref, draw_ref = preparation["outputs"]["menus"], preparation["inputs"]["drawings"]
    menu = signed(check_unsealed(Path(menu_ref["path"])), menu_ref["digest"])
    drawings = signed(check_unsealed(Path(draw_ref["path"])), draw_ref["digest"])
    inputs.update(v4_analog_preparation=manifest, v4_analog_menu=menu, v4_analog_drawings=drawings)
    prompts = (pl.scan_parquet(menu).filter(panel="w1").select(pl.col("qid").cast(pl.Int64),
                                                               "seed_rows", "seed_keys", "seed_scans")
               .join(cohort.select("qid", "truth_key").lazy(), on="qid", validate="1:1").collect())
    if (prompts.height != EXPECTED or prompts.filter(pl.any_horizontal(
            *(pl.col(name).list.len() != 4 for name in ("seed_rows", "seed_keys", "seed_scans")))).height):
        raise ValueError("V4 measured analog prefix differs from the archived four slots")
    rows = (prompts.with_columns(rank=pl.int_ranges(1, 5)).explode("seed_rows", "seed_keys", "seed_scans", "rank")
            .rename({"seed_rows": "row", "seed_keys": "key"}).with_columns(pl.col("row").cast(pl.Int64)))
    mapped = (pl.scan_parquet(drawings).select(pl.col("row").cast(pl.Int64), "smiles")
              .join(rows.select("row").unique().lazy(), on="row", how="semi").collect())
    donors = rows.join(mapped, on="row", validate="m:1")
    if (donors.height != 4 * EXPECTED or donors["smiles"].null_count()
            or donors.filter(pl.col("key") == pl.col("truth_key")).height
            or donors.select("qid", "key").n_unique() != donors.height):
        raise ValueError("V4 donor archive contains missing or reused held keys")
    return donors.with_columns(source=pl.lit(V4_K4), admitted=pl.lit(True)).select(*PAIR_SCHEMA).cast(PAIR_SCHEMA)


def _tensors(columns, row):
    begin, end = columns["atom_off"][row:row + 2]
    labels = columns["atom"][begin:end]
    if not len(labels):
        return None
    start, stop = columns["bond_off"][row:row + 2]
    a, b = columns["bond"][start:stop].T
    adjacency = np.zeros((len(labels), len(labels)), np.uint8)
    adjacency[a, b] = adjacency[b, a] = columns["bond_feat"][start:stop, 0]
    return MolTensors(labels[:, 0], labels[:, CHARGE], labels[:, HS], adjacency)


def _bounds(a, b):
    """Use deterministic witnesses; spend extra restarts only on threshold straddlers."""
    best = couple_across(a, b, rounds=0)
    lower = best.lower
    if not best.proven:
        reverse = couple_across(b, a, rounds=0)
        lower = max(lower, reverse.lower)
        if reverse.n_diff < best.n_diff:
            best = reverse
    if lower <= NEAR < best.n_diff:
        for target, seed in ((a, b), (b, a)):
            attempt = couple_across(target, seed, rounds=5)
            if attempt.n_diff < best.n_diff:
                best = attempt
            lower = max(lower, attempt.lower)
            if not lower <= NEAR < best.n_diff:
                break
    if lower > best.n_diff:
        raise ValueError("coupling lower bound exceeds its feasible witness")
    return {"lower": lower, "upper": best.n_diff, "atom_changes": best.n_atom, "bond_changes": best.n_bond,
            "node_changes": best.n_node, "same_formula": best.n_atom == 0 and a.hs.sum() == b.hs.sum()}


def _near_certificate(a, b):
    ca, cb = (np.bincount(m.element, minlength=len(ELEMENTS)) for m in (a, b))
    more_a, more_b = np.maximum(ca - cb, 0), np.maximum(cb - ca, 0)
    atom_changes = int(more_a.sum() + more_b.sum())
    if atom_changes > NEAR:
        return {"lower": atom_changes}
    aa = _padded(a, np.repeat(np.arange(len(ca)), more_b))
    bb = _padded(b, np.repeat(np.arange(len(cb)), more_a))
    cost, permutation, done = exact(aa, bb, upper=NEAR + 1 - atom_changes, max_nodes=EXACT_MAX_NODES)
    if permutation is None:
        return {"lower": NEAR + 1} if done else {}
    native = np.where(permutation[:len(a)] < len(b), permutation[:len(a)], -1)
    witness = align(a, b, perm=native, across=True).coupling
    if witness.n_diff != cost + atom_changes or witness.n_diff > NEAR:
        raise ValueError("bounded near coupling does not certify the reported distance")
    found = {"upper": witness.n_diff, "atom_changes": witness.n_atom, "bond_changes": witness.n_bond,
             "node_changes": witness.n_node}
    return found | {"lower": witness.n_diff} if done else found


def _refine(pairs, graph):
    candidates = pairs.filter((pl.col("lower") <= NEAR) & (pl.col("upper") > NEAR))
    owners = pairs.group_by("qid", "source").agg(pl.col("upper").min()).filter(pl.col("upper") > NEAR)
    frontier = pl.concat([candidates.filter(rank=1), candidates.join(owners, on=["qid", "source"], how="semi")])
    physical = (frontier.select(pl.min_horizontal("seed_graph", "truth_graph").alias("first"),
                                pl.max_horizontal("seed_graph", "truth_graph").alias("second")).unique().sort("first", "second"))
    if not physical.height:
        return pairs, 0
    fields = ("lower", "upper", "atom_changes", "bond_changes", "node_changes")
    checked = [{"first": a, "second": b} | _near_certificate(graph(a), graph(b))
               for a, b in physical.iter_rows()]
    choices = pl.DataFrame(checked, schema={"first": pl.Int64, "second": pl.Int64} | dict.fromkeys(fields, pl.Int64))
    result = (pairs.with_columns(first=pl.min_horizontal("seed_graph", "truth_graph"),
                                 second=pl.max_horizontal("seed_graph", "truth_graph"))
              .join(choices, on=["first", "second"], how="left", validate="m:1", suffix="_certificate")
              .with_columns(*(pl.coalesce(f"{field}_certificate", field).alias(field) for field in fields))
              .drop("first", "second", *(f"{field}_certificate" for field in fields)))
    return result, physical.height


def _pair_bounds(cohort, offers):
    data = offers.join(cohort.select("qid", "truth_key", "truth_smiles"), on="qid", validate="m:1")
    store = graph_cache()
    drawings = pl.concat((data["smiles"], cohort["truth_smiles"])).unique().sort()
    rows = dict(zip(drawings, store.rows(drawings, workers=min(grant(), 4)), strict=True))
    cols = store.columns()

    @cache
    def graph(row):
        return _tensors(cols, row)

    @cache
    def distance(left, right):
        a, b = graph(left), graph(right)
        return _bounds(a, b) if a is not None and b is not None else {}

    def one(row):
        seed = rows[row["smiles"]]
        target = rows[row["truth_smiles"]]
        return ({name: row[name] for name in PAIR_SCHEMA if name != "smiles"}
                | {"smiles": row["smiles"], "seed_graph": int(seed), "truth_graph": int(target),
                   "exact_key": row["key"] == row["truth_key"]} | distance(*sorted((seed, target))))

    result = pl.DataFrame((one(row) for row in data.iter_rows(named=True)), schema_overrides={
        "lower": pl.Int64, "upper": pl.Int64, "atom_changes": pl.Int64, "bond_changes": pl.Int64,
        "node_changes": pl.Int64, "same_formula": pl.Boolean,
    })
    result, refined = _refine(result, graph)
    return result, {"root": str(store.root.resolve()), "generation": store.generation(),
                    "drawings": len(drawings), "distinct_pairs": distance.cache_info().currsize,
                    "bounded_search_pairs": refined, "bounded_search_node_cap": EXACT_MAX_NODES}


def _owners(cohort, pairs):
    frames = []
    for source, rows in pairs.group_by("source"):
        for mode in ("rank1", "nearest"):
            selected = rows.filter(rank=1) if mode == "rank1" else rows
            limits = selected.group_by("qid").agg(
                pl.len().alias("offered"), pl.col("upper").count().alias("supported"),
                pl.col("upper").min(), pl.col("lower").min(), pl.col("exact_key").any(),
                pl.col("same_formula").fill_null(False).any(),
            )
            owners = cohort.select("qid", "family", "c3_copy_exposed").join(limits, on="qid", how="left")
            owners = owners.with_columns(
                status=pl.when(pl.col("offered").is_null()).then(pl.lit("no_offer"))
                .when(pl.col("upper").is_null()).then(pl.lit("unsupported"))
                .when(pl.col("upper") <= NEAR).then(pl.lit("certified_near"))
                .when((pl.col("lower") > NEAR) & (pl.col("supported") == pl.col("offered")))
                .then(pl.lit("certified_far")).otherwise(pl.lit("unresolved")),
                source=pl.lit(source[0]), mode=pl.lit(mode),
            )
            frames.append(owners)
    return pl.concat(frames).sort("source", "mode", "qid")


def _histogram(values):
    bins = Counter(next((label for limit, label in HISTOGRAM if v <= limit), "21+") for v in values)
    return {label: bins[label] for label in (*[label for _, label in HISTOGRAM], "21+")}


def _summary(owners):
    result = {}
    for (source, mode), rows in owners.group_by("source", "mode"):
        supported = rows.filter(pl.col("upper").is_not_null())
        states = dict(rows.group_by("status").len().iter_rows())
        misses = rows.filter(~pl.col("exact_key").fill_null(False))
        result.setdefault(source, {})[mode] = {
            "cohort": rows.height, "status": states, "exact_key_owners": rows["exact_key"].sum(),
            "same_formula_owners": rows["same_formula"].sum(), "observed_lower_bound_histogram": _histogram(supported["lower"]),
            "feasible_upper_bound_histogram": _histogram(supported["upper"]),
            "supported_median_bounds": [supported["lower"].median(), supported["upper"].median()],
            "without_archived_exact": {"owners": misses.height,
                                       "status": dict(misses.group_by("status").len().iter_rows())},
            "decision": "majority_near" if states.get("certified_near", 0) > rows.height / 2 else (
                "majority_far" if states.get("certified_far", 0) > rows.height / 2 else "majority_unresolved"),
        }
    return result


def main():
    from scripts.specworld.w1_c3_seed_roles import AUDITED, engine_sources

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = check_unsealed(args.out)
    out.mkdir(parents=True)
    with usage.Scope() as scope:
        inputs = {}
        cohort = cohort_rows(inputs)
        offers = pl.concat([analog_sources(cohort, inputs), *[x.cast(PAIR_SCHEMA) for x in engine_sources(cohort, inputs)]])
        if (offers.select("qid", "source", "rank").n_unique() != offers.height
                or not offers["qid"].is_in(cohort["qid"].implode()).all()
                or offers.group_by("qid", "source").agg(pl.col("rank").min()).filter(pl.col("rank") != 1).height):
            raise ValueError("seed source offers must retain ranked physical query roles")
        pairs, graphs = _pair_bounds(cohort, offers)
        audit_rows = pairs.filter(source=AUDITED)
        split_route = audit_rows.with_columns(
            source=pl.when("admitted").then(pl.lit(AUDITED + "_admitted")).otherwise(pl.lit(AUDITED + "_bypassed")),
        )
        owners = _owners(cohort, pl.concat((pairs, split_route)))
        paths = {name: out / f"{name}.parquet" for name in ("pairs", "owners")}
        pairs.write_parquet(paths["pairs"])
        owners.write_parquet(paths["owners"])
        report = receipt.receipt(inputs, {"cohort": EXPECTED, "threshold": NEAR, "graph_gauge": "as drawn, aromatic"})
        report.update(graphs=graphs, summary=_summary(owners),
                      outputs={name: receipt.file_digest(path) for name, path in paths.items()}, scope=scope.report())
        receipt.write(out / "report.json", report)
        print(json.dumps(report["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
