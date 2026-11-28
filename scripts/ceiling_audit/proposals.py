"""Read guarded proposal ceilings from archived placements and exact-key witnesses."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.data.splits import CLASS_MIX

V6 = Path("tmp/specworld_substructure_v6_20261127")
LEDGERS = Path("tmp/lead_ideas_20261126")
GUARD = Path("tmp/c3_search_20261124/inputs")
GRAFT = Path("tmp/specworld_generator_20261127")
NEIGHBORS = Path("tmp/c3_neighbor_20261125")
OPEN_DB = Path("tmp/c3_open_catalogue_20261125/final")
NOMINATION = Path("tmp/codex_s1_rescue_20261126")
SET_RANK = Path("tmp/setrank_20261124")
PANELS = {"w1": 1713, "np500-k128": 500, "h1-k128": 154, "z_np": 204}
K = (48, 128, 512)
W1_LEDGER_SHA = "c33ec6a1ae824c054a0ccee927d26b609953c8798b51fc7664fa06668e9cced5"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def file(data: Path, relative: Path, inputs: dict, expected: dict | str | None = None) -> Path:
    path = data / relative
    info = receipt.file_digest(path)
    if isinstance(expected, dict):
        expected = {k: expected[k] for k in info}
    if expected is not None and expected not in (info, info["sha256"]):
        raise ValueError(f"input digest changed for {path}")
    inputs[str(relative)] = info
    return path


def read_roster(data: Path, inputs: dict) -> pl.DataFrame:
    sums = file(data, V6 / "artifact-digests.sha256", inputs)
    digests = {line.split()[1]: line.split()[0] for line in sums.read_text().splitlines()}
    ranks = pl.read_parquet(file(data, V6 / "eval/queries.parquet", inputs, digests["eval/queries.parquet"]))
    ranks = ranks.filter((pl.col("panel") != "w1") | pl.col("disjoint"))
    parts = []
    for panel in tuple(PANELS)[:-1]:
        path = file(data, LEDGERS / f"error_budget_{panel}.parquet", inputs,
                    W1_LEDGER_SHA if panel == "w1" else None)
        col_class = pl.col("cls") if panel == "w1" else pl.lit(None, pl.String).alias("cls")
        labels = pl.read_parquet(path).select(pl.col("qid", "bag_id").cast(pl.Int64), col_class,
                                              "truth_key", "truth_formula", "truth_smiles")
        part = ranks.filter(pl.col("panel") == panel).join(labels, on=["qid", "bag_id"], validate="1:1")
        if part.height != PANELS[panel] or part["truth_key"].null_count():
            raise ValueError(f"roster mismatch for {panel}")
        parts.append(part)
    guard = read_json(file(data, GUARD / "panels.json", inputs))
    z = pl.read_parquet(file(data, GUARD / "truths.parquet", inputs, guard["outputs"]["truths.parquet"]))
    z = z.filter(panel="clean_z", pool="z_np").select(
        "qid", panel=pl.lit("z_np"), truth_key="mkey", truth_formula="formula", truth_smiles="smiles",
    )
    if z.height != PANELS["z_np"] or z["qid"].n_unique() != z.height:
        raise ValueError("z_np roster mismatch")
    return pl.concat([*parts, z], how="diagonal_relaxed").sort("panel", "qid")


def add_catalogue(roster: pl.DataFrame, data: Path, inputs: dict) -> pl.DataFrame:
    report = read_json(file(data, V6 / "eval/report.json", inputs))
    meta = next(v for p, v in report["inputs"].items() if p.endswith("/e2s/isomers/meta.json"))
    file(data, Path("e2s/isomers/meta.json"), inputs, meta)
    census = read_json(file(data, OPEN_DB / "manifest.json", inputs))
    if census["inputs"]["isomer_index"] != meta:
        raise ValueError("the z_np coverage audit uses another isomer release")
    z = (pl.read_parquet(file(data, OPEN_DB / "per-query.parquet", inputs,
                             census["outputs"]["per-query.parquet"]))
         .filter(pl.col("source").is_in(["db_index", "db_plus_open"]), pool="z_np")
         .group_by("qid", "truth_key", "truth_formula").agg(
             z_catalogue=pl.col("exact_formula_present").filter(pl.col("source") == "db_index").first(),
             z_expanded=pl.col("exact_formula_present").filter(pl.col("source") == "db_plus_open").first(),
         )
         .with_columns(panel=pl.lit("z_np")))
    roster = roster.join(z, on=["panel", "qid", "truth_key", "truth_formula"], how="left", validate="1:1")
    if any(roster[c].is_not_null().sum() != PANELS["z_np"] for c in ("z_catalogue", "z_expanded")):
        raise ValueError("z_np catalogue audit and signed truth roster differ")
    # A finite placement witnesses presence. Resolve the missing placements separately.
    unresolved = roster.filter(pl.col("z_catalogue").is_null() & pl.col("better").is_null())
    recovered = catalogue_misses(data, unresolved)
    return (roster.join(recovered, on=["panel", "qid"], how="left", validate="1:1")
            .with_columns(catalogue=pl.coalesce("z_catalogue", "resolved", pl.col("better").is_not_null()))
            .drop("z_catalogue", "resolved"))


def catalogue_misses(data: Path, unresolved: pl.DataFrame) -> pl.DataFrame:
    from casmi.e2s.isomers import IsomerStore
    from scripts.specworld.evaluate_stage1 import freeze_truth_rows

    store = IsomerStore.open(data / "e2s/isomers", unmasked=True)
    requests = defaultdict(list)
    for row in unresolved.select("panel", "qid", "truth_formula", "truth_key", "truth_smiles").iter_rows(named=True):
        requests[row["truth_formula"]].append(row)
    freeze_truth_rows(SimpleNamespace(store=store), requests)
    return pl.DataFrame(
        [(r["panel"], r["qid"], r.get("truth_row", -1) >= 0) for rows in requests.values() for r in rows],
        schema={"panel": pl.String, "qid": pl.Int64, "resolved": pl.Boolean}, orient="row",
    )


def w1_nomination(data: Path, inputs: dict, roster: pl.DataFrame) -> pl.DataFrame:
    union = read_json(file(data, SET_RANK / "w1-union.json", inputs))
    archive = (pl.read_parquet(file(data, SET_RANK / "w1-union-top128-diagnostic.parquet", inputs, union["slate"]),
                               columns=["qid", "mkey", "nomination_rank"])
               .select(pl.col("qid").cast(pl.Int64), truth_key="mkey", stage1_rank="nomination_rank"))
    pruned = (pl.read_parquet(file(data, NOMINATION / "w1/w1-misses.parquet", inputs),
                              columns=["qid", "truth_key", "union_rank"])
              .select(pl.col("qid").cast(pl.Int64), "truth_key", stage1_rank="union_rank"))
    parent = (pl.read_parquet(file(data, NOMINATION / "w1/w1-coverage.parquet", inputs),
                              columns=["qid", "truth_key", "parent_hit", "parent_length"])
              .with_columns(pl.col("qid").cast(pl.Int64)))
    labels = roster.filter(panel="w1").select("qid", "truth_key", "legacy_retained")
    recovered = pl.concat([archive, pruned], how="vertical_relaxed").join(
        labels, on=["qid", "truth_key"], how="semi",
    )
    check = labels.join(parent, on=["qid", "truth_key"], how="left", validate="1:1")
    check = check.join(recovered, on=["qid", "truth_key"], how="left", validate="1:1")
    if (check["parent_hit"].null_count() or check["parent_length"].max() > 512
            or not check["parent_hit"].equals(check["stage1_rank"].is_not_null())
            or not check["legacy_retained"].equals(check["stage1_rank"].le(128).fill_null(False))):
        raise ValueError("W1 archived K128 or full-parent truth reach changed")
    return recovered.with_columns(panel=pl.lit("w1"))


def add_legacy(roster: pl.DataFrame, data: Path, inputs: dict) -> pl.DataFrame:
    parts = [w1_nomination(data, inputs, roster)]
    for panel in ("np500", "h1"):
        tape = (pl.read_parquet(file(data, NOMINATION / f"held/{panel}-per-query.parquet", inputs),
                                columns=["qid", "truth_key", "stage1_rank", "k128_hit"])
                .with_columns(pl.col("qid").cast(pl.Int64), panel=pl.lit(panel + "-k128")))
        expected = roster.filter(pl.col("panel") == panel + "-k128").select("qid", "truth_key", "legacy_retained")
        check = tape.join(expected, on=["qid", "truth_key"], validate="1:1")
        if (len(check) != len(expected)
                or not check["legacy_retained"].equals(check["k128_hit"])
                or not check["k128_hit"].equals(check["stage1_rank"].le(128).fill_null(False))):
            raise ValueError(f"{panel} archived nomination tape differs from the retained key witness")
        parts.append(tape.drop("k128_hit"))
    ranked = pl.concat(parts, how="vertical_relaxed")
    out = roster.join(ranked, on=["panel", "qid", "truth_key"], how="left", validate="1:1")
    for k in K:
        out = out.with_columns(
            pl.when(pl.col("panel") != "z_np").then(recall_expr("better", "tied", k)).alias(f"v6_r{k}"),
            pl.when(pl.col("panel") != "z_np")
            .then(pl.col("stage1_rank").le(k).fill_null(False)).alias(f"legacy_r{k}"),
        )
    return out


def recall_expr(better: str, tied: str, k: int) -> pl.Expr:
    b, t = pl.col(better).cast(pl.Int64), pl.col(tied).cast(pl.Int64) + 1
    return ((k - b).clip(0, t) / t).fill_null(0.0)


def wilson(p: float, n: float) -> list[float]:
    z2 = 1.95996398454**2
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    radius = np.sqrt((p * (1 - p) + z2 / (4 * n)) / n) * np.sqrt(z2) / denom
    return [max(0., center - radius), min(1., center + radius)]


def interval(values: pl.DataFrame, value: str, *, conditional: bool = False, mixed: bool = False) -> dict | None:
    """Resample formula clusters within each class. Mix numerator and denominator separately."""
    if values.is_empty() or values[value].null_count() == values.height:
        return None
    if values[value].null_count():
        raise ValueError(f"partially observed metric {value}")
    groups = (values.partition_by("cls", as_dict=True) if mixed else {(None,): values})
    if mixed and set(q[0] for q in groups) != set(CLASS_MIX):
        return None
    rs = np.random.default_rng(20261128)
    hits, total, n, n_eligible = 0., 0., 0, 0
    bootstrap = np.zeros((2000, 2))
    for (cls,), rows in sorted(groups.items()):
        eligible = pl.col("catalogue") if conditional else pl.lit(True)
        by_formula = rows.group_by("truth_formula").agg(
            num=pl.when(eligible).then(pl.col(value)).otherwise(0.).sum(),
            den=pl.when(eligible).then(1).otherwise(0).sum() if conditional else pl.len(),
            n=pl.len(),
        ).sort("truth_formula").select("num", "den", "n").to_numpy()
        num, den, count = by_formula.sum(axis=0)
        weight = CLASS_MIX[cls] if mixed else 1.
        hits += weight * num / count
        total += weight * den / count
        n += int(count)
        n_eligible += int(den)
        draw = by_formula[rs.integers(len(by_formula), size=(len(bootstrap), len(by_formula)))].sum(axis=1)
        bootstrap += weight * draw[:, :2] / draw[:, 2:3]
    if total == 0:
        return None
    p = hits / total
    observed = bootstrap[:, 1] > 0
    low, high = np.quantile(bootstrap[observed, 0] / bootstrap[observed, 1], [.025, .975])
    if high == low:
        low, high = wilson(p, n_eligible)
    return {"value": float(p), "ci95": [float(low), float(high)], "n": n_eligible, "roster": n}


def delta_depths(pairs) -> list[int | None]:
    """Elemental feasibility through four moves, with unlimited compatible sites."""
    from casmi.generate.delta import DIRECT, ZERO, add, formula_delta, subtract

    one = set(DIRECT) | {ZERO}
    two = {add(a, b) for a in one for b in one}
    can_change = np.any(np.asarray(list(one)) != 0, axis=0)

    def depth(delta):
        if any(x and not can_change[i] for i, x in enumerate(delta)):
            return None
        if delta in one:
            return 1
        if delta in two:
            return 2
        if any(subtract(delta, a) in two for a in one):
            return 3
        if any(subtract(delta, a) in two for a in two):
            return 4
        return None

    deltas = [formula_delta(seed, target) if seed else None for seed, target in pairs]
    lookup = {d: depth(d) for d in set(deltas) if d is not None}
    return [lookup.get(d) for d in deltas]


def add_graft(roster: pl.DataFrame, data: Path, inputs: dict, *, exact_one: bool) -> pl.DataFrame:
    report = read_json(file(data, GRAFT / "guarded_graft/eval/report.json", inputs))
    menus = pl.read_parquet(file(data, GRAFT / "prepared/menus.parquet", inputs, report["inputs"]["data:menus"]))
    menus = menus.filter(pl.col("panel").is_in(["w1", "np500", "z_np"])).with_columns(
        pl.col("panel").replace({"np500": "np500-k128"})
    )
    joined = menus.select("panel", "qid", "actions", "seed_rows", "seed_formulas", "seed_keys").join(
        roster.select("panel", "qid", "truth_key", "truth_formula", "truth_smiles"),
        on=["panel", "qid"], validate="1:1",
    )
    if joined.filter(pl.col("seed_keys").list.contains(pl.col("truth_key"))).height:
        raise ValueError("an archived donor is the query's held truth identity")
    offers = joined.select("panel", "qid", "truth_key", "actions").explode("actions", empty_as_null=True).with_columns(
        match=pl.col("actions").struct.field("key") == pl.col("truth_key")
    ).group_by("panel", "qid").agg(graft=pl.col("match").fill_null(False).any())
    if (offers.height != 1143 or offers["graft"].sum() != 129):
        raise ValueError("fixed graft archive does not reproduce its menu ceiling")
    depths = delta_depths(joined.select(pl.col("seed_formulas").list.first(), "truth_formula").iter_rows())
    limits = joined.select("panel", "qid").with_columns(tailoring_delta_depth=pl.Series(depths, dtype=pl.UInt8))
    if exact_one:
        limits = limits.join(read_exact_one(data, inputs, joined), on=["panel", "qid"], validate="1:1")
        outside = limits.filter(pl.col("exact_one_v4_nearest") &
                                pl.col("tailoring_delta_depth").ne(1).fill_null(True))
        if outside.height:
            raise ValueError("nearest-donor exact hit violates its elemental bound")
    return (roster.join(offers, on=["panel", "qid"], how="left", validate="1:1")
            .join(limits, on=["panel", "qid"], how="left", validate="1:1"))


def read_exact_one(data: Path, inputs: dict, joined: pl.DataFrame) -> pl.DataFrame:
    from casmi.absent.evolve import _unpack, prepare_parents
    from casmi.compile_cache import grant
    from casmi.generate.delta import DIRECT, counts, formula_delta, graph_counts
    from casmi.generate.edit_beam import parent_graph
    from casmi.generate.switch import skeleton_hash
    from scripts.editsearch.c3_audit import _hit, _options

    plan = []
    seed_rows = set()
    truth_drawings = set()
    for row in joined.drop("actions").iter_rows(named=True):
        target = row["truth_formula"]
        donors = [(rank, seed, formula)
                  for rank, (seed, formula) in enumerate(zip(row["seed_rows"], row["seed_formulas"], strict=True))
                  if formula_delta(formula, target) in DIRECT]
        seed_rows.update(seed for _, seed, _ in donors)
        if donors:
            truth_drawings.add(row["truth_smiles"])
        plan.append((row, donors))

    prep = read_json(file(data, GRAFT / "prepared/prepare.json", inputs))
    path = Path("e2s/kgroups/smiles.parquet")
    addresses = (pl.scan_parquet(file(data, path, inputs, prep["inputs"]["drawings"]["digest"]))
                 .filter(pl.col("row").is_in(sorted(seed_rows))).collect())
    seed_draw = dict(addresses.select("row", "smiles").iter_rows())
    if set(seed_draw) != seed_rows or addresses.height != len(seed_rows):
        raise ValueError("archived donor ordinal lost its unique physical drawing")
    wires = prepare_parents(sorted(set(seed_draw.values())), workers=min(2, grant()))
    graphs = {s: _unpack(wire).graph for s, wire in wires.items() if wire is not None}
    truths = {s: parent_graph(s) for s in truth_drawings}
    result = []
    for row, donors in plan:
        target = counts(row["truth_formula"])
        truth = truths.get(row["truth_smiles"])
        nearest, any_donor, supported = False, False, 0
        if donors and truth is not None and len(truth) <= 96 and graph_counts(truth) == target:
            skel = skeleton_hash(truth.element, truth.hs, truth.bonds)
            for rank, seed, formula in donors:
                found = graphs.get(seed_draw[seed])
                if found is None:
                    continue
                if graph_counts(found) != counts(formula):
                    raise ValueError(f"cached donor {seed} differs from its licensed formula")
                supported += 1
                menu = _options(found, target, 1)
                if _hit(menu, target, skel, row["truth_key"]):
                    any_donor = True
                    nearest = rank == 0
                    break
        result.append({"panel": row["panel"], "qid": row["qid"], "exact_one_v4_nearest": nearest,
                       "exact_one_v4_any": any_donor, "any_applicable_supported_donor": supported > 0})
    return pl.DataFrame(result)


def z_neighbor(roster: pl.DataFrame, data: Path, inputs: dict) -> pl.DataFrame:
    manifest = read_json(file(data, NEIGHBORS / "read/read.json", inputs))
    if manifest["inputs"]["c3_truths"] != inputs[str(GUARD / "truths.parquet")]:
        raise ValueError("z_np older edit certificates were measured on other truth roles")
    pairs = pl.read_parquet(file(data, NEIGHBORS / "read/pairs.parquet", inputs,
                                 manifest["outputs"]["pairs.parquet"]))
    # These are the signed older spectral retrieval lanes, separate from V4 top-donor admission.
    witnesses = (pairs.filter(pool="z_np", source="spectral")
                 .group_by("qid").agg(
                     any_one=pl.col("edit_distance").eq(1).any(),
                     any_two=pl.col("edit_distance").is_in([1, 2]).any(),
                 ))
    return (roster.filter(panel="z_np").join(witnesses, on="qid", how="left", validate="1:1")
            .with_columns(pl.col("any_one", "any_two").fill_null(False)))


def summarize(roster: pl.DataFrame, neighbor: pl.DataFrame) -> dict:
    out = {}
    for panel in PANELS:
        rows = roster.filter(pl.col("panel") == panel)
        out[panel] = {"catalogue": interval(rows, "catalogue")}
        for law in ("legacy", "v6"):
            out[panel][law] = {str(k): interval(rows, f"{law}_r{k}", conditional=True) for k in K}
        graft = rows.filter(pl.col("graft").is_not_null())
        out[panel]["fixed_graft"] = interval(graft, "graft")
        out[panel]["nearest_v4_tailoring_upper_bound"] = {
            str(k): interval(graft.with_columns(feasible=pl.col("tailoring_delta_depth").le(k).fill_null(False)),
                             "feasible")
            for k in (1, 2, 3, 4)
        }
        for col in ("exact_one_v4_nearest", "exact_one_v4_any", "any_applicable_supported_donor"):
            if col in graft.columns:
                out[panel][col] = interval(graft, col)
        if panel == "z_np":
            out[panel]["expanded_catalogue"] = interval(rows, "z_expanded")
            out[panel]["older_spectral_k8"] = {col: interval(neighbor, col) for col in ("any_one", "any_two")}
            local = pl.col("graft") | pl.col("any_two")
            if "exact_one_v4_any" in neighbor.columns:
                local = local | pl.col("exact_one_v4_any")
            union = neighbor.with_columns(
                outside_tested=~(pl.col("catalogue") | local),
                outside_expanded=~(pl.col("z_expanded") | local),
            )
            out[panel]["outside_tested_catalogue_and_local_menus"] = interval(union, "outside_tested")
            out[panel]["outside_expanded_catalogue_and_local_menus"] = interval(union, "outside_expanded")
    w1 = roster.filter(panel="w1")
    out["w1_class_mix"] = {"catalogue": interval(w1, "catalogue", mixed=True), "weights": CLASS_MIX}
    for law in ("legacy", "v6"):
        out["w1_class_mix"][law] = {str(k): interval(w1, f"{law}_r{k}", conditional=True, mixed=True) for k in K}
    out["w1_class_mix"]["classes"] = {
        cls: interval(w1.filter(pl.col("cls") == cls), "catalogue") for cls in CLASS_MIX
    }
    board = w1.with_columns(structural_catalogue=pl.col("catalogue") & pl.col("cls").ne("C3"))
    out["w1_class_mix"]["catalogue_if_c3_truly_absent"] = interval(board, "structural_catalogue", mixed=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exact-one", action="store_true",
                        help="also check every licensed single edit from the signed V4 donor roster")
    args = parser.parse_args()
    inputs = {}
    with usage.Scope() as scope:
        roster = read_roster(args.data, inputs)
        rows = add_legacy(add_catalogue(roster, args.data, inputs), args.data, inputs)
        rows = add_graft(rows, args.data, inputs, exact_one=args.exact_one)
        result = summarize(rows, z_neighbor(rows, args.data, inputs))
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "proposals.parquet"
    rows.drop("truth_smiles").sort("panel", "qid").write_parquet(target)
    receipt.write(args.out / "proposals.json", {"metrics": result, "inputs": inputs,
                                               "output": receipt.file_digest(target), "usage": scope.report()})
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
