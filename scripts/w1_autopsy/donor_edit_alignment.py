"""Test exact one-operation evidence from the same measured W1 donors as Morgan."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.cache import cached_values
from casmi.chem import keys_sharing, parse_formula
from casmi.compile_cache import grant
from casmi.generate.edits import EDITS
from casmi.generate.guided import GUIDED_EDITS
from casmi.generate.pipeline import EDIT_CACHE, IDENTITY_CACHE, _identities, _products
from scripts.iso_unified.evaluate import paired
from scripts.w1_autopsy.report import ID, rank

INPUT = Path("tmp/iso_rag_20261125/wide-donors/w1-input/input.json")
SIDECAR = Path("tmp/iso_rag_20261125/v4-flash-sidecars/w1-r25/manifest.json")
WIDTH, PREFIX = 25, 4
ARMS = ("morgan_flash", "morgan_mean", "edit_owner_count", "morgan_plus_edit")


@dataclass(frozen=True)
class Inputs:
    bags: pl.DataFrame
    candidates: pl.DataFrame
    donors: pl.DataFrame
    donor_flash: np.ndarray
    tanimoto: np.ndarray
    blocked_keys: int
    blocked_slots: int
    inputs: dict


def load(data: Path, root: Path) -> Inputs:
    stage = root / "stage-v3/read.json"
    origin, sidecar = data / INPUT, data / SIDECAR
    spec, manifest, ledger = map(read_json, (origin, sidecar, stage))
    digests = {role: receipt.file_digest(path) for role, path in (
        ("w1_stage", stage), ("r25_origin", origin), ("r25_sidecar", sidecar),
    )}
    if (spec["format"] != "iso-rag-input-v1" or manifest["format"] != "iso-rag-sidecar-v3"
            or (manifest["width"], manifest["peak_width"]) != (WIDTH, PREFIX)
            or manifest["inputs"]["origin"] != digests["r25_origin"]):
        raise ValueError("R25 sidecar does not bind its W1 input and donor widths")

    def checked(role, path, digest):
        exact = require_digest(path, digest)
        digests[role] = digest
        return exact

    def stage_table(name, columns=None):
        file = name + ".parquet"
        return pl.read_parquet(checked(name, stage.with_name(file), ledger["outputs"][file]), columns=columns)

    def native_table(name, columns):
        table = spec["tables"][name]
        file = Path(table["path"])
        if manifest["inputs"][file.name] != table["digest"]:
            raise ValueError(f"R25 sidecar addresses another {name} ledger")
        return pl.read_parquet(checked(name + "_native", origin.parent / file, table["digest"]), columns=columns)

    def array(name):
        file = name + ".npy"
        return np.load(checked(name, sidecar.with_name(file), manifest["outputs"][file]),
                       mmap_mode="r", allow_pickle=False)

    w1 = stage_table("queries")
    bags = w1.filter(pl.col("guarded") & (pl.col("pool") == "np") & ~pl.col("member"))
    if len(w1) != 2750 or int(w1["guarded"].sum()) != 2736 or len(bags) != 97 or bags["bag_id"].is_duplicated().any():
        raise ValueError("W1 query ledger does not preserve the 97 broad-guard NP nonmembers")
    blocked = (w1.join(bags.select("family").unique(), on="family", how="semi")["truth_key"]
               .drop_nulls().unique())
    if not bags["truth_key"].is_in(blocked.implode()).all():
        raise ValueError("W1 family closure does not cover every selected truth")

    old = stage_table("candidates")
    native = native_table("candidates", [*ID, "row"]).sort("bag_id", "row")
    bag_ids, candidate_keys, flash, present, pair = map(
        array, ("bag_ids", "candidate_keys", "flash_entropy", "donor_present", "pair"),
    )
    shape = (len(bag_ids), WIDTH)
    columns = ["bag_id", "row"]
    if (len(old) != 351632 or len(native) != len(old) or old["full_row"].is_duplicated().any()
            or not old.select(ID).sort(*ID).equals(native.select(ID).sort(*ID))
            or native.select(columns).is_duplicated().any()
            or not np.array_equal(candidate_keys, native.select(columns).to_numpy())
            or not np.array_equal(bag_ids, w1["bag_id"].sort().to_numpy())
            or flash.shape != shape or present.shape != shape or present.dtype != bool
            or pair.ndim != 3 or pair.shape[:2] != (len(native), WIDTH)):
        raise ValueError("R25 arrays do not match the signed physical K128 slate")

    drawings = native_table("drawings", ["row", "smiles"])
    at = np.flatnonzero(native["bag_id"].is_in(bags["bag_id"].implode()).to_numpy())
    candidates = (native[at].join(old, on=list(ID), validate="1:1", maintain_order="left")
                  .join(drawings, on="row", how="left", validate="m:1", maintain_order="left"))
    if len(candidates) != len(at) or candidates["smiles"].null_count():
        raise ValueError("NP candidate drawings do not bind every selected physical row")

    donors = native_table("donors", ["bag_id", "lib_row", "query_row", "rank", "key", "formula"])
    donors = donors.filter(pl.col("bag_id").is_in(bags["bag_id"].implode()))
    if (donors.select("bag_id", "rank").is_duplicated().any() or donors.select("bag_id", "key").is_duplicated().any()
            or donors.filter(pl.col("rank") >= WIDTH).height or donors.null_count().sum_horizontal().item()):
        raise ValueError("NP donors repeat a slot or a metric owner, or have an invalid row")
    native_bags = native_table("bags", ["bag_id", "spectra"])
    bound = donors.join(native_bags, on="bag_id", how="left", validate="m:1")
    if not bound.select(pl.col("spectra").list.contains(pl.col("query_row")).fill_null(False).all()).item():
        raise ValueError("a donor match cites a query scan outside its signed bag")

    bag_pos = np.searchsorted(bag_ids, donors["bag_id"].to_numpy())
    slot = donors["rank"].to_numpy()
    strength = flash[bag_pos, slot]
    observed = present[bag_pos, slot] & np.isfinite(strength) & (strength > 0)
    excluded = donors["key"].is_in(blocked.implode()).to_numpy()
    keep = observed & ~excluded
    weights = np.zeros(shape, dtype=np.float32)
    weights[bag_pos[keep], slot[keep]] = strength[keep]
    donors = (donors.with_columns(flash=pl.Series(strength)).filter(pl.Series(keep))
              .rename({"key": "donor_key", "formula": "donor_formula"}))

    location = spec["stores"]["reference_store"]
    meta = origin.parent / location["path"] / "meta.parquet"
    digest = location["files"]["meta.parquet"]
    if manifest["inputs"]["reference_store/meta.parquet"] != digest:
        raise ValueError("R25 sidecar addresses another physical spectrum store")
    ids = pl.read_parquet(checked("reference_meta", meta, digest), columns=["mol_id"])["mol_id"]
    physical = donors["lib_row"].to_numpy()
    if len(physical) and (physical.min() < 0 or physical.max() >= len(ids)):
        raise ValueError("measured donor outside its signed physical spectrum store")
    refs = native_table("reference_structures", ["mol_id", "metric_key", "formula", "smiles"])
    donors = (donors.with_columns(ids.gather(physical).cast(refs.schema["mol_id"]))
              .join(refs, on="mol_id", how="left", validate="m:1"))
    if (donors["smiles"].null_count()
            or not donors.select(((pl.col("donor_key") == pl.col("metric_key"))
                                  & (pl.col("donor_formula") == pl.col("formula"))).fill_null(False).all()).item()):
        raise ValueError("a measured physical donor disagrees with its signed key, formula or drawing")

    candidate_bags = np.searchsorted(bag_ids, candidates["bag_id"].to_numpy())
    donor_keys = np.full(shape, b"", dtype="S14")
    # Assign keys from the retained physical ledger so the mask excludes each candidate's own identity.
    donor_keys[np.searchsorted(bag_ids, donors["bag_id"].to_numpy()), donors["rank"].to_numpy()] = (
        donors["donor_key"].to_numpy().astype("S14")
    )
    same_key = donor_keys[candidate_bags] == candidates["key"].to_numpy().astype("S14")[:, None]
    usable_flash = np.where(same_key, 0., weights[candidate_bags])
    tanimoto = np.asarray(pair[at, :, 0])
    if not np.isfinite(tanimoto[usable_flash > 0]).all():
        raise ValueError("a retained donor has no finite aligned Morgan comparator")

    supported = (candidates.join(bags.select("bag_id", "truth_key"), on="bag_id", validate="m:1")
                 .filter(pl.col("key") == pl.col("truth_key")).select("bag_id").unique().sort("bag_id"))
    reference_support = (stage_table("baselines", ["bag_id", "supported"]).filter("supported")
                         .join(bags.select("bag_id"), on="bag_id", how="semi").select("bag_id").sort("bag_id"))
    if not supported.equals(reference_support):
        raise ValueError("NP candidate rows do not preserve signed K128 truth support")
    return Inputs(bags, candidates, donors, usable_flash, tanimoto, len(blocked), int((observed & excluded).sum()), digests)


@cache
def _formula(formula: str) -> tuple[tuple[str, int], ...]:
    return tuple(sorted(parse_formula(formula).items()))


@cache
def _shift(formula: str, edit: int) -> tuple[tuple[str, int], ...] | None:
    counts = dict(_formula(formula))
    for element, delta in EDITS[edit].delta_counts.items():
        counts[element] = counts.get(element, 0) + delta
    return None if min(counts.values(), default=0) < 0 else tuple(sorted((e, n) for e, n in counts.items() if n))


def schedule(donors: pl.DataFrame, candidates: pl.DataFrame) -> pl.DataFrame:
    bag_formulas = {}
    for bag, group in candidates.select("bag_id", "formula").unique().group_by("bag_id"):
        lookup = bag_formulas.setdefault(bag[0], {})
        for formula in group["formula"]:
            lookup.setdefault(_formula(formula), []).append(formula)
    columns = ["bag_id", "rank", "lib_row", "donor_key", "flash", "smiles", "donor_formula"]
    plan = []
    for bag, slot, lib, owner, flash, drawing, formula in donors.select(columns).iter_rows():
        targets = bag_formulas.get(bag, {})
        for edit in GUIDED_EDITS:
            shifted = _shift(formula, edit)
            for target in targets.get(shifted, ()):
                plan.append((bag, slot, lib, owner, flash, EDITS[edit].name, target, f"{edit}\t{drawing}"))
    return pl.DataFrame(plan, schema={
        "bag_id": donors.schema["bag_id"], "rank": donors.schema["rank"], "lib_row": pl.Int64,
        "donor_key": pl.String, "flash": pl.Float32, "edit": pl.String, "formula": pl.String, "task": pl.String,
    }, orient="row")


def witnesses(plan: pl.DataFrame, candidates: pl.DataFrame, workers: int) -> tuple[pl.DataFrame, dict]:
    tasks = plan["task"].unique().to_list()
    products = cached_values(EDIT_CACHE, tasks, _products, {"products": pl.List(pl.String)}, workers,
                             chunk=64, key="task")
    drawings = (products.explode("products").rename({"products": "product"}).drop_nulls("product")
                .select("task", "product"))
    counts = {
        "formula_compatible_routes": len(plan), "unique_seed_edit_tasks": len(tasks),
        "failed_tasks": products["products"].null_count(), "unique_task_products": len(drawings),
    }
    wanted = drawings["product"].unique()
    keys = keys_sharing(wanted.to_list(), candidates["smiles"].unique().to_list(), workers)
    keyed = (pl.DataFrame({"product": wanted, "key": pl.Series(keys, dtype=pl.Binary).cast(pl.String)})
             .filter((pl.col("key") != "") & pl.col("key").is_in(candidates["key"].implode())))
    hit = (plan.join(drawings.join(keyed, on="product", validate="m:1"), on="task")
           .filter(pl.col("key") != pl.col("donor_key"))
           .join(candidates.select("bag_id", "qid", "row", "full_row", "formula", "key"),
                 on=["bag_id", "formula", "key"]))
    # Even if a template emits an off-formula product, only exact elemental witnesses can count.
    identity = cached_values(IDENTITY_CACHE, hit["product"].unique().to_list(), _identities,
                             {"ik14": pl.String, "formula": pl.String, "mono": pl.Float64}, workers,
                             chunk=64, key="product")
    # Compare Hill-style formulas by their neutral counts, accepting different field spellings.
    confirmed = {(product, target) for product, target, actual in
                 hit.select("product", "formula").unique().join(
                     identity.select("product", actual="formula"), on="product", validate="m:1",
                 ).iter_rows() if actual and _formula(actual) == _formula(target)}
    exact_formula = pl.Series([(product, formula) in confirmed
                               for product, formula in hit.select("product", "formula").iter_rows()], dtype=pl.Boolean)
    hit = (hit.filter(exact_formula)
           .drop("task").sort("bag_id", "row", "rank", "edit", "product"))
    counts["unique_product_drawings"] = len(wanted)
    counts["products_with_candidate_key"] = len(keyed)
    return hit, counts


def scores(data: Inputs, hit: pl.DataFrame) -> pl.DataFrame:
    by_candidate = hit.group_by("bag_id", "row").agg(
        raw_route_rows=pl.len(), edit_owner_count=pl.col("donor_key").n_unique(), best_witness_flash=pl.col("flash").max(),
        r4_owner_count=pl.col("donor_key").filter(pl.col("rank") < PREFIX).n_unique(),
    )
    flash, tan = data.donor_flash, data.tanimoto
    # Invalid or withheld slots contribute neither a maximum nor a weighted-mean denominator.
    tan = np.where(flash > 0, tan, 0.)
    weights = flash.astype(np.float64)**4
    total = weights.sum(axis=1)
    mean = np.divide((weights * tan).sum(axis=1), total, out=np.zeros_like(total), where=total > 0)
    return (data.candidates.drop("smiles").with_columns(
        morgan_flash=pl.Series((flash * tan).max(axis=1)), morgan_mean=pl.Series(mean),
        measured_owners=pl.Series(np.count_nonzero(flash, axis=1)),
    ).join(by_candidate, on=["bag_id", "row"], how="left", validate="1:1", maintain_order="left")
        .with_columns(pl.col("raw_route_rows", "edit_owner_count", "best_witness_flash", "r4_owner_count").fill_null(0))
        .with_columns(morgan_plus_edit=pl.col("morgan_flash") + .5 * pl.col("best_witness_flash")))


def summarize(bags: pl.DataFrame, candidates: pl.DataFrame) -> tuple[dict, pl.DataFrame]:
    per = rank(bags, candidates, ARMS)
    joined = candidates.join(bags.select("bag_id", "truth_key"), on="bag_id", validate="m:1")
    truths = joined.filter(pl.col("key") == pl.col("truth_key"))
    counts = {}
    for field in ("edit_owner_count", "r4_owner_count"):
        counts[field] = {
            f"ge_{threshold}": {
                "candidates": joined.filter(pl.col(field) >= threshold).select("bag_id", "key").unique().height,
                "truths": truths.filter(pl.col(field) >= threshold)["bag_id"].n_unique(),
            } for threshold in (1, 2)
        }
    family = per["family"].to_numpy()
    return {
        "queries": len(per), "supported_truths": int(per["supported"].sum()),
        "candidate_rows": len(candidates), "candidate_keys": joined.select("bag_id", "key").unique().height,
        "coverage": counts,
        "mrr_at_25": {arm: per[arm].mean() for arm in ARMS},
        "paired_vs_morgan_flash": {arm: paired((per[arm] - per["morgan_flash"]).to_numpy(), family)
                                   for arm in ARMS if arm != "morgan_flash"},
    }, per


def run(data: Path, root: Path, out: Path) -> None:
    with usage.Scope() as scope:
        panel = load(data.resolve(), root.resolve())
        routes = schedule(panel.donors, panel.candidates)
        hit, work = witnesses(routes, panel.candidates, grant())
        rows = scores(panel, hit)
        result, per = summarize(panel.bags, rows)
        out.mkdir(parents=True)
        outputs = {"witnesses.parquet": hit, "candidates.parquet": rows,
                   "per-query.parquet": per.drop("truth_key")}
        for name, frame in outputs.items():
            frame.write_parquet(out / name)
        config = {
            **result, **work, "blocked_family_truth_keys": panel.blocked_keys,
            "blocked_observed_donor_slots": panel.blocked_slots, "observed_donor_slots": len(panel.donors),
            "observed_np_bags": panel.donors["bag_id"].n_unique(),
            "edit_names": [EDITS[i].name for i in GUIDED_EDITS], "witness_weight": .5,
            "usage": scope.report(),
        }
        record = receipt.receipt({}, config)
        record["inputs"] = panel.inputs
        record["outputs"] = {name: receipt.file_digest(out / name) for name in outputs}
        receipt.write(out / "read.json", record)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.root, args.out)


if __name__ == "__main__":
    main()
