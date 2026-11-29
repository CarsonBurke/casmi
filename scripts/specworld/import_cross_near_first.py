"""Project Arm B's published pool identities onto Arm C's signed candidate tapes."""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.e2s.isomers import IsomerStore
from casmi.specworld.data import check_unsealed
from scripts.frag_physics.roster import Inputs, read
from scripts.neuralms.fitdata import V4_CORPUS
from scripts.specworld.analog_delta_coverage import ROUTE
from scripts.specworld.diagnose_analog_delta_shift import ROSTER, ROSTER_SHA
from scripts.specworld.physics_data import open_signed_fit
from scripts.specworld.profile_analog_delta import ROOT
from scripts.specworld.read_analog_delta_quarter import held_tables, paired_w1_gate

W1_CELL = "w1q x w1-slate"
NEAR_CELL = "valq x nearest-63"
KEY = ["bag_id", "row", "key", "is_true"]


def w1_rows(tape, sha, inputs):
    cases = pl.read_parquet(inputs.bind(tape, sha)).filter(pl.col("cell") == W1_CELL)
    if (cases["qid"].n_unique() != 200 or set(cases["graph_store"]) != {"w1"}
            or set(cases["unit_store"]) != {"w1"} or ((cases["slot"] == 0) != cases["is_truth"]).any()
            or not cases["forward_v4"].is_finite().all()):
        raise ValueError("Arm B's witness must bind the 200 signed W1 sample bags")
    drawn, bags, _ = held_tables("w1", inputs)
    sample = cases.select(bag_id="qid", row="row", key="key", is_true="is_truth", producer_forward="forward_v4")
    identity = drawn.select(KEY).schema
    sample = sample.cast(identity)
    parity = sample.join(drawn.select(*KEY, "forward_v4"), on=KEY, validate="1:1")
    if len(parity) != len(sample) or (parity["producer_forward"] != parity["forward_v4"]).any():
        raise ValueError("Arm B and Arm C disagree on W1 drawing identities or Forward-v4 scores")
    # The key-deduped exact RR@25 law can differ from Arm B's rounded midrank mean.
    report = paired_w1_gate(drawn.with_columns(reader=pl.col("forward_v4")), bags, sample)
    return sample.select(KEY).sort(KEY), {"bags": report["bags"], "rows": len(sample),
                                         "forward_v4_mrr_at_25": report["mrr_at_25"]["forward_v4"]}


def signed_folds(inputs):
    proof = read(inputs.bind(ROSTER / "manifest.json", ROSTER_SHA))
    for part in proof["parts"]:
        folder = ROSTER / part["path"]
        stamp = read(inputs.bind(folder / "manifest.json", part["manifest"]))
        yield part["fold"], inputs.bind(folder / "negatives.parquet", stamp["outputs"]["negatives.parquet"])


def validation_family(family):
    return int(hashlib.blake2b(family.encode(), digest_size=4).hexdigest(), 16) % 50 == 0


def owner_rows(root, source, inputs):
    pack = root / "pack"
    manifest = read(inputs.bind(pack / "manifest.json"))
    if manifest["binding"] != source.binding:
        raise ValueError("Arm B's physical graph pack differs from the signed V4 store")
    members = source.members.with_row_index("owner").select(
        pl.col("owner").cast(pl.UInt32), pl.col("mol_id").cast(pl.Int64).alias("qid"), "key", "formula", "row",
    )
    own = pl.read_parquet(inputs.bind(pack / "owners.parquet"))
    own = own.cast({"owner": pl.UInt32}).join(members, on=["owner", "key", "formula"], validate="1:1").sort("owner")
    if len(own) != len(members) or len(own) != 240_400:
        raise ValueError("Arm B's owner ordinals differ from the full V4 signed order")
    roots = ROOT / "family-routes"
    stamp = read(inputs.bind(roots / "manifest.json", ROUTE))
    roles = pl.read_parquet(inputs.bind(roots / "keys.parquet", stamp["outputs"]["keys.parquet"])).select(
        "qid", "component_key", key="metric_key", family="family", fold="fold",
    )
    route_fields = ["qid", "key", "family", "fold"]
    roles = roles.cast(own.select(route_fields).schema)
    routed = own.join(roles, on=route_fields, validate="1:1", maintain_order="left")
    if len(routed) != len(own):
        raise ValueError("Arm B's graph owners differ from the signed family fold")
    validation = pl.Series([validation_family(family) for family in own["family"]])
    routed = routed.with_columns(validation=validation).with_columns(
        closed_validation=pl.col("validation").any().over("component_key"),
    )
    return routed, manifest


def native_graphs(source, own, catalogue_graphs, inputs):
    families = own.group_by("formula").agg(pl.len().alias("owners"), pl.col("key").first().alias("only_key"))
    generic = (source.candidates.select("formula", "row", "key").unique(["formula", "key"], keep="first")
               .join(families, on="formula", how="inner", validate="m:1")
               .filter((pl.col("owners") > 1) | (pl.col("key") != pl.col("only_key"))).select("row", "key", "formula"))
    native = pl.concat((generic, own.select(*generic.columns)), how="vertical_relaxed").unique()
    if native["row"].is_duplicated().any() or len(native) != catalogue_graphs:
        raise ValueError("cannot reproduce Arm B's native graph row ordinals")
    roots = source.packed.parent
    rival = read(inputs.bind(V4_CORPUS.parent / "rivals/manifest.json"))
    base_receipt = next(value for name, value in rival["inputs"].items() if name.endswith("/kgroups/smiles.parquet"))
    pool_receipt = next(value for name, value in rival["inputs"].items() if name.endswith("/kmine2/pool.parquet"))
    base = pl.read_parquet(inputs.bind(roots / "smiles.parquet", base_receipt), columns=["row", "smiles"])
    pool = (pl.scan_parquet(inputs.bind(roots / "pool.parquet", pool_receipt)).select("row", "smiles")
            .join(native.select("row").lazy(), on="row", how="semi")
            .filter(pl.col("row") > base["row"].max()).unique().collect())
    if pool["row"].is_duplicated().any():
        raise ValueError("the signed kmine2 extension has ambiguous native graph drawings")
    draws = pl.concat((base, pool), how="vertical_relaxed")
    if not native.join(draws.select("row"), on="row", how="anti").is_empty():
        raise ValueError("the signed kmine2 drawing tables do not cover Arm B's complete native graph pack")
    return (native.sort("row").with_row_index("pack").cast({"pack": pl.Int64})
            .join(draws, on="row", validate="1:1", maintain_order="left"))


def check_native_bindings(root, own, native, inputs):
    pack = root / "pack"
    candidates = (pl.scan_parquet(inputs.bind(pack / "candidates.parquet")).filter(pl.col("pack") < len(native))
                  .select("pack", "key").unique().collect(engine="streaming"))
    truth = np.load(inputs.bind(pack / "truth_pack.npy"), allow_pickle=False)
    if truth.shape != (len(own),):
        raise ValueError("Arm B's native truth pack lost a V4 owner")
    spec = native.select("pack", "key")
    truths = own.select("key", pack=pl.Series(truth)).cast(spec.schema)
    if not candidates.join(spec, on=["pack", "key"], how="anti").is_empty() or not truths.join(
        spec, on=["pack", "key"], how="anti",
    ).is_empty():
        raise ValueError("Arm B's pack ordinals and signed native key mapping disagree")
    return len(candidates)


def selected_shared_keys(root, requested, boundary, inputs):
    stamp = read(inputs.bind(root / "shared/manifest.json"))
    if stamp["roster_manifest_sha256"] != ROSTER_SHA:
        raise ValueError("Arm B's shared graph pack was built from another roster")
    shared = inputs.bind(root / "shared/shared.parquet")
    required = requested.filter(pl.col("pack") >= boundary).select((pl.col("pack") - boundary).alias("shared"))
    decoded = (pl.scan_parquet(shared).select("shared", "key").join(required.lazy(), on="shared", how="semi")
               .unique().collect().select((pl.col("shared") + boundary).alias("pack"), "key"))
    if len(decoded) != len(required) or decoded["pack"].is_duplicated().any():
        raise ValueError("Arm B's shared graph row lacks an unambiguous signed metric key")
    return decoded


def generated_index(wanted, own, fold, inputs):
    origins = []
    for origin, path in signed_folds(inputs):
        subset = (pl.scan_parquet(path).select("qid", "metric_key", "formula", "smiles", "source_flags")
                  .rename({"metric_key": "key"}).join(wanted.lazy(), on="key", how="semi").collect())
        origins.append(subset.with_columns(origin=pl.lit(origin, pl.Int8)))
    positives = own.select("qid", validation="closed_validation")
    union = pl.concat(origins).join(positives, on="qid", validate="m:1", maintain_order="left")
    if union["validation"].null_count():
        raise ValueError("generated source origin is absent from the V4 signed owners")
    return union.group_by("key").agg(pl.col("formula").first(), pl.col("formula").n_unique().alias("formulas"),
                                     pl.col("smiles").first(), pl.col("source_flags").bitwise_or(),
                                     drawing_count=pl.col("smiles").n_unique(),
                                     origin_min=pl.col("origin").min(), origin_max=pl.col("origin").max(),
                                     from_validation=pl.col("validation").any(),
                                     own_fold=(pl.col("origin") == fold).any())


def admit_origins(fold):
    truth = pl.col("truth_fold").is_null() | ((pl.col("truth_fold") == fold)
                                             & (~pl.col("truth_val") | pl.col("o_val")))
    derived = (pl.col("own_fold") & (pl.col("origin_min") == fold) & (pl.col("origin_max") == fold)
               & (~pl.col("from_validation") | pl.col("o_val")))
    return truth & (pl.col("native_smiles").is_not_null() | derived)


def normalized_fold(root, pools_sha, fold, limit, own, manifest, native, inputs):
    path = inputs.bind(root / "pack/pools.parquet", pools_sha)
    owners = own.filter(pl.col("fold") == fold).select(
        "owner", "qid", "formula", own_key="key", o_val="closed_validation",
    )
    pools = (pl.scan_parquet(path).select("owner", "pack", "source", "sim")
             .join(owners.select("owner").lazy(), on="owner", how="semi").collect())
    if (not len(pools) or pools.select("owner", "pack").is_duplicated().any()
            or not pools["sim"].is_finite().all() or not pools["source"].is_in([0, 1, 3, 4, 5, 6]).all()):
        raise ValueError("the published pool lacks valid row/source identities")
    keys = selected_shared_keys(root, pools.select("pack").unique(), manifest["catalogue_graphs"], inputs)
    provenance = generated_index(keys.select("key").unique(), own, fold, inputs)
    generic = native.sort("row").unique(["formula", "key"], maintain_order=True).select(
        "formula", "key", native_smiles="smiles",
    )
    own_keys = own.select("key", truth_fold="fold", truth_val="closed_validation")
    index = (pl.concat((native.select("pack", "key", packed_smiles="smiles", packed_formula="formula"), keys),
                       how="diagonal_relaxed").join(provenance, on="key", how="left", validate="m:1"))
    index = index.join(own_keys, on="key", how="left", validate="m:1")
    candidates = (pools.join(index, on="pack", how="left", validate="m:1")
                  .join(owners, on="owner", validate="m:1", suffix="_owner"))
    checks = candidates.select(
        unresolved=pl.col("key").is_null().sum(), own_truth=(pl.col("key") == pl.col("own_key")).sum(),
        generated_formula_conflict=(pl.col("formula").is_not_null() & ((pl.col("formulas") != 1)
                                    | (pl.col("formula") != pl.col("formula_owner")))).sum(),
        packed_formula_conflict=(pl.col("packed_formula") != pl.col("formula_owner")).sum(),
    ).row(0, named=True)
    if any(checks.values()):
        raise ValueError(f"Arm B's pool conflicts with Arm C's signed identities: {checks}")
    candidates = (candidates.drop("formula").rename({"formula_owner": "formula"})
                  .join(generic, on=["key", "formula"], how="left", validate="m:1"))
    filtered = (candidates.filter(admit_origins(fold))
                .with_columns(smiles=pl.coalesce("packed_smiles", "native_smiles", "smiles"),
                              source_flags=pl.when(pl.col("native_smiles").is_not_null())
                              .then(pl.lit(1, dtype=pl.UInt8)).otherwise(pl.col("source_flags")))
                .sort("qid", "sim", "key", descending=[False, True, False])
                .unique(["qid", "key"], maintain_order=True).group_by("qid", maintain_order=True).head(limit))
    if filtered["smiles"].null_count():
        raise ValueError("a routed pool key has no signed drawing")
    rows = filtered.with_columns(rank=pl.int_range(pl.len(), dtype=pl.Int32).over("qid")).select(
        "qid", metric_key="key", smiles="smiles", formula="formula", source_flags="source_flags", rank="rank",
    )
    missing = owners.join(rows.select("qid").unique(), on="qid", how="anti")
    if len(missing):
        # A strict fold recheck can exhaust an imported slate. Preserve the signed local roster for that owner.
        original = next(path for local, path in signed_folds(inputs) if local == fold)
        local = (pl.scan_parquet(original).join(missing.select("qid", "o_val").lazy(), on="qid", how="inner")
                 .rename({"metric_key": "key"}).collect())
        public = local.filter(((pl.col("source_flags") & 1) != 0) & pl.col("isomer_row").is_not_null())
        if len(public):
            catalogue = IsomerStore(unmasked=True)
            meta = catalogue.path / "meta.json"
            original_stamp = read(inputs.bind(original.parent / "manifest.json"))
            inputs.bind(meta, original_stamp["inputs"][str(meta.resolve())])
            public = public.select("qid", "key").with_columns(
                catalogue_smiles=pl.Series(catalogue.smiles(public["isomer_row"].to_numpy())),
            )
        else:
            public = public.select("qid", "key").with_columns(catalogue_smiles=pl.lit(None, dtype=pl.String))
        origin = generated_index(local.select("key").unique(), own, fold, inputs).drop("formula", "smiles", "source_flags")
        fallback = (local.join(own_keys, on="key", how="left").join(origin, on="key", validate="m:1")
                    .join(generic, on=["key", "formula"], how="left", validate="m:1")
                    .join(public, on=["qid", "key"], how="left", validate="1:1")
                    .with_columns(native_smiles=pl.coalesce("native_smiles", "catalogue_smiles"))
                    .filter(admit_origins(fold)).with_columns(
                        smiles=pl.coalesce("native_smiles", "smiles"),
                        source_flags=pl.when(pl.col("native_smiles").is_not_null()).then(1)
                        .otherwise(pl.col("source_flags")).cast(pl.UInt8),
                    ).sort("qid", "key")
                    .group_by("qid", maintain_order=True).head(limit).with_columns(
                        rank=pl.int_range(pl.len(), dtype=pl.Int32).over("qid"), metric_key=pl.col("key"),
                    ).select(rows.columns).cast(rows.schema))
        if fallback["qid"].n_unique() != len(missing):
            raise ValueError("the strict cross-fold replay left an owner without legal rivals")
        rows = pl.concat((rows, fallback)).sort("qid", "rank")
    return rows, {"received": len(pools), "retained": len(rows), "covered_owners": rows["qid"].n_unique(),
                  "routed_owners": len(owners), "fallback_owners": len(missing),
                  "shared_native_drawings": filtered.filter(pl.col("packed_smiles").is_null()
                                                           & pl.col("native_smiles").is_not_null()).height,
                  "shared_ambiguous_drawings": filtered.filter(pl.col("packed_smiles").is_null()
                                                              & (pl.col("drawing_count") > 1)).height}


def nearest_rows(root, tape, sha, own, manifest, native, inputs):
    cases = pl.read_parquet(inputs.bind(tape, sha)).filter(pl.col("cell") == NEAR_CELL)
    if (cases["qid"].n_unique() != 200 or set(cases["graph_store"]) != {"pack"} or set(cases["unit_store"]) != {"v4"}
            or ((cases["slot"] == 0) != cases["is_truth"]).any() or cases.select("qid", "slot").is_duplicated().any()):
        raise ValueError("Arm B's nearest-63 cell is missing signed V4 graph or acquisition roles")
    units = root / "units/v4"
    unit_id = cases["unit"].to_numpy()
    item = np.load(inputs.bind(units / "item.npy"), mmap_mode="r", allow_pickle=False)
    slots = np.load(inputs.bind(units / "slot_scan.npy"), mmap_mode="r", allow_pickle=False)
    if (unit_id.min() < 0 or unit_id.max() >= len(item) or not np.array_equal(item[unit_id], cases["qid"].to_numpy())
            or np.any(slots[unit_id, 0] < 0)):
        raise ValueError("Arm B's sampled unit ordinal does not belong to its V4 owner")
    cases = cases.select(owner=pl.col("qid").cast(pl.UInt32), pack="row", case_key="key", is_true="is_truth").with_columns(
        scan=pl.Series(slots[unit_id, 0]),
    )
    requested = cases.select("pack").unique()
    keys = selected_shared_keys(root, requested, manifest["catalogue_graphs"], inputs)
    union = generated_index(keys.select("key").unique(), own, -1, inputs)
    draws = pl.concat((native.select("pack", "key", "smiles", "formula"),
                       keys.join(union, on="key", validate="m:1").select("pack", "key", "smiles", "formula", "drawing_count")),
                      how="diagonal_relaxed")
    rows = (cases.join(draws, on="pack", how="left", validate="m:1")
            .join(own.select("owner", "qid", "validation", own_key="key", own_formula="formula"),
                  on="owner", validate="m:1"))
    if (len(rows) != len(cases) or rows["key"].null_count() or not rows["validation"].all()
            or not (rows["formula"] == rows["own_formula"]).all()
            or ((rows["case_key"] != "") & (rows["case_key"] != rows["key"])).any()
            or ((rows["own_key"] == rows["key"]) != rows["is_true"]).any()
            or rows.select("qid", "key").is_duplicated().any()):
        raise ValueError("nearest-63 rows failed their signed owner, formula or exact-key join")
    return rows.select("qid", metric_key="key", smiles="smiles", formula="formula", is_true="is_true", scan="scan"), {
        "owners": rows["qid"].n_unique(), "rows": len(rows),
        "shared_ambiguous_drawings": rows.filter(pl.col("drawing_count") > 1).height,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--w1-cases", type=Path, required=True)
    parser.add_argument("--w1-sha256", required=True)
    parser.add_argument("--cross-root", type=Path)
    parser.add_argument("--pools-sha256")
    parser.add_argument("--nearest-cases", type=Path)
    parser.add_argument("--nearest-sha256")
    parser.add_argument("--limit", type=int, default=63)
    args = parser.parse_args()
    if (bool(args.cross_root) != bool(args.pools_sha256 or args.nearest_cases)
            or bool(args.nearest_cases) != bool(args.nearest_sha256) or args.limit < 12):
        parser.error("provide the producer root with a final pool digest or pinned nearest-63 cases and at least 12 rivals")
    out = check_unsealed(args.out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temporary, usage.Scope() as scope:
        began = time.perf_counter()
        stage = Path(temporary) / "handoff"
        stage.mkdir()
        inputs = Inputs()
        cases = check_unsealed(args.w1_cases)
        w1, w1_report = w1_rows(cases, args.w1_sha256, inputs)
        w1.write_parquet(stage / "w1.parquet")
        fit_report = []
        native_report = nearest_report = None
        if args.cross_root is not None:
            root = check_unsealed(args.cross_root)
            source = open_signed_fit(read_peak_features=False)
            own, manifest = owner_rows(root, source, inputs)
            native = native_graphs(source, own, manifest["catalogue_graphs"], inputs)
            native_report = {"graph_rows": len(native), "candidate_bindings": check_native_bindings(root, own, native, inputs),
                             "validation_families_owners": int(own["validation"].sum()),
                             "validation_copy_closed_owners": int(own["closed_validation"].sum())}
            own.filter("validation").select("qid", metric_key="key").write_parquet(stage / "validation-owners.parquet")
            if args.nearest_cases is not None:
                nearest, nearest_report = nearest_rows(
                    root, check_unsealed(args.nearest_cases), args.nearest_sha256, own, manifest, native, inputs,
                )
                nearest.write_parquet(stage / "nearest63.parquet")
            if args.pools_sha256:
                for fold in range(4):
                    started = time.perf_counter()
                    rows, checked = normalized_fold(root, args.pools_sha256, fold, args.limit, own, manifest, native, inputs)
                    rows.write_parquet(stage / f"fold-{fold}.parquet")
                    del rows
                    fit_report.append({"fold": fold, **checked, "wall_s": time.perf_counter() - started})
                    print(fit_report[-1], flush=True)
        outputs = {path.name: receipt.file_digest(path) for path in sorted(stage.glob("*.parquet"))}
        receipt.write(stage / "manifest.json", {"w1": w1_report, "native": native_report, "nearest63": nearest_report,
                                                "folds": fit_report, "outputs": outputs,
                                                "wall_s": time.perf_counter() - began,
                                                "inputs": inputs.digests, "usage": scope.report()})
        stage.rename(out)


if __name__ == "__main__":
    main()
