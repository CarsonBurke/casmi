"""Freeze an embargo-checked hard-negative side for c2-rank, with original graph and acquisition IDs.

Prepare each population once. Its native read can be published by scripts.hardneg.judge.read_terms
after the final writer cohort lands. Source provenance describes observed issuers independently of
training labels. A list with any unknown issuer is marked unavailable for the provenance-aware arm.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import hardneg
from casmi.cache import locked, write_part
from casmi.receipt import file_digest
from casmi.usage import Scope
from scripts.hardneg import issued_side, joint, judge

EXPERIMENT = Path("data/tmp/hardneg_20261120")
CONTESTS = Path("data/aligned/contests")
FROZEN_C2 = "b8aab786911d20930f236941958a4992419df46c017e1fb8c333fdb831e65450"
KEY = judge.IDENTITY


def certified_table(path, manifest, field):
    actual = file_digest(path)
    if manifest["outputs"].get(field) != actual:
        raise ValueError(f"{field} no longer matches its certified split or producer")
    return pl.read_parquet(path)


def issuer_table(catalogue=None, c2_pool=None):
    """Only genuinely independent nominations. C5 and historical W1 were target-censored/owner-seeded."""
    sets = []
    if catalogue is not None:
        sets.append(catalogue.select(*KEY, issuer=pl.lit("blind_catalogue_top96"), kind=pl.lit(0)))
    if c2_pool is not None:
        sets.append(
            c2_pool.drop_nulls("metric_key").select(*KEY, issuer=pl.lit("c2_emission"), kind=pl.lit(2))
        )
    if not sets:
        return pl.DataFrame(
            schema={
                "bag_id": pl.String,
                "metric_key": pl.String,
                "kind": pl.Int32,
                "issuers": pl.List(pl.String),
            }
        )
    return (
        pl.concat(sets)
        .unique()
        .group_by(KEY)
        .agg(pl.col("kind").min().alias("kind"), pl.col("issuer").unique().sort().alias("issuers"))
    )


def annotate_issuers(rows, issuers):
    result = rows.join(issuers, on=KEY, how="left", validate="1:1", maintain_order="left").rename(
        {"kind": "issuer_kind"}
    )
    known = pl.col("issuer_kind").is_not_null()
    # The answer identity never picks an issuer. It is used solely to exclude lists with no eligible loss.
    return (
        result.with_columns(
            kind_available=known.all().over("bag_id"),
            prov_subset=known
            & (pl.col("is_true") & known).any().over("bag_id")
            & (~pl.col("is_true") & known).any().over("bag_id"),
        )
        .with_columns(kind=pl.when("kind_available").then("issuer_kind").otherwise(None).cast(pl.Int64))
        .with_columns(prov=pl.col("kind"))
    )


def project_emissions(composite, selection, split_path, attempted, den, rows):
    """Project a published producer onto an independently registered physical subset, retaining every emission."""
    split = json.loads(split_path.read_text())
    role = composite["cohort_role"]
    parent = split_path.parent / (role + ".parquet")
    if composite["cohort_binding"] != file_digest(split_path) or composite["cohort"] != file_digest(parent):
        raise ValueError("C2 producer was bound to a different parent cohort")
    produced = certified_table(parent, split, role)
    selected = certified_table(selection, split, selection.stem)
    if produced["bag_id"].n_unique() != len(produced) or selected["bag_id"].n_unique() != len(selected):
        raise ValueError("cohort has repeated physical owners")
    if (
        produced.columns != selected.columns
        or selected.join(produced, on=selected.columns, how="anti").height
    ):
        raise ValueError("selected block is not a registered subset of the producer cohort")
    physical = ["bag_id", "spectra", "formula"]
    if not attempted.select(physical).sort("bag_id").equals(produced.select(physical).sort("bag_id")):
        raise ValueError("producer attempted different source spectra or formulas")
    if not den.select("qid", "bag_id").equals(attempted.select("qid", "bag_id")):
        raise ValueError("producer denominator changed its owner bindings")
    identity = selected.select("bag_id")
    selected_den = den.join(identity, on="bag_id", how="semi")
    selected_rows = rows.join(identity, on="bag_id", how="semi")
    observed = selected_rows.group_by("qid", "bag_id").len()
    check = selected_den.join(observed, on=["qid", "bag_id"], how="left", validate="1:1").with_columns(
        pl.col("len").fill_null(0)
    )
    if (
        len(selected_rows) != selected_den["emitted"].sum()
        or check.filter(pl.col("emitted") != pl.col("len")).height
    ):
        raise ValueError("producer projection lost a physical nomination")
    return selected_rows, selected_den


def published_emissions(store, iterations, emitted, finish_path, selection, split_path):
    source = finish_path.parent
    finish = json.loads(finish_path.read_text())
    artifact = source / "producer.json"
    composite = json.loads(artifact.read_text())
    opts = source / "proposal_binding.json"
    signed = json.loads(opts.read_text())
    digests = {
        name: file_digest(path)
        for name, path in {
            "finish.json": finish_path,
            "emitted.parquet": emitted,
            "observations.parquet": source / "observations.parquet",
            "denominator.parquet": source / "denominator.parquet",
            "attempted.parquet": source / "attempted.parquet",
            "binding.json": source / "binding.json",
        }.items()
    }
    if (
        finish["emitted"] != digests["emitted.parquet"]
        or finish["binding"] != digests["binding.json"]
        or composite["checkpoint"]["sha256"] != FROZEN_C2
        or signed["producer_artifact"] != file_digest(artifact)
        or not all(composite["files"][k] == v for k, v in digests.items())
    ):
        raise ValueError("emitted physical observations disagree with the composite C2 writer receipt")
    received = [hardneg.verify_round(store, i)["inputs"] for i in iterations]
    if not any(
        r.get("binding") == file_digest(opts)
        and r.get("observations") == digests["observations.parquet"]
        and r.get("producer_manifest") == composite
        and r.get("producer_artifact") == file_digest(artifact)
        for r in received
    ):
        raise ValueError("the selected rounds did not admit this exact C2 producer batch")
    rows = pl.read_parquet(emitted)
    if not rows["producer"].eq(composite["producer"]).all():
        raise ValueError("wrong C2 version for an emitted row")
    return project_emissions(
        composite,
        selection,
        split_path,
        pl.read_parquet(source / "attempted.parquet"),
        pl.read_parquet(source / "denominator.parquet"),
        rows,
    )


def strict_side(
    store,
    out,
    iterations,
    selection,
    split_path,
    own,
    search,
    *,
    c2_pool_path=None,
    c2_binding=None,
    catalogue_dir=None,
):
    split = json.loads(split_path.read_text())
    chosen = certified_table(selection, split, selection.stem).sort("bag_id")
    if (
        not len(chosen)
        or chosen["bag_id"].n_unique() != len(chosen)
        or chosen.filter(
            (pl.col("external_split") != "TRAIN")
            | (pl.col("role") != "fit")
            | ~pl.col("fold").is_between(0, 4)
        ).height
    ):
        raise ValueError("require distinct, external TRAIN, internal-fit bags with bound c2 folds")
    base = hardneg.verify_round(store, 0)
    registry = {x["outputs"].get("source_rows", {}).get("sha256") for x in base["inputs"]["producers"]}
    if file_digest(own)["sha256"] not in registry or not any(
        r["outputs"].get("pool") == file_digest(search) for r in base["inputs"]["producers"]
    ):
        raise ValueError("native search/spelling source disagrees with round zero")
    c2_pool = c2_den = None
    if (c2_pool_path is None) != (c2_binding is None):
        raise ValueError("need both the actual C2 emissions and their producer binding")
    if c2_pool_path is not None:
        c2_pool, c2_den = published_emissions(
            store, iterations, c2_pool_path, c2_binding, selection, split_path
        )
    cat = None
    if catalogue_dir is not None:
        receipt = json.loads((catalogue_dir / "binding.json").read_text())
        queries = certified_table(catalogue_dir / "queries.parquet", receipt, "queries")
        cat = certified_table(catalogue_dir / "nominations.parquet", receipt, "nominations")
        chem = chosen.select("bag_id", "formula").sort("bag_id")
        if not queries.select("bag_id", "formula").sort("bag_id").equals(chem):
            raise ValueError("blind catalogue issuer did not examine the same signed bags and formulas")
        inputs = receipt["inputs"]
        cohort = inputs.get("cohort") if "cohort_role" in inputs else inputs.get("first128")
        role = inputs.get("cohort_role", "first128")
        if (
            role != selection.stem
            or cohort != file_digest(selection)
            or inputs.get("split") != file_digest(split_path)
        ):
            raise ValueError("blind catalogue issuer was not bound to this bag selection")
    parent = EXPERIMENT / "c2/draw_split"
    panel = parent / "c2rank"
    physical_split = json.loads((panel / "split.json").read_text())
    parent_d = file_digest(parent / "split.json")
    if parent_d not in physical_split["inputs"].values():
        raise ValueError("guard manifest is not the declared c2-rank embargo parent")
    allowed = certified_table(panel / "allowed_bags.parquet", physical_split, "allowed_bags")
    ledger_keys, ledger_spectra = hardneg.training_exclusions(store)
    if chosen.select("spectra").explode("spectra").filter(pl.col("spectra").is_in(ledger_spectra)).height:
        raise ValueError("registered selection contains an externally held physical spectrum")
    identity = [
        "bag_id",
        "mol_id",
        "truth_key",
        "truth_smiles",
        "formula",
        "spectra",
        "fold",
        "role",
        "external_split",
        "lib",
        "e180",
    ]
    if len(chosen.join(allowed.select(identity), on=identity, how="anti")):
        raise ValueError("selected owners or folds do not agree with authoritative c2-rank embargo")
    args = {
        "rounds": {str(i): file_digest(store / "rounds" / f"{i:08d}" / "manifest.json") for i in iterations},
        "selection": file_digest(selection),
        "split": file_digest(split_path),
        "own": file_digest(own),
        "search": file_digest(search),
        "c2_emissions": file_digest(c2_pool_path) if c2_pool_path else None,
        "c2_binding": file_digest(c2_binding) if c2_binding else None,
        "protocol": "independent-source-v2",
        "builder": file_digest(Path(__file__)),
        "issuer_builder": file_digest(Path(issued_side.__file__)),
        "joint_builder": file_digest(Path(joint.__file__)),
        "adapter": file_digest(Path(judge.__file__)),
        "guard_parent": parent_d,
        "protected_keys": file_digest(parent / "protected_keys.parquet"),
        "ledger_exclusions": file_digest(store / "rounds/00000000/exclusions.json"),
        "catalogue_receipt": file_digest(catalogue_dir / "binding.json")
        if catalogue_dir is not None
        else None,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with locked(out.parent / ("." + out.name + ".lock")):
        if out.exists():
            old = json.loads((out / "side.json").read_text())
            if old["inputs"] != args:
                raise ValueError("a different cohort already owns this immutable side path")
            for name, d in old["files"].items():
                if file_digest(out / name) != d:
                    raise ValueError(f"published side changed: {name}")
            return old
        with tempfile.TemporaryDirectory(dir=out.parent) as d:
            ready = Path(d) / "side"
            parent = EXPERIMENT / "c2/draw_split"
            guards = certified_table(
                parent / "protected_keys.parquet",
                json.loads((parent / "split.json").read_text()),
                "protected_keys",
            )
            local_keys = guards["key"].to_list()
            protected = sorted(set(ledger_keys).union(local_keys))
            guards = pl.DataFrame({"metric_key": protected}, schema={"metric_key": pl.String})
            owners, all_rows = judge.training_view(store, iterations, chosen["bag_id"].to_list())
            if all_rows.filter(
                pl.col("is_true") & pl.col("metric_key").is_in(guards["metric_key"].to_list())
            ).height:
                raise ValueError("selected graph target is embargoed")
            all_rows = all_rows.join(guards, on="metric_key", how="anti")
            info = judge.prepare_side(
                store,
                iterations,
                ready,
                Path("data/aligned/wpack2"),
                chosen["bag_id"].to_list(),
                archives=(own, search, CONTESTS),
                physical_roster=(owners, all_rows),
            )
            pairs = pl.read_parquet(ready / "pairs.parquet")
            bags = pl.read_parquet(ready / "bags.parquet")
            signed = ["bag_id", "mol_id", "truth_key", "truth_smiles", "formula", "spectra", "lib"]
            if not chosen.select(signed).equals(owners.select(signed).sort("bag_id")):
                raise ValueError(
                    "source acquisition or target differs between embargo and physical training side"
                )
            labels = chosen.select("bag_id", "fold", "e180", "role", "external_split")
            bags = bags.join(labels, on="bag_id", validate="1:1", maintain_order="left")
            owners = owners.join(labels, on="bag_id", validate="1:1", maintain_order="left")
            metadata = labels.select("bag_id", "fold", "e180")
            all_rows, cache = judge.bind_graphs(all_rows)
            issuers = issuer_table(cat, c2_pool).join(guards, on="metric_key", how="anti")
            pairs = pairs.drop("graph_sid").join(
                all_rows.select(*judge.PHYSICAL, "graph_sid", "graph_available"),
                on=judge.PHYSICAL,
                validate="1:1",
                maintain_order="left",
            )
            if pairs["graph_sid"].null_count():
                raise ValueError("token row has no bound physical graph")
            pairs = (
                annotate_issuers(pairs, issuers)
                .join(metadata, on="bag_id", validate="m:1", maintain_order="left")
                .with_row_index("feature_row")
            )
            graphs = (
                annotate_issuers(all_rows, issuers)
                .join(metadata, on="bag_id", validate="m:1", maintain_order="left")
                .join(
                    pairs.select(*judge.PHYSICAL, "feature_row"),
                    on=judge.PHYSICAL,
                    how="left",
                    validate="1:1",
                    maintain_order="left",
                )
                .with_row_index("graph_pair")
            )
            write_part(graphs, ready / "graph_pairs.parquet")
            write_part(owners, ready / "graph_bags.parquet")
            if not pairs["bag"].is_sorted() or pairs.select(pl.struct(KEY).n_unique()).item() != len(pairs):
                raise ValueError("native side lost its unique bag/metric-key row order")
            write_part(pairs, ready / "pairs.parquet")
            write_part(bags, ready / "bags.parquet")
            write_part(bags.select("bag_id", "formula", "fold").sort("bag_id"), ready / "folds.parquet")
            ids = pairs.select("feature_row", *KEY, "smiles", "hypothesis", "c", "spelling", "graph_sid")
            write_part(ids, ready / "row_order.parquet")
            joint_price = None
            blind = None
            if cat is not None and c2_pool is not None:
                blind = issued_side.build(
                    store,
                    iterations,
                    ready / "blind",
                    owners,
                    graphs,
                    cat,
                    c2_pool,
                    guards["metric_key"].to_list(),
                    (own, search, CONTESTS),
                    c2_den,
                )
                # This primary arm is the label-censored historical corpus. Learned kinds are exclusively
                # available on the complete, independent producer union in blind/. Conditional intersection
                # counts remain descriptive and must never be read as independent-pool training.
                pairs = pairs.with_columns(
                    kind_available=pl.lit(False), kind=pl.lit(None, pl.Int64), prov=pl.lit(None, pl.Int64)
                )
                graphs = graphs.with_columns(
                    kind_available=pl.lit(False), kind=pl.lit(None, pl.Int64), prov=pl.lit(None, pl.Int64)
                )
                write_part(pairs, ready / "pairs.parquet")
                write_part(graphs, ready / "graph_pairs.parquet")
                physical, maps = joint.joint_side([ready, ready / "blind"], ready / "joint")
                lengths = np.diff(np.load(ready / "joint/cands/sp_off.npy"))[physical["c"].to_numpy()] - 1
                joint_price = dict(
                    distinct_reads=len(physical),
                    target_tokens=int(lengths.sum()),
                    logical_rows=sum(map(len, maps)),
                    shared_reads=sum(map(len, maps)) - len(physical),
                )
            files = {
                str(p.relative_to(ready)): file_digest(p) for p in sorted(ready.rglob("*")) if p.is_file()
            }
            lengths = np.diff(np.load(ready / "cands/sp_off.npy"))[pairs["spelling"].to_numpy()] - 1
            report = dict(
                inputs=args,
                guard_files={
                    "ledger_exclusions": str((store / "rounds/00000000/exclusions.json").resolve()),
                    "protected_keys": str((parent / "protected_keys.parquet").resolve()),
                },
                guard_counts={
                    "ledger_keys": len(ledger_keys),
                    "panel_keys": len(local_keys),
                    "union_keys": len(protected),
                    "ledger_spectra": len(ledger_spectra),
                },
                independent_pool=blind,
                joint_price=joint_price,
                files=files,
                pair_order_sha256=files["pairs.parquet"]["sha256"],
                canonical_order_sha256=files["row_order.parquet"]["sha256"],
                bags=len(bags),
                pairs=len(pairs),
                targets=int(lengths.sum()),
                graph_pairs=len(graphs),
                graph_bags=len(owners),
                graph_order_sha256=files["graph_pairs.parquet"]["sha256"],
                graphs=pairs["graph_sid"].n_unique(),
                unavailable_graphs=pairs.filter(~pl.col("graph_available")).height,
                graph_cache=cache.root.name,
                graph_generation=cache.generation(),
                preparation=info,
                provenance_bags=pairs.filter("kind_available")["bag_id"].n_unique(),
                origin=pairs.group_by("source", "producer", "kind", "is_true")
                .len()
                .sort("source", "producer", "kind", "is_true")
                .to_dicts(),
                partial_provenance_bags=pairs.filter("prov_subset")["bag_id"].n_unique(),
                independently_issued_support=pairs.filter("prov_subset")
                .group_by("issuer_kind", "is_true")
                .len()
                .sort("issuer_kind", "is_true")
                .to_dicts(),
                kind_rule="Historical source fields are diagnostic only. Use blind/ for provenance training. Each key in its complete catalogue/C2 union is assigned catalogue=0 when nominated there, otherwise native C2=2. Both issuers are preserved on shared keys. No blind class-1 source was run.",
            )
            (ready / "side.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
            ready.rename(out)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--store", type=Path, default=Path("data/aligned/hardneg/v1"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iterations", type=int, nargs="+", required=True)
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--own", type=Path, default=EXPERIMENT / "own/pilot_512/source_rows.parquet")
    ap.add_argument("--search", type=Path, default=EXPERIMENT / "retrieval/pool.parquet")
    ap.add_argument("--catalogue", type=Path)
    ap.add_argument("--c2-pool", type=Path)
    ap.add_argument("--c2-binding", type=Path)
    args = ap.parse_args()
    with Scope(interval=0.1, whole=True) as usage:
        result = strict_side(
            args.store,
            args.out,
            args.iterations,
            args.selection,
            args.split,
            args.own,
            args.search,
            c2_pool_path=args.c2_pool,
            c2_binding=args.c2_binding,
            catalogue_dir=args.catalogue,
        )
    print(
        json.dumps(
            {
                "side": str(args.out),
                "receipt": file_digest(args.out / "side.json"),
                "pairs": result["pairs"],
                "bags": result["bags"],
                "targets": result["targets"],
                "usage": usage.report(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
