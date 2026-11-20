"""Bind the complete blind C2 producer archive and publish its scoreable discoveries on all attempted bags."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import hardneg
from casmi.receipt import file_digest, require
from casmi.usage import Scope
from scripts.hardneg import c2
from scripts.hardneg.loop import proposal_binding


def publish(out: Path, iteration: int) -> dict:
    from scripts.hardneg import c2_ordinals

    finish = c2.load_json(out / "finish.json")
    ordinal = c2_ordinals.seal(out, finish)
    native = c2.load_json(c2.checked(out / "native.json", finish["native"]))
    prep = c2.load_json(c2.checked(out / "prepare.json", native["prepare"]))
    if prep.get("internal_role", "fit") != "fit":
        raise ValueError("reserved internal validation C2 draws cannot enter a TRAIN round")
    launch = c2.load_json(out / "launch.json")
    if (
        launch["native_driver"] != prep["driver"]
        or launch["prepare"] != native["prepare"]
        or launch["release"] != prep["release"]
    ):
        raise ValueError("C2 runtime environment is bound to a different release or bag set")
    out_files = {
        "emitted": "emitted.parquet",
        "denominator": "denominator.parquet",
        "binding": "binding.json",
    }
    for name, path in out_files.items():
        c2.checked(out / path, finish[name])
    eos = native["vocab"].index("<eos>")
    trajectory_counts = []
    for qid, fingerprint in native["files"].items():
        path = c2.checked(out / "draws" / f"{int(qid)}.npz", fingerprint)
        with np.load(path) as draw:
            ids, done, scores = draw["ids"], draw["done"], draw["scores"]
            if len(ids) != prep["draws"] or done.shape != (len(ids),) or scores.shape != done.shape:
                raise ValueError("C2 raw trajectory count disagrees with production depth")
            completed = ids[done]
            same = completed == eos
            if not same.any(axis=1).all() or not np.isfinite(scores[done]).all():
                raise ValueError("completed C2 raw trajectory lacks a finite score or terminator")
            unique = len(
                {row[: end + 1].tobytes() for row, end in zip(completed, same.argmax(axis=1), strict=True)}
            )
            trajectory_counts.append((int(qid), len(ids), len(completed), unique))
    registry, based_on = Path(prep["registry"]), prep["based_on"]
    if not 0 <= based_on < iteration:
        raise ValueError("publish C2 after the bound training registry")
    attempted = pl.read_parquet(c2.checked(out / "attempted.parquet", prep["attempted"]))
    den = pl.read_parquet(out / "denominator.parquet")
    if not den.select("qid", "bag_id").equals(attempted.select("qid", "bag_id")) or finish[
        "attempted"
    ] != len(den):
        raise ValueError("C2 denominator differs from the attempted physical bag order")
    native_status = den.filter(pl.col("status") == "decoded")
    if (
        len(den) != len(native["status"])
        or den["status"].to_list() != native["status"]
        or {str(i) for i in native_status["qid"]} != native["files"].keys()
        or finish["decoded"] != len(native_status)
    ):
        raise ValueError("C2 denominator disagrees with decoded trajectory shards")
    registered = hardneg.training_bags(
        registry, iterations=list(range(based_on + 1)), bag_ids=attempted["bag_id"].to_list()
    ).collect()
    if not c2.cohort(registered, attempted).equals(attempted):
        raise ValueError("C2 tried a different physical spectrum bag from its TRAIN registry")
    model = c2.checked(c2.RELEASE / "run/best.pt", prep["checkpoint"])
    proposals = out / "observations.parquet"
    opts = dict(
        store=registry, based_on=based_on, producer=prep["producer"], proposals=proposals, source="own_write"
    )
    if c2.load_json(out / "binding.json") != proposal_binding(**opts, model=model):
        raise ValueError("C2 mining receipt disagrees with its checkpoint, parent or observations")
    discoveries = pl.read_parquet(proposals)
    if (
        len(discoveries) != finish["proposals"]
        or den["keyed"].sum() != len(discoveries)
        or discoveries.filter(
            (pl.col("source") != "own_write") | (pl.col("producer") != prep["producer"])
        ).height
    ):
        raise ValueError("C2 proposal count or source disagrees with the complete native producer")
    artifact = out / "producer.json"
    manifest = dict(
        format="casmi.hardneg.c2_own.v1",
        producer=prep["producer"],
        release=prep["release"],
        checkpoint=prep["checkpoint"],
        native_driver=prep["driver"],
        runtime=file_digest(out / "launch.json"),
        ordinals=ordinal,
        ordinal_binding=file_digest(out / "ordinal_binding.json"),
        chemistry_driver=finish["chemistry_driver"],
        hypothesis=prep["hypothesis"],
        draws=prep["draws"],
        train_registry=prep["physical_registry"],
        cohort=prep["cohort"],
        cohort_role=prep["cohort_role"],
        cohort_binding=prep["cohort_receipt"],
        split_binding=prep["split_binding"],
        bag_binding=prep["bag_binding"],
        attempted_bags=len(den),
        decoded_bags=len(native_status),
        emitted_rows=den["emitted"].sum(),
        keyed_rows=len(discoveries),
        zero_keyed_bags=den.filter(pl.col("keyed") == 0).height,
        # qid is the row of attempted.parquet, which records immutable bag_id and its ordered acquisitions.
        trajectory_counts_columns=["qid", "draws", "ended", "distinct_ended_sequences"],
        trajectory_counts=[list(row) for row in sorted(trajectory_counts)],
        formula_disagreements=int(
            (discoveries["candidate_formula"] != discoveries["native_hypothesis_formula"]).sum()
        ),
        files={
            name: file_digest(out / name)
            for name in (
                "prepare.json",
                "attempted.parquet",
                "native.json",
                "finish.json",
                "emitted.parquet",
                "denominator.parquet",
                "observations.parquet",
                "binding.json",
            )
        },
    )
    require(artifact, manifest)
    bound = proposal_binding(**opts, model=artifact)
    binding = out / "proposal_binding.json"
    require(binding, bound)
    keys, spectra = hardneg.training_exclusions(registry)
    receipt = hardneg.publish_round(
        registry,
        iteration,
        registered,
        discoveries,
        excluded_keys=keys,
        excluded_spectra=spectra,
        inputs=bound
        | {
            "action": "new_proposals",
            "binding": file_digest(binding),
            "producer_manifest": manifest,
            "archive": str(out.resolve()),
        },
    )
    return {
        "iteration": iteration,
        "bags": receipt["bags"],
        "all_emitted": manifest["emitted_rows"],
        "target_aliases": receipt["target_aliases"],
        "observations": receipt["observations"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=c2.OUTPUT)
    ap.add_argument("--iteration", type=int, required=True)
    args = ap.parse_args()
    with Scope() as scope:
        result = publish(args.out, args.iteration)
    print(result | {"usage": scope.report()}, flush=True)


if __name__ == "__main__":
    main()
