"""Read each distinct bag, spelling and formula once for the historical and independent c2-rank sides."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi.cache import locked, write_part
from casmi.receipt import file_digest
from casmi.usage import Scope
from scripts.hardneg import judge

PHYSICAL_READ = ["bag_id", "smiles", "hypothesis"]


def joint_side(sides, out):
    rosters = [pl.read_parquet(side / "pairs.parquet") for side in sides]
    both = pl.concat([p.select("bag", *PHYSICAL_READ, "metric_key") for p in rosters])
    if (
        both.select("smiles", "metric_key").unique()["smiles"].n_unique()
        != both.select("smiles", "metric_key").unique().height
    ):
        raise ValueError("different metric identities were attached to an identical physical string")
    rows = (
        both.unique(PHYSICAL_READ, keep="first")
        .sort("bag", "smiles", "hypothesis")
        .with_row_index("read_row")
    )
    spellings = rows.select("smiles", "metric_key").unique().sort("smiles").with_row_index("c")
    if spellings["smiles"].n_unique() != len(spellings):
        raise ValueError("conflicting metric identities for one physical string")
    vocab = [json.loads((side / "cands/vocab.json").read_text())["tokens"] for side in sides]
    if vocab[0] != vocab[1]:
        raise ValueError("cannot combine different native vocabularies")
    records = {}
    for side in sides:
        c = side / "cands"
        sp = np.load(c / "c_sp.npy", mmap_mode="r")
        tok = np.load(c / "sp_tok.npy", mmap_mode="r")
        off = np.load(c / "sp_off.npy", mmap_mode="r")
        smiles = pl.read_parquet(c / "cands.parquet")["smiles"]
        for i, s in enumerate(smiles):
            a = sp[i]
            seq = tok[off[a] : off[a + 1]].tobytes()
            if s in records and records[s] != seq:
                raise ValueError("same drawing and vocabulary has a different token sequence")
            records[s] = seq
    bags = (
        pl.concat(
            [pl.read_parquet(side / "bags.parquet").select("bag", "bag_id", "spectra") for side in sides]
        )
        .unique()
        .sort("bag")
    )
    if bags["bag_id"].n_unique() != len(bags) or bags["bag"].n_unique() != len(bags):
        raise ValueError("physical bag numbering differs")
    rows = rows.join(spellings.select("smiles", "c"), on="smiles", validate="m:1", maintain_order="left")
    maps = [
        p.select("feature_row", *PHYSICAL_READ)
        .join(
            rows.select("read_row", *PHYSICAL_READ), on=PHYSICAL_READ, validate="1:1", maintain_order="left"
        )
        .select("feature_row", "read_row")
        for p in rosters
    ]
    if any(
        len(m) != len(p) or not np.array_equal(m["feature_row"].to_numpy(), np.arange(len(m)))
        for m, p in zip(maps, rosters, strict=True)
    ):
        raise ValueError("projection changes a native side's physical order")
    with tempfile.TemporaryDirectory(dir=out.parent) as stage:
        ready = Path(stage) / "joint"
        c = ready / "cands"
        c.mkdir(parents=True)
        seq = [records[s] for s in spellings["smiles"]]
        np.save(c / "sp_tok.npy", np.frombuffer(b"".join(seq), dtype=np.uint8))
        np.save(c / "sp_off.npy", np.cumsum([0, *map(len, seq)], dtype=np.int64))
        np.save(c / "c_sp.npy", np.arange(len(seq) + 1, dtype=np.int64))
        spellings.select(
            "smiles", "metric_key", ik14="metric_key", canonical=pl.lit(True), spellings=pl.lit(1)
        ).write_parquet(c / "cands.parquet")
        (c / "vocab.json").write_bytes((sides[0] / "cands/vocab.json").read_bytes())
        rows.write_parquet(ready / "pairs.parquet")
        bags.write_parquet(ready / "bags.parquet")
        for i, m in enumerate(maps):
            m.write_parquet(ready / f"projection{i}.parquet")
        ready.rename(out)
    return rows, maps


def scatter(terms, off, where):
    lengths = off[where + 1] - off[where]
    new_off = np.cumsum(np.r_[0, lengths], dtype=np.int64)
    at = np.repeat(off[where] - new_off[:-1], lengths) + np.arange(new_off[-1])
    return terms[at], new_off


def read(side, checkpoint, device):
    sides = [side, side / "blind"]
    manifest = json.loads((side / "side.json").read_text())
    with locked(side / ".joint.lock"):
        for name, digest in manifest["files"].items():
            if file_digest(side / name) != digest:
                raise ValueError(f"published source side changed: {name}")
        joint = side / "joint"
        if not joint.exists():
            joint_side(sides, joint)
        result = judge.read_terms(joint, checkpoint, device)
        terms = np.load(joint / "read/tok.npy", mmap_mode="r")
        offsets = np.load(joint / "read/tok_off.npy", mmap_mode="r")
        outputs = []
        for index, dest in enumerate(sides):
            mapping = pl.read_parquet(joint / f"projection{index}.parquet")
            physical = pl.read_parquet(joint / "pairs.parquet", columns=PHYSICAL_READ)[
                mapping["read_row"].to_numpy()
            ]
            local = pl.read_parquet(dest / "pairs.parquet", columns=PHYSICAL_READ)
            if not physical.equals(local):
                raise ValueError("native scatter projection changes the scored bag/spelling/hypothesis")

            if not (dest / "read").exists():
                data, off = scatter(terms, offsets, mapping["read_row"].to_numpy())
                with tempfile.TemporaryDirectory(dir=dest) as staging:
                    ready = Path(staging) / "read"
                    ready.mkdir()
                    np.save(ready / "tok.npy", data)
                    np.save(ready / "tok_off.npy", off)
                    projection = dict(
                        inputs={name: judge._digest(dest / name) for name in judge.SIDE_INPUTS},
                        outputs={name: judge._digest(ready / name) for name in judge.SIDE_OUTPUTS},
                        checkpoint_sha256=result["checkpoint_sha256"],
                        step=result["step"],
                        device=device,
                        runtime=result["runtime"],
                        joint_read=judge._digest(joint / "read/read.json"),
                        mapping=judge._digest(joint / f"projection{index}.parquet"),
                        pairs=len(mapping),
                        targets=len(data),
                        batches=0,
                        gpu_s=0,
                        physical_read_in_joint=True,
                    )
                    (ready / "read.json").write_text(json.dumps(projection, indent=2) + "\n")
                    ready.rename(dest / "read")
            bound = judge._read_binding(dest)
            if bound.get("joint_read") != judge._digest(joint / "read/read.json") or bound.get(
                "mapping"
            ) != judge._digest(joint / f"projection{index}.parquet"):
                raise ValueError("scattered features belong to a different physical read")
            eligible, table = judge.pair_table(dest, "cpu")
            report = {
                "side": str(dest),
                "pairs": table.pairs,
                "eligible_pairs": len(eligible),
                "eligible_bags": eligible["bag_id"].n_unique(),
                "read": file_digest(dest / "read/read.json"),
                "order": file_digest(dest / "pairs.parquet"),
            }
            if index:
                local = pl.read_parquet(dest / "pairs.parquet", columns=["bag_id"])
                native_off = np.load(dest / "read/tok_off.npy", mmap_mode="r")
                local_terms = np.load(dest / "read/tok.npy", mmap_mode="r")
                finite = np.logical_and.reduceat(np.isfinite(local_terms).all(axis=1), native_off[:-1])
                readiness = (
                    local.with_columns(finite=pl.Series(finite))
                    .group_by("bag_id")
                    .agg(pl.col("finite").sum().alias("finite_pairs"))
                )
                den = (
                    pl.read_parquet(dest / "denominator.parquet")
                    .join(readiness, on="bag_id", how="left", validate="1:1")
                    .with_columns(pl.col("finite_pairs").fill_null(0))
                    .with_columns(
                        final_eligible=pl.col("strict_eligible")
                        & (pl.col("native_pairs") == pl.col("finite_pairs"))
                    )
                )
                if int(den["final_eligible"].sum()) != report["eligible_bags"]:
                    raise ValueError("native training masks differ from the independent full denominator")
                write_part(den, dest / "post_read_denominator.parquet")
                report["nonfinite_bags"] = den.filter(pl.col("native_pairs") != pl.col("finite_pairs")).height
                report["declared_complete_lost_to_read"] = den.filter(
                    pl.col("strict_eligible") & ~pl.col("final_eligible")
                ).height
                report["post_read_denominator"] = file_digest(dest / "post_read_denominator.parquet")
                report["eligible_kind_support"] = (
                    eligible.group_by("kind", "is_true").len().sort("kind", "is_true").to_dicts()
                )
            outputs.append(report)
        return dict(
            physical_pairs=result["pairs"],
            targets=result["targets"],
            batches=result["batches"],
            gpu_s=result["gpu_s"],
            physical_read=judge._digest(joint / "read/read.json"),
            reused_pairs=sum(x["pairs"] for x in outputs) - result["pairs"],
            sides=outputs,
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("side", type=Path)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = ap.parse_args()
    with Scope(interval=0.1, whole=True) as usage:
        report = read(args.side, args.checkpoint, args.device)
    report["usage"] = usage.report()
    report["joint_builder"] = file_digest(Path(__file__))
    (args.side / "joint_read.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
