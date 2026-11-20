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


def assert_guarded(root, manifest, sides):
    """Independently check all serialized consumable rosters against the same global and panel guard union."""
    if (root / "RETIRED.json").exists() or "guard_files" not in manifest:
        raise ValueError("native training requires a side with both the ledger and panel embargo")
    guards = {name: Path(path) for name, path in manifest["guard_files"].items()}
    for name, path in guards.items():
        if file_digest(path) != manifest["inputs"][name]:
            raise ValueError("training embargo file was changed")
    ledger, spectra = json.loads(guards["ledger_exclusions"].read_text())
    keys = sorted(set(ledger).union(pl.read_parquet(guards["protected_keys"], columns=["key"])["key"]))
    for side in sides:
        for p in (side / "pairs.parquet", side / "graph_pairs.parquet"):
            if (
                p.exists()
                and pl.scan_parquet(p)
                .filter(pl.col("metric_key").is_in(keys))
                .select(pl.len())
                .collect()
                .item()
            ):
                raise ValueError("a frozen training side exposes a globally or locally forbidden identity")
        scans = pl.read_parquet(side / "bags.parquet", columns=["spectra"]).explode("spectra")
        if scans.filter(pl.col("spectra").is_in(spectra)).height:
            raise ValueError("a frozen training side exposes an externally held acquisition")


def joint_side(sides, out):
    rosters = [pl.read_parquet(side / "pairs.parquet") for side in sides]
    rosters = [p if "feature_row" in p else p.with_row_index("feature_row") for p in rosters]
    exposures = [pl.read_parquet(side / "bags.parquet").select("bag", "bag_id", "spectra") for side in sides]
    for bags, pairs in zip(exposures, rosters, strict=True):
        if (
            bags["bag_id"].n_unique() != len(bags)
            or bags["bag"].n_unique() != len(bags)
            or (
                pairs.select("bag_id", "bag")
                .unique()
                .join(bags.select("bag_id", "bag"), on=["bag_id", "bag"], how="anti")
                .height
            )
        ):
            raise ValueError("local pair table points to a different physical owner")
    bags = pl.concat([b.select("bag_id", "spectra") for b in exposures]).unique().sort("bag_id")
    if bags["bag_id"].n_unique() != len(bags):
        raise ValueError("a common bag has different ordered source spectra")
    bags = bags.with_row_index("bag")
    both = pl.concat([p.select(*PHYSICAL_READ, "metric_key") for p in rosters]).join(
        bags.select("bag_id", "bag"), on="bag_id", validate="m:1", maintain_order="left"
    )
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
    if any(v != vocab[0] for v in vocab[1:]):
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


def _published(side, manifest):
    for name, digest in manifest["files"].items():
        if file_digest(side / name) != digest:
            raise ValueError(f"published source side changed: {name}")


def curriculum_plan(side, curriculum):
    """Price and freeze one combined physical master. The signed original two-arm master stays available."""
    source = curriculum.parent / "manifest.json"
    m = json.loads(source.read_text())
    for name in judge.SIDE_INPUTS:
        if file_digest(curriculum / name) != m["files"][f"{curriculum.name}/{name}"]:
            raise ValueError("curriculum native input disagrees with its signed selection")
    receipt = side / "side.json"
    base = json.loads(receipt.read_text())
    _published(side, base)
    assert_guarded(side, base, [side, side / "blind", curriculum])
    args = {
        "side": file_digest(receipt),
        "curriculum": file_digest(source),
        "planner": file_digest(Path(__file__)),
    }
    out = side / "joint_curriculum"
    with locked(side / ".joint-plan.lock"):
        if out.exists():
            result = json.loads((out / "plan.json").read_text())
            if result["inputs"] != args:
                raise ValueError("different source or builder for this frozen curriculum master")
            _published(out, result)
            return out, result
        with tempfile.TemporaryDirectory(dir=side) as stage:
            ready = Path(stage) / "master"
            physical, maps = joint_side([side, side / "blind", curriculum], ready)
            lengths = np.diff(np.load(ready / "cands/sp_off.npy"))[physical["c"].to_numpy()] - 1
            prior = np.union1d(maps[0]["read_row"], maps[1]["read_row"])
            shared = len(np.intersect1d(prior, maps[2]["read_row"]))
            result = dict(
                inputs=args,
                distinct_reads=len(physical),
                owners=physical["bag_id"].n_unique(),
                target_tokens=int(lengths.sum()),
                logical_rows=sum(map(len, maps)),
                logical_sides=[len(m) for m in maps],
                curriculum_shared=shared,
                curriculum_new=len(maps[2]) - shared,
                files={str(p.relative_to(ready)): file_digest(p) for p in ready.rglob("*") if p.is_file()},
            )
            (ready / "plan.json").write_text(json.dumps(result, indent=2) + "\n")
            ready.rename(out)
    return out, result


def read(side, checkpoint, device, curriculum=None):
    sides = [side, side / "blind"]
    manifest = json.loads((side / "side.json").read_text())
    joint = side / "joint"
    if curriculum is not None:
        sides.append(curriculum)
        joint, _ = curriculum_plan(side, curriculum)
    with locked(side / ".joint.lock"):
        _published(side, manifest)
        assert_guarded(side, manifest, sides)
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
            if index == 1:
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
    ap.add_argument("--curriculum", type=Path)
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    with Scope(interval=0.1, whole=True) as usage:
        if args.plan_only:
            if args.curriculum is None:
                ap.error("--plan-only requires a signed --curriculum native side")
            _, report = curriculum_plan(args.side, args.curriculum)
            print(json.dumps({k: v for k, v in report.items() if k != "files"}, indent=2))
            return
        report = read(args.side, args.checkpoint, args.device, args.curriculum)
    report["usage"] = usage.report()
    report["joint_builder"] = file_digest(Path(__file__))
    (args.side / "joint_read.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
