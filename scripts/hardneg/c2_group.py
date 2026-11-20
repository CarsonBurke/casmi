"""Decode disjoint fit and formula-control cohorts in one production C2 CUDA workspace.

The first shard precedes the second in the seeded stream. Child qids index their own immutable attempts;
a physical acquisition/drawing is never silently transferred between fit and control. The group archive
preserves the true encoder/decoder input order and the joint evidence hashes used by the released sampler.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import polars as pl

from casmi.cache import locked, write_part
from casmi.receipt import file_digest, require
from scripts.hardneg import c2


def run(out, fit, control):
    archives = [fit, control]
    pp = [c2.load_json(a / "prepare.json") for a in archives]
    if [p.get("internal_role", "fit") for p in pp] != ["fit", "control"]:
        raise ValueError("mixed C2 launch requires disjoint fit then reserved formula-control cohorts")
    same = ("driver", "release", "checkpoint", "producer", "draws", "split_binding", "physical_registry")
    if any(pp[0][k] != pp[1][k] for k in same):
        raise ValueError("C2 cohorts disagree about their native writer or the signed split")
    bag = [
        pl.read_parquet(c2.checked(a / "attempted.parquet", p["attempted"]))
        for a, p in zip(archives, pp, strict=True)
    ]
    for col in ("bag_id", "formula"):
        if set(bag[0][col]) & set(bag[1][col]):
            raise ValueError(f"protected C2 cohorts share {col}")
    if set(bag[0]["spectra"].explode(empty_as_null=False)) & set(
        bag[1]["spectra"].explode(empty_as_null=False)
    ):
        raise ValueError("protected C2 cohorts share a physical spectrum")
    all_bags = pl.concat([b.drop("qid") for b in bag]).with_row_index("qid")
    out.mkdir(parents=True, exist_ok=True)
    with locked(out / ".group.lock"):
        path = out / "attempted.parquet"
        if path.exists():
            if not pl.read_parquet(path).equals(all_bags):
                raise ValueError("a different mixed C2 collector already owns the output")
        else:
            write_part(all_bags, path)
        require(
            out / "prepare.json",
            {k: pp[0][k] for k in same}
            | {
                "attempted": file_digest(path),
                "child_prepares": [file_digest(a / "prepare.json") for a in archives],
            },
        )
    c2.decode(argparse.Namespace(out=out))
    native, launch = c2.load_json(out / "native.json"), c2.load_json(out / "launch.json")
    c2.checked(out / "prepare.json", native["prepare"])
    offset = 0
    for index, (a, b) in enumerate(zip(archives, bag, strict=True)):
        count = len(b)
        child_prep = file_digest(a / "prepare.json")
        evidence = {
            "shared_native": file_digest(out / "native.json"),
            "shared_launch": file_digest(out / "launch.json"),
            "shared_registry": file_digest(out / "attempted.parquet"),
            "archive": str(out.resolve()),
            "offset": offset,
            "rows": count,
        }
        with locked(a / ".decode.lock"):
            require(a / "launch.json", launch | {"prepare": child_prep, "joint": evidence})
            files = {}
            (a / "draws").mkdir(exist_ok=True)
            for i in range(count):
                key = str(offset + i)
                if key not in native["files"]:
                    continue
                src = c2.checked(out / "draws" / f"{key}.npz", native["files"][key])
                dest = a / "draws" / f"{i}.npz"
                if dest.exists():
                    c2.checked(dest, native["files"][key])
                else:
                    os.link(src, dest)
                files[str(i)] = native["files"][key]
            require(
                a / "native.json",
                {
                    "prepare": child_prep,
                    "joint": evidence,
                    "vocab": native["vocab"],
                    "status": native["status"][offset : offset + count],
                    "files": files,
                    "joint_evidence": native["evidence"],
                    "joint_decode_s": native["native_decode_s"],
                    "joint_scope": native["scope"],
                    "internal_role": ["fit", "control"][index],
                },
            )
        offset += count


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "fit", "control"):
        ap.add_argument("--" + k, type=Path, required=True)
    a = ap.parse_args()
    run(a.out, a.fit, a.control)
