"""Bind the compact-only generated competition to its pre-registered assignment."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.discovery import generated_competition_split as design
from scripts.discovery import generated_custody as custody
from scripts.discovery import generated_search as generator
from scripts.discovery.far_proposer_grammar import require, sha

MASK_SHA = "7df8a555af05fe4984c99af75a02d522d7708e4ee51a5406561b39b1da10068f"
DEST = generator.ROOT / "issued"


def bind(plans, roles):
    q = plans["ordinals"]
    train = plans["train_keep"]
    held = plans["held"]
    fit = plans["fit"]
    require(np.array_equal(q, np.flatnonzero(fit | held)), "changed pseudoquery order")
    require(
        roles.eligible[q].all() and not (fit & ~train).any() and not (train & held).any(), "invalid roles"
    )
    require(not np.intersect1d(roles.family[held], roles.family[train]).size, "shared component")
    for source in np.unique(roles.source_ids[held]):
        require(not (train & ~roles.disjoint[source]).any(), "held contributor in donor set")
    return {k: generator.digest(v) for k, v in plans.items()}


def validate(rows, proof, plans, roles):
    train = plans["train_keep"]
    ordinals = plans["ordinals"]
    require(proof["code"] == generator.hashes() and proof["pins"] == generator.PINS, "projection drift")
    require(
        proof["depth"] == generator.LIMIT and tuple(rows.columns) == ("owner_idx", *generator.COLUMNS),
        "wrong schema",
    )
    require(np.array_equal(ordinals, rows["owner_idx"].to_numpy()), "incomplete roster")
    for name in generator.COLUMNS:
        require(
            (rows[name].list.len() == generator.LIMIT).all() and not rows[name].null_count(),
            "incorrect positions",
        )
    seen = []
    for view in proof["groups"]:
        require(set(view["input"]) == generator.FILES, "invalid projection")
        for q in view["ordinals"]:
            expected = roles.donors(q, train)
            require(
                generator.digest(expected) == view["mask"] and view["donors"] == int(expected.sum()),
                "different donor set",
            )
            seen.append(q)
    require(np.array_equal(np.sort(seen), ordinals), "missing projection")


def code():
    return {
        k: sha(Path(v))
        for k, v in (("run", __file__), ("custody", custody.__file__), ("design", design.__file__))
    }


def main():
    scope = usage.Scope()
    require(not DEST.exists(), "sealed search exists")
    plans = design.load(MASK_SHA)
    roles = custody.load()
    axes = bind(plans, roles)
    frame, proof = generator.generate(
        plans["ordinals"], plans["train_keep"], roles.source_ids, roles.disjoint, family=roles.family
    )
    validate(frame, proof, plans, roles)
    counts = {k: frame[k].list.drop_nulls().list.len().to_numpy() for k in generator.COLUMNS}
    summary = {
        name: {"empty_rows": int((v == 0).sum()), "occupied": int(v.sum())} for name, v in counts.items()
    }
    occupied = int((np.sum(list(counts.values()), axis=0) > 0).sum())
    with tempfile.TemporaryDirectory(dir=generator.ROOT) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        path = stage / "offers.parquet"
        frame.write_parquet(path, metadata={"assignment": MASK_SHA, "search": sha(generator.WORKER)})
        require(pl.read_parquet(path).equals(frame), "altered artifact")
        report = {
            "assignment": MASK_SHA,
            "plans": axes,
            "custody": custody.PINS,
            "controller": code(),
            "search": proof,
            "file": sha(path),
            "summary": summary,
            "any": occupied,
            "usage": scope.report(),
            "process": usage.process(),
        }
        receipt.write(stage / "issue.json", report)
        stage.rename(DEST)
    print(
        sha(DEST / "issue.json"),
        summary,
        occupied,
        len(proof["groups"]),
        proof["groups"][-1]["cpu_s"],
        proof["groups"][-1]["rss"],
        report["process"],
        report["usage"],
    )


if __name__ == "__main__":
    main()
