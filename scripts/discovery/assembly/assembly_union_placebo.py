"""Reissue only the missing matched mixed component on the full paired permutation."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.discovery.cross_source_mixed_judge import MIXED, validate
from scripts.discovery.cross_source_mixed_run import RESULT, WORKER, expanded, isolate
from scripts.discovery.cross_source_run import physical
from scripts.discovery.far_panel_replay import RELEASE, bound, load
from scripts.discovery.far_proposer_contacts import subset
from scripts.discovery.far_proposer_grammar import require, sha
from scripts.discovery.far_proposer_stress import DOMAINS, eligible, project_signal
from scripts.discovery.parent_rank_run import signal

ROOT = Path("data/tmp/discovery_assembly_union_20261211")
EXTRA = ROOT / "mixed-placebo.parquet"


def one_arm(folder, raw, roles, expected):
    roster = raw["molecule_id"].unique(maintain_order=True)
    unique, group = np.unique(roles, axis=0, return_inverse=True)
    references = expanded()
    spectra = signal()
    parts, proof = [], []
    with isolate(folder) as proc:
        batch = folder / "batch"
        for i, (keep, binding) in enumerate(zip(unique, expected, strict=True)):
            ids = roster.filter(pl.Series(group == i))
            table = subset(*references, keep).drop("skeleton")
            table.write_ipc(batch / "parts.arrow")
            project_signal(*spectra, keep, batch / "measured.npz")
            view = {
                "n": len(ids),
                "parts": len(table),
                "dictionary": sha(batch / "parts.arrow"),
                "signal": sha(batch / "measured.npz"),
                "fit": int(keep.sum()),
            }
            require(view == binding, "different dictionary or measurements")
            raw.filter(pl.col("molecule_id").is_in(ids.implode())).write_ipc(batch / "test.arrow")
            proc.stdin.write("issue\n")
            proc.stdin.flush()
            require(proc.stdout.readline().strip() == "done", "worker failed")
            offer = batch / "offers.arrow"
            response = pl.read_ipc(offer, memory_map=False)
            require(response["molecule_id"].equals(ids), "partial response")
            parts.append(response)
            proof.append({**view, "input": sha(batch / "test.arrow"), "output": sha(offer)})
            for f in batch.iterdir():
                f.unlink()
    return pl.concat(parts).sort("molecule_id"), proof


def main():
    scope = usage.Scope()
    validate()
    release = bound(RELEASE)
    original = json.loads((RESULT / "issue.json").read_bytes())
    root = ROOT
    root.mkdir(exist_ok=True)
    require(not EXTRA.exists(), "fresh destination required")
    raw = physical(load("placebo/test.parquet"), "placebo")
    roster = raw["molecule_id"].unique(maintain_order=True)
    roles, _ = eligible(roster, load("fit/owners.parquet")["molecule_id"])
    with tempfile.TemporaryDirectory(dir=root) as folder:
        frame, views = one_arm(
            Path(folder).resolve(), raw, roles["matched"], original["outputs"]["matched"]["views"]
        )
    primary = pl.read_parquet(RESULT / "matched-query.parquet")
    require(frame["molecule_id"].equals(roster) and frame.height == 739, "population drift")
    require(
        frame.select("molecule_id", "routes").equals(primary.select("molecule_id", "routes")),
        "changed legal parents",
    )
    meta = {
        "casmi.raw": release["outputs"]["placebo/test.parquet"]["sha256"],
        "mixed": MIXED,
        "worker": sha(WORKER),
        "eligibility": DOMAINS,
    }
    frame.select("molecule_id", "smiles").write_parquet(EXTRA, metadata=meta)
    report = {
        **meta,
        "release": RELEASE,
        "script": sha(Path(__file__)),
        "views": views,
        "proposal": sha(EXTRA),
        "usage": scope.report(),
        "process": usage.process(),
    }
    path = EXTRA.with_suffix(".json")
    receipt.write(path, report)
    print(sha(path), len(views), frame["routes"].sum(), report["usage"], report["process"])


if __name__ == "__main__":
    main()
