"""Reproduce only the missing connector proposals on the complete paired intensity permutation."""

import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.discovery import assembly_union_judge as union
from scripts.discovery import complement_judge as connectors
from scripts.discovery.complement_run import RESULT, WORKER, isolate
from scripts.discovery.cross_source_mixed_run import expanded
from scripts.discovery.cross_source_run import physical
from scripts.discovery.far_panel_replay import RELEASE, load
from scripts.discovery.far_proposer_contacts import subset
from scripts.discovery.far_proposer_grammar import require, sha
from scripts.discovery.far_proposer_stress import DOMAINS, eligible, project_signal
from scripts.discovery.parent_rank_run import signal

ROOT = Path("data/tmp/discovery_assembly_rank_extension_20261211")
OUT = ROOT / "placebo.parquet"
PROOF = OUT.with_suffix(".json")


def generate(folder, roster, roles, raw, reference):
    masks, indices = np.unique(roles, axis=0, return_inverse=True)
    features = expanded()
    profiles = signal()
    log = []
    frames = []
    with isolate(folder) as child:
        batch = folder / "batch"
        for i, (keep, expected) in enumerate(zip(masks, reference, strict=True)):
            subset_ids = roster.filter(pl.Series(indices == i))
            parts = subset(*features, keep).drop("skeleton")
            parts.write_ipc(batch / "parts.arrow")
            project_signal(*profiles, keep, batch / "measured.npz")
            view = {
                "n": len(subset_ids),
                "parts": len(parts),
                "fit": int(keep.sum()),
                "dictionary": sha(batch / "parts.arrow"),
                "signal": sha(batch / "measured.npz"),
            }
            require(view == expected, "changed projection")
            raw.filter(pl.col("molecule_id").is_in(subset_ids.implode())).write_ipc(batch / "test.arrow")
            child.stdin.write("issue\n")
            child.stdin.flush()
            require(child.stdout.readline().strip() == "done", "issuance failure")
            frame = pl.read_ipc(batch / "offers.arrow", memory_map=False)
            require(frame["molecule_id"].equals(subset_ids), "changed roster")
            frames.append(frame)
            log.append({**view, "raw": sha(batch / "test.arrow"), "response": sha(batch / "offers.arrow")})
            for path in batch.iterdir():
                path.unlink()
    return pl.concat(frames).sort("molecule_id"), log


def main():
    scope = usage.Scope()
    require(not OUT.exists() and not PROOF.exists(), "existing connector run")
    originals, _, release = union.lock(union.DEST)
    connectors.verify()
    reference = json.loads((RESULT / "issue.json").read_bytes())["outputs"]["matched"]["views"]
    raw = physical(load("placebo/test.parquet"), "placebo")
    roster = raw["molecule_id"].unique(maintain_order=True)
    roles, _ = eligible(roster, load("fit/owners.parquet")["molecule_id"])
    ROOT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT.resolve()) as scratch:
        issued, logs = generate(Path(scratch), roster, roles["matched"], raw, reference)
    direct = originals["placebo"].select("molecule_id", pl.col("mixed").alias("direct"))
    require(issued.select(direct.columns).equals(direct), "direct placebo did not reproduce")
    historical = pl.read_parquet(RESULT / "matched-query.parquet")
    fields = ["molecule_id", "routes", "families"]
    require(issued.select(fields).equals(historical.select(fields)), "changed permitted routes")
    issued.select("molecule_id", "extended").write_parquet(OUT)
    doc = {
        "arm": release["outputs"]["placebo/test.parquet"]["sha256"],
        "issuance": connectors.PROOF,
        "graph": union.ISSUED,
        "domains": DOMAINS,
        "release": RELEASE,
        "worker": sha(WORKER),
        "script": sha(Path(__file__)),
        "output": sha(OUT),
        "views": logs,
        "routes": int(issued["routes"].sum()),
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(PROOF, doc)
    print(sha(PROOF), doc["output"], doc["routes"], doc["process"], doc["usage"])


if __name__ == "__main__":
    main()
