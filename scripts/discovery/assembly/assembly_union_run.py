"""Bind every source projection, stage two independent rank-only workers, then freeze outputs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from scripts.discovery.assembly_union import LIMIT, OUTPUTS, ROLES, pad
from scripts.discovery.assembly_union_placebo import EXTRA, ROOT
from scripts.discovery.attachment_apply_judge import ISSUED as SITE_LOCK
from scripts.discovery.attachment_apply_judge import lock
from scripts.discovery.cross_source_judge import SIGNATURE, locked
from scripts.discovery.cross_source_mixed_judge import MIXED, validate
from scripts.discovery.cross_source_mixed_run import RESULT, WORKER
from scripts.discovery.cross_source_run import ISSUED as PURE
from scripts.discovery.far_panel_replay import RELEASE
from scripts.discovery.far_proposer_grammar import require, sha
from scripts.discovery.far_proposer_stress import DOMAINS
from scripts.discovery.parent_rank_judge import ISSUED as PARENT_LOCK

PLACEBO = "90b68f02e95e5b1edcbb22d4ed9c1116054935899660bcfdf20c8be34eb67254"
LOCKS = {"parent": PARENT_LOCK, "site": SITE_LOCK, "pure": SIGNATURE, "mixed": MIXED, "placebo": PLACEBO}
ISSUER = Path(__file__).with_name("assembly_union.py").resolve()
DEST = ROOT / "issued"
ARMS = ("query", "placebo")


def signed_inputs():
    paths, release, raw, _ = lock()
    locked()
    mixed = validate()["matched"]["query"]
    extra_receipt = EXTRA.with_suffix(".json")
    require(sha(extra_receipt) == PLACEBO, "wrong permutation")
    proof = json.loads(extra_receipt.read_bytes())
    require(proof["proposal"] == sha(EXTRA) and proof["worker"] == sha(WORKER), "altered mixed response")
    require(proof["mixed"] == MIXED and proof["eligibility"] == DOMAINS, "exclusion drift")
    require(proof["script"] == sha(Path(__file__).with_name("assembly_union_placebo.py")), "script drift")
    require(proof["casmi.raw"] == release["outputs"]["placebo/test.parquet"]["sha256"], "wrong placebo")
    projected = json.loads((RESULT / "issue.json").read_bytes())["outputs"]["matched"]["views"]
    for view, reference in zip(proof["views"], projected, strict=True):
        require(all(view[k] == v for k, v in reference.items()), "different donor set")
    roster = raw["molecule_id"].unique(maintain_order=True)
    require(len(roster) == 739, "population drift")
    arms = {}
    for arm in ARMS:
        parts = [
            pl.read_parquet(paths[f"{arm}-fit_joint"]),
            pl.read_parquet(paths[f"{arm}-site_joint"]),
            pl.read_parquet(PURE / f"{arm}.parquet"),
            mixed if arm == "query" else pl.read_parquet(EXTRA),
        ]
        for part in parts:
            require(part["molecule_id"].equals(roster), "proposal order drift")
            require(
                part["smiles"].null_count() == 0 and part["smiles"].list.len().max() <= LIMIT, "budget drift"
            )
        arms[arm] = pl.DataFrame(
            {
                "molecule_id": roster,
                **{k: v["smiles"] for k, v in zip(ROLES, parts, strict=True)},
            }
        )
    return arms, release


def one(frame, staged, arm):
    with tempfile.TemporaryDirectory(dir=staged.parent) as scratch:
        folder = Path(scratch).resolve()
        offers = folder / "offers.arrow"
        frame.write_ipc(offers)
        env = {k: os.environ[k] for k in ("PATH", "POLARS_MAX_THREADS") if k in os.environ}
        subprocess.run([sys.executable, "-I", str(ISSUER), str(folder)], env=env, check=True, cwd=folder)
        result = pl.read_ipc(folder / "ranked.arrow")
        require(result["molecule_id"].equals(frame["molecule_id"]), "response roster")
        require(tuple(result.columns) == ("molecule_id", *OUTPUTS), "response schema")
        for k in OUTPUTS:
            require(
                (result[k].list.len() == LIMIT).all() and not result[k].null_count(), "incorrect slot count"
            )
        for k in ROLES:
            require(
                result[k].to_list() == [pad(row) for row in frame[k].to_list()], "changed frozen baseline"
            )
        out = staged / f"{arm}.parquet"
        result.write_parquet(out, metadata={"arm": arm, "merge": sha(ISSUER), "source": sha(offers)})
        return {"input": sha(offers), "output": sha(out), "slots": len(result) * LIMIT}


def main():
    scope = usage.Scope()
    require(not DEST.exists(), "new destination required")
    arms, _ = signed_inputs()
    with tempfile.TemporaryDirectory(dir=ROOT) as scratch:
        staged = Path(scratch).resolve() / "frozen"
        staged.mkdir()
        proofs = {k: one(frame, staged, k) for k, frame in arms.items()}
        report = {
            "release": RELEASE,
            "locks": LOCKS,
            "ranker": sha(ISSUER),
            "runner": sha(Path(__file__)),
            "arms": proofs,
            "process": usage.process(),
            "usage": scope.report(),
        }
        receipt.write(staged / "issue.json", report)
        staged.rename(DEST)
    print(sha(DEST / "issue.json"), proofs, report["process"], report["usage"])


if __name__ == "__main__":
    main()
