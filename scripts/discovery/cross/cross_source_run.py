"""Lock four runs with an empty training inventory before the custody-only judge starts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.disk import clone
from scripts.discovery.bridge_checks_issue import POLICIES, shuffle_visible
from scripts.discovery.cross_source_grammar import INDEX, ROOT, TABLES
from scripts.discovery.cross_source_index import LOCK, SITES
from scripts.discovery.cross_source_search import FIELDS, SITE_PROOF
from scripts.discovery.far_panel_replay import BUNDLE, RELEASE
from scripts.discovery.far_proposer_grammar import require, sha
from scripts.discovery.far_proposer_stress import DOMAINS, eligible

ISSUER = Path(__file__).with_name("cross_source_search.py").resolve()
ISSUED = ROOT / "issued"


def physical(scans, name):
    if name == "visible":
        scans = shuffle_visible(scans)
    if name == "precursor":
        scans = scans.with_columns(pl.lit([], dtype=scans.schema[k]).alias(k) for k in FIELDS[-2:])
    return scans.select(*FIELDS)


def one(scans, folder, name):
    """Same filenames and procedure for all arms. Training files never enter the isolated root."""
    with tempfile.TemporaryDirectory(dir=folder.parent) as work:
        root = Path(work).resolve()
        for source in [*(INDEX / f for f in (*TABLES, "index.json")), SITES, ROOT / "sites.json"]:
            clone(source, root / source.name)
        raw = physical(scans, name)
        raw.write_parquet(root / "test.parquet")
        env = {
            k: os.environ[k]
            for k in ("PATH", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "POLARS_MAX_THREADS")
            if k in os.environ
        }
        env["CASMI_CACHE_ROOT"] = str(root / "empty-cache")
        subprocess.run([sys.executable, "-I", str(ISSUER)], cwd=root, env=env, check=True)
        spec = json.loads((root / "summary.json").read_bytes())
        require(
            spec["policy"] == sha(ISSUER) and spec["physical"] == sha(root / "test.parquet"), "changed policy"
        )
        require(spec["primitives"] == LOCK and spec["sites"] == SITE_PROOF, "unverified unit table")
        require(
            sha(root / "offers.parquet") == spec["offers"] and sha(root / "actions.npz") == spec["actions"],
            "response drift",
        )
        expected = raw["molecule_id"].unique(maintain_order=True)
        require(
            pl.read_parquet(root / "offers.parquet", columns=["molecule_id"])["molecule_id"].equals(expected),
            "partial proposals",
        )
        (root / "offers.parquet").rename(folder / f"{name}.parquet")
        (root / "actions.npz").rename(folder / f"{name}.npz")
        print(name, spec["offers"], spec["counts"], spec["process"], flush=True)
        return spec


def run():
    scope = usage.Scope()
    require(not ISSUED.exists() and sha(BUNDLE / "release.json") == RELEASE, "changed source or destination")
    inputs = json.loads((BUNDLE / "release.json").read_bytes())["outputs"]
    for name in ("query/test.parquet", "placebo/test.parquet", "fit/owners.parquet"):
        require(sha(BUNDLE / name) == inputs[name]["sha256"], "unexpected source")
    original = pl.read_parquet(BUNDLE / "query/test.parquet")
    negatives = pl.read_parquet(BUNDLE / "placebo/test.parquet")
    require(original.drop(FIELDS[-1]).equals(negatives.drop(FIELDS[-1])), "counterfactual inputs")
    roster = original["molecule_id"].unique(maintain_order=True)
    ref_ids = pl.read_parquet(BUNDLE / "fit/owners.parquet", columns=["molecule_id"])["molecule_id"]
    projections, _ = eligible(roster, ref_ids)
    admitted = np.zeros(len(ref_ids), bool)
    require(all(not (admitted & ~v).any() for v in projections.values()), "forbidden training exposure")
    with tempfile.TemporaryDirectory(dir=ROOT) as parent:
        folder = Path(parent) / "sealed"
        folder.mkdir()
        arms = {name: one(negatives if name == "placebo" else original, folder, name) for name in POLICIES}
        require(len({v["legal"] for v in arms.values()}) == 1, "precursor search changed")
        report = {
            "primitives": LOCK,
            "sites": SITE_PROOF,
            "runner": sha(Path(__file__)),
            "release": RELEASE,
            "domains": DOMAINS,
            "admitted_fit": int(admitted.sum()),
            "arms": arms,
            "usage": scope.report(),
            "process": usage.process(),
            "projections": {k: len(np.unique(v, axis=0)) for k, v in projections.items()},
        }
        receipt.write(folder / "issue.json", report)
        folder.rename(ISSUED)
        print(sha(ISSUED / "issue.json"), report["usage"], report["process"])


if __name__ == "__main__":
    run()
