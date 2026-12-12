"""Verify, isolate and independently grade one pre-registered arm.

Commands are verify, stage --arm query|placebo --out DIR, and grade --... .
Stage passes only raw observations and a separate approved training table.
Grade requires a full response even for a model that abstains on every query.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import MetricKeys, keys_sharing
from casmi.compile_cache import grant
from casmi.disk import clone
from casmi.eval.transfer import checked
from scripts.discovery.far_panel import ROOT
from scripts.discovery.far_panel_release import (
    BUNDLE,
    copy_indices,
    inputs,
    library,
    negative,
    observed,
    project,
)
from scripts.discovery.far_panel_scope import RELEASE
from scripts.discovery.lineage_core import check
from scripts.discovery.lineage_release import TOPOLOGY, resolve

LARGE = "108b6d154455f020eb202b2a39272d259d24155b3bb4d100cb52c1d2732f24ac"
SCHEMA = {"molecule_id": pl.String, "smiles": pl.List(pl.String)}
PATHS = {
    "fit/owners.parquet",
    "fit/scans.parquet",
    "query/test.parquet",
    "placebo/test.parquet",
    "judge/targets.parquet",
}


def bound(release=RELEASE):
    check(not BUNDLE.is_symlink(), "symlinked bundle")
    refs = json.loads(checked(BUNDLE / "release.json", release).read_bytes())
    paths = list(BUNDLE.rglob("*"))
    check(not any(p.is_symlink() for p in paths), "unexpected linked file")
    check(
        set(refs["outputs"]) == PATHS
        and {str(p.relative_to(BUNDLE)) for p in paths if p.is_file()} == PATHS | {"release.json"},
        "unexpected runtime payload",
    )
    for name, entry in refs["outputs"].items():
        check(receipt.file_digest(BUNDLE / name) == entry, f"unexpected file {name}")
    return refs


def larger(digest=LARGE, release=RELEASE):
    """Return allowed measured, donor, teacher and fit-scan maps in upstream position order."""
    audit = json.loads(checked(ROOT / "large.json", digest).read_bytes())
    check(audit["release"] == release and audit["topology"] == TOPOLOGY, "wrong measured guard")
    old, _ = resolve()
    with np.load(checked(ROOT / "large.npz", audit["arrays"]["sha256"])) as archive:
        check(set(archive) == {"measured", "donor", "teacher", "scan"}, "unqualified training role")
        masks = {k: archive[k] for k in archive}
    for k in ("measured", "donor", "teacher"):
        base = getattr(old, k)
        check(
            masks[k].dtype == bool and masks[k].shape == base.shape and not (masks[k] & ~base).any(),
            "resurrected owner",
        )
    check(
        not (masks["donor"] & ~masks["measured"]).any() and masks["scan"].dtype == bool,
        "ineligible donor or recording",
    )
    for k, v in masks.items():
        name = {"donor": "donors", "scan": "measured_scans"}.get(k, k)
        check(int(v.sum()) == audit["sizes"][name], "role count")
        v.setflags(write=False)
    return masks


def stage(release, arm, out):
    """Use a new directory on the data filesystem. No parent inventory is copied."""
    check(arm in {"query", "placebo"} and not out.exists(), "invalid input or used destination")
    report = bound(release)
    files = {
        "test.parquet": arm + "/test.parquet",
        "fit/owners.parquet": "fit/owners.parquet",
        "fit/scans.parquet": "fit/scans.parquet",
    }
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        root = Path(folder)
        (root / "fit").mkdir()
        for dest, src in files.items():
            clone(BUNDLE / src, root / dest)
            check(receipt.file_digest(root / dest) == report["outputs"][src], "projection changed bytes")
        root.rename(out)


def grade_rows(response, panel):
    check(dict(response.schema) == SCHEMA and not response["smiles"].null_count(), "unexpected response")
    check(response["molecule_id"].equals(panel["opaque"]), "wrong owner or order")
    sizes = response["smiles"].list.len().to_numpy().astype(np.int64)
    check((sizes <= 25).all(), "more than 25 offers")
    idx = np.repeat(np.arange(len(panel)), sizes)
    rr = np.zeros(len(panel))
    if len(idx):
        proposals = response["smiles"].explode(empty_as_null=False)
        check(not proposals.null_count(), "missing spelling")
        keys = keys_sharing(
            proposals.to_list(),
            panel["smiles"].to_list(),
            workers=grant(),
            groups=idx,
            target_groups=np.arange(len(panel)),
        )
        hits = keys == panel["truth_key"].to_numpy().astype("S14")[idx]
        ranks = np.arange(1, len(idx) + 1) - np.repeat(np.cumsum(sizes) - sizes, sizes)
        np.maximum.at(rr, idx[hits], 1 / ranks[hits])
    return rr


def aggregates(panel, family, values):
    """The observed population is owner-weighted. Resample whole connected families."""
    natural = panel["naturally_absent"].to_numpy()
    masked = (panel["regime"] == "C3").to_numpy()
    members = ~masked
    slices = {
        "all": np.ones(len(panel), bool),
        "natural": natural,
        "deleted": masked & ~natural,
        "controls": members,
    }
    check((~natural | masked).all() and len(values) == len(panel) == len(family), "corrupt judge roster")
    _, groups = np.unique(family, return_inverse=True)
    k = int(groups.max()) + 1
    draws = np.random.default_rng(20261211).multinomial(k, np.full(k, 1 / k), size=4096)
    result = {}
    for name, mask in slices.items():
        x = values[mask]
        total = np.zeros((k, 3))
        np.add.at(total, groups[mask], np.column_stack((x, x > 0, np.ones(len(x)))))
        boot = draws @ total
        keep = boot[:, 2] > 0
        sample = boot[keep, :2] / boot[keep, 2:3]
        result[name] = {
            "n": int(mask.sum()),
            "families": int((total[:, 2] > 0).sum()),
            "hit": int((x > 0).sum()),
            "mrr25": float(x.mean()),
            "reach": float((x > 0).mean()),
            "mrr_ci95": np.quantile(sample[:, 0], [0.025, 0.975]).tolist(),
            "reach_ci95": np.quantile(sample[:, 1], [0.025, 0.975]).tolist(),
        }
    return result


def load(name):
    return pl.read_parquet(BUNDLE / name)


def check_binding(proposal, arm, proofs):
    check(arm in ("query", "placebo"), "unknown arm")
    metadata = pl.read_parquet_metadata(proposal)
    for field, path in {
        "casmi.raw": arm + "/test.parquet",
        "casmi.fit_scans": "fit/scans.parquet",
        "casmi.fit_owners": "fit/owners.parquet",
    }.items():
        check(metadata.get(field) == proofs[path]["sha256"], f"wrong proposal input {path}")


def run_grade(release, arm, path, digest):
    meta = bound(release)
    _, panel, _ = inputs(meta["population"])
    family = load("judge/targets.parquet")["family"].to_numpy()
    check_binding(checked(path, digest), arm, meta["outputs"])
    pred = pl.read_parquet(path)
    return {
        "input": meta["outputs"][arm + "/test.parquet"],
        "release": release,
        "proposal": digest,
        "summaries": aggregates(panel, family, grade_rows(pred, panel)),
    }


def verify(release, large):
    scope = usage.Scope()
    bound_release = bound(release)
    masks = larger(large, release)
    source, panel, raw = inputs(bound_release["population"])
    query = load("query/test.parquet")
    placebo = load("placebo/test.parquet")
    train = load("fit/scans.parquet")
    labels = load("fit/owners.parquet")
    grade = load("judge/targets.parquet")
    check(
        grade["opaque"].equals(panel["opaque"]) and grade["truth_key"].equals(panel["truth_key"]),
        "target drift",
    )
    check(query.equals(project(raw, panel)) and placebo.equals(negative(query)), "wrong physical arm")
    check(
        query["ms2_normalized_intensities"]
        .list.sort()
        .equals(placebo["ms2_normalized_intensities"].list.sort()),
        "placebo scale",
    )
    check(train["molecule_id"].unique(maintain_order=True).equals(labels["molecule_id"]), "fit order")
    check(
        not query["molecule_id"].is_in(labels["molecule_id"].implode()).any()
        and not train["spectrum_id"].is_in(query["spectrum_id"].implode()).any(),
        "overlapping owner or spectrum",
    )
    train_ids = source.filter(pl.col("opaque").is_in(labels["molecule_id"].implode()))
    check(len(train_ids) == len(labels) and train_ids["approved"].all(), "unbound reference")
    check(
        not set(train_ids["closure"].explode(empty_as_null=False))
        & set(panel["closure"].explode(empty_as_null=False)),
        "alias exposure",
    )
    check(
        not copy_indices(observed(query), library(train), np.arange(len(train))).size,
        "surviving training copy",
    )
    self_hits = copy_indices(observed(query), library(query), np.arange(len(query)))
    counts = {}
    canonical = MetricKeys().keys(panel["smiles"].to_list(), workers=grant(), counts=counts)
    check(np.array_equal(canonical, panel["truth_key"].to_numpy().astype("S14")), "canonical owner mismatch")

    def sentinel(names):
        return pl.DataFrame({"molecule_id": panel["opaque"], "smiles": names}, schema=SCHEMA)

    own = [[s] for s in panel["smiles"]]
    yes = grade_rows(sentinel(own), panel)
    wrong = grade_rows(sentinel(own[1:] + own[:1]), panel)
    empty = grade_rows(sentinel([[] for _ in own]), panel)
    check((yes == 1).all() and not wrong.any() and not empty.any(), "judge failed a negative control")
    check(
        aggregates(panel, grade["family"].to_numpy(), yes)["all"]["mrr_ci95"] == [1.0, 1.0],
        "family accounting",
    )
    result = {
        "release": release,
        "large": large,
        "self_copy": len(self_hits),
        "canonical": counts,
        "self_hits": int(yes.sum()),
        "wrong_hits": int(wrong.sum()),
        "empty_hits": int(empty.sum()),
        "teacher": int(masks["teacher"].sum()),
        "process": usage.process(),
        "usage": scope.report(),
        "source": receipt.file_digest(Path(__file__)),
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", default=RELEASE)
    options = parser.add_subparsers(dest="action", required=True)
    pre = options.add_parser("verify")
    pre.add_argument("--large", default=LARGE)
    create = options.add_parser("stage")
    create.add_argument("--out", type=Path, required=True)
    grade = options.add_parser("grade")
    grade.add_argument("--proposal", type=Path, required=True)
    grade.add_argument("--sha256", required=True)
    for sub in (create, grade):
        sub.add_argument("--arm", choices=["query", "placebo"], required=True)
    args = parser.parse_args()
    if args.action == "verify":
        result = verify(args.release, args.large)
        receipt.write(ROOT / "verification.json", result)
        print(result)
    elif args.action == "stage":
        stage(args.release, args.arm, args.out)
    else:
        print(json.dumps(run_grade(args.release, args.arm, args.proposal, args.sha256), indent=2))


if __name__ == "__main__":
    main()
