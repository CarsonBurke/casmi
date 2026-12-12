"""Materialize a single fit-only conditional choice tape shared across treatments."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.discovery import attachment_rank_evidence as ions
from scripts.discovery import attachment_rank_graph as graph
from scripts.discovery import attachment_rank_split as split
from scripts.discovery import far_panel_release as release
from scripts.discovery import far_proposer_grammar as grammar
from scripts.discovery.far_proposer import decode, owner_index
from scripts.discovery.far_proposer_grammar import require, sha

ROLES = "c23ad85f6fe49fce1aa26666979974141f30bfb4458ab2b8c6c5f0b1d873266d"
DOMAIN = "2c523d9e081b34ada2e6035f8efcbc01a642ab5b2153d0d65992f664b18f03ed"
OUT = split.ROOT / "sites.npz"
REPORT = split.ROOT / "sites.json"


def source(owners):
    path = grammar.BASE / "sources"
    receipt = json.loads(checked(path / "roles.json", DOMAIN).read_bytes())
    frame = (
        pl.scan_parquet(checked(path / "domains.parquet", receipt["labels"]))
        .filter(pl.col("molecule_id").is_in(owners["molecule_id"].implode()))
        .select("molecule_id", "source")
        .sort("molecule_id")
        .collect()
    )
    require(frame["molecule_id"].equals(owners["molecule_id"]), "fit role drift")
    return frame["source"].list.contains("gnps").to_numpy()


def alternatives(cap, atom, partner, observed):
    """Conditional prediction features without any label or owner inputs."""
    keys, roots, label, ends, kind = graph.sites(cap, atom)
    if len(keys) < 2:
        return None
    b, code, _, _ = decode(partner)
    shift = graph.formula(code, True)
    masses, mask, equal = graph.options(label, ends, kind, roots, shift)
    x = graph.topology(label, ends, kind, roots, code[b])
    z = ions.evidence(len(keys), masses, mask, observed)
    return keys, x, z, equal


def task(drawings, cuts, observed):
    result = []
    for i, a, b in cuts:
        binding = graph.unmark(drawings[a])
        if binding is None:
            continue
        cap, atom = binding
        data = alternatives(cap, atom, drawings[b], observed)
        if data is None:
            continue
        keys, x, z, equal = data
        # Only the external judge resolves which site was observed.
        target = keys.index(drawings[a])
        digest = hashlib.sha256(cap).digest()[:16]
        result.append((int(i), len(keys), target, digest, equal, x, z))
    return result


def build():
    frozen = json.loads(checked(split.RECEIPT, ROLES).read_bytes())
    checked(Path(split.__file__), frozen["split_source"])
    with np.load(checked(split.INDEX, frozen["index"])) as index:
        family, fold, cuts = index["family"], index["fold"], index["cuts"]
    owners, scans, table = split.load_fit()
    gnps = source(owners)
    require(gnps.sum() == 1004, "wrong GNPS projection")
    ids, idx = owner_index(scans)
    require(ids.equals(owners["molecule_id"]) and (np.diff(idx) >= 0).all(), "scan alignment")
    # Keep the intensity-positive support identical in every view.
    control = release.negative(scans)
    drawings = table["drawing"].to_list()
    offsets = np.r_[0, np.bincount(idx, minlength=len(owners)).cumsum()]
    tasks = np.r_[0, np.bincount(cuts[:, 0], minlength=len(owners)).cumsum()]
    require((np.diff(cuts[:, 0]) >= 0).all(), "invalid task order")

    def one(i):
        rows = slice(int(offsets[i]), int(offsets[i + 1]))
        obs = ions.observed(scans[rows], control[rows])
        return task(drawings, cuts[tasks[i] : tasks[i + 1]], obs)

    # Compile kernels on the first real question before concurrent dispatch.
    output = []
    used = 0
    while not output:
        output.extend(one(used))
        used += 1
    print("first", used, process(), flush=True)
    with ThreadPoolExecutor(max_workers=grant()) as executor:
        for i, result in enumerate(executor.map(one, range(used, len(owners))), used + 1):
            output.extend(result)
            if i in (256, 2048):
                print("profile", i, len(output), sum(row[1] for row in output), process(), flush=True)
    who, counts, target, cap, same, x, z = zip(*output, strict=True)
    x, z = np.concatenate(x), np.concatenate(z)
    require(np.isfinite(x).all() and np.isfinite(z).all(), "nonfinite evidence")
    np.savez(
        OUT,
        owner=np.array(who),
        counts=np.array(counts),
        target=np.array(target),
        cap=np.array(cap, dtype="V16"),
        equal=np.array(same),
        x=x,
        z=z,
        family=family,
        fold=fold,
        gnps=gnps,
    )
    return {
        "split": ROLES,
        "source_domains": DOMAIN,
        "eligible": len(who),
        "equal": int(sum(same)),
        "positions": int(len(x)),
        "owners": len(set(who)),
        "bytes": OUT.stat().st_size,
        "tape": sha(OUT),
        "sources": {f.name: sha(f) for f in map(Path, [__file__, graph.__file__, ions.__file__])},
    }


if __name__ == "__main__":
    require(not OUT.exists() and not REPORT.exists(), "existing tape")
    with Scope() as usage:
        report = build()
    report.update(process=process(), scope=usage.report())
    with REPORT.open("x") as f:
        f.write(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(sha(REPORT), report)
