"""Reprice every original target inside all blind displacement omission policies."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.e2s import isomers
from scripts.discovery import observed_search_absent_release as signed
from scripts.discovery import observed_search_condition as policy
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_composition_conditioning_20261212")
ARMS = (*policy.issue.model.ARMS, "chemical", "signed_chemical", "count_chemical", "joint")


def binding():
    return dict(
        schema="casmi.discovery.condition.v1",
        issued=signed.PINS,
        source=policy.issue.proof(),
        code=digest(__file__),
        control=digest(policy.__file__),
        term=digest(policy.code.__file__),
        rank=digest(policy.code.rank.__file__),
        arms=list(ARMS),
        allow_promotion=False,
    )


def reprice(stage, grid, table, folder):
    issue = policy.issue
    archive, raw, _ = issue.load(signed.PINS[stage], stage)
    x = np.zeros(len(raw))
    choices = np.empty_like(archive["positions"])
    off = archive["off"]

    def process(span):
        i = slice(off[span.start], off[span.stop])
        v = issue.model.decode(raw[i], grid.formula)
        owner = np.repeat(archive["source"][span], np.diff(off)[span])
        require(table.observed[owner].all(), "unmeasured composition")
        x[i] = table.project(owner, v)
        keys = isomers.formula_keys(v)
        z = raw["score"][i].astype(np.float64) + x[i]
        for j in range(span.start, span.stop):
            local = slice(off[j] - i.start, off[j + 1] - i.start)
            global_index = slice(off[j], off[j + 1])
            _, selected, _, _ = issue.model.rank(
                keys[local], z[local], archive["delta"][global_index], archive["counts"][global_index]
            )
            choices[j] = selected
        return len(owner)

    with ThreadPoolExecutor(max_workers=min(grant(), 2)) as pool:
        completed = sum(pool.map(process, issue.windows(off)))
    require(
        completed == len(raw)
        and np.isfinite(x).all()
        and (x <= 0).all()
        and np.array_equal(choices >= 0, archive["positions"] >= 0),
        "invalid updated prices",
    )
    out = folder / (stage + ".npz")
    np.savez(out, chemistry=x, positions=choices)
    return dict(
        sha=digest(out),
        n=len(archive["source"]),
        sources=sha(archive["source"]),
        rows=len(raw),
        zero=int((x == 0.0).sum()),
        change=(choices[:, 0, :, 0] != archive["positions"][:, 0, :, 0]).sum(0).tolist(),
    )


def apply(scope):
    before = binding()
    issue = policy.issue
    obs = issue.prior.observation
    grid = obs.obs.catalogue()
    ROOT.mkdir(parents=True, exist_ok=True)
    target = ROOT / "step"
    require(not target.exists(), "existing issue")
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp)
        reports = {}
        for role in issue.PLANS:
            ids = None if role == "fit" else obs.obs.load(role, obs.chemistry.PINS[role]).ids
            table = policy.load(role, ids)
            for stage in ("profile", "fit") if role == "fit" else (role,):
                reports[stage] = reprice(stage, grid, table, folder)
                print(stage, reports[stage], flush=True)
        require(before == binding(), "changed projection")
        doc = dict(binding=before, reports=reports, usage=usage.process(), scope=scope.report())
        (folder / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
        folder.rename(target)
    print(digest(target / "receipt.json"), doc["usage"], doc["scope"])


def load(pin, stage):
    folder = ROOT / "step"
    rec = folder / "receipt.json"
    require(stage in signed.PINS and digest(rec) == pin, "changed targets")
    doc = json.loads(rec.read_bytes())
    require(binding() == doc["binding"], "different release")
    path = folder / (stage + ".npz")
    report = doc["reports"][stage]
    require(digest(path) == report["sha"], "different positions")
    table, raw, _ = policy.issue.load(signed.PINS[stage], stage)
    require(sha(table["source"]) == report["sources"] and len(raw) == report["rows"], "changed source axis")
    with np.load(path, allow_pickle=False) as f:
        return table, raw, dict(f)


if __name__ == "__main__":
    with usage.Scope() as scope:
        apply(scope)
