"""Blind complete elemental menus with verified top-K pruning and fixed calibration."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import absent_composition
from casmi.inverse import universal_rank as rank
from scripts.discovery import observed_search_absent as prior
from scripts.discovery import observed_search_universal as source
from scripts.discovery.refit_model_data import digest, require, sha

WORK = "f57a12cca9ab6b1322b8f27b342c25046db6b8aa4271af769b5a22a59887dad0"
STAGES = ("profile", "rest")


def binding():
    return dict(
        schema="casmi.discovery.elemental.v1",
        rank=digest(rank.__file__),
        selections=list(rank.ARMS),
        depth=rank.DEPTH,
        field=prior.HEAD,
        work=WORK,
        context=source.binding(),
        code=digest(__file__),
        allow_promotion=False,
    )


def rows(n, stage):
    require(stage in STAGES, "unsupported stage")
    i = np.arange(n, dtype=np.int32)
    selected = i % source.PROFILE == 0
    return i[selected if stage == "profile" else ~selected]


def apply(stage, role, w, folder):
    (raw, batch, x), width, offsets = source.load(WORK, role)
    selected = rows(len(raw.ids), stage)
    shape = (len(selected), len(rank.ARMS), rank.DEPTH)
    atoms = np.zeros((*shape, 16), np.int16)
    terms = np.zeros((*shape, 3), np.float64)
    timings = np.zeros((len(selected), 4))
    detailed = np.zeros(len(selected), np.int64)

    def one(j):
        i = selected[j]
        snapshot = absent_composition.select(x, np.array([i]))
        result = rank.rank(snapshot, batch._vocab, w, offsets=offsets(i), verify=stage == "profile")
        n = min(width[i], rank.DEPTH)
        require(
            result.checked == width[i] and result.vectors.shape == (len(rank.ARMS), n, 16),
            "incomplete profile",
        )
        require(np.all(rank.lattice.admissible(result.vectors.reshape(-1, 16))), "illegal address")
        atoms[j, :, :n] = result.vectors
        terms[j, :, :n] = result.terms
        timings[j] = result.masses_s, result.screening_s, result.exact_s, result.error
        detailed[j] = result.exact

    start = perf_counter()
    with ThreadPoolExecutor(max_workers=min(4, grant())) as pool:
        order = np.argsort(-(width[selected] * x.counts[selected]), kind="stable")
        for _ in pool.map(one, order):
            pass
    wall = perf_counter() - start
    path = folder / (role + ".npz")
    np.savez_compressed(
        path, source=selected, width=width[selected], atoms=atoms, terms=terms, details=detailed
    )
    return dict(
        digest=digest(path),
        ids=sha(raw.ids),
        n=len(selected),
        count=int(width[selected].sum()),
        pairs=int(width[selected] @ x.counts[selected]),
        selected=int(detailed.sum()),
        wall_s=wall,
        summed_worker_s=timings[:, :3].sum(0).tolist(),
        max_error=float(timings[:, 3].max()),
        max_worker_s=float(timings[:, :3].sum(1).max()),
    )


def issue(stage, scope):
    path = source.ROOT / stage
    require(stage in STAGES and not path.exists(), "invalid target")
    before = binding()
    weights = prior.fit.load(prior.HEAD)[0]
    rank.lattice.index()
    with TemporaryDirectory(dir=source.ROOT) as tmp:
        folder = Path(tmp)
        reports = {}
        for role in source.ROLES:
            reports[role] = apply(stage, role, weights, folder)
            print(role, reports[role], flush=True)
        require(binding() == before, "producer drift")
        doc = dict(stage=stage, binding=before, roles=reports, usage=usage.process(), scope=scope.report())
        (folder / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
        folder.rename(path)
    print(digest(path / "receipt.json"), doc["usage"], doc["scope"])


def recover(stage, pin, role):
    require(stage in STAGES and role in source.ROLES, "invalid source")
    path = source.ROOT / stage
    note = path / "receipt.json"
    require(digest(note) == pin, "changed issue")
    doc = json.loads(note.read_bytes())
    require(doc["binding"] == binding() and doc["stage"] == stage, "invalid binding")
    report = doc["roles"][role]
    blob = path / (role + ".npz")
    require(digest(blob) == report["digest"], "changed decisions")
    with np.load(blob, allow_pickle=False) as f:
        return dict(f), report["ids"]


def load(profile, rest, role):
    (raw, batch, x), width, _ = source.load(WORK, role)
    merged = {}
    for stage, pin in zip(STAGES, (profile, rest), strict=True):
        block, ids = recover(stage, pin, role)
        i = rows(len(raw.ids), stage)
        require(
            ids == sha(raw.ids)
            and np.array_equal(block["source"], i)
            and np.array_equal(width[i], block["width"]),
            "lost physical alignment",
        )
        for k, a in block.items():
            if k not in merged:
                merged[k] = np.empty((len(raw.ids), *a.shape[1:]), a.dtype)
            merged[k][i] = a
    require(np.array_equal(merged["source"], np.arange(len(raw.ids))), "changed axes")
    return (raw, batch, x), merged


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    args = parser.parse_args()
    with usage.Scope() as scope:
        issue(args.stage, scope)
