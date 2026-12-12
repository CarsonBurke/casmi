"""Conservative full and stripped entropy-coincidence pressure, aggregate only."""

from __future__ import annotations

import json
from math import sqrt

import numba as nb
import numpy as np

from casmi import chem, usage
from casmi.compile_cache import grant
from scripts.discovery import deployment_census as census
from scripts.discovery import deployment_recordings as recordings
from scripts.discovery import multiplex_screen as bitmap
from scripts.discovery.prospective_frame import require, sha

OUT = census.cap.ROOT / "similarity.json"
CAPACITY = "99fa32eefdb1e1da2a749d1104d2741607f0dc1a193cb6e5605341cfda9f4fb4"


def interval(k, n):
    if not n:
        return None
    z = 1.959963984540054
    p = k / n
    mid = p + z * z / (2 * n)
    radius = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [max(0.0, (mid - radius) / (1 + z * z / n)), min(1.0, (mid + radius) / (1 + z * z / n))]


def sample(owners, key, vectors):
    distinct, first = np.unique(key[owners], return_index=True)
    formulas = vectors[owners[first]]
    free = formulas[:, chem.ELEMENT_INDEX["N"]] == 0
    rich = formulas[:, chem.ELEMENT_INDEX["O"]] >= 4
    rng = np.random.Generator(np.random.PCG64(587172))
    sample = {}
    for label, keep in (("oxygen", free & rich), ("other_free", free & ~rich), ("nitrogen", ~free)):
        choices = distinct[keep]
        sample[label] = (len(choices), rng.choice(choices, size=min(len(choices), 512), replace=False))
    return sample


def report(groups, owners, hits, sizes):
    require(not ((hits & 3) != 0).any(), "missed physical mirror")
    result = {}
    for label, (n, keys) in groups.items():
        rows = np.isin(owners, keys)
        require(np.array_equal(np.unique(owners[rows]), np.sort(keys)), "missing sampled observation")
        contact = rows & (hits != 0)
        k = len(np.unique(owners[contact]))
        result[label] = dict(
            population=n,
            owners=len(keys),
            scans=int(rows.sum()),
            owners_affected=k,
            proportion=(k / len(keys) if len(keys) else None),
            interval=interval(k, len(keys)),
            contact_scans=int(contact.sum()),
            short_contact_scans=int((sizes[contact] < 8).sum()),
            full_first=int((hits[contact] == 4).sum()),
            fragment_first=int((hits[contact] == 8).sum()),
            longer_affected=len(np.unique(owners[contact & (sizes >= 8)])),
        )
    return result


def execute(scope):
    require(not OUT.exists(), "already measured")
    receipt = json.loads(census.cap.multiplex.file(census.OUTPUT, CAPACITY).read_text())
    require(receipt["allow_training"] is False and receipt["role"] == "deployment_capacity", "wrong scope")
    selected, _, keys, vectors, _, counts, source = census.stage()
    require(receipt["binding"] == source and receipt["counts"] == counts, "changed composition eligibility")
    owners, pmz, mode, data = recordings.source()
    ids = selected["mol_id"].to_numpy()
    draws = sample(ids, keys, vectors)
    selected_rows = np.isin(keys[ids], np.concatenate([v for _, v in draws.values()]))
    rows = selected["scan"].to_numpy()[selected_rows].astype(np.int64)
    hits, work = bitmap.screen(rows, pmz, mode, keys[owners], data)
    summary = report(draws, keys[owners[rows]], hits, selected["n_peaks"].to_numpy()[selected_rows])
    doc = dict(
        capacity=CAPACITY,
        producer=sha(__file__),
        bitmap=sha(bitmap.__file__),
        test=recordings.guard.manifest(),
        allow_training=False,
        allow_promotion=False,
        allow_evaluation=False,
        profile=work,
        counts=summary,
        process=usage.process(),
        cost=scope.report(),
    )
    with OUT.open("x") as f:
        f.write(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    print(sha(OUT), summary, usage.process(), flush=True)


if __name__ == "__main__":
    nb.set_num_threads(min(grant(), nb.config.NUMBA_NUM_THREADS))
    with usage.Scope() as budget:
        execute(budget)
    print(budget.report())
