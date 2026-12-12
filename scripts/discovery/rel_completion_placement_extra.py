"""Unlisted composition-changing parent supplement, with the same exact placement issuer."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import cache, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import novel_fit_unlisted as expansion
from scripts.discovery import rel_completion_placement as base
from scripts.discovery.refit_model_data import require

NOVEL = "93f7c1017337b1059ac4f6f61b3e31566dfb772af23acfac4e762ef156a3dd0f"
ROOT = base.ROOT / "extra"


def binding():
    return dict(
        base=base.binding(),
        support=NOVEL,
        operator=grammar.digest(expansion.__file__),
        producer=grammar.digest(__file__),
    )


def tasks():
    _, x = expansion.load(NOVEL)
    allowed = expansion.source.isomers.LITERATURE | expansion.source.NATURAL
    q = x["contacts"][(x["flags"] & allowed) == 0, :3]
    q = q[np.lexsort((q[:, 0], q[:, 2], q[:, 1]))]
    require(
        (q[:, 2] >= 0).all() and np.isin(q[:, 0], x["source"]).all() and not (q[1:] == q[:-1]).all(1).any(),
        "invalid full grant",
    )
    prior = base.nominations()[0]
    require(not np.isin(q[:, 1], prior[prior[:, 2] >= 0, 1]).any(), "overlapping public search")
    ptr = np.r_[0, 1 + np.flatnonzero((q[1:, 1:] != q[:-1, 1:]).any(1)), len(q)]
    return q[ptr[:-1], 1:], ptr, q[:, 0]


def issue(root):
    jobs, ptr, owners = tasks()
    obs = base.rel_ions.load_fit()
    require(grammar.sha(obs.owners) == base.binding()["owner"], "different observations")
    table = base.ions.match.carriers()
    cols = grammar.model.store_columns()
    require((cols["status"][jobs[:, 0]] == 0).all(), "invalid parent")
    graph = tuple(cols[k] for k in base.COLS)

    def project(i):
        sid, r = jobs[i]
        return base.project(int(sid), int(r), owners[ptr[i] : ptr[i + 1]], obs.values, table, graph)

    results = [project(0)]
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        for start in range(1, len(jobs), 512):
            results.extend(pool.map(project, range(start, min(start + 512, len(jobs)))))
            cache.release_random()
    counts = np.asarray([r[0] for r in results], dtype="<i4")
    np.savez(
        root / "tasks.npz", jobs=jobs, ptr=ptr, owners=owners, counts=counts, positions=np.arange(len(jobs))
    )
    for m, key in enumerate(base.FILES, 1):
        with (root / key).open("xb") as f:
            for r in results:
                if r[m].size:
                    f.write(memoryview(r[m]).cast("B"))
    files = {k: grammar.digest(root / k) for k in (*base.FILES, "tasks.npz")}
    stats = dict(
        jobs=len(jobs),
        owners=len(owners),
        totals=counts.sum(0).tolist(),
        measured=int(np.diff(ptr) @ counts[:, 3].astype(np.int64)),
        single=int((counts[:, 3] == 1).sum()),
    )
    print(stats, flush=True)
    return stats, files


def load(pin, names=()):
    doc = json.loads(checked(ROOT / "receipt.json", pin).read_bytes())
    require(doc["binding"] == binding(), "foreign supplement")
    with np.load(checked(ROOT / "tasks.npz", doc["files"]["tasks.npz"]), allow_pickle=False) as f:
        out = dict(f)
    for k in names:
        dt, w = base.FILES[k]
        v = np.memmap(checked(ROOT / k, doc["files"][k]), dtype=dt, mode="r")
        out[k] = v.reshape(-1, w) if w > 1 else v
    return out, doc


if __name__ == "__main__":
    require(not ROOT.exists(), "existing supplement")
    with TemporaryDirectory(dir=base.ROOT) as folder:
        root = Path(folder) / "release"
        root.mkdir()
        with usage.Scope() as scope:
            stats, files = issue(root)
        grammar.stamp(
            root / "receipt.json",
            dict(binding=binding(), stats=stats, files=files, usage=usage.process(), scope=scope.report()),
        )
        root.rename(ROOT)
    print(usage.process(), scope.report())
