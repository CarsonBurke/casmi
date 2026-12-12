"""Condition on authenticated FIT donors and operators. Issue all site choices before labels."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import cache, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion_placement as law
from casmi.inverse import convergent_products as native
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import novel_fit_contacts as novel
from scripts.discovery import rel_completion_placement_evidence as ions
from scripts.discovery import rel_ions
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_rel_placement_20261212")
NOVEL = "0536746635c071f9e58c4dc4f79c152a9c054ef2797a95c0b51cda23611aea74"
COLS = ("atom_off", "atom", "bond_off", "bond", "bond_feat")
FILES = dict(
    digest=("<u8", 1),
    op=("<i2", 4),
    chemistry=("<f4", law.CHEMISTRY),
    single=("<u8", 1),
    spectrum=("<f4", ions.WIDTH),
)
STRIDE = 128


def binding():
    return dict(
        schema="casmi.discovery.fit-conditional-products.v1",
        role="fit",
        novel=NOVEL,
        folds=novel.fit.ranks.TARGET,
        owner=novel.fit.source.fit_projection.OWNERS_SHA,
        hydrogen=novel.fit.binding(),
        peaks=rel_ions.FIT,
        stride=STRIDE,
        code=grammar.digest(__file__),
        inputs={
            m.__name__: grammar.digest(m.__file__)
            for m in (law, law.local, law.completion, native, ions, ions.match, novel, rel_ions)
        },
        conditioned=["owner", "parent", "operator"],
        allow_promotion=False,
        allow_evaluation=False,
    )


def nominations():
    """Reduce both labelled searches to their conditioning axes, excluding the true site."""
    _, x = novel.load(NOVEL)
    public = x["contacts"][:, :3].copy()
    del x
    owner, _, sid = novel.fit.read_edges()
    exchange = np.column_stack((owner, sid, np.full(len(sid), law.EXCHANGE, np.int32)))
    q = np.concatenate((exchange, public)).astype("<i4")
    q = q[np.lexsort((q[:, 0], q[:, 2], q[:, 1]))]
    jobs = np.r_[0, 1 + np.flatnonzero(np.any(q[1:, 1:] != q[:-1, 1:], axis=1)), len(q)]
    require(
        len(q) == 52213 + 19888
        and np.all(q[:, :2] >= 0)
        and np.all(q[:, 0] < 70902)
        and np.all(q[:, 2] >= -1)
        and np.all(q[:, 2] < len(law.local.RULES))
        and not np.any(np.all(q[1:] == q[:-1], axis=1)),
        "invalid contact tasks",
    )
    return q, jobs


@njit(cache=True, nogil=True)
def project(row, rule, owners, values, carriers, graph):
    atom, ends, order = native.native(row, *graph)
    keys, handles, n, self_count, lost = law.alternatives(atom, ends, order, rule)
    chemistry = np.zeros((len(keys), law.CHEMISTRY), np.float32)
    tag = np.zeros(len(keys), np.uint64)
    aligned = np.zeros((len(owners), len(keys), ions.WIDTH), np.float32)
    references = [ions.index(values[j], carriers) for j in owners]
    for i in range(len(keys)):
        op = tuple_handle(handles[i])
        z, e, o = law.draw(atom, ends, order, rule, op)
        adj = law.certify.csr_of(len(z), e, np.arange(len(e)))
        law.topology(z, e, o, adj, chemistry[i])
        cuts = ions.tree(z, e, o, adj)
        for j in range(len(owners)):
            tag[i] = ions.measure(cuts, references[j], values[owners[j]], aligned[j, i])
    return (n, self_count, lost, len(keys)), keys, handles.astype(np.int16), chemistry, tag, aligned


@njit(cache=True, inline="always")
def tuple_handle(row):
    return (int(row[0]), int(row[1]), int(row[2]), int(row[3]))


def issue(root, profile):
    begin = perf_counter()
    assignments, starts = nominations()
    positions = np.arange(len(starts) - 1)
    use = positions[(positions % STRIDE == 0) == profile]
    jobs = assignments[starts[use], 1:]
    owners = np.concatenate([assignments[starts[k] : starts[k + 1], 0] for k in use])
    ptr = np.r_[0, np.diff(starts)[use].cumsum()]
    del assignments
    obs = rel_ions.load_fit()
    require(grammar.sha(obs.owners) == binding()["owner"], "foreign raw spectra")
    table = ions.match.carriers()
    cols = grammar.model.store_columns()
    require((cols["status"][jobs[:, 0]] == 0).all(), "unknown donor graph")
    graph = tuple(cols[k] for k in COLS)
    counts = np.zeros((len(jobs), 4), "<i4")
    before = perf_counter()

    def block(k):
        sid, rule = jobs[k]
        return project(int(sid), int(rule), owners[ptr[k] : ptr[k + 1]], obs.values, table, graph)

    with ExitStack() as stack:
        streams = [stack.enter_context((root / k).open("xb", buffering=1024 * 1024)) for k in FILES]

        def emit(k, records):
            counts[k] = records[0]
            for stream, col in zip(streams, records[1:], strict=True):
                stream.write(memoryview(col).cast("B") if col.size else b"")

        emit(0, block(0))
        warm = perf_counter()
        with ThreadPoolExecutor(max_workers=grant()) as pool:
            for a in range(1, len(jobs), 160):
                for k, records in enumerate(pool.map(block, range(a, min(len(jobs), a + 160))), a):
                    emit(k, records)
                cache.release_random()
    finished = perf_counter()
    votes = int(counts[:, 3].astype(np.int64) @ np.diff(ptr))
    physical = int(counts[:, 3].sum())
    for name, (dt, width) in FILES.items():
        size = votes if name == "spectrum" else physical
        require((root / name).stat().st_size == size * np.dtype(dt).itemsize * width, "short graph stream")
    meta = dict(jobs=jobs, owners=owners, ptr=ptr, counts=counts, positions=use)
    np.savez(root / "tasks.npz", **meta)
    stats = dict(
        owners=len(owners),
        measured=votes,
        jobs=len(jobs),
        physical=physical,
        all_jobs=len(positions),
        horizon=int(counts[:, 3].max()),
        activation_s=before - begin,
        cold_s=warm - before,
        bulk_s=finished - warm,
    )
    for key, active in (("exchange", jobs[:, 1] < 0), ("changing", jobs[:, 1] >= 0)):
        y = counts[active]
        stats[key] = dict(
            physical=len(y),
            totals=y.sum(0).tolist(),
            single=int((y[:, 3] == 1).sum()),
            refused=int((y[:, 3] == 0).sum()),
        )
    print(stats, flush=True)
    return stats, {k: grammar.digest(root / k) for k in (*FILES, "tasks.npz")}


def load(stage, pin, names=()):
    root = ROOT / stage
    doc = json.loads(checked(root / "receipt.json", pin).read_bytes())
    require(doc["binding"] == binding() and doc["stage"] == stage, "foreign placement issue")
    parts = doc["files"]
    with np.load(checked(root / "tasks.npz", parts["tasks.npz"]), allow_pickle=False) as f:
        x = dict(f)
    for k in names:
        dt, width = FILES[k]
        x[k] = np.memmap(checked(root / k, parts[k]), mode="r", dtype=dt)
        if width > 1:
            x[k] = x[k].reshape(-1, width)
    return x, doc


def run(profile_pin):
    tag = "remaining" if profile_pin else "profile"
    ROOT.mkdir(exist_ok=True)
    require(not (ROOT / tag).exists(), "already projected")
    if profile_pin:
        previous, _ = load("profile", profile_pin)
    with TemporaryDirectory(dir=ROOT) as folder:
        tmp = Path(folder) / "release"
        tmp.mkdir()
        with usage.Scope() as scope:
            stats, files = issue(tmp, not profile_pin)
        if profile_pin:
            require(len(previous["jobs"]) + stats["jobs"] == stats["all_jobs"], "missing tasks")
        doc = dict(
            binding=binding(),
            stage=tag,
            previous=profile_pin,
            stats=stats,
            files=files,
            scope=scope.report(),
            usage=usage.process(),
        )
        grammar.stamp(tmp / "receipt.json", doc)
        tmp.rename(ROOT / tag)
    print(doc["usage"], doc["scope"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-pin")
    run(parser.parse_args().profile_pin)
