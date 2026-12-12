"""Fresh frozen search with near-unit per-acquisition donor and alias exclusion."""

import json
import os
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl

from casmi import analogs, usage
from casmi.spectra import SpectrumStore

from ..v13.v13_domain_data import check, publish, sha
from .cross_v13_source import ASSETS, INDEX, OVERLAY, PROFILE, ROOT, TEST

SOURCE = "4efc02e9c5a28cb98d2451c04aabe29d4a1da9dc59b03bcb8b24c31125b30dd6"
PROFILE_PIN = "010ea0611fc0320bb3632d0494a0c4d6c73ac651a05a38b7039d5b0983633f3d"
REMAINING = "72bf384033a28198929b3774abff7d80f31e31d4dd0f3d8efabf195ae5e6bd8f"
MASKED = ROOT / "masked"
CUTOFF = 0.9999
STARTS = [0, *range(PROFILE, 730, 32)]


def collapse(mols, sims, rows, blocked=(), limit=25):
    """Apply exclusion before the scan cut, then best spectrum and structure tie order."""
    eligible = mols >= 0
    if blocked:
        eligible &= ~np.isin(mols, list(blocked))
    keep = eligible & (eligible.cumsum(axis=1) <= limit)
    m, s, r = mols[keep], sims[keep], rows[keep]
    order = np.lexsort((r, -s, m))
    _, first = np.unique(m[order], return_index=True)
    best = order[first]
    top = best[np.lexsort((m[best], -s[best]))[:limit]]
    return m[top], s[top], r[top]


def alias_graph(lib):
    aliases = lib.explode("train_ik14s", empty_as_null=False).drop_nulls()
    shared = aliases.filter(pl.col("train_ik14s").is_duplicated())
    graph = defaultdict(set)
    for ids in shared.group_by("train_ik14s").agg("lib_mol_id")["lib_mol_id"].to_list():
        for i in ids:
            graph[i].update(ids)
    return graph


def closure(links, seeds):
    closed = set(seeds)
    stack = list(closed)
    while stack:
        for i in links.get(stack.pop(), ()):
            if i not in closed:
                stack.append(i)
                closed.add(i)
    return closed


def direct():
    blocked = defaultdict(set)
    parents = {}
    for start in STARTS:
        p = ROOT / f"pool-{start:03d}.parquet"
        lib = ROOT / f"library-{p.name}"
        src = lib.with_suffix(".json")
        parents[src.name] = sha(src)
        r = json.loads(src.read_text())
        assert r["source"] == SOURCE and r["references"] == (REMAINING if start else PROFILE_PIN)
        c = pl.read_parquet(check(p, r["pool"]), columns=["qid", "ik14", "lib_mol_id"])
        s = pl.read_parquet(check(lib, r["features"]), columns=["qid", "ik14", "lib_sim_max"])
        assert c.select("qid", "ik14").equals(s.select("qid", "ik14"))
        for q, m in c.filter(s["lib_sim_max"] >= CUTOFF).select("qid", "lib_mol_id").iter_rows():
            blocked[q].add(int(m))
    return blocked, parents


def search(q, qs):
    # Retain the same top 2000 spectra and donor tie order as the release.
    # Keep each scan's native top-25 cut adjustable until all its owner's scans are known.
    scans = q.select("qid", "spectra").explode("spectra", empty_as_null=False).rename({"spectra": "qidx"})
    scans = scans.join(qs.meta.with_row_index("qidx").select("qidx", "mode"), on="qidx")
    assert len(scans) == 3228
    out = defaultdict(list)
    assert analogs.index_ready(INDEX, np.ones(len(SpectrumStore(ASSETS / "corpus/spectra_store")), bool))
    workers = min(4, len(os.sched_getaffinity(0)), int(os.environ.get("MLQ_CPUS", 4)))
    with analogs._pool(workers) as pool:
        for mode in analogs.MODES:
            start = perf_counter()
            sub = scans.filter(pl.col("mode") == mode)
            qids = sub["qid"].to_numpy()
            idx = sub["qidx"].to_numpy()
            path = INDEX / mode
            mapping = np.load(path / "rows.npy", mmap_mode="r")
            futures = []
            for lo in range(0, len(idx), 32):
                take = idx[lo : lo + 32]
                prec = qs.precursor_mz[take].astype(float).tolist()
                peaks = [analogs._clean(*qs.peaks(int(i)), p) for i, p in zip(take, prec, strict=True)]
                f = pool.submit(
                    analogs._search_chunk, path, prec, peaks, np.full(len(take), -1, np.int64), 2000, 2000
                )
                futures.append((lo, f))
            for lo, f in futures:
                ids, sim, pos = f.result()
                rr = mapping[pos].astype(np.int64)
                for j in range(len(ids)):
                    out[int(qids[lo + j])].append((ids[j], sim[j], rr[j]))
            print(mode, len(sub), round(perf_counter() - start, 3), usage.process(), flush=True)
    return out


def run():
    src = json.loads(check(ROOT / "source.json", SOURCE).read_text())
    for name, pin in src["store"].items():
        check(TEST / "spectra_store" / name, pin)
    q = pl.read_parquet(check(ROOT / "query.parquet", src["queries"]), columns=["qid", "spectra"])
    old = []
    for part, pin in [("profile", PROFILE_PIN), ("remaining", REMAINING)]:
        spec = json.loads(check(ROOT / f"{part}.json", pin).read_text())
        assert spec["parent"] == SOURCE
        old.append(pl.read_parquet(check(ROOT / f"{part}.parquet", spec["hits"])))
    original = pl.concat(old).partition_by("qid", as_dict=True)
    direct_ids, parents = direct()
    lib = pl.read_parquet(ASSETS / "corpus/structures.parquet", columns=["mol_id", "train_ik14s"]).rename(
        {"mol_id": "lib_mol_id"}
    )
    graph = alias_graph(lib)
    matches = search(q, SpectrumStore(TEST / "spectra_store"))
    assert len(matches) == len(original) == len(q) == 730
    excluded = []
    results = []
    stats = defaultdict(int)
    for owner, scans in sorted(matches.items()):
        ids, sim, rows = [np.stack(z) for z in zip(*scans, strict=True)]
        baseline = collapse(ids, sim, rows)
        prev = original[(owner,)]
        for observed, name in zip(baseline, ["mol_id", "sim", "lib_row"], strict=True):
            if not np.array_equal(observed, prev[name].to_numpy()):
                raise ValueError(f"native agreement failed at {owner} {name}")
        hybrid = set(ids[sim >= CUTOFF].tolist())
        assert hybrid and -1 not in hybrid
        seeds = hybrid | direct_ids[owner]
        blocked = closure(graph, seeds)
        m, s, r = collapse(ids, sim, rows, blocked)
        assert not set(m) & blocked and (s < CUTOFF).all() and len(m) > 0
        stats["hybrid"] += len(hybrid)
        stats["direct"] += len(direct_ids[owner])
        stats["direct_only"] += len(seeds - hybrid)
        stats["alias_only"] += len(blocked - seeds)
        stats["full"] += int(len(m) == 25)
        excluded.extend((owner, i) for i in sorted(blocked))
        results.extend((owner, i, v, row) for i, v, row in zip(m, s, r, strict=True))
    refs = pl.DataFrame(excluded, schema={"qid": pl.UInt32, "lib_mol_id": pl.UInt32}, orient="row")
    refs = refs.join(lib, on="lib_mol_id", how="left", maintain_order="left", validate="m:1")
    assert not refs["train_ik14s"].null_count()
    hits = pl.DataFrame(results, schema=old[0].schema, orient="row")
    assert not hits.rename({"mol_id": "lib_mol_id"}).join(refs, on=["qid", "lib_mol_id"]).height
    MASKED.mkdir(exist_ok=True)
    path = MASKED / "masked-references.parquet"
    hpath = MASKED / "hits.parquet"
    assert not path.exists() and not hpath.exists()
    refs.write_parquet(path)
    hits.write_parquet(hpath)
    top = hits.group_by("qid").agg(pl.col("sim").max())["sim"].to_numpy()
    print(dict(stats), len(refs), len(hits), flush=True)
    return dict(
        source=SOURCE,
        profile=PROFILE_PIN,
        remaining=REMAINING,
        parents=parents,
        code=sha(__file__),
        kernel=sha(analogs.__file__),
        references=sha(path),
        hits=sha(hpath),
        excluded=len(refs),
        retained=len(hits),
        top=np.quantile(top, [0, 0.5, 0.9, 1]).tolist(),
        **stats,
    )


if __name__ == "__main__":
    assert Path(usage.__file__).resolve().is_relative_to(OVERLAY.resolve())
    with usage.Scope() as scope:
        result = run()
    publish(MASKED / "masked-references.json", scope, **result)
