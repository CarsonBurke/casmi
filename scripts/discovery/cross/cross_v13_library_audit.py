"""Aggregate near-unit analogs and byte-identical pilot scan overlaps. No query identity joins."""

import argparse
import json

import numpy as np
import polars as pl

from casmi import usage
from casmi.spectra import SpectrumStore

from .cross_v13_library import ASSETS, PROFILE_PIN, ROOT, TEST, check, publish, sha

PIN = "4efc02e9c5a28cb98d2451c04aabe29d4a1da9dc59b03bcb8b24c31125b30dd6"
REMAINING = "72bf384033a28198929b3774abff7d80f31e31d4dd0f3d8efabf195ae5e6bd8f"
CUTOFF = 0.9999


def measure(store, i):
    mz, intensity = store.peaks(i)
    return (float(store.precursor_mz[i]), mz.tobytes(), intensity.tobytes())


def analog():
    source = json.loads(check(ROOT / "source.json", PIN).read_text())
    for name, pin in source["store"].items():
        check(TEST / "spectra_store" / name, pin)
    q = pl.read_parquet(check(ROOT / "query.parquet", source["queries"]), columns=["qid", "spectra"])
    query = SpectrumStore(TEST / "spectra_store")
    ref = SpectrumStore(ASSETS / "corpus/spectra_store")
    assert query.mz.dtype == ref.mz.dtype and query.intensity.dtype == ref.intensity.dtype
    hits = []
    for part, pin in [("profile", PROFILE_PIN), ("remaining", REMAINING)]:
        spec = json.loads(check(ROOT / f"{part}.json", pin).read_text())
        assert spec["parent"] == PIN
        hits.append(pl.read_parquet(check(ROOT / f"{part}.parquet", spec["hits"])))
    h = pl.concat(hits).filter(pl.col("sim") >= CUTOFF)
    assert np.array_equal(ref.mol_id[h["lib_row"].to_numpy()], h["mol_id"].to_numpy())
    refs = (
        pl.DataFrame({"mol_id": ref.mol_id})
        .with_row_index("ref")
        .join(h.select("mol_id").unique(), on="mol_id", how="semi")
        .group_by("mol_id")
        .agg("ref")
    )
    # Reuse per-scan keys while comparing, never publish donor or query identifiers.
    keys = {i: measure(ref, i) for rows in refs["ref"].to_list() for i in rows}
    index = {m: {keys[i] for i in rows} for m, rows in refs.iter_rows()}
    hist = []
    for owner, scans in q.iter_rows():
        values = [measure(query, i) for i in scans]
        donors = h.filter(pl.col("qid") == owner)
        assert len(donors) > 0 and donors["sim"].is_sorted(descending=True)
        exact = [len(set(values) & index[m]) for m in donors["mol_id"]]
        selected = [keys[i] in values for i in donors["lib_row"]]
        all_values = set().union(*(index[m] for m in donors["mol_id"]))
        hist.append(
            dict(
                qualifying=len(donors),
                tied=int((donors["sim"] == donors["sim"][0]).sum() > 1),
                multiple=int(len(donors) > 1),
                top_selected=int(selected[0]),
                any_selected=int(any(selected)),
                top_donor=int(exact[0] > 0),
                any_donor=int(any(exact)),
                exact_donors=sum(x > 0 for x in exact),
                multiple_exact=int(sum(x > 0 for x in exact) > 1),
                complete=int(all(v in all_values for v in values)),
                scans=len(values),
                exact_scans=sum(v in all_values for v in values),
            )
        )
    assert len(hist) == 730 and len(h) == 947
    return dict(rows=len(hist), **pl.DataFrame(hist).sum().row(0, named=True))


def direct():
    parents = {}
    costs = {}
    size = 0
    stats = {}
    for kind in ("pool", "new"):
        counts = []
        for start in [0, *range(12, 730, 32)]:
            path = ROOT / f"library-{kind}-{start:03d}.parquet"
            producer = json.loads((ROOT / f"{kind}-{start:03d}.json").read_text())
            receipt = path.with_suffix(".json")
            r = json.loads(receipt.read_text())
            assert r["pool"] == producer["pool"] and r["source"] == PIN
            assert r["references"] == (REMAINING if start else PROFILE_PIN)
            parents[receipt.name] = sha(receipt)
            size += receipt.stat().st_size + path.stat().st_size
            scope = r["scope"]
            costs[scope["cgroup"]] = dict(
                cpu=scope["cpu_s"], rss=r["process"]["peak_rss_gb"], anon=scope["anon_peak_gb"]
            )
            x = pl.read_parquet(check(path, r["features"]), columns=["qid", "lib_sim_max", "ana_s1"])
            assert len(x) == r["rows"] == producer["rows"] and x["lib_sim_max"].count() == r["matching"]
            assert x["ana_s1"].count() == len(x) and (x["ana_s1"] >= CUTOFF).all()
            strong = x.filter(pl.col("lib_sim_max") >= 0.95)
            assert strong["qid"].n_unique() == r["strong"]
            near = strong.filter(pl.col("lib_sim_max") >= CUTOFF)
            counts.append(
                dict(
                    rows=len(x),
                    library=r["library_rows"],
                    matching=r["matching"],
                    strong_owners=r["strong"],
                    near_owners=near["qid"].n_unique(),
                    near_hits=len(near),
                    near_multiple=near.group_by("qid").len().filter(pl.col("len") > 1).height,
                )
            )
        stats[kind] = pl.DataFrame(counts).sum().row(0, named=True)
    return dict(
        parents=parents,
        size=size,
        jobs=len(costs),
        cpu=sum(x["cpu"] for x in costs.values()),
        anon=max(x["anon"] for x in costs.values()),
        rss=max(x["rss"] for x in costs.values()),
        **stats,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("analog", "direct"))
    mode = parser.parse_args().mode
    with usage.Scope() as scope:
        result = analog() if mode == "analog" else direct()
    print({k: v for k, v in result.items() if k != "parents"})
    publish(
        ROOT / f"library-{mode}.json",
        scope,
        source=PIN,
        profile=PROFILE_PIN,
        remaining=REMAINING,
        code=sha(__file__),
        **result,
    )
