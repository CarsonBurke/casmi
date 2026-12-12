"""Compare archived primary precursor terms to current raw observation math.

This independent projection retains the physical candidate order throughout.
No E, prior, scores, teacher metadata or answer columns are used.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.physics.precursor_iso_ppm import measure_bag_precursor_isotopes
from casmi.usage import process
from casmi.v32.c3 import compute_bag_iso_ppm_scores
from casmi.v32.input import bag_iso_scans, group_rows_to_bags
from casmi.v33.live_writer import _OPTIONAL, _RAW
from scripts.discovery import live_inverse
from scripts.discovery import live_replay as replay
from scripts.posterior import prepare as source
from scripts.v33.masked_policy import opaque

FIELDS = ["formula", "exact_mass", "is_alt_precursor_hyp", "precursor_hyp_type", "hyp_adduct"]


def main():
    raw = pl.read_parquet(
        checked(replay.TMP / "v33_masked_20261211/inputs/test.parquet", replay.RAW_SHA),
        columns=sorted(_RAW | _OPTIONAL),
    )
    scans = raw.partition_by("molecule_id", as_dict=True)
    sampled = replay._select(set(raw["molecule_id"]))
    unsupported = {
        (q, keys[i]): float(packed["ll_fwd"][i])
        for q, keys, packed, _ in sampled
        for i in np.flatnonzero(~packed["cand_valid"])
    }
    first = {q for q, *_ in sampled}
    del sampled
    src = replay._read(
        f"{source.SPLIT}/{source.TEST}/assembled_candidates.parquet",
        ["query_id", "metric_key", "is_c3", "route", *FIELDS, "log_p_iso", "log_p_ppm"],
    )
    keep = [uid for uid in src["query_id"].unique() if (opaque(uid),) in scans]
    eligible = src.filter(pl.col("query_id").is_in(keep))
    bad = Counter()
    for (q, k), ll in unsupported.items():
        one = eligible.filter(query_id=q, metric_key=k)
        require(len(one) == 1, "unbound invalid candidate")
        bad[(one["route"][0], int(one["is_alt_precursor_hyp"][0]), ll)] += 1
    print("unsupported (route, alternate, forward)", bad, flush=True)
    primary = eligible.filter(is_alt_precursor_hyp=0)
    require(len(keep) == 845 and len(primary) == 419395, "wrong development support")
    del src, eligible
    stats = []
    for (uid,), rows in primary.group_by("query_id", maintain_order=True):
        observed = scans[opaque(uid),].iter_rows(named=True)
        (bag,) = group_rows_to_bags(live_inverse._anonymous(observed))
        iso = measure_bag_precursor_isotopes(bag_iso_scans(bag))
        physical = rows.select(FIELDS).to_dicts()
        measured = compute_bag_iso_ppm_scores(bag, physical, iso, sigma_ppm=2.0, ppm_offset=0.0)
        result = {}
        for key, values in zip(("iso", "ppm"), measured, strict=True):
            delta = np.abs(values - rows[f"log_p_{key}"].to_numpy())
            require(np.isfinite(delta).all(), "nonfinite comparison")
            result[key] = delta
        stats.append(
            rows.select("query_id", "route", "is_c3").with_columns(
                selected=pl.lit(uid in first), iso=pl.Series(result["iso"]), ppm=pl.Series(result["ppm"])
            )
        )
    values = pl.concat(stats)
    for label, frame in [("all", values), ("first", values.filter(pl.col("selected")))]:
        print(label, len(frame), frame["query_id"].n_unique())
        for key in ("iso", "ppm"):
            x = frame[key].to_numpy()
            mismatch = frame.filter(pl.col(key) > 1e-6)
            print(
                key,
                "nonzero, beyond 1e-6, owners, p50/p99/max",
                int((x > 0).sum()),
                len(mismatch),
                mismatch["query_id"].n_unique(),
                np.quantile(x, [0.5, 0.99, 1]).tolist(),
                dict(Counter(mismatch["route"])),
            )
    print(process())


if __name__ == "__main__":
    main()
