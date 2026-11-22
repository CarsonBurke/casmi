"""Build acquisition-matched cross-collection scan opportunities from compact libmatch lists.

Train on contrasts with one same-identity reference and at least one same-formula measured
isomer for the exact query scan, reference collection, instrument, precision, energy
compatibility and peak-count bin. Apply the same label-blind reference selector to all
evaluated candidate keys. Opportunity construction reads metadata and the copy map, not peaks.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from casmi import usage  # noqa: E402
from casmi.data.domains import DOMAIN_INDEX  # noqa: E402
from casmi.data.held_panels import CLEAN_SERIES, exclusion  # noqa: E402
from casmi.data.mirrors import Mirrors  # noqa: E402

MAX_QUERY_SCANS = 4
UNKNOWN_DOMAIN = DOMAIN_INDEX["unknown"]
LIST_NAMES = {"train": "train_v2", "bench": "bench_rivals_v2"}
LIST_ARRAYS = ("q_off", "q_rows", "c_off", "c_key", "r_off", "r_rows", "label")
META_ARRAYS = ("lib", "domain", "adduct", "ce_unit", "ce_lo", "ce_hi", "n", "accurate", "mol_id")
FIELDS = ("li", "ci", "qrow", "rrow", "key_id", "anchor_id", "contrast", "ce_match")
ROW_FIELDS = {
    "qlib": ("lib", "qrow"), "rlib": ("lib", "rrow"),
    "q_domain": ("domain", "qrow"), "r_domain": ("domain", "rrow"),
    "adduct": ("adduct", "qrow"), "q_n": ("n", "qrow"), "r_n": ("n", "rrow"),
    "q_accurate": ("accurate", "qrow"), "r_accurate": ("accurate", "rrow"),
}


def metadata(data: Path) -> dict[str, np.ndarray]:
    """Read only the required arrays from the version-bound libmatch metadata cache."""
    store = data / "library/spectra_store"
    source = store / "mz.npy"
    stamp = source.stat()
    version = data / "libmatch/store/k128" / f"mz.npy.{stamp.st_size}.{stamp.st_mtime_ns}"
    cached = {name: np.load(version / f"{name}.npy", mmap_mode="r") for name in META_ARRAYS}
    cached["mirrors"] = Mirrors.open(store, data / "library/mirrors").group
    if len({len(a) for a in cached.values()}) != 1:
        raise ValueError("copy map and libmatch metadata address different scan releases")
    return cached


def structures(data: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return library owners and the libmatch key ordinals, excluding ambiguous formulas from training."""
    owners = pl.read_parquet(data / "library/structures.parquet", columns=["mol_id", "key", "formula"])
    keys = (owners.group_by("key")
            .agg(pl.when(pl.col("formula").n_unique() == 1).then(pl.col("formula").first()).alias("formula"))
            .sort("key").with_row_index("key_id"))
    return owners, keys


def training_guard(
    data: Path, keys: pl.DataFrame, owners: pl.DataFrame, attrs: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Close held scan/key exclusions over reference-store mirror groups."""
    held = exclusion(CLEAN_SERIES, data / "corpus", bench=data / "bench")
    protected_keys = [held.keys, pl.read_parquet(data / "bench/v3/dev/queries.parquet", columns=["truth_key"])
                      ["truth_key"].alias("key")]
    embargo_paths = (
        "splits/panel_enveda_ext_frozen.parquet", "bench/fresh/v1/fresh-enveda.parquet",
        "bench/fresh/v1/fresh-massbank.parquet",
    )
    embargo = [pl.read_parquet(data / path, columns=["key", "formula"]) for path in embargo_paths]
    protected_keys.extend(t["key"] for t in embargo)
    protected_keys.extend(pl.read_parquet(data / path, columns=["key"])["key"] for path in (
        "splits/panel_policy_fresh.parquet", "splits/panel_gnps_fresh.parquet",
    ))
    bad_keys = pl.concat(protected_keys).drop_nulls().unique()
    bad_formulas = pl.concat([t["formula"] for t in embargo]).drop_nulls().unique()
    deny = pl.col("key").is_in(bad_keys.implode()) | pl.col("formula").is_in(bad_formulas.implode())
    deny_owner = owners.filter(deny)["mol_id"].to_numpy()
    bad_scan = np.isin(attrs["mol_id"], deny_owner)
    if len(held.spectra) > len(bad_scan):
        raise ValueError("held scans must index the corpus prefix of the reference store")
    bad_scan[:len(held.spectra)] |= held.spectra
    bad_scan |= np.isin(attrs["mirrors"], attrs["mirrors"][bad_scan])
    bad_key = keys.select((deny | pl.col("formula").is_null()).alias("held"))["held"].to_numpy()
    return bad_key, bad_scan


@njit(cache=True)
def peak_bin(n):
    return int(n >= 16) + int(n >= 64)


@njit(cache=True)
def ce_cell(q, r, unit, mid):
    if unit[q] == 0 or unit[q] != unit[r] or not (np.isfinite(mid[q]) and np.isfinite(mid[r])):
        return 0
    return 1 if abs(mid[q] - mid[r]) <= 5 else 2


@njit(cache=True)
def priority(q, r, domain, unit, mid):
    # Unknown domains do not earn the matched-instrument preference.
    ce = ce_cell(q, r, unit, mid)
    return 3 * int(domain[q] != UNKNOWN_DOMAIN and domain[q] == domain[r]) + (2 if ce == 1 else int(ce == 2))


@njit(cache=True)
def reference_slots(q, qbag, refs, lib, domain, adduct, unit, mid, mirrors, bad_scan, best):
    """One non-copy reference per other collection, selected before observing similarity."""
    best[:] = -1
    for r in refs:
        if bad_scan[r] or lib[q] == lib[r] or adduct[q] != adduct[r]:
            continue
        if any_mirror(qbag, mirrors[r], mirrors):
            continue
        collection = lib[r]
        previous = best[collection]
        if previous < 0:
            best[collection] = r
            continue
        favor = priority(q, r, domain, unit, mid)
        prior = priority(q, previous, domain, unit, mid)
        if favor > prior or (favor == prior and r < previous):
            best[collection] = r
    # Copies filed in multiple reference collections must contribute a single opportunity.
    for collection in range(len(best)):
        r = best[collection]
        if r < 0:
            continue
        for earlier in range(collection):
            previous = best[earlier]
            if previous < 0 or mirrors[previous] != mirrors[r]:
                continue
            favor = priority(q, r, domain, unit, mid)
            prior = priority(q, previous, domain, unit, mid)
            if favor > prior or (favor == prior and r < previous):
                best[earlier] = -1
            else:
                best[collection] = -1
            break


@njit(cache=True)
def any_mirror(rows, group, mirrors):
    for row in rows:  # noqa: SIM110 - Numba cannot lower a generator here.
        if mirrors[row] == group:
            return True
    return False


@njit(cache=True)
def write_opportunity(output, n, li, ci, q, r, key, anchor, contrast, ce):
    output[n, 0] = li
    output[n, 1] = ci
    output[n, 2] = q
    output[n, 3] = r
    output[n, 4] = key
    output[n, 5] = anchor
    output[n, 6] = contrast
    output[n, 7] = ce


@njit(cache=True)
def opportunity_rows(
    output, q_off, q_rows, c_off, c_key, r_off, r_rows, label, anchors, formula_codes,
    lib, domain, adduct, unit, mid, peaks, accurate, mirrors, bad_key, bad_scan, n_libraries, train,
):
    """Count and emit the exact same selected rows in two bounded passes."""
    write = len(output) > 0
    best = np.empty(n_libraries, np.int32)
    positive = np.empty(n_libraries, np.int32)
    support = np.empty(n_libraries, np.bool_)
    query_groups = np.empty(MAX_QUERY_SCANS, mirrors.dtype)
    n = 0
    n_positive = 0
    for li in range(len(label)):
        anchor = anchors[li]
        start = c_off[li]
        stop = c_off[li + 1]
        target = start + label[li]
        qbag = q_rows[q_off[li]:q_off[li + 1]]
        if train:
            if label[li] < 0 or stop - start < 2 or bad_key[anchor]:
                continue
            held = False
            for q in qbag:
                held |= bad_scan[q]
            if held:
                continue
        n_queries = 0
        for q in qbag:
            if adduct[q] < 0 or peaks[q] < 3:
                continue
            if mirrors[q] in query_groups[:n_queries]:
                continue
            query_groups[n_queries] = mirrors[q]
            contrast_start = (li * MAX_QUERY_SCANS + n_queries) * n_libraries
            n_queries += 1
            if train:
                reference_slots(q, qbag, r_rows[r_off[target]:r_off[target + 1]], lib, domain, adduct,
                                unit, mid, mirrors, bad_scan, positive)
                support[:] = False
            for c in range(start, stop):
                key = c_key[c]
                if train and (key == anchor or bad_key[key] or formula_codes[key] != formula_codes[anchor]):
                    continue
                reference_slots(q, qbag, r_rows[r_off[c]:r_off[c + 1]], lib, domain, adduct,
                                unit, mid, mirrors, bad_scan, best)
                for rlib in range(n_libraries):
                    r = best[rlib]
                    if r < 0:
                        continue
                    ce = ce_cell(q, r, unit, mid)
                    if train:
                        own = positive[rlib]
                        if own < 0 or domain[own] != domain[r] or accurate[own] != accurate[r]:
                            continue
                        if peak_bin(peaks[own]) != peak_bin(peaks[r]) or ce_cell(q, own, unit, mid) != ce:
                            continue
                        if mirrors[own] == mirrors[r]:
                            continue
                        support[rlib] = True
                    if write:
                        write_opportunity(output, n, li, c - start, q, r, key, anchor, contrast_start + rlib, ce)
                    n += 1
                    n_positive += not train and c == target
            if train:
                for rlib in range(n_libraries):
                    if support[rlib]:
                        r = positive[rlib]
                        if write:
                            write_opportunity(output, n, li, target - start, q, r, anchor, anchor,
                                              contrast_start + rlib, ce_cell(q, r, unit, mid))
                        n += 1
                        n_positive += 1
            if n_queries == MAX_QUERY_SCANS:
                break
    return n, n_positive


def build(
    lists_path: Path, keys: pl.DataFrame, attrs: dict[str, np.ndarray],
    bad_key: np.ndarray, bad_scan: np.ndarray, train: bool, count_only: bool,
) -> tuple[pl.DataFrame | None, dict[str, int]]:
    lists = {name: np.load(lists_path / f"{name}.npy", mmap_mode="r") for name in LIST_ARRAYS}
    meta = pl.read_parquet(lists_path / "meta.parquet").sort("list_id")
    if not np.array_equal(meta["list_id"].to_numpy(), np.arange(len(lists["label"]))):
        raise ValueError(f"{lists_path}: list metadata is not in CSR order")
    if train:
        anchors = meta["key_id"].to_numpy().astype(np.int32)
        ci = np.flatnonzero(lists["label"] >= 0)
        if not np.array_equal(anchors[ci], lists["c_key"][lists["c_off"][ci] + lists["label"][ci]]):
            raise ValueError(f"{lists_path}: same-identity candidates do not match anchor key")
    else:
        anchors = np.full(len(meta), -1, np.int32)
    formula = keys["formula"].cast(pl.Categorical).to_physical().fill_null(2**32 - 1).to_numpy()
    n_libraries = int(attrs["lib"].max()) + 1
    capacity = len(meta) * MAX_QUERY_SCANS * n_libraries
    if capacity > np.iinfo(np.int32).max:
        raise ValueError("contrast ordinals exceed the opportunity table index type")
    ce_lo, ce_hi = attrs["ce_lo"], attrs["ce_hi"]
    ce_mid = np.full_like(ce_lo, np.nan)
    np.add(ce_lo, ce_hi, out=ce_mid, where=np.isfinite(ce_lo) & np.isfinite(ce_hi))
    ce_mid *= 0.5
    args = (
        *lists.values(), anchors, formula, attrs["lib"], attrs["domain"], attrs["adduct"], attrs["ce_unit"],
        ce_mid, attrs["n"], attrs["accurate"], attrs["mirrors"],
        bad_key, bad_scan, n_libraries, train,
    )
    n, n_positive = opportunity_rows(np.empty((0, len(FIELDS)), np.int32), *args)
    stats = {"opportunities": n, "same_identity": n_positive, "different_identity": n - n_positive}
    if count_only:
        return None, stats
    selected = np.empty((n, len(FIELDS)), np.int32)
    if opportunity_rows(selected, *args) != (n, n_positive):
        raise ValueError("non-deterministic opportunity selection")
    raw = pl.DataFrame(selected, schema=list(FIELDS), orient="row")
    frame = raw.with_columns(
        **{column: pl.Series(attrs[attr][raw[index].to_numpy()]) for column, (attr, index) in ROW_FIELDS.items()},
        truth=pl.Series(raw["ci"].to_numpy() == lists["label"][raw["li"].to_numpy()]),
    ).with_columns(
        *[((pl.col(f"{side}_n") >= 16).cast(pl.Int8) + (pl.col(f"{side}_n") >= 64).cast(pl.Int8))
          .alias(f"{side}_peak_bin") for side in ("q", "r")],
    )
    if train:
        contrasts = frame.filter("truth").group_by("anchor_id").len("n_contrasts")
        frame = frame.join(contrasts, on="anchor_id", validate="m:1", maintain_order="left").with_columns(
            formula=keys["formula"].gather(frame["anchor_id"]),
        ).with_columns(
            weight=0.5 / (pl.col("n_contrasts") * pl.len().over("contrast", "truth")),
        ).drop("n_contrasts")
        stats["anchors"] = contrasts.height
    else:
        frame = frame.with_columns(formula=pl.lit(None, pl.String), weight=pl.lit(None, pl.Float64))
    return frame, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO.parent.parent / "data")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=["train", "bench", "both"], default="both")
    parser.add_argument("--count-only", action="store_true")
    args = parser.parse_args()
    if not args.count_only:
        args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope(whole=True) as scope:
        attrs = metadata(args.data)
        owners, keys = structures(args.data)
        results = {}
        for mode, name in LIST_NAMES.items():
            if args.mode not in (mode, "both"):
                continue
            train = mode == "train"
            if train:
                bad_key, bad_scan = training_guard(args.data, keys, owners, attrs)
            else:
                bad_key, bad_scan = np.zeros(len(keys), bool), np.zeros(len(attrs["n"]), bool)
            frame, report = build(args.data / "libmatch/lists" / name, keys, attrs,
                                  bad_key, bad_scan, train, args.count_only)
            results[mode] = {"source": name, "held_key_count": int(bad_key.sum()),
                             "held_scan_count": int(bad_scan.sum()), **report}
            if frame is not None:
                frame.write_parquet(args.out / f"{mode}_opportunities.parquet")
                del frame
    result = {"lists": results, "max_query_scans": MAX_QUERY_SCANS, "usage": scope.report(),
              "process": usage.process()}
    print(json.dumps(result, indent=2), flush=True)
    if not args.count_only:
        (args.out / f"opportunities_{args.mode}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
