"""Measure physical support, common-ion abundance and matched acquisition interventions."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from casmi import receipt, usage

READERS = ("fwd", "omni")
ROLES = ("truth", "rival")
CHANNELS = ("support", "shape", "budget", "kernel")
PEAK_ID = ("panel", "bag_id", "scan")
EDGE_ID = (*PEAK_ID, "scorer", "role", "arm")


@dataclass(frozen=True)
class Ion:
    mass: float
    density: float
    abs_dmz: float


def ion_table(rows):
    """Pool alternate paths only for the identical charged ion at the same peak."""
    accum = defaultdict(lambda: [0., 0., np.inf])
    for peak, code, distance, log_share, kernel in rows:
        if code is None or not np.isfinite(distance) or np.isnan(log_share) or log_share == np.inf:
            raise ValueError("invalid native item identity, residual or mass")
        value = accum[(int(peak), code)]
        mass = np.exp(log_share)
        value[0] += mass
        value[1] += mass * np.exp(kernel) if kernel is not None and np.isfinite(kernel) else 0.
        value[2] = min(value[2], abs(distance))
    return {k: Ion(*v) for k, v in accum.items()}


def shared_ions(right, mz):
    """Use one physical peak per ion, with a tight residual across every side."""
    sets = [set(table) for table in right.values()]
    common = set.intersection(*sets)
    ranked = []
    for peak, code in common:
        residual = max(table[(peak, code)].abs_dmz for table in right.values())
        if residual <= max(0.001, mz[peak] * 5e-6):
            ranked.append((residual, peak, code))
    by_ion = {}
    for _, peak, code in sorted(ranked):
        by_ion.setdefault(code, peak)
    return by_ion


def abundance(table, common, weights):
    """Conditional abundance, matched ion mass and learned mass-window contribution."""
    ids = np.array(sorted(set(common.values())), dtype=np.int64)
    if not len(ids):
        return np.nan, np.nan, np.nan
    mass = np.zeros(len(weights))
    density = np.zeros(len(weights))
    for code, peak in common.items():
        item = table.get((peak, code))
        if item is None:
            raise ValueError("matched ion disappeared in changed acquisition")
        mass[peak] += item.mass
        density[peak] += item.density
    total = mass.sum()
    w = weights[ids]
    if total <= 0 or w.sum() <= 0:
        return np.nan, np.nan, np.nan
    w = w / w.sum()
    logp = np.log(mass[ids].clip(min=1e-30))
    kernel = float(w @ (np.log(density[ids].clip(min=1e-30)) - logp)) if (density[ids] > 0).all() else np.nan
    return float(w @ logp - np.log(total)), np.log(total), kernel


def swap_weights(common, other, w, w_other, mz, mz_other):
    """Permute only unique common ion intensities, preserving their target weight."""
    counts = defaultdict(int)
    others = defaultdict(int)
    for peak in common.values():
        counts[peak] += 1
    for peak in other.values():
        others[peak] += 1
    coordinates = [(peak, other[code]) for code, peak in common.items()
                   if code in other and counts[peak] == others[other[code]] == 1
                   and abs(mz[peak] - mz_other[other[code]]) <= max(.001, mz[peak] * 5e-6)]
    if len(coordinates) < 2:
        return None
    a, b = np.asarray(sorted(coordinates)).T
    if w[a].sum() <= 0 or w_other[b].sum() <= 0:
        return None
    swapped = w.copy()
    swapped[a] = w_other[b] * (w[a].sum() / w_other[b].sum())
    if np.allclose(swapped[a], w[a], rtol=1e-6, atol=1e-9):
        return None
    selected = set(a)
    restricted = {code: peak for code, peak in common.items() if peak in selected}
    return swapped, restricted, float(w[a].sum())


def _margins(result, label, tables, common, weights):
    for scorer in READERS:
        t, r = [abundance(tables[(scorer, role)], common, weights) for role in ROLES]
        for name, a, b in zip(CHANNELS[1:], t, r, strict=True):
            result[f"{scorer}_{label}_{name}"] = a - b


def scan_checks(peaks, edges):
    """Each output row is one physical acquisition. Multiple scans share one bag."""
    required = {*EDGE_ID, "peak", "ion", "dmz_da", "log_share"}
    if not required <= set(edges.columns):
        raise ValueError(f"missing edge fields {required - set(edges.columns)}")
    if "log_kernel" not in edges:
        edges = edges.with_columns(pl.lit(None, dtype=pl.Float64).alias("log_kernel"))
    edge_groups = {}
    for key, group in edges.partition_by(EDGE_ID, as_dict=True).items():
        physical = group.filter("physical_ion") if "physical_ion" in group else group
        items = physical.select("peak", "ion", "dmz_da", "log_share", "log_kernel").iter_rows()
        edge_groups[key] = (ion_table(items), group.height)
    acquisitions = defaultdict(list)
    for key, g in peaks.partition_by(PEAK_ID, as_dict=True).items():
        g = g.sort("peak")
        if not np.array_equal(g["peak"].to_numpy(), np.arange(len(g))):
            raise ValueError(f"physical peak tape has gaps or duplicate rows at {key}")
        mz, weight = (g[name].to_numpy().astype(float) for name in ("mz", "w"))
        if not np.isfinite(weight).all() or (weight < 0).any() or not np.isclose(weight.sum(), 1, atol=2e-5):
            raise ValueError(f"invalid observed weights at {key}")
        right = {}
        row = dict(zip(PEAK_ID, key, strict=True))
        metadata = g.row(0, named=True)
        row["adduct"] = metadata["adduct"]
        for scorer in READERS:
            counts = []
            occupied = []
            for role in ROLES:
                table, edge_count = edge_groups.pop((*key, scorer, role, "right"), ({}, 0))
                right[(scorer, role)] = table
                valid = {p for p, _ in table}
                counts.append(edge_count)
                occupied.append(valid)
                row[f"{scorer}_edges_{role}"] = edge_count
            row[f"{scorer}_equal_edges"] = counts[0] == counts[1]
            row[f"{scorer}_equal_occupied"] = occupied[0] == occupied[1]
            row[f"{scorer}_equal_ions"] = right[(scorer, "truth")].keys() == right[(scorer, "rival")].keys()
            row[f"{scorer}_support"] = float(weight[list(occupied[0])].sum() - weight[list(occupied[1])].sum())
        common = shared_ions(right, mz)
        row["common_ions"] = len(common)
        row["common_peaks"] = len(set(common.values()))
        row["common_weight"] = float(weight[list(set(common.values()))].sum())
        _margins(row, "right", right, common, weight)
        ce_groups = {
            (scorer, role): edge_groups.pop((*key, scorer, role, "ce_swap"), (None, 0))[0]
            for scorer in READERS for role in ROLES
        }
        row["ce_swap"] = any(table is not None for table in ce_groups.values())
        if row["ce_swap"]:
            # A zero-edge trace side has no rows in either arm.
            ce_groups = {k: ({} if table is None else table) for k, table in ce_groups.items()}
            for k, table in ce_groups.items():
                if table.keys() != right[k].keys():
                    raise ValueError(f"CE swap changed physical ion support at {(*key, *k)}")
            _margins(row, "ce_swap", ce_groups, common, weight)
        acquisitions[key[:2]].append((row, metadata, right, common, mz, weight))
    if edge_groups:
        raise ValueError("orphaned edges outside the physical peak tape")

    rows = []
    for scans in acquisitions.values():
        for target, meta, right, common, mz, w in scans:
            options = []
            condition = tuple(meta.get(k) for k in ("adduct", "domain", "charge", "lib"))
            for other, other_meta, _, shared, other_mz, other_w in scans:
                if other["scan"] == target["scan"] or condition != tuple(
                    other_meta.get(k) for k in ("adduct", "domain", "charge", "lib")
                ):
                    continue
                z = swap_weights(common, shared, w, other_w, mz, other_mz)
                if z is not None:
                    options.append((len(z[1]), z[2], -other["scan"], z))
            target["intensity_swap"] = bool(options)
            if options:
                _, moved, neg_scan, (swapped, keys, _) = max(options, key=lambda item: item[:3])
                target["intensity_swap_source"] = -neg_scan
                target["intensity_swap_weight"] = moved
                _margins(target, "intensity_control", right, keys, w)
                _margins(target, "intensity_swap", right, keys, swapped)
            rows.append(target)
    return pl.DataFrame(rows, infer_schema_length=None)


def _auc(x):
    if not len(x):
        return None
    return float(np.mean((x > 1e-12) + .5 * (np.abs(x) <= 1e-12)))


def interval(values, families, reps=2000):
    """Query-family clustered bootstrap with the full held group sampled intact."""
    values = np.asarray(values)
    if not len(values):
        return None
    unique, g = np.unique(families, return_inverse=True)
    denom, num = np.bincount(g), np.bincount(g, weights=values)
    pick = np.random.default_rng(20261126).integers(len(unique), size=(reps, len(unique)))
    means = num[pick].sum(axis=1) / denom[pick].sum(axis=1)
    return np.quantile(means, [.025, .975]).tolist()


def win_credit(values):
    return (values > 1e-12) + .5 * (np.abs(values) <= 1e-12)


def paired_win_delta(rows, left, right):
    if not {left, right} <= set(rows.columns):
        return None
    take = rows.filter(pl.col(left).is_finite(), pl.col(right).is_finite())
    diff = win_credit(take[left].to_numpy()) - win_credit(take[right].to_numpy())
    return dict(n=len(diff), mean=float(diff.mean()) if len(diff) else None,
                ci=interval(diff, take["family_component"].to_numpy()))


def describe(rows, column):
    if column not in rows:
        return None
    take = rows.filter(pl.col(column).is_finite())
    values = take[column].to_numpy()
    wins = win_credit(values)
    return dict(n=len(values), win=_auc(values), ci=interval(wins, take["family_component"].to_numpy()),
                mean=float(values.mean()) if len(values) else None)


def probe_scores(bags):
    """Use only audit-qualified W1 fit pairs, and embargo both endpoint keys."""
    if "fwd_pair_clean" not in bags or "fold" not in bags:
        return {}
    features = {"occupied": ("fwd_support", "omni_support"),
                "intensity": ("fwd_right_shape", "omni_right_shape"),
                "both": ("fwd_support", "omni_support", "fwd_right_shape", "omni_right_shape")}
    result = {}
    read_cols = features["both"]
    if not set(read_cols) <= set(bags.columns):
        return {}
    data = bags.filter(pl.all_horizontal([pl.col(c).is_finite() for c in read_cols]))
    # The arms use the same bags, including the occupied-only comparator.
    for name, cols in features.items():
        fit = data.filter((pl.col("panel") == "w1") & pl.col("fwd_pair_clean").fill_null(False))
        scopes = [(f"w1-fold{fold}", fit.filter(pl.col("fold") == fold), fit.filter(pl.col("fold") != fold))
                  for fold in fit["fold"].drop_nulls().unique().sort().to_list()]
        transfer_fit = fit.filter(pl.col("transfer_key_disjoint").fill_null(False)) if "transfer_key_disjoint" in fit else fit
        scopes.extend((p, data.filter(pl.col("panel") == p), transfer_fit) for p in ("np500-k128", "h1-k128"))
        scores = defaultdict(list)
        for split, test, train in scopes:
            keys = set(test["truth_key"].to_list()) | set(test["rival_key"].to_list())
            train = train.filter(~pl.col("truth_key").is_in(keys), ~pl.col("rival_key").is_in(keys),
                                 ~pl.col("family_component").is_in(test["family_component"].to_list()))
            if len(train) < 20 or not len(test):
                continue
            x = train.select(cols).to_numpy()
            scale = np.maximum(x.std(axis=0), 1e-6)
            mirror = np.concatenate((x, -x)) / scale
            model = LogisticRegression(fit_intercept=False, max_iter=1000).fit(
                mirror, np.r_[np.ones(len(x)), np.zeros(len(x))]
            )
            margin = model.decision_function(test.select(cols).to_numpy() / scale)
            panel = "w1_oof" if split.startswith("w1-fold") else split
            scores[panel].append(test.select("family_component").with_columns(pl.Series("margin", margin)))
        result[name] = {k: describe(pl.concat(v), "margin") for k, v in scores.items()}
    return result


def report(bags, scans):
    results = {}
    for panel, p in bags.partition_by("panel", as_dict=True).items():
        strata = {"all": p, "occupied_equal": p.filter(pl.col("fwd_equal_occupied") & pl.col("omni_equal_occupied")),
                  "distinct_ion_equal": p.filter(pl.col("fwd_equal_ions") & pl.col("omni_equal_ions")),
                  "native_equal_edges": p.filter("omni_equal_edges")}
        if "fwd_pair_clean" in p:
            strata["audit_clean"] = p.filter(pl.col("fwd_pair_clean").fill_null(False))
        if {"truth_frag_status", "rival_frag_status"} <= set(p.columns):
            strata["fallback"] = p.filter((pl.col("truth_frag_status") == 1) | (pl.col("rival_frag_status") == 1))
        label = "physics_case" if panel[0] == "w1" and "physics_case" in p else "case"
        if label in p:
            for (name,), block in p.partition_by(label, as_dict=True).items():
                strata[str(name)] = block
                strata[f"{name}/equal_edges"] = block.filter("omni_equal_edges")
                strata[f"{name}/equal_occupied"] = block.filter("fwd_equal_occupied", "omni_equal_occupied")
                if panel[0] == "w1" and name == "lgbm_only":
                    clean = block.filter(pl.col("fwd_pair_clean").fill_null(False))
                    strata["lgbm_only/audit_clean"] = clean
                    strata["lgbm_only/audit_clean/equal_occupied"] = clean.filter(
                        "fwd_equal_occupied", "omni_equal_occupied",
                    )
        if "mass" in p:
            strata["heavy"] = p.filter(pl.col("mass") >= 550)
        if "adducts" in p:
            for ion in ("[M+Na]+", "[M+Cl]-"):
                strata[ion] = p.filter(pl.col("adducts").list.contains(ion))
        results[panel[0]] = {}
        for scope, cohort in strata.items():
            reads = {f"{r}_{c}": describe(cohort, f"{r}_{c}")
                     for r in READERS for c in ("support", "right_shape", "right_budget", "right_kernel",
                                                "native_ll", "ce_ll_drop", "ce_shape_drop", "intensity_shape_drop")}
            results[panel[0]][scope] = {
                "n": cohort.height,
                "common_peak_weight": cohort["common_weight"].mean(),
                "scans_with_ce_swaps": int(cohort["ce_swap"].sum()),
                "scans_with_intensity_swaps": int(cohort["intensity_swap"].sum()),
                "reads": reads,
                "fwd_minus_omni": {
                    c: paired_win_delta(cohort, f"fwd_{c}", f"omni_{c}")
                    for c in ("native_ll", "right_shape", "right_budget", "right_kernel")
                },
            }
    return {"scans": scans.height, "panels": results, "probe": probe_scores(bags)}


def read_panel(path, panel, manifest, pairs):
    """Recover one copy of the shared observed tape from the four native reads."""
    files = {name: path / f"{panel}-{name}.parquet" for name in ("peaks", "scans", "edges")}
    for f in files.values():
        if receipt.file_digest(f) != manifest["outputs"][f.name]:
            raise ValueError(f"native evidence digest mismatch at {f}")
    scans = pl.read_parquet(files["scans"])
    peaks = pl.read_parquet(files["peaks"])
    right = pl.col("arm") == "right"
    canonical = right & (pl.col("scorer") == "fwd") & (pl.col("role") == "truth")
    obs = scans.filter(canonical).select(*PEAK_ID, "adduct", "domain", "charge", "lib", "precursor_mz", "peak_count")
    expected = pairs.filter(pl.col("panel") == panel).select(
        "panel", "bag_id", pl.col("spectra").alias("scan"),
    ).explode("scan", empty_as_null=False)
    if obs.select(*PEAK_ID).n_unique() != obs.height or expected.join(obs, on=PEAK_ID, how="anti").height or obs.height != expected.height:
        raise ValueError(f"{panel} scan rows differ from signed roster")
    physical = peaks.filter(right).group_by(*PEAK_ID, "peak").agg(
        pl.len().alias("copies"), pl.col("mz").n_unique().alias("mz"), pl.col("weight").n_unique().alias("weight")
    )
    if physical.filter((pl.col("copies") != 4) | (pl.col("mz") != 1) | (pl.col("weight") != 1)).height:
        raise ValueError(f"{panel} readers disagree on the observed peak tape")
    observed = peaks.filter(canonical).rename({"weight": "w"}).join(obs, on=PEAK_ID, validate="m:1")
    n_peaks = observed.group_by(*PEAK_ID).len()
    if obs.join(n_peaks, on=PEAK_ID, how="left", validate="1:1").filter(
        pl.col("len").fill_null(0) != pl.col("peak_count")
    ).height:
        raise ValueError(f"{panel} did not retain all signed physical peaks")
    owner = obs["bag_id"].unique().sort().to_numpy()
    blocks = []
    for start in range(0, len(owner), 64):
        ids = owner[start:start + 64]
        keep = pl.col("bag_id").is_between(int(ids[0]), int(ids[-1]))
        batch = pl.scan_parquet(files["edges"]).filter(keep).collect()
        blocks.append(scan_checks(observed.filter(keep), batch))
    scan_contrasts = pl.concat(blocks, how="diagonal_relaxed")
    value = scans.group_by(*PEAK_ID, "scorer", "arm").agg(
        pl.col("spec_ll").filter(pl.col("role") == "truth").first().alias("truth"),
        pl.col("spec_ll").filter(pl.col("role") == "rival").first().alias("rival"),
        pl.len(),
    )
    if value.filter((pl.col("len") != 2) | pl.col("truth").is_null() | pl.col("rival").is_null()).height:
        raise ValueError(f"{panel} has a missing or duplicate native scan likelihood")
    value = value.with_columns(margin=pl.col("truth") - pl.col("rival"))
    for r in READERS:
        subtotal = value.filter(pl.col("scorer") == r)
        scan_contrasts = scan_contrasts.join(
            subtotal.filter(right).select(*PEAK_ID, pl.col("margin").alias(f"{r}_native_ll")),
            on=PEAK_ID, validate="1:1",
        ).join(
            subtotal.filter(~right).select(*PEAK_ID, pl.col("margin").alias(f"{r}_ce_ll")),
            on=PEAK_ID, how="left", validate="1:1",
        ).with_columns((pl.col(f"{r}_native_ll") - pl.col(f"{r}_ce_ll")).alias(f"{r}_ce_ll_drop"))
    if scan_contrasts.height != obs.height:
        raise ValueError(f"{panel} native likelihood did not retain every physical scan")
    active = pl.col("fwd_ce_ll").is_not_null()
    if scan_contrasts.filter((active != pl.col("omni_ce_ll").is_not_null()) | (pl.col("ce_swap") & ~active)).height:
        raise ValueError(f"{panel} did not share a complete CE intervention across readers")
    if scan_contrasts.select(active.sum()).item() != manifest["ce_swap_acquisitions"][panel]:
        raise ValueError(f"{panel} CE scan set differs from the native receipt")
    # Zero-edge CE arms still return a native null likelihood.
    return scan_contrasts.with_columns(active.alias("ce_swap"))


def bag_contrasts(scans, pairs):
    # A swap difference exists only for a scan actually eligible for both arms.
    agg = [
        *(pl.col(c).all() for c in scans.columns if "_equal_" in c),
        pl.col("ce_swap").sum(), pl.col("intensity_swap").sum(), pl.col("common_weight").mean(),
        *(pl.col(c).filter(pl.col(c).is_finite()).mean() for c, t in scans.schema.items()
          if c.startswith(READERS) and t in (pl.Float32, pl.Float64) and "_edges_" not in c),
    ]
    bags = scans.group_by("panel", "bag_id").agg(agg).join(pairs, on=["panel", "bag_id"], validate="m:1")
    if bags.height != scans.select("panel", "bag_id").n_unique():
        raise ValueError("unbound physical bags")
    return bags


def h1_adduct_scopes(scans, pairs):
    h1 = scans.filter(pl.col("panel") == "h1-k128")
    result = {}
    for name in ("[M+Na]+", "[M+Cl]-"):
        block = h1.filter(pl.col("adduct") == name)
        if block.is_empty():
            continue
        cohort = bag_contrasts(block, pairs)
        result[name] = {
            "scans": block.height,
            "bags": cohort.height,
            "common_peak_weight": cohort["common_weight"].mean(),
            "reads": {f"{r}_{c}": describe(cohort, f"{r}_{c}") for r in READERS for c in (
                "native_ll", "support", "right_shape", "right_budget",
            )},
        }
    return result


def run(roster, inputs, out):
    pairs = pl.read_parquet(roster)
    with usage.Scope() as scope:
        all_scans = []
        manifests = []
        for path in inputs:
            manifest = json.loads((path / "manifest.json").read_text())
            if receipt.file_digest(roster)["sha256"] != manifest["pairs"]["sha256"]:
                raise ValueError("native evidence came from another pair roster")
            for panel in manifest["panels"]:
                scans = read_panel(path, panel, manifest, pairs).with_columns(
                    pl.col("adduct").replace_strict(dict(enumerate(manifest["adducts"])), return_dtype=pl.String)
                )
                all_scans.append(scans)
            manifests.append(receipt.file_digest(path / "manifest.json"))
        scans = pl.concat(all_scans, how="diagonal_relaxed")
        if scans.select(PEAK_ID).n_unique() != len(scans):
            raise ValueError("overlapping peak packs")
        for r in READERS:
            columns = set(scans.columns)
            for tag, a, b in (("ce", "right", "ce_swap"), ("intensity", "intensity_control", "intensity_swap")):
                x, y = f"{r}_{a}_shape", f"{r}_{b}_shape"
                expr = pl.col(x) - pl.col(y) if {x, y} <= columns else pl.lit(None, dtype=pl.Float64)
                scans = scans.with_columns(expr.alias(f"{r}_{tag}_shape_drop"))
        bags = bag_contrasts(scans, pairs)
        out.mkdir(parents=True, exist_ok=True)
        scans.write_parquet(out / "scan_contrasts.parquet")
        bags.write_parquet(out / "pair_contrasts.parquet")
        result = report(bags, scans)
        result["h1_adduct_scans"] = h1_adduct_scopes(scans, pairs)
        result["usage"] = scope.report()
        result["bindings"] = {
            "pair_roster": receipt.file_digest(roster),
            "manifests": manifests,
        }
        receipt.write(out / "probe.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    run(a.pairs, a.evidence, a.out)


if __name__ == "__main__":
    main()
