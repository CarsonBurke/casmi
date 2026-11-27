"""Replay the two archived likelihood gates on exact observed peak coordinates."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from scripts.shared_yield.diagnose import MATCH_ABS, MATCH_PPM, linear_product, mixture

FRAG = Path("tmp/frag_physics_20261126")
YIELD = Path("tmp/codex_shared_yield_20261126")
PANELS = {
    "w1": ("w1", "w1"),
    "np500-k128": ("np500", "np500-table"),
    "h1-k128": ("h1", "h1-k128"),
}
PAIR = ("panel", "bag_id", "qid", "truth_ik14", "truth_row", "rival_ik14", "rival_row")
SCAN = ("bag_id", "qid", "scan")
SIDE = (*SCAN, "role")
PEAK = (*SIDE, "peak")
ROW = "_intensity_row"


def checked(path, expected, inputs=None):
    if inputs is not None:
        return inputs.bind(path, expected)
    if receipt.file_digest(path) != expected:
        raise ValueError(f"archived intensity input changed: {path}")
    return path


def read_json(path, inputs=None):
    bound = path if inputs is None else inputs.bind(path)
    return json.loads(bound.read_text())


def fold_peaks(frame, peak, side, fields):
    """Stack one contiguous NumPy view for each unique acquisition and role."""
    frame = frame.sort(*side, peak)
    identities = frame.select(side)
    switch = identities.select(pl.any_horizontal(pl.col(k).ne_missing(pl.col(k).shift(1)) for k in side)).to_series()
    offsets = np.flatnonzero(switch)
    arrays = frame.select(peak, *fields).to_numpy().astype(np.float64, copy=False).T
    return {
        key: arrays[:, begin:end]
        for key, begin, end in zip(identities[offsets].iter_rows(), offsets, np.r_[offsets[1:], len(frame)], strict=True)
    }


def v2_tape(source, panel, roster_digest, bags, inputs):
    root = source / f"native-{PANELS[panel][0]}"
    stamp = read_json(root / "manifest.json", inputs)
    if {key: stamp["pairs"][key] for key in roster_digest} != roster_digest:
        raise ValueError(f"{panel}: legacy peak evidence came from a different pair roster")
    paths = {}
    for field in ("peaks", "scans", "edges"):
        name = f"{panel}-{field}.parquet"
        paths[field] = checked(root / name, stamp["outputs"][name], inputs)
    retired = (pl.col("scorer") == "fwd") & (pl.col("arm") == "right")
    bags = list(bags)

    def opened(name, names):
        return pl.scan_parquet(paths[name]).filter(retired & pl.col("bag_id").is_in(bags)).select(names)

    terms = opened("edges", (*PEAK, "log_share", "log_kernel", "dmz_da"))
    log_weight = pl.col("log_share").cast(pl.Float64) + pl.col("log_kernel")
    sparse = (terms.with_columns(_density=log_weight).filter(pl.col("_density").is_finite())
              .group_by(PEAK).agg(
                  signal=pl.col("_density").max()
                  + (pl.col("_density") - pl.col("_density").max()).exp().sum().log(),
                  closest=pl.col("dmz_da").abs().min().cast(pl.Float64),
              ))
    peaks = (opened("peaks", (*PEAK, "mz", "weight", "gate"))
             .join(sparse, on=PEAK, how="left", validate="1:1")
             .with_columns(pl.col("signal").fill_null(-np.inf), pl.col("closest").fill_null(np.inf))
             .collect())
    meta = opened("scans", (*SIDE, "drawing_row", "precursor_mz", "spec_ll")).collect()
    if meta.select(SIDE).n_unique() != meta.height:
        raise ValueError(f"{panel}: legacy per-scan evidence is not unique")
    return (fold_peaks(peaks, "peak", SIDE, ("mz", "weight", "signal", "gate", "closest")),
            {tuple(row[:len(SIDE)]): row[len(SIDE):] for row in meta.iter_rows()})


def v31_tape(data, panel, pair_subset, inputs):
    path = data / YIELD
    stage = read_json(path / "stage" / "receipt.json", inputs)
    replay = read_json(path / "replay" / "replay.json", inputs)
    if stage["checkpoint"] != replay["checkpoint"]:
        raise ValueError("input is not the pre-treatment observation-gate replay")
    panel_stage = PANELS[panel][1]
    record = replay["panels"][panel_stage]
    if record["stage"] != stage["plans"][panel_stage]["stage"]:
        raise ValueError(f"{panel}: native peak tape differs from signed fixed stage")
    archived_pairs = pl.read_parquet(checked(path / "stage" / "pairs.parquet", stage["pairs"], inputs))
    keys = [key for key in PAIR if key != "panel"]
    loc = (archived_pairs.filter(pl.col("panel") == panel_stage).select(*keys, "spectra")
           .join(pair_subset.select(*keys, "spectra"), on=keys, validate="m:1"))
    loc = loc.filter(pl.col("spectra").list.sort() == pl.col("spectra_right").list.sort()).select(keys).unique()
    if not loc.height:
        return set(), {}, {}
    ids = list(loc["bag_id"].unique())
    paths = {}
    for name in ("peaks", "scans"):
        row = record["outputs"][name]
        paths[name] = checked(path / "replay" / row["file"], row["digest"], inputs)
    side = (*SCAN, "row", "ik14")
    peaks = (pl.scan_parquet(paths["peaks"]).filter(pl.col("bag_id").is_in(ids))
             .select(*side, "peak_ordinal", "mz", "weight_sqrt", "log_signal", "noise_logit", "tight_log_signal")
             .collect())
    meta = (pl.scan_parquet(paths["scans"]).filter(pl.col("bag_id").is_in(ids))
            .select(*side, "precursor_mz", "log_range", "native_ll").collect())
    if meta.select(side).n_unique() != meta.height:
        raise ValueError(f"{panel}: replay per-scan evidence is not unique")
    return (set(loc.iter_rows()), fold_peaks(peaks, "peak_ordinal", side,
                                            ("mz", "weight_sqrt", "log_signal", "noise_logit", "tight_log_signal")),
            {tuple(row[:len(side)]): row[len(side):] for row in meta.iter_rows()})


def conditional(mz, weights, a, b, mask):
    kl = linear_product(mz, weights**2, a, b, mask & np.isfinite(a) & np.isfinite(b))
    return None if kl is None else float(kl[1] - kl[0])


def partition(mz, w, a, b, marginal, product, prefix):
    supported_a, supported_b = np.isfinite(a), np.isfinite(b)
    shared = product & supported_a & supported_b
    exclusive = product & (supported_a != supported_b)
    absent = product & ~supported_a & ~supported_b
    tic = max((w[product]**2).sum(), 1e-30)
    return {
        f"{prefix}_shared_tic": float((w[shared]**2).sum() / tic),
        f"{prefix}_exclusive_tic": float((w[exclusive]**2).sum() / tic),
        f"{prefix}_unmatched_tic": float((w[absent]**2).sum() / tic),
        f"{prefix}_shared_margin": float(w[shared] @ marginal[shared]),
        f"{prefix}_exclusive_margin": float(w[exclusive] @ marginal[exclusive]),
        f"{prefix}_unmatched_margin": float(w[absent] @ marginal[absent]),
        f"{prefix}_nonproduct_margin": float(w[~product] @ marginal[~product]),
        f"{prefix}_conditional_margin": conditional(mz, w, a, b, shared),
    }


def logit_mean(g, h):
    # Average the probabilities, not the logits. This gives both sides
    # the same gate without substituting a magnitude from another model.
    return np.logaddexp(-np.logaddexp(0, -g), -np.logaddexp(0, -h)) - np.logaddexp(
        -np.logaddexp(0, g), -np.logaddexp(0, h),
    )


def measured(w, product):
    if not product.any():
        return dict.fromkeys(("peak_dynamic_log10", "peak_floor_log10", "peak_top3_product_tic"))
    intensity = w[product]**2
    log10 = np.log10(intensity)
    return {
        "peak_dynamic_log10": float(log10.max() - np.quantile(log10, .1)),
        "peak_floor_log10": float(log10.min() - log10.max()),
        "peak_top3_product_tic": float(np.sort(intensity)[-3:].sum() / intensity.sum()),
    }


def fixed_gates(prefix, w, a, b, log_range):
    return {
        f"{prefix}_gate{percent}_margin": float(w @ (mixture(a, gate, log_range) - mixture(b, gate, log_range)))
        for percent, gate in ((25, -np.log(3)), (80, np.log(4)))
    }


def v2_scan(left, right, lm, rm, expected_rows):
    if not (np.array_equal(left[:3], right[:3]) and (lm[0], rm[0]) == expected_rows and lm[1] == rm[1]):
        raise ValueError("legacy measured peaks/acquisition differ across exact drawing roles")
    _, mz, w, sa, ga, close_a = left
    sb, gb, close_b = right[3:]
    prec = lm[1]
    log_range = np.log(prec + 2)
    ma, mb = mixture(sa, ga, log_range), mixture(sb, gb, log_range)
    error = float(max(abs(w @ ma - lm[2]), abs(w @ mb - rm[2])))
    if error > 3e-4:
        raise ValueError(f"legacy native likelihood replay drift {error:g}")
    product = (mz > 1) & (mz < prec - max(MATCH_ABS, prec * MATCH_PPM * 1e-6)) & (w > 0)
    margin = ma - mb
    shared_gate = logit_mean(ga, gb)
    tight_width = np.maximum(.001, mz * 5e-6)
    result = {
        "fwd_v2_replayed_margin": float(w @ margin),
        "fwd_v2_replay_max_error": error,
        "fwd_v2_symgate_margin": float(w @ (mixture(sa, shared_gate, log_range) - mixture(sb, shared_gate, log_range))),
        "fwd_v2_gate_prob_margin": float(w @ (np.exp(-np.logaddexp(0, -ga)) - np.exp(-np.logaddexp(0, -gb)))),
        "fwd_v2_tight_mask_conditional_margin": conditional(
            mz, w, sa, sb, product & (close_a <= tight_width) & (close_b <= tight_width),
        ),
    }
    result.update(fixed_gates("fwd_v2", w, sa, sb, log_range))
    result.update(measured(w, product))
    result.update(partition(mz, w, sa, sb, margin, product, "fwd_v2"))
    return result, product, margin, sa, sb, ga, gb, log_range


def cross_scan(left, right, lm, rm, old, old_rival, decoded):
    _, product, legacy_margin, sa, sb, ga, gb, old_range = decoded
    if lm[:2] != rm[:2] or not np.array_equal(left[:3], right[:3]) or not np.array_equal(left[:2], old[:2]):
        return {}
    _, mz, w, a, gt, ta = left
    b, gr, tb = right[3:]
    if not (np.allclose(w, old[2], atol=1e-7, rtol=1e-6) and abs(lm[1] - old_range) < 1e-6):
        return {}
    if not np.allclose(gt, gr, atol=1e-5, rtol=1e-6):
        raise ValueError("v3.1 observation-only gate changed with the candidate")
    log_range = lm[1]
    ma, mb = mixture(a, gt, log_range), mixture(b, gr, log_range)
    error = float(max(abs(w @ ma - lm[2]), abs(w @ mb - rm[2])))
    if error > 3e-4:
        raise ValueError(f"v3.1 native likelihood replay drift {error:g}")
    common = product & np.isfinite(a) & np.isfinite(b) & np.isfinite(sa) & np.isfinite(sb)
    tight_width = np.maximum(.001, mz * 5e-6)
    common_tight = product & np.isfinite(ta) & np.isfinite(tb) & (old[5] <= tight_width) & (old_rival[5] <= tight_width)
    new_margin = ma - mb
    result = {
        "v31_replayed_margin": float(w @ new_margin),
        "v31_replay_max_error": error,
        "fwd_v2_v31gate_margin": float(old[2] @ (mixture(sa, gt, old_range) - mixture(sb, gr, old_range))),
        "v31_fwd_v2gate_margin": float(w @ (mixture(a, ga, log_range) - mixture(b, gb, log_range))),
        "fwd_v2_common4_margin": float(old[2][common] @ legacy_margin[common]),
        "v31_common4_margin": float(w[common] @ new_margin[common]),
        "peak_common4_tic": float((w[common]**2).sum() / max((w[product]**2).sum(), 1e-30)),
        "fwd_v2_common4_conditional_margin": conditional(mz, w, sa, sb, common),
        "v31_common4_conditional_margin": conditional(mz, w, a, b, common),
        "v31_common4_tight_conditional_margin": conditional(mz, w, ta, tb, common_tight),
        "v31_gate_mean": float(w @ np.exp(-np.logaddexp(0, -gt))),
    }
    result.update(fixed_gates("v31", w, a, b, log_range))
    result.update(partition(mz, w, a, b, new_margin, product, "v31"))
    return result


def add(frame, data, *, inputs=None):
    """Append measured range and exact archived peak, density and gate contrasts."""
    source = data / FRAG
    manifest = read_json(source / "roster.json", inputs)
    roster = pl.read_parquet(checked(source / "pairs.parquet", manifest["pairs"], inputs)).select(*PAIR, "spectra")
    requested = frame.with_row_index(ROW)
    bound = requested.select(ROW, *PAIR, "spectra").join(roster, on=PAIR, validate="1:1")
    if bound.height != requested.height or not bound.select(
        (pl.col("spectra").list.sort() == pl.col("spectra_right").list.sort()).all(),
    ).item():
        raise ValueError("intensity audit pair identities or acquired scans differ from the archived roster")
    rows = []
    for (panel,), line in bound.partition_by("panel", as_dict=True).items():
        old, om = v2_tape(source, panel, manifest["pairs"], line["bag_id"], inputs)
        loc, new, nm = v31_tape(data, panel, line, inputs)
        ext = [key for key in PAIR if key != "panel"]
        for pair in line.iter_rows(named=True):
            cross = tuple(pair[key] for key in ext) in loc
            for scan in pair["spectra"]:
                prefix = (pair["bag_id"], pair["qid"], scan)
                left, right = (*prefix, "truth"), (*prefix, "rival")
                previous = v2_scan(old[left], old[right], om[left], om[right], (pair["truth_row"], pair["rival_row"]))
                stats = {"v31_replayed_margin": None, **previous[0]}
                if cross:
                    left, right = [(*prefix, pair[f"{role}_row"], pair[f"{role}_ik14"]) for role in ("truth", "rival")]
                    stats.update(cross_scan(new[left], new[right], nm[left], nm[right],
                                            old[(*prefix, "truth")], old[(*prefix, "rival")], previous))
                rows.append({ROW: pair[ROW], "scan": scan, **stats})
    values = pl.DataFrame(rows, infer_schema_length=None, schema_overrides={"v31_replayed_margin": pl.Float64})
    cols = [name for name in values.columns if name not in (ROW, "scan", "v31_replayed_margin")]
    agg = [
        pl.len().alias("peak_v2_scans"),
        pl.col("v31_replayed_margin").count().alias("peak_cross_scans"),
        pl.col("v31_replayed_margin").mean(),
        *(pl.col(name).max() if name.endswith("_max_error") else pl.col(name).mean() for name in cols),
    ]
    result = values.group_by(ROW).agg(agg).cast({ROW: requested.schema[ROW]})
    return requested.join(result, on=ROW, validate="1:1", maintain_order="left").drop(ROW)
