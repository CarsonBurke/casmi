"""Measure conditional discrimination on fixed common product peaks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import logsumexp

from casmi import receipt, usage
from casmi.e2s.gpumatch import MATCH_ABS, MATCH_PPM
from scripts.iso_unified.evaluate import paired

KEY = ("bag_id", "qid", "row", "ik14", "scan")
PEAK = ("peak_ordinal", "mz", "weight_sqrt", "log_signal", "tight_log_signal", "noise_logit")
MEANS = ("yield_margin", "truth_kl", "rival_kl", "sqrt_yield_margin", "shared_signal_mass_margin",
         "shared_ungated_margin", "shared_gate_delta", "shared_native_margin", "outside_native_margin",
         "exclusive_native_margin", "nonproduct_native_margin", "both_unmatched_product_tic",
         "native_shared_tic", "shared_peaks", "tight_yield_margin")


def mixture(signal, noise, log_range):
    """Log density of the original observation-only gate mixture."""
    return np.logaddexp(signal - np.logaddexp(0., noise), -np.logaddexp(0., -noise) - log_range)


def conditional(left, right, weight):
    q = weight / weight.sum()
    zones = np.array([logsumexp(left), logsumexp(right)])
    target = np.log(q)
    kls = np.array([q @ (target - left + zones[0]), q @ (target - right + zones[1])])
    return kls, float(zones[0] - zones[1])


def linear_product(mz, intensity, a, b, mask):
    """Coalesce duplicate observed coordinates with one predicted bin."""
    _, first = np.unique(mz[mask], return_index=True)
    if len(first) < 2:
        return None
    return conditional(np.maximum.reduceat(a[mask], first), np.maximum.reduceat(b[mask], first),
                       np.add.reduceat(intensity[mask], first))[0]


def diagnose_scan(left, right, left_meta, right_meta):
    # Ordinal, coordinates, weights and gate concern the very same acquisition.
    if (not np.array_equal(left[:3], right[:3])
            or not np.allclose(left[5], right[5], atol=1e-5, rtol=1e-6)):
        raise ValueError("paired candidates disagree on their acquired peaks or observation-only noise gate")
    ll_a, explained_a, log_range, precursor = left_meta
    ll_b, explained_b, other_range, other_precursor = right_meta
    if precursor != other_precursor or log_range != other_range:
        raise ValueError("paired candidates disagree on the acquisition range")
    _, mz, weight, a, tight_a, gate = left
    b, tight_b = right[3:5]
    mix_a, mix_b = mixture(a, gate, log_range), mixture(b, gate, log_range)
    n_a, n_b = weight @ mix_a, weight @ mix_b
    if not np.allclose([n_a, n_b], [ll_a, ll_b], atol=2e-5, rtol=4e-6):
        raise ValueError(f"native likelihood cannot be reconstructed: {n_a}/{ll_a}, {n_b}/{ll_b}")
    product = (mz > 1) & (mz < precursor - max(MATCH_ABS, precursor * MATCH_PPM * 1e-6)) & (weight > 0)
    support_a, support_b = np.isfinite(a), np.isfinite(b)
    shared = product & support_a & support_b
    exclusive = product & (support_a != support_b)
    unmatched = product & ~support_a & ~support_b
    intensity = weight ** 2
    kls = linear_product(mz, intensity, a, b, shared)
    tight = product & np.isfinite(tight_a) & np.isfinite(tight_b)
    tight_kls = linear_product(mz, intensity, tight_a, tight_b, tight)
    shared_mix = weight[shared] @ (mix_a[shared] - mix_b[shared])
    exclusive_mix = weight[exclusive] @ (mix_a[exclusive] - mix_b[exclusive])
    nonproduct_mix = weight[~product] @ (mix_a[~product] - mix_b[~product])
    total_product = max(intensity[product].sum(), 1e-30)
    result = {
        "eligible": kls is not None, "native_margin": ll_a - ll_b, "tight_eligible": tight_kls is not None,
        "explained_margin": explained_a - explained_b, "shared_peaks": int(np.unique(mz[shared]).size),
        "native_shared_tic": float(intensity[shared].sum() / total_product),
        "both_unmatched_product_tic": float(intensity[unmatched].sum() / total_product),
        "exclusive_peaks": int(exclusive.sum()),
        "bright_exclusive": bool(np.any(exclusive & (intensity >= .05 * intensity[product].max(initial=0.)))),
        "shared_native_margin": float(shared_mix), "outside_native_margin": float(ll_a - ll_b - shared_mix),
        "exclusive_native_margin": float(exclusive_mix), "nonproduct_native_margin": float(nonproduct_mix),
        "tight_yield_margin": None if tight_kls is None else float(tight_kls[1] - tight_kls[0]),
    }
    if kls is None:
        return result | dict.fromkeys(("yield_margin", "truth_kl", "rival_kl", "sqrt_yield_margin",
                                      "shared_signal_mass_margin", "shared_ungated_margin", "shared_gate_delta"))
    shape, mass = conditional(a[shared], b[shared], weight[shared])
    scale = float(weight[shared].sum())
    shape_margin, mass_margin = scale * float(shape[1] - shape[0]), scale * mass
    raw_margin = float(weight[shared] @ (a[shared] - b[shared]))
    if not np.isclose(raw_margin, shape_margin + mass_margin, atol=1e-9, rtol=1e-8):
        raise ValueError("shared signal margin failed its additive identity")
    return result | {
        "yield_margin": float(kls[1] - kls[0]), "truth_kl": float(kls[0]), "rival_kl": float(kls[1]),
        "sqrt_yield_margin": shape_margin, "shared_signal_mass_margin": mass_margin,
        "shared_ungated_margin": raw_margin, "shared_gate_delta": float(shared_mix - raw_margin),
    }


def index_peaks(frame):
    keys = frame.select(KEY)
    arrays = frame.select(PEAK).to_numpy().astype(np.float64, copy=False).T
    if not frame.height:
        raise ValueError("empty per-peak tape")
    boundary = keys.select(pl.any_horizontal(pl.col(k).ne_missing(pl.col(k).shift(1)) for k in KEY)).to_series()
    starts = np.flatnonzero(boundary)
    index = dict(zip(keys[starts].iter_rows(), zip(starts, np.r_[starts[1:], len(frame)], strict=True), strict=True))
    if len(index) != len(starts):
        raise ValueError("per-peak tape contains noncontiguous scan rows")
    return index, arrays


def summarize(frame):
    result = {"pairs": frame.height, "eligible_pairs": int(frame["yield_margin"].is_not_null().sum()),
              "tight_eligible_pairs": int(frame["tight_yield_margin"].is_not_null().sum()),
              "scans": int(frame["scan_replay_count"].sum()), "eligible_scans": int(frame["eligible_scans"].sum()),
              "complete_native_wins": score_wins(frame["native_full"].to_numpy()).mean().item() if len(frame) else None}
    tight = frame.filter(pl.col("tight_yield_margin").is_not_null())
    if len(tight):
        result["tight_native_wins"] = float(score_wins(tight["tight_native_eligible"].to_numpy()).mean())
        result["tight_conditional_wins"] = float(score_wins(tight["tight_yield_margin"].to_numpy()).mean())
    archived = frame.filter(pl.col("archived_margin").is_not_null())
    if len(archived):
        old = score_wins(archived["archived_margin"].to_numpy())
        new = score_wins(archived["native_full"].to_numpy())
        result["native_parity"] = {"pairs": len(archived), "gpu_native_wins": float(old.mean()),
                                   "cpu_native_wins": float(new.mean()), "decision_changes": int((old != new).sum())}
    ok = frame.filter(pl.col("yield_margin").is_not_null())
    if not len(ok):
        return result
    native = score_wins(ok["native_eligible"].to_numpy())
    condition = score_wins(ok["yield_margin"].to_numpy())
    delta = condition - native
    families = ok["family_component"].to_numpy()
    result |= {
        "means": {name: ok[name].mean() for name in MEANS},
        "matched_native_wins": float(native.mean()), "conditional_wins": float(condition.mean()),
        "delta": paired(delta, families), "rescues": int((delta > 0).sum()), "losses": int((delta < 0).sum()),
    }
    rescued = ok.filter(pl.Series(delta > 0))
    if len(rescued):
        result["rescues_mean_decomposition"] = {key: rescued[key].mean() for key in (
            "sqrt_yield_margin", "shared_signal_mass_margin", "shared_gate_delta", "outside_native_margin",
        )}
        result["rescues_negative_components"] = {key: int((rescued[key] < -1e-12).sum()) for key in (
            "shared_signal_mass_margin", "shared_gate_delta", "outside_native_margin",
        )}
    return result


def score_wins(values):
    return (values > 1e-12) + .5 * (np.abs(values) <= 1e-12)


def analyze(pairs, scan_results):
    keys = ["pair_id"]
    grouped = scan_results.group_by(keys).agg(
        pl.len().alias("scan_replay_count"), pl.col("eligible").sum().alias("eligible_scans"),
        pl.col("native_margin").mean().alias("native_full"),
        pl.col("native_margin").filter("eligible").mean().alias("native_eligible"),
        pl.col("native_margin").filter("tight_eligible").mean().alias("tight_native_eligible"),
        pl.col("exclusive_peaks").sum().alias("native_exclusive_peaks"),
        pl.col("bright_exclusive").any().alias("native_bright_exclusive"),
        *[pl.col(name).filter("eligible").mean().alias(name) for name in MEANS if name != "tight_yield_margin"],
        pl.col("tight_yield_margin").mean(),
    )
    result = pairs.join(grouped, on=keys, validate="1:1")
    if len(result) != len(pairs) or not result["scan_replay_count"].equals(
        result["spectra"].list.len(), check_dtypes=False, check_names=False,
    ):
        raise ValueError("a frozen pair lost physical acquisitions")
    scopes = {}
    for cohort in result["cohort"].unique().sort():
        for panel in result.filter(pl.col("cohort") == cohort)["panel"].unique().sort():
            frame = result.filter((pl.col("cohort") == cohort) & (pl.col("panel") == panel))
            same = frame.filter("same_formula")
            close = same.filter("close_isomer")
            scopes[f"{cohort}/{panel}"] = {
                "all": summarize(frame), "same_formula": summarize(same),
                "tight_shared_only": summarize(same.filter(pl.col("tight_peak_class") == "shared_only")),
                "close_same_formula": summarize(close),
                "close_tight_shared_only": summarize(close.filter(pl.col("tight_peak_class") == "shared_only")),
                "native_shared_only": summarize(same.filter(pl.col("native_exclusive_peaks") == 0)),
                "native_no_bright_exclusive": summarize(same.filter(~pl.col("native_bright_exclusive"))),
                "both_endpoints_unseen": summarize(same.filter(
                    (pl.col("truth_fit_scans") == 0) & (pl.col("rival_fit_scans") == 0))),
            }
    return result, scopes


def report(stage, replay, out):
    pairs_path = stage / "pairs.parquet"
    admission, tape = stage / "receipt.json", replay / "replay.json"
    staged, scored = (json.loads(path.read_text()) for path in (admission, tape))
    if (staged["pairs"] != receipt.file_digest(pairs_path)
            or scored.get("pair_checkpoint", scored["checkpoint"]) != staged["checkpoint"]
            or ("pair_admission" in scored and scored["pair_admission"] != receipt.file_digest(admission))
            or scored["format"] != "shared-yield-cpu-replay-v1"):
        raise ValueError("CPU replay or pair inventory differs from staged admission")
    pairs = pl.read_parquet(pairs_path)
    collected = []
    archived = []
    parity = {}
    inputs = {str(path): receipt.file_digest(path) for path in (admission, tape, pairs_path, Path(__file__))}
    with usage.Scope() as scope:
        for panel in pairs["panel"].unique().sort():
            files = {key: replay / f"{panel}-{key}.parquet" for key in ("peaks", "scans", "parity")}
            native = scored["panels"][panel]
            if native["stage"] != staged["plans"][panel]["stage"]:
                raise ValueError(f"{panel}: CPU replay stage differs from admission")
            for key, path in files.items():
                actual = receipt.file_digest(path)
                if native["outputs"][key] != {"file": path.name, "digest": actual}:
                    raise ValueError(f"{panel}: per-peak replay output changed")
                inputs[str(path)] = actual
            peaks = pl.read_parquet(files["peaks"]).sort(*KEY, "peak_ordinal")
            positions, arrays = index_peaks(peaks)
            scan = pl.read_parquet(files["scans"])
            meta = dict(zip(scan.select(KEY).iter_rows(), scan.select(
                "native_ll", "mean_explained", "log_range", "precursor_mz",
            ).iter_rows(), strict=True))
            control = pl.read_parquet(files["parity"])
            error = (control["forward_v3_ll"] - control["archived_gpu_ll"]).abs()
            parity[panel] = {"rows": len(control), "mae": error.mean(), "max_abs": error.max(),
                             "p95_abs": error.quantile(.95)}
            archived_ll = dict(zip(control.select(KEY[:-1]).iter_rows(), control["archived_gpu_ll"], strict=True))
            for case in pairs.filter(pl.col("panel") == panel).iter_rows(named=True):
                old = [archived_ll.get((case["bag_id"], case["qid"], case[f"{side}_row"], case[f"{side}_ik14"]))
                       for side in ("truth", "rival")]
                archived.append({"pair_id": case["pair_id"],
                                 "archived_margin": None if None in old else old[0] - old[1]})
                for physical in case["spectra"]:
                    keys = [(case["bag_id"], case["qid"], case[f"{side}_row"], case[f"{side}_ik14"], physical)
                            for side in ("truth", "rival")]
                    left, right = (arrays[:, slice(*positions[key])] for key in keys)
                    result = diagnose_scan(left, right, *(meta[k] for k in keys))
                    collected.append({"pair_id": case["pair_id"], "scan": physical, **result})
        scan_results = pl.DataFrame(collected, infer_schema_length=None)
        summary, strata = analyze(pairs.join(pl.DataFrame(archived, infer_schema_length=None).cast(
            {"pair_id": pairs.schema["pair_id"], "archived_margin": pl.Float64}), on="pair_id", validate="1:1"),
            scan_results)
        out.mkdir(parents=True, exist_ok=False)
        summary.write_parquet(out / "pairs.parquet")
        scan_results.write_parquet(out / "scan_metrics.parquet")
    result = {"strata": strata, "cpu_gpu_native_parity": parity, "inputs": inputs, "usage": scope.report(),
              "outputs": {name: receipt.file_digest(out / name) for name in ("pairs.parquet", "scan_metrics.parquet")}}
    receipt.write(out / "report.json", result)
    print(json.dumps({"parity": parity, "strata": strata}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report(args.stage, args.replay, args.out)


if __name__ == "__main__":
    main()
