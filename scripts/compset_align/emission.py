"""Compare peak contrast on the preselected, signed Forward-v3.1 pair replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.forward.data import MATCH_ABS, MATCH_PPM
from casmi.forward.refit import signed
from scripts.frontier_autopsy.sources import FORWARD, forward_fit
from scripts.iso_unified.evaluate import paired

SHARED = Path("tmp/codex_shared_yield_20261126")
KEY = ("bag_id", "qid", "row", "ik14", "scan")
PEAK = ("peak_ordinal", "mz", "weight_sqrt", "log_signal", "tight_log_signal", "noise_logit")
SCAN = ("native_ll", "log_range", "precursor_mz")
ARMS = ("native", "broad_pointwise", "broad_spread", "broad_bayes_vote",
        "tight_pointwise", "tight_spread", "tight_bayes_vote")


def _density(signal: np.ndarray, gate: np.ndarray, log_range: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the native mixture and the posterior signal responsibility."""
    log_peak_signal = signal - np.logaddexp(0., gate)
    log_noise = -np.logaddexp(0., -gate) - log_range
    mix = np.logaddexp(log_peak_signal, log_noise)
    return mix, np.exp(log_peak_signal - mix)


def matched_margins(
    left: np.ndarray, right: np.ndarray, left_scan: tuple[float, ...], right_scan: tuple[float, ...],
) -> dict[str, float]:
    """Share scan weights and form competition only at identical measured coordinates."""
    if (left.shape != right.shape or not np.array_equal(left[:3], right[:3])
            or not np.allclose(left[5], right[5], atol=1e-5, rtol=1e-6)):
        raise ValueError("paired candidates do not bind identical observed peaks and the observation-only gate")
    left_ll, log_range, precursor = left_scan
    right_ll, other_range, other_precursor = right_scan
    if log_range != other_range or precursor != other_precursor:
        raise ValueError("paired emissions differ in the observed range or precursor")
    ordinal, mz, weight, _, _, gate = left
    if (not np.array_equal(ordinal, np.arange(len(ordinal))) or not np.isfinite(mz).all()
            or not np.isfinite(weight).all() or (weight < 0).any() or not np.isfinite(gate).all()):
        raise ValueError("invalid physical peak tape")

    product = (mz > 1.) & (mz < precursor - max(MATCH_ABS, precursor * MATCH_PPM * 1e-6))
    product_weight = weight * product
    result = {}
    for name, source in (("broad", 3), ("tight", 4)):
        l, lp = _density(left[source], gate, log_range)
        r, rp = _density(right[source], gate, log_range)
        if name == "broad":
            reconstruction = np.array([weight @ l, weight @ r])
            archived = np.array([left_ll, right_ll])
            if not np.allclose(reconstruction, archived, atol=2e-5, rtol=4e-6):
                raise ValueError(f"native CPU likelihood parity failed: {reconstruction}, expected {archived}")
            result["native"] = float(reconstruction[0] - reconstruction[1])
        margin = l - r
        result[f"{name}_pointwise"] = float(product_weight @ margin)
        result[f"{name}_spread"] = float(product_weight @ (margin * np.abs(lp - rp)))
        # Subtracting the same log normalizer cancels in a two-way log margin.
        # Convert to the difference of candidate posterior probabilities first.
        result[f"{name}_bayes_vote"] = float(product_weight @ np.tanh(.5 * margin))
    return result


def _positions(peaks: pl.DataFrame) -> tuple[dict, np.ndarray]:
    peaks = peaks.sort(*KEY, "peak_ordinal")
    boundaries = peaks.select(pl.any_horizontal(pl.col(k).ne_missing(pl.col(k).shift(1)) for k in KEY))
    start = np.flatnonzero(boundaries.to_series())
    names = peaks[start].select(KEY).iter_rows()
    spans = (slice(a, b) for a, b in zip(start, np.r_[start[1:], len(peaks)], strict=True))
    index = dict(zip(names, spans, strict=True))
    if not index:
        raise ValueError("no physical peak replay rows")
    return index, peaks.select(PEAK).to_numpy().astype(np.float64, copy=False).T


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _wins(margin: np.ndarray) -> np.ndarray:
    return np.where(np.abs(margin) <= 1e-12, .5, margin > 0)


def _summary(rows: pl.DataFrame) -> dict:
    family = rows["family_component"].to_numpy()
    base = _wins(rows["archived_margin"].to_numpy())
    result = {"pairs": len(rows), "scans": int(rows["scan_count"].sum()),
              "archived_win_rate": float(base.mean())}
    for name in ARMS:
        margin = rows[name].to_numpy()
        win = _wins(margin)
        comparator = ("native" if name == "native" else f"{name.split('_', 1)[0]}_pointwise")
        delta = win - _wins(rows[comparator].to_numpy())
        result[name] = {
            "wins": float(win.sum()),
            "win_rate": float(win.mean()),
            "versus_archived": paired(win - base, family),
            "versus_matched_pointwise": paired(delta, family),
            "rescues_over_matched_pointwise": int((delta > 0).sum()),
            "losses_under_matched_pointwise": int((delta < 0).sum()),
            "mean_margin": float(margin.mean()),
        }
    return result


def _path(root: Path, metadata: dict, paths: list[Path]) -> Path:
    path = signed(root / metadata["file"], metadata["digest"])
    paths.append(path)
    return path


def _read_panel(
    data: Path, name: str, pairs: pl.DataFrame, admitted: dict, replay: dict,
    source: dict, stage: Path, replay_root: Path, paths: list[Path],
) -> pl.DataFrame:
    files = replay["outputs"]
    stage_receipt = signed(stage / name / "manifest.json", admitted["plans"][name]["stage"])
    if replay["stage"] != admitted["plans"][name]["stage"]:
        raise ValueError("emission replay and pair admission cite different staged tiles")
    source_root = data / FORWARD
    source_metadata = signed(source_root / f"{name}.json", source["panels"][name])
    source_side = _read(source_metadata)
    native_source = signed(source_root / f"{name}.parquet", source_side["output"])
    if replay["source_archive"] != source_side["output"] or replay["peak_sidecar"] != source_side["binding"]["peaks"]:
        raise ValueError("emission replay cites a different physical Forward lane")
    paths.extend((stage_receipt, source_metadata, native_source))

    peaks = pl.read_parquet(_path(replay_root, files["peaks"], paths))
    scan = pl.read_parquet(_path(replay_root, files["scans"], paths))
    proof = pl.read_parquet(_path(replay_root, files["parity"], paths))
    archive = pl.read_parquet(native_source, columns=[*KEY[:-1], "forward_v3_ll", "scan_count"])
    expected = archive.join(proof.select(*KEY[:-1]), on=KEY[:-1], how="semi")
    archived = proof.select(*KEY[:-1], "scan_count", forward_v3_ll="archived_gpu_ll")
    if (not expected.select(archived.columns).sort(*KEY[:-1]).equals(archived.sort(*KEY[:-1]))
            or len(peaks) != replay["counts"]["peaks"] or len(scan) != replay["counts"]["instances"]):
        raise ValueError("replayed candidate identities, scans or sealed native margins changed")
    positions, columns = _positions(peaks)
    metadata = dict(zip(scan.select(KEY).iter_rows(), scan.select(SCAN).iter_rows(), strict=True))
    if len(positions) != len(scan) or len(metadata) != len(scan) or positions.keys() != metadata.keys():
        raise ValueError("emission peak sets and physical scan rows differ")
    archived_scores = dict(zip(archived.select(KEY[:-1]).iter_rows(), archived["forward_v3_ll"], strict=True))
    rows = []
    for item in pairs.iter_rows(named=True):
        endpoints = [(item["bag_id"], item["qid"], item[f"{role}_row"], item[f"{role}_ik14"])
                     for role in ("truth", "rival")]
        values = []
        for physical in item["spectra"]:
            a, b = (endpoint + (physical,) for endpoint in endpoints)
            values.append(matched_margins(columns[:, positions[a]], columns[:, positions[b]], metadata[a], metadata[b]))
        if not values or len(set(item["spectra"])) != len(values):
            raise ValueError("selected pair has no unique observed scans")
        archive_margin = (archived_scores[endpoints[0]] - archived_scores[endpoints[1]]) / len(values)
        rows.append({"pair_id": item["pair_id"], "scan_count": len(values), "archived_margin": archive_margin,
                     **{arm: sum(v[arm] for v in values) / len(values) for arm in ARMS}})
    return pl.DataFrame(rows).cast({"pair_id": pairs.schema["pair_id"]})


def run_emission(data: Path, out: Path) -> dict:
    source, paths = forward_fit(data)
    root = data / SHARED
    stage, replay = root / "stage", root / "replay"
    admission, tape = stage / "receipt.json", replay / "replay.json"
    admitted, stored = _read(admission), _read(tape)
    binding = source["binding"]
    if (stored["format"] != "shared-yield-cpu-replay-v1" or admitted["format"] != "shared-yield-pair-stage-v1"
            or stored["checkpoint"] != admitted["checkpoint"] or stored["checkpoint"] != binding["checkpoint"]
            or stored["fit_guard"] != binding["guard"]
            or stored["archive"] != receipt.file_digest(data / FORWARD / "scores.json")):
        raise ValueError("frozen pair geometry and Forward-v3.1 checkpoint or fit guard changed")
    pairs_path = signed(stage / "pairs.parquet", admitted["pairs"])
    paths += [admission, tape, pairs_path]
    pairs = pl.read_parquet(pairs_path)
    measurements = []
    for name, group in pairs.partition_by("panel", as_dict=True).items():
        panel = name[0]
        measurements.append(_read_panel(data, panel, group, admitted, stored["panels"][panel],
                                        source, stage, replay, paths))
    merged = pairs.join(pl.concat(measurements), on="pair_id", validate="1:1")
    if (len(merged) != len(pairs) or not merged["scan_count"].equals(merged["spectra"].list.len(), check_dtypes=False)):
        raise ValueError("selected emission replay lost a pair or physical acquisition")
    groups = {}
    for (cohort, panel), subset in merged.partition_by("cohort", "panel", as_dict=True).items():
        clean = subset.filter(pl.col("same_formula") & pl.col("both_endpoint_clean"))
        groups[f"{cohort}/{panel}"] = {"all_selected": _summary(subset),
                                       "same_formula_both_unexposed": _summary(clean)}
    out.mkdir(parents=True, exist_ok=True)
    pair_output = out / "emission-pairs.parquet"
    merged.sort("pair_id").write_parquet(pair_output)
    return receipt.receipt(
        {"signed_inputs": sorted(set(paths)), "outputs": [pair_output]},
        {"groups": groups, "physical_roles": len(merged), "arithmetic": stored["arithmetic"],
         "scope": "Outcome-conditioned pair replay plus fixed W1 control pairs. No full-slate or swap evidence."},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with usage.Scope() as measured:
        result = run_emission(args.data.resolve(), args.out)
    receipt.write(args.out / "report.json", result | {"usage": measured.report()})
    print(args.out / "report.json", flush=True)


if __name__ == "__main__":
    main()
