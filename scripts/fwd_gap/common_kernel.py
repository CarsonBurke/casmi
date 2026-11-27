"""Cross the frozen W1 NP emission allocations with both mass kernels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.forward.likelihood import measurement_log_density, scatter_lse
from casmi.forward.model import ForwardConfig, ForwardModel
from casmi.forward.score import load_model
from scripts.forward_v3.peak_features import PeakFeatureSidecar, packed_eval_path
from scripts.forward_v3.report import Inputs, read
from scripts.forward_v3.score import checked_endpoint
from scripts.fwd_gap.analyze import V31, contrast
from scripts.fwd_gap.intensity import PAIR, SIDE, fold_peaks
from scripts.path_ion_fit.inputs import CANDIDATE, open_staged
from scripts.shared_yield.diagnose import MATCH_ABS, MATCH_PPM, linear_product
from scripts.shared_yield.replay import CHECKPOINT, score_tile
from scripts.shared_yield.stage import IDS, pack_lane

SCRATCH = Path("tmp/codex_fwd_gap_20261126")
SHARED = Path("tmp/codex_shared_yield_20261126")
FRAG = Path("tmp/frag_physics_20261126/native-w1")
COORDS = (*SIDE, "peak")
NEW_COORDS = ("bag_id", "qid", "scan", "row", "ik14", "peak")
KERNELS = ("flat", "v2", "v31")
DENSITIES = tuple(f"log_{name}" for name in KERNELS)


def digest(record):
    return {key: record[key] for key in ("sha256", "bytes")}


def selected_pairs(data, inputs):
    previous = data / SCRATCH / "autopsy"
    report = read(inputs.bind(previous / "report.json"))
    pairs = pl.read_parquet(inputs.bind(previous / "pairs.parquet", report["outputs"]["pairs.parquet"]))
    subset = pairs.filter(scope="W1_both_cleared", pool="np")
    if (subset.height != 143 or subset["n_scans"].sum() != 351
            or subset["bag_id"].n_unique() != 143 or not subset["both_endpoint_clean"].all()):
        raise ValueError("selected W1 NP fixed pair scope changed")
    return subset


def kernel(model, mz, dmz, domain, mode):
    return measurement_log_density(mz, dmz, domain, mode, model.offset_ppm,
                                   model.log_sigma_ppm, model.log_sigma_abs)


def replay_v2(data, pairs, inputs, v31):
    base = data / FRAG
    manifest = read(inputs.bind(base / "manifest.json"))
    ckpt = inputs.bind(Path(manifest["fwd"]["path"]), digest(manifest["fwd"]))
    old, _ = load_model(ckpt, torch.device("cpu"))
    if not isinstance(old, ForwardModel) or old.cfg.noise_gate != "molecule":
        raise ValueError("legacy native checkpoint layout changed")
    bags = pairs["bag_id"].to_list()
    def opened(kind, names):
        file = f"w1-{kind}.parquet"
        return (pl.scan_parquet(inputs.bind(base / file, digest(manifest["outputs"][file])))
                .filter((pl.col("scorer") == "fwd") & (pl.col("arm") == "right") & pl.col("bag_id").is_in(bags))
                .select(names).collect())

    peaks = opened("peaks", (*COORDS, "mz", "weight"))
    scans = opened("scans", (*SIDE, "domain", "charge", "drawing_row", "precursor_mz"))
    edges = opened("edges", (*COORDS, "dmz_da", "log_share", "log_kernel", "iso"))
    edges = (edges.join(peaks.select(*COORDS, "mz"), on=COORDS, validate="m:1")
             .join(scans.select(*SIDE, "domain", "charge"), on=SIDE, validate="m:1"))
    if edges.height == 0 or (edges["iso"] != 0).any() or not edges["log_share"].is_finite().all():
        raise ValueError("legacy matching tape is empty or differs from the monoisotopic allocation")
    fast = edges.filter(pl.col("dmz_da").abs() <= pl.max_horizontal(
        pl.lit(.001, dtype=pl.Float32), pl.col("mz").cast(pl.Float32) * 5e-6,
    ))
    mz, dmz, share = (torch.from_numpy(fast[k].to_numpy().copy()).float() for k in ("mz", "dmz_da", "log_share"))
    domain = torch.from_numpy(fast["domain"].to_numpy().copy())
    mode = torch.from_numpy((fast["charge"].to_numpy() > 0).astype(np.int64))
    legacy_k = kernel(old, mz, dmz, domain, mode)
    error = float(np.max(np.abs(legacy_k.numpy() - fast["log_kernel"].to_numpy())))
    if error > 2e-5:
        raise ValueError(f"archived legacy mass kernel changed by {error:g}")
    fast = fast.with_columns(*(pl.Series(name, val.numpy()) for name, val in zip(
        DENSITIES, (share, share + legacy_k, share + kernel(v31, mz, dmz, domain, mode)), strict=True)))
    # Matching residual lists are kept for the identical-edge-support sensitivity.
    grouped = fast.group_by(COORDS).agg(
        pl.col("dmz_da").sort().alias("residuals"),
        *((pl.col(x).max() + (pl.col(x) - pl.col(x).max()).exp().sum().log()).alias(x) for x in DENSITIES),
    )
    peaks = peaks.join(grouped, on=COORDS, how="left", validate="1:1").with_columns(
        pl.col(DENSITIES).fill_null(-np.inf))
    return old, peaks, scans, error, fast.height


def retile(data, inputs, pairs, finish, output):
    root = data / SHARED / "stage"
    audit = read(inputs.bind(root / "receipt.json"))
    if audit["checkpoint"] != finish["checkpoint"]:
        raise ValueError("compact stage is for a different Forward-v3.1 fit")
    fields = (*PAIR, "spectra")
    signed = pl.read_parquet(inputs.bind(root / "pairs.parquet", audit["pairs"]))
    bound = signed.filter(cohort="w1_clean").select(fields)
    if pairs.select(fields).join(bound, on=list(fields[:-1]), suffix="_signed", validate="1:1").filter(
            pl.col("spectra").list.sort() == pl.col("spectra_signed").list.sort()).height != pairs.height:
        raise ValueError("NP fixed pairs changed exact endpoints or scans")
    inputs.bind(root / "w1/manifest.json", audit["plans"]["w1"]["stage"])
    compact = open_staged(root / "w1")
    native = data / "tmp/path_ion_fit_20261126/eval/w1"
    report = read(inputs.bind(data / V31 / "peak-mono-scores/scores.json"))
    score = read(inputs.bind(data / V31 / "peak-mono-scores/w1.json", report["panels"]["w1"]))
    inputs.bind(native / "manifest.json", score["binding"]["stage"])
    endpoints = pl.concat([pairs.select("bag_id", "qid", *(pl.col(f"{role}_{key}").alias(key) for key in ("row", "ik14")))
                           for role in ("truth", "rival")])
    rows = (compact.rows.join(endpoints, on=list(IDS), how="semi").select(CANDIDATE)
            .with_row_index("cell_index").with_columns(panel=pl.lit("w1")))
    if rows.height != 2 * len(pairs):
        raise ValueError("compact stage failed exact NP endpoint projection")
    bags = compact.bags.join(pairs.select("bag_id", "qid"), on=["bag_id", "qid"], how="semi")
    pack_lane("w1", native, compact, rows, bags, output, inputs.digests.copy())
    stage = open_staged(output)
    if len(stage.i_spec) != 702 or stage.adducts != compact.adducts:
        raise ValueError("retiled W1 stage changed the fixed physical acquisition scope")
    sidecar = PeakFeatureSidecar.open(data / "tmp/forward_v3_20261126/held-peak-features/w1",
                                     packed_eval_path(root / "w1"))
    if sidecar.digest != score["binding"]["peaks"]:
        raise ValueError("original native peak features changed")
    return stage, sidecar


def replay_v31(stage, sidecar, v31, old):
    names = ("mz", "weight", "domain", "mode", *DENSITIES)
    chunks, residuals, n_edges = [], {}, 0
    physical = stage.rows["row"].to_numpy()
    for i in range(len(stage)):
        packed = stage.batch(i)
        batch, scored, _, fields = score_tile(v31, packed, sidecar, stage.hits)
        a, b = stage.inst_off[i:i + 2]
        counts = stage.spectra.off[stage.i_spec[a:b] + 1] - stage.spectra.off[stage.i_spec[a:b]]
        starts = np.r_[0, counts.cumsum()]
        peak_count = int(starts[-1])
        owners = np.repeat(np.arange(b - a), counts)
        ordinals = np.arange(peak_count) - starts[owners]
        coordinates = stage.rows[stage.cell_index[a:b][owners]].select("bag_id", "qid", "row", "ik14").with_columns(
            pl.Series("scan", stage.i_spec[a:b][owners]), pl.Series("peak", ordinals))
        if (not np.array_equal(batch["peak_spec"][:peak_count].numpy(), owners)
                or not np.array_equal(physical[stage.cell_index[a:b]], packed.i_mol)):
            raise ValueError("native scored peaks changed their physical owners")
        mask = fields["e_dmz"].float().abs() <= (fields["e_mz"].float() * 5e-6).clamp_min(.001)
        peak = fields["e_peak"][mask]
        if len(peak) == 0 or int(peak.max()) >= peak_count:
            raise ValueError("unexpected padding or empty retiled matched support")
        mz, dmz = fields["e_mz"][mask].float(), fields["e_dmz"][mask].float()
        domain = batch["domain_id"][batch["peak_spec"]]
        mode = batch["mode"][batch["peak_spec"]]
        base = scored["log_item"].reshape(-1)[fields["e_item"][mask]]
        if not torch.isfinite(base).all():
            raise ValueError("nonfinite v3.1 pre-kernel valid allocations")
        log_v2 = base + kernel(old, mz, dmz, domain[peak], mode[peak])
        log_v31 = base + kernel(v31, mz, dmz, domain[peak], mode[peak])
        projections = tuple(scatter_lse(values, peak, peak_count) for values in (base, log_v2, log_v31))
        values = (batch["peak_mz"][:peak_count], batch["peak_w"][:peak_count], domain[:peak_count],
                  mode[:peak_count], *projections)
        chunks.append(coordinates.with_columns(*(pl.Series(k, v.numpy()) for k, v in zip(names, values, strict=True))))
        # Preserve the matched residual multiset for each peak without storing ion rows.
        peaks_np, dmz_np = peak.numpy(), dmz.numpy()
        sort = np.lexsort((dmz_np, peaks_np))
        sorted_peak, sorted_dmz = peaks_np[sort], dmz_np[sort]
        unique, offsets = np.unique(sorted_peak, return_index=True)
        identities = coordinates.select(NEW_COORDS)
        for index, lo, hi in zip(unique, offsets, np.r_[offsets[1:], len(sort)], strict=True):
            residuals[identities.row(int(index))] = sorted_dmz[lo:hi]
        n_edges += len(peak)
    return pl.concat(chunks), residuals, n_edges


def validate_projection(data, inputs, new):
    root = data / SHARED / "replay"
    report = read(inputs.bind(root / "replay.json"))
    if report["checkpoint"]["sha256"] != CHECKPOINT:
        raise ValueError("reference peak replay checkpoint changed")
    item = report["panels"]["w1"]["outputs"]["peaks"]
    archive = pl.read_parquet(inputs.bind(root / item["file"], item["digest"]),
                              columns=[*NEW_COORDS[:-1], "peak_ordinal", "mz", "weight_sqrt", "tight_log_signal"])
    archive = archive.rename({"peak_ordinal": "peak"}).cast({key: new.schema[key] for key in NEW_COORDS})
    check = new.join(archive, on=NEW_COORDS, suffix="_archive", validate="1:1")
    if (check.height != new.height or not check["mz"].equals(check["mz_archive"], check_names=False)
            or not check["weight"].equals(check["weight_sqrt"], check_names=False)
            or not np.array_equal(check["log_v31"].is_finite(), check["tight_log_signal"].is_finite())):
        raise ValueError("retile changed signed observed peaks, weights or tight support")
    delta = check.filter(pl.col("log_v31").is_finite()).select(
        (pl.col("log_v31") - pl.col("tight_log_signal")).abs()).to_series().to_numpy()
    if np.quantile(delta, .95) > .01 or delta.max() > .1:
        raise ValueError("retiled BF16 tight emissions drifted from the signed native CPU replay")
    return {"peaks": check.height, "tight_supported": len(delta), "mae": float(delta.mean()),
            "p95": float(np.quantile(delta, .95)), "max": float(delta.max())}


def compare(pairs, legacy, old_scans, new, residuals):
    endpoints = pl.concat([
        pairs.select("bag_id", "qid", pl.col(f"{role}_row").alias("row"),
                     pl.col(f"{role}_ik14").alias("ik14"), pl.lit(role).alias("role"))
        for role in ("truth", "rival")
    ]).cast({key: new.schema[key] for key in ("bag_id", "qid", "row", "ik14")})
    new = new.join(endpoints, on=["bag_id", "qid", "row", "ik14"], validate="m:1")
    if not new.height or new.select(COORDS).n_unique() != new.height or new.height != legacy.height:
        raise ValueError("projected peaks changed scope")
    peak_fields = ("mz", "weight", *DENSITIES)
    old_by_acq = fold_peaks(legacy, "peak", SIDE, peak_fields)
    new_by_acq = fold_peaks(new, "peak", SIDE, peak_fields)
    old_meta = {tuple(x[:len(SIDE)]): x[len(SIDE):] for x in old_scans.select(
        *SIDE, "drawing_row", "domain", "charge", "precursor_mz").iter_rows()}
    new_meta = {tuple(x[:len(SIDE)]): x[len(SIDE):] for x in new.select(
        *SIDE, "row", "domain", "mode").unique().iter_rows()}
    old_residuals = {tuple(x[:-1]): np.asarray(x[-1]) for x in legacy.select(*COORDS, "residuals")
                     .drop_nulls("residuals").iter_rows()}
    folds = []
    for pair in pairs.iter_rows(named=True):
        for scan in pair["spectra"]:
            prefix = (pair["bag_id"], pair["qid"], scan)
            sides = [(*prefix, role) for role in ("truth", "rival")]
            old = [old_by_acq[key] for key in sides]
            current = [new_by_acq[key] for key in sides]
            if any(not np.array_equal(old[0][:2], values[:2])
                   or not np.allclose(old[0][2], values[2], atol=1e-7, rtol=1e-6)
                   for values in (old[1], *current)):
                raise ValueError("candidate acquisitions disagree on measured m/z or intensity")
            checked = []
            for role, key in zip(("truth", "rival"), sides, strict=True):
                row, domain, charge, precursor = old_meta[key]
                if (row != pair[f"{role}_row"] or new_meta[key] != (row, domain, int(charge > 0))):
                    raise ValueError("cross-kernel scan roles or acquisition domains changed")
                checked.append(precursor)
            if checked[0] != checked[1]:
                raise ValueError("paired precursor m/z changed")
            ordinal, mz, weight = old[0][:3]
            in_product = (mz > 1) & (mz < precursor - max(MATCH_ABS, precursor * MATCH_PPM * 1e-6)) & (weight > 0)
            common = in_product & np.isfinite(np.stack([x[3] for x in (*old, *current)])).all(axis=0)
            identical = common.copy()
            for index in np.flatnonzero(common):
                for role, key in zip(("truth", "rival"), sides, strict=True):
                    old_dmz = old_residuals[(*key, int(ordinal[index]))]
                    new_dmz = residuals[(*prefix, pair[f"{role}_row"], pair[f"{role}_ik14"], int(ordinal[index]))]
                    if not np.array_equal(old_dmz, new_dmz):
                        identical[index] = False
                        break
            intensity = weight**2
            values = {"bag_id": pair["bag_id"], "qid": pair["qid"], "scan": scan,
                      "shared_bins": int(common.sum()), "identical_bins": int(identical.sum()),
                      "shared_tic": float(intensity[common].sum() / max(intensity[in_product].sum(), 1e-30))}
            for label, support in (("common", common), ("identical", identical)):
                for emitter, (left, right) in zip(("v2", "v31"), (old, current), strict=True):
                    for i, name in enumerate(KERNELS, start=3):
                        kl = linear_product(mz, intensity, left[i], right[i], support)
                        values[f"{label}_{emitter}_{name}"] = None if kl is None else float(kl[1] - kl[0])
            folds.append(values)
    scans = pl.DataFrame(folds, infer_schema_length=None)
    if len(scans) != 351 or scans.select("bag_id", "scan").n_unique() != 351:
        raise ValueError("comparison changed the frozen acquisitions")
    margins = [name for name in scans.columns if name.startswith(("common_", "identical_")) and name.count("_") == 2]
    by_bag = scans.group_by("bag_id").agg(*(pl.col(name).mean() for name in margins))
    scored = pairs.join(by_bag.cast({"bag_id": pairs.schema["bag_id"]}), on="bag_id", validate="1:1")
    result = {label: {
        **{name: contrast(scored, f"{label}_v2_{name}", f"{label}_v31_{name}") for name in KERNELS},
        "native_kernels": contrast(scored, f"{label}_v2_v2", f"{label}_v31_v31"),
        "v2_kernel_swap": contrast(scored, f"{label}_v2_v2", f"{label}_v2_v31"),
        "v31_kernel_swap": contrast(scored, f"{label}_v31_v31", f"{label}_v31_v2"),
    } for label in ("common", "identical")}
    result["coverage"] = {"shared_bins": int(scans["shared_bins"].sum()),
                          "identical_bins": int(scans["identical_bins"].sum()),
                          "mean_shared_tic": scans["shared_tic"].mean(),
                          "acquisitions_informative": int(scans["common_v2_flat"].is_not_null().sum())}
    return scored.select(*PAIR, "family_component", *margins), result


@torch.inference_mode()
def analyze(data, out):
    torch.set_num_threads(grant())
    torch.set_num_interop_threads(1)
    inputs = Inputs()
    with usage.Scope() as scope:
        pairs = selected_pairs(data, inputs)
        audit = inputs.bind(data / "tmp/path_ion_full_20261126/audit.json")
        saved, finish = checked_endpoint(Path("runs/forward/v31-peak-long"), audit)
        if finish["checkpoint"]["sha256"] != CHECKPOINT:
            raise ValueError("v3.1 kernel run requires the exact signed checkpoint")
        net = ForwardModel(ForwardConfig(**saved["config"]["model"])).eval()
        net.load_state_dict(saved["weights"], strict=True)
        old, legacy, old_scans, kernel_error, old_edges = replay_v2(data, pairs, inputs, net)
        with TemporaryDirectory(prefix=".np-kernel-", dir=out.parent) as temp:
            stage, sidecar = retile(data, inputs, pairs, finish, Path(temp) / "w1")
            print(f"retiled {len(stage.i_spec)} acquisitions into {len(stage)} native CPU tiles", flush=True)
            new, residuals, new_edges = replay_v31(stage, sidecar, net, old)
        parity = validate_projection(data, inputs, new)
        result, numbers = compare(pairs, legacy, old_scans, new, residuals)
        out.mkdir(exist_ok=False)
        result.write_parquet(out / "pairs.parquet")
    kernels = {name: {"offsets_ppm": m.offset_ppm.tolist(), "sigmas_ppm": m.log_sigma_ppm.exp().tolist(),
                      "sigmas_abs_da": m.log_sigma_abs.exp().tolist()} for name, m in (("v2", old), ("v31", net))}
    proof = {"results": numbers, "kernels": kernels, "v31_tight_parity": parity,
             "v2_kernel_max_error": kernel_error, "tight_edge_counts": {"v2": old_edges, "v31": new_edges},
             "fit": finish["checkpoint"], "inputs": inputs.digests, "usage": scope.report(),
             "code": receipt.file_digest(Path(__file__)),
             "outputs": {"pairs.parquet": receipt.file_digest(out / "pairs.parquet")}}
    receipt.write(out / "report.json", proof)
    print(json.dumps(numbers), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.data, args.out)


if __name__ == "__main__":
    main()
