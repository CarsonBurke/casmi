"""Read a guarded Forward-v3 endpoint on sealed physical candidate/scan tiles."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from inspect import getfile
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static, use_expandable_segments
from casmi.e2s.kpack import _copy_rows
from casmi.forward.data import N_PEAK_FEATURES
from casmi.forward.model import ForwardConfig, ForwardModel
from scripts.forward_v3.train import CONTINUATION_EPOCHS, EPOCHS, AugmentedForward
from scripts.forward_v3.train import FORMAT as FIT_FORMAT
from scripts.path_ion_fit.inputs import StagedEval, open_staged
from scripts.path_ion_fit.replay import replay_buffers
from scripts.path_ion_full.audit import open_audit

FORMAT = "forward-v3-held-native-v1"
LL = "forward_v3_ll"


class LikelihoodTile(AugmentedForward):
    """Keep only the outputs needed for the native likelihood and edge audit."""

    def _forward_tensor(self, views):
        out = super()._forward_tensor(views)
        return tuple(out[k] for k in ("spec_ll", "explained", "edges", "edge_overflow", "hit_overflow"))


def physical_slots(local: np.ndarray, physical: np.ndarray) -> np.ndarray:
    """Bind QueryReadCollator's local (query, spectrum) slots in slot order."""
    slots, first = np.unique(local, return_index=True)
    if not len(slots) or not np.array_equal(slots, np.arange(len(slots))):
        raise ValueError("held tile contains missing or out-of-bounds local spectrum slots")
    scans = physical[first]
    if not np.array_equal(scans[local], physical):
        raise ValueError("one local spectrum slot cites two physical acquisitions")
    return scans


class PeakBuffer:
    """Asynchronous sidecar uploads into a shape's capture-stable input view."""

    def __init__(self, shape, device: torch.device):
        self.output = torch.zeros((shape.upeaks, N_PEAK_FEATURES), dtype=torch.float32, device=device)
        self.host = [torch.empty_like(self.output, device="cpu", pin_memory=True) for _ in range(2)]
        self.ready = [torch.cuda.Event() for _ in self.host]
        self.calls = 0

    def load(self, sidecar, scans: np.ndarray, counts: np.ndarray) -> None:
        slot = self.calls % len(self.host)
        if self.calls >= len(self.host):
            self.ready[slot].synchronize()
        if scans.min() < 0 or scans.max() >= len(sidecar.off) - 1:
            raise ValueError("held peak features cite an unbound physical spectrum")
        lengths = sidecar.off[scans + 1] - sidecar.off[scans]
        if not np.array_equal(lengths, counts) or lengths.sum() > self.output.shape[0]:
            raise ValueError("held peak feature rows disagree with their decoded spectrum slots")
        # A shared physical scan can occur in two query slots. Copy each slot in the same order as p_mz and p_w.
        _copy_rows(self.host[slot].numpy().reshape(-1), sidecar.features.reshape(-1),
                   sidecar.off, scans, N_PEAK_FEATURES)
        self.output.copy_(self.host[slot], non_blocking=True)
        self.ready[slot].record()
        self.calls += 1


def checked_endpoint(run: Path, audit: Path, *, fresh_only: bool = False) -> tuple[dict, dict]:
    """An emitted checkpoint must finish every registered, zero-exposure pass."""
    finish = json.loads((run / "result.json").read_text())
    checkpoint_path = run / "ema_fixed.pt"
    if (finish["checkpoint"] != receipt.file_digest(checkpoint_path)
            or finish["guard"] != receipt.file_digest(audit)
            or finish["schedule"] != receipt.file_digest(run / "schedule.npy")):
        raise ValueError("Forward-v3 checkpoint, schedule or corpus audit changed after training")
    guard = open_audit(audit)
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = saved["config"]
    scans = int(guard["fit_binding"]["inventory_scans"])
    actual = finish["epoch_draws"]
    epoch = guard["epoch"]
    if (
        config["format"] != FIT_FORMAT or finish["format"] != FIT_FORMAT or finish["profile"]
        or config["guard"] != finish["guard"] or (fresh_only and config["initializer"] is not None)
        or config["fit_scans"] != scans or finish["distinct_scans"] != scans
        or config["epochs"] < 1 or actual != [scans] * config["epochs"]
        or not saved["step"] == finish["step"] == config["fixed_steps"] == len(actual) * int(epoch["steps"])
        or not config["epoch_tape"] == finish["epoch_tape"] == epoch["manifest"]
        or finish.get("updates", {}).get("adamw") != finish["step"]
        or finish.get("updates", {}).get("ema") != finish["step"]
    ):
        raise ValueError("Forward-v3 is missing complete audited fit coverage")
    c = ForwardConfig(**config["model"])
    features = "native14" if c.noise_gate == "peak" else "none"
    if c.library or c.n_adducts != len(config["adducts"]) or config["peak_features"] != features:
        raise ValueError("Forward-v3 model and bound acquisition features disagree")
    init = config["initializer"]
    if init is None:
        if c.noise_gate != "peak" or config["epochs"] != EPOCHS:
            raise ValueError("fresh Forward-v3 must use the registered three-pass peak gate")
    else:
        parent = Path(init["run"])
        control, control_finish = checked_endpoint(parent, audit, fresh_only=True)
        source = control["config"]
        if (init["checkpoint"] != control_finish["checkpoint"]
                or init["result"] != receipt.file_digest(parent / "result.json")
                or init["prior_updates"] != control["step"] or config["epochs"] != CONTINUATION_EPOCHS
                or any(config[k] != source[k] for k in ("endpoint_admission", "fit_peak_features", "epoch_tape", "adducts"))
                or config["model"] != (source["model"] | {"noise_gate": c.noise_gate})):
            raise ValueError("Forward-v3 continuation does not bind the registered clean parent")
    return saved, finish


def score_panel(net: ForwardModel, panel: StagedEval, sidecar, workers: int,
                device: torch.device, *, isotope=None, spectrum_readout: bool = False) -> tuple[pl.DataFrame, dict]:
    """Score every physical instance with the selected native match law."""
    native = torch.empty(len(panel.cell_index), device=device)
    signal = torch.empty_like(native)
    spectral = None
    if spectrum_readout:
        from scripts.forward_v3.distribution import FEATURES, DistributionTile

        spectral = torch.empty((len(panel.cell_index), len(FEATURES)), device=device)
    readers = []
    features = []
    for shape in panel.shapes:
        if shape.peak_feats:
            raise ValueError("held tape already has peak feature columns")
        augmented = replace(shape, peak_feats=N_PEAK_FEATURES) if net.per_peak_noise else shape
        if spectrum_readout:
            tile = DistributionTile(net, augmented, panel.hits).eval()
        else:
            tile = LikelihoodTile(net, augmented, panel.hits, isotope=isotope).eval()
        static = StaticBatch(shape, device)
        peaks = PeakBuffer(shape, device) if net.per_peak_noise else None
        if peaks is not None:
            static.views["p_feat"] = peaks.output
        features.append(peaks)
        readers.append(GraphedForward(tile, compile_static(tile, variants=1, fullgraph=True),
                                      static, torch.bfloat16))
    matching = torch.zeros(3, dtype=torch.int64, device=device)
    for step, bucket, raw in replay_buffers(panel.steps, len(panel), workers):
        a, b = map(int, panel.inst_off[step:step + 2])
        views = panel.shapes[bucket].views(raw)
        scans = physical_slots(views["i_spec"][:b - a].numpy(), panel.i_spec[a:b])
        counts = views["s_peaks"].numpy()
        if int(views["n"][1]) != b - a or np.count_nonzero(counts) != len(scans):
            raise ValueError(f"{panel.panel}: instance or distinct spectrum count differs from sealed tape")
        readers[bucket].batch.load(raw)
        if features[bucket] is not None:
            features[bucket].load(sidecar, scans, counts[:len(scans)])
        result = readers[bucket](None)
        ll, explained, edges, edge_overflow, hit_overflow = result[:5]
        native[a:b].copy_(ll[:b - a])
        signal[a:b].copy_(explained[:b - a])
        if spectral is not None:
            if counts.max() > 128:
                raise ValueError(f"{panel.panel}: spectral rank readout needs a wider retained peak grid")
            spectral[a:b].copy_(result[5][:b - a])
        matching.add_(torch.stack((edges, edge_overflow, hit_overflow)))
        if (step + 1) % 1024 == 0:
            print(f"{panel.panel} {step + 1}/{len(panel)} physical tiles", flush=True)
    edges, edge_overflow, hit_overflow = matching.tolist()
    if edges <= 0 or edge_overflow or hit_overflow:
        raise ValueError(f"{panel.panel}: invalid native matching totals: {edges}, {edge_overflow}, {hit_overflow}")
    physical = panel.rows.select("panel", "bag_id", "qid", "row", "ik14")
    if not np.array_equal(panel.rows["cell_index"].to_numpy(), np.arange(physical.height)):
        raise ValueError(f"{panel.panel}: score owners differ from sealed physical candidate order")
    cells = panel.cell_index
    data = torch.stack((native, signal)).cpu().numpy()
    counts = np.bincount(cells, minlength=physical.height)
    if not np.isfinite(data).all() or len(counts) != physical.height or (counts == 0).any():
        raise ValueError(f"{panel.panel}: missing or nonfinite scan score")
    values = physical.with_columns(
        pl.Series(LL, np.bincount(cells, data[0], minlength=physical.height)),
        pl.Series("mean_explained", np.bincount(cells, data[1], minlength=physical.height) / counts),
        pl.Series("scan_count", counts.astype(np.uint32)),
    )
    # The input tape's counts came from the isotope-aware packer, which sizes tiles.
    match_name = "isotope_edges" if isotope is not None else "monoisotopic_edges"
    match_counts = {match_name: edges, "archived_packing_edges": int(panel.edges.sum()),
                    "edge_overflow": edge_overflow, "hit_overflow": hit_overflow}
    if spectral is not None:
        values, coverage = pool_spectral_readout(panel, values, spectral.cpu().numpy(), FEATURES, counts)
        match_counts["coverage"] = coverage
    return values, match_counts


def pool_spectral_readout(panel, rows, spectra, names, counts):
    from scripts.forward_v3.distribution_pool import curve_agreement, mean_by, slate_mass

    cells, scans = panel.cell_index, panel.i_spec
    if not np.isfinite(spectra).all():
        raise ValueError(f"{panel.panel}: nonfinite predicted spectral statistic")
    features = dict(zip(names, spectra.T, strict=True))
    observed = features.pop("obs_mass_mean")
    predicted = features.pop("pred_mass_mean")
    features["neg_jsd"] = -features.pop("js_divergence")
    agreement, coverage = curve_agreement(panel.spectra, scans, cells, counts, observed, predicted)
    relative = slate_mass(rows["bag_id"].to_numpy()[cells], scans, features["assigned_ion_mass"],
                          cells, counts, len(panel.spectra.ce))
    columns = [pl.Series(name, mean_by(cells, value, counts)) for name, value in features.items()]
    return rows.with_columns(*columns, pl.Series("relative_ion_mass", relative), pl.Series("ce_curve", agreement)), coverage


def score(run: Path, audit: Path, inputs: tuple[Path, ...], peaks: dict[str, Path], out: Path, workers: int,
          *, matching: str = "monoisotopic", spectrum_readout: bool = False,
          endpoint_reader=checked_endpoint, model_factory: type[ForwardModel] = ForwardModel) -> None:
    from scripts.forward_v3.peak_features import PeakFeatureSidecar, packed_eval_path

    saved, finish = endpoint_reader(run, audit)
    vocab = tuple(saved["config"]["adducts"])
    device = torch.device("cuda")
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native BF16 is required")
    model = model_factory(ForwardConfig(**saved["config"]["model"])).to(device).eval()
    model.load_state_dict(saved["weights"], strict=True)
    if spectrum_readout and (matching != "monoisotopic" or not model.per_peak_noise):
        raise ValueError("spectrum readout requires the native monoisotopic peak-gate checkpoint")
    isotope = None
    if matching == "isotope":
        from scripts.forward_v3.isotopes import IsotopeLikelihood

        isotope = IsotopeLikelihood(vocab).to(device).eval()
    out.mkdir(parents=True, exist_ok=True)
    release = {
        "checkpoint": finish["checkpoint"], "fit_result": receipt.file_digest(run / "result.json"),
        "matching_law": matching,
        "guard": finish["guard"], "endpoint_admission": saved["config"]["endpoint_admission"], "code": {
            "score": receipt.file_digest(Path(__file__)),
            "ragged": receipt.file_digest(Path(__file__).with_name("train.py")),
            "emission": receipt.file_digest(Path(__file__).resolve().parents[2] / "src/casmi/models/forward/model.py"),
            "cascade": receipt.file_digest(Path(__file__).resolve().parents[2] / "src/casmi/models/forward/cascade.py"),
        },
    }
    if model_factory is not ForwardModel:
        release["code"]["packed_model"] = receipt.file_digest(Path(getfile(model_factory)))
    if isotope is not None:
        release["code"]["isotopes"] = receipt.file_digest(Path(__file__).with_name("isotopes.py"))
    if spectrum_readout:
        for name in ("distribution", "distribution_pool"):
            release["code"][name] = receipt.file_digest(Path(__file__).with_name(f"{name}.py"))
    results = {}
    with usage.Scope() as scope:
        for path in inputs:
            started = time.monotonic()
            manifest_path = path / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            name = manifest["panel"]
            if name in results or name not in peaks or Path(name).name != name:
                raise ValueError(f"{name}: duplicate panel or missing bound peak sidecar")
            packed = packed_eval_path(path)
            sidecar_path = peaks[name]
            sidecar = PeakFeatureSidecar.open(sidecar_path, packed)
            bound = release | {
                "panel": name, "stage": receipt.file_digest(manifest_path),
                "peaks": receipt.file_digest(sidecar_path / "manifest.json"),
            }
            tape, marker = out / f"{name}.parquet", out / f"{name}.json"
            if marker.is_file():
                finished = json.loads(marker.read_text())
                if finished["binding"] != bound or finished["output"] != receipt.file_digest(tape):
                    raise ValueError(f"{name}: completed panel differs from its admission or output")
            else:
                panel = open_staged(path)
                if panel.adducts != vocab:
                    raise ValueError(f"{name}: physical adduct vocabulary differs from guarded fit")
                torch.cuda.reset_peak_memory_stats()
                values, match_counts = score_panel(model, panel, sidecar, workers, device, isotope=isotope,
                                                   spectrum_readout=spectrum_readout)
                coverage = match_counts.pop("coverage", None)
                pending = tape.with_suffix(".tmp")
                values.write_parquet(pending)
                pending.replace(tape)
                finished = {
                    "format": FORMAT, "binding": bound, "output": receipt.file_digest(tape),
                    "rows": values.height, "instances": len(panel.cell_index), "steps": len(panel),
                    "matching": match_counts,
                    "peak_gib": torch.cuda.max_memory_reserved() / 2**30,
                    "wall_s": time.monotonic() - started,
                }
                if coverage is not None:
                    finished["coverage"] = coverage
                receipt.write(marker, finished)
                del panel, values
                torch.cuda.empty_cache()
            results[name] = receipt.file_digest(marker)
            print(json.dumps(finished), flush=True)
    receipt.write(out / "scores.json", {
        "format": FORMAT, "binding": release, "panels": results, "usage": scope.report(),
    })


def main(endpoint_reader=checked_endpoint):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--audit", type=Path, required=True)
    cli.add_argument("--inputs", type=Path, nargs="+", required=True)
    cli.add_argument("--peaks", action="append", default=[], metavar="PANEL=PATH")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--matching", choices=("monoisotopic", "isotope"), default="monoisotopic")
    cli.add_argument("--spectrum-readout", action="store_true")
    args = cli.parse_args()
    pairs = [item.split("=", 1) for item in args.peaks]
    if any(len(pair) != 2 or not all(pair) for pair in pairs) or len({pair[0] for pair in pairs}) != len(pairs):
        cli.error("--peaks must supply one PANEL=PATH per requested panel")
    score(args.run, args.audit, tuple(args.inputs), {name: Path(path) for name, path in pairs}, args.out, args.workers,
          matching=args.matching, spectrum_readout=args.spectrum_readout, endpoint_reader=endpoint_reader)


if __name__ == "__main__":
    main()
