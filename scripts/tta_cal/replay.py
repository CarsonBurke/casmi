"""Apply signed scan-only acquisition patches to frozen Forward-v3.1 tiles."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static, use_expandable_segments
from casmi.e2s.gpumatch import expand
from casmi.e2s.kpack import _copy_rows
from casmi.forward.data import N_PEAK_FEATURES
from casmi.forward.model import INDEX_FIELDS, ForwardConfig, ForwardModel
from casmi.forward.refit import signed
from casmi.kernels.match_lik import match_likelihood
from scripts.forward_v3.peak_features import PeakFeatureSidecar, packed_eval_path
from scripts.forward_v3.score import LikelihoodTile, PeakBuffer, checked_endpoint, physical_slots
from scripts.forward_v3.train import AugmentedForward
from scripts.frontier_autopsy.sources import FORWARD, FORWARD_FIT, FORWARD_RUN, forward_fit
from scripts.path_ion_fit.inputs import open_staged
from scripts.path_ion_fit.replay import replay_buffers

FORMAT = "forward-v31-tta-held-v1"
PANELS = ("h1-k128", "np500-table", "np500-table_perm", "w1")
ARMS = ("forward_v3_ll", "constant_ll", "ce_ll", "tta_ll")
EXPLAINED = ("mean_explained", "constant_mean_explained", "ce_mean_explained", "tta_mean_explained")
IDENTITY = ("panel", "bag_id", "qid", "row", "ik14")
NULL_OBSERVATION = np.array([0., 0., 0., 0., 1.], dtype=np.float32)


@dataclass(frozen=True)
class Patch:
    """One immutable physical row per active scan in a bound input slate."""

    scan: np.ndarray
    ce: np.ndarray
    constant_ce: np.ndarray
    knobs: np.ndarray

    @classmethod
    def load(cls, path: Path, active: np.ndarray, original_ce: np.ndarray) -> Patch:
        with np.load(path, allow_pickle=False) as source:
            patch = cls(*(source[name] for name in ("scan", "ce", "constant_ce", "knobs")))
        n = len(active)
        if (patch.scan.dtype != np.int64 or not np.array_equal(patch.scan, active)
                or patch.ce.shape != original_ce.shape or patch.constant_ce.shape != original_ce.shape
                or patch.ce.dtype != np.float32 or patch.constant_ce.dtype != np.float32
                or patch.knobs.shape != (n, len(NULL_OBSERVATION)) or patch.knobs.dtype != np.float32
                or not np.isfinite(patch.knobs).all() or np.any(patch.knobs[:, 4] <= 0.)):
            raise ValueError("calibration patch differs from the exact active physical scan layout")
        known = np.isfinite(original_ce).any(axis=1)
        if (not np.array_equal(patch.ce[known], original_ce[known], equal_nan=True)
                or not np.array_equal(patch.constant_ce[known], original_ce[known], equal_nan=True)
                or not np.array_equal(np.isfinite(patch.ce), np.isfinite(patch.constant_ce))
                or np.isinf(patch.ce).any() or np.isinf(patch.constant_ce).any()):
            raise ValueError("CE patch modifies known metadata or changes the constant comparator's filled mask")
        return patch

    def local_index(self, scans: np.ndarray) -> np.ndarray:
        indices = np.searchsorted(self.scan, scans)
        if np.any(indices >= len(self.scan)) or not np.array_equal(self.scan[indices], scans):
            raise ValueError("calibration read addresses a different physical scan")
        return indices


def adjusted_weights(off: np.ndarray, native: np.ndarray, scan: np.ndarray, gamma: np.ndarray):
    """Prepare only active scan rows, preserving the packed weights at identity."""
    offsets = np.r_[0, np.cumsum(off[scan + 1] - off[scan], dtype=np.int64)]
    weights = np.empty(offsets[-1], dtype=np.float32)
    for local, (index, power) in enumerate(zip(scan, gamma, strict=True)):
        a, b = off[index:index + 2]
        x = native[a:b]
        if power != 1.:
            y = x.astype(np.float64) ** power
            total = y.sum()
            if not np.isfinite(total) or total <= 0.:
                raise ValueError("adjusted peak weights have no finite positive intensity")
            x = y / total
        weights[offsets[local]:offsets[local + 1]] = x
    return offsets, weights


@dataclass(frozen=True)
class Acquisition:
    domain: np.ndarray
    noise: np.ndarray
    weight_offsets: np.ndarray
    weights: np.ndarray
    offsets: torch.Tensor
    sigma_ppm: torch.Tensor
    sigma_abs: torch.Tensor

    @classmethod
    def bind(cls, patch: Patch, spectra, model: ForwardModel) -> Acquisition:
        # Only the mass matcher uses these observation groups. The frozen
        # condition encoder still reads the archive's domain and polarity.
        domains = spectra.domain_id[patch.scan]
        groups, inverse = np.unique(np.column_stack((domains, patch.knobs[:, :3])), axis=0, return_inverse=True)
        base = groups[:, 0].astype(np.int64)
        if base.min() < 0 or base.max() >= len(model.log_sigma_ppm):
            raise ValueError("observed calibration group has an unknown native domain")
        device = model.offset_ppm.device
        base_ids = torch.as_tensor(base, device=device)
        delta = torch.as_tensor(np.ascontiguousarray(groups[:, 1:].astype(np.float32)), device=device)
        offsets = model.offset_ppm.detach()[base_ids] + delta[:, 0, None]
        ppm = model.log_sigma_ppm.detach()[base_ids] + delta[:, 1]
        native_abs = model.log_sigma_abs.detach()
        absolute = (native_abs if native_abs.ndim == 0 else native_abs[base_ids]) + delta[:, 2]
        off, w = adjusted_weights(spectra.off, spectra.w, patch.scan, patch.knobs[:, 4])
        return cls(inverse.astype(np.int32), patch.knobs[:, 3].copy(), off, w, offsets, ppm, absolute)


class CalibratedTile(AugmentedForward):
    """Score the inferred-energy observation twice with the same ion logits."""

    def __init__(self, net, shape, hits, acquisition: Acquisition):
        super().__init__(net, shape, hits)
        device = acquisition.offsets.device
        self.register_buffer("offsets", acquisition.offsets)
        self.register_buffer("sigma_ppm", acquisition.sigma_ppm)
        self.register_buffer("sigma_abs", acquisition.sigma_abs)
        self.register_buffer("scan_domain", torch.zeros(shape.uspectra, dtype=torch.int32, device=device))
        self.register_buffer("scan_noise", torch.zeros(shape.uspectra, dtype=torch.float32, device=device))
        self.register_buffer("calibrated_weight", torch.zeros(shape.upeaks, dtype=torch.float32, device=device))

    def _forward_tensor(self, views):
        batch, geometry = expand(views, self.shape)
        net = self.model
        indexed = {name: value.long() if name in INDEX_FIELDS else value for name, value in batch.items()}
        rows, glob, condition, _ = net._ion_logits(indexed)
        noise = net.noise_logits(indexed, glob, condition)
        merged = batch | geometry
        native = match_likelihood(merged, rows, noise, net.offset_ppm, net.log_sigma_ppm, net.log_sigma_abs,
                                  edges=self.shape.edges, hits=self.hits, per_peak=True)
        scan = geometry["inst_spec"]
        peak_scan = scan[batch["peak_spec"].long()]
        real_peak = batch["spec_valid"][batch["peak_spec"].long()]
        edited = merged | {
            "domain_id": self.scan_domain[scan].contiguous(),
            "peak_w": torch.where(real_peak, self.calibrated_weight[geometry["peak_u"]], 0.).contiguous(),
        }
        varied = match_likelihood(edited, rows, (noise + self.scan_noise[peak_scan]).contiguous(),
                                  self.offsets, self.sigma_ppm, self.sigma_abs,
                                  edges=self.shape.edges, hits=self.hits, per_peak=True)
        keys = ("spec_ll", "explained", "edges", "edge_overflow", "hit_overflow")
        return tuple(native[k] for k in keys), tuple(varied[k] for k in keys)


class PatchBuffer:
    """Double-buffer scan metadata and transformed weights without blocking each tile."""

    def __init__(self, static: StaticBatch, calibrated: CalibratedTile):
        self.static, self.calibrated = static, calibrated
        ce = static.views["s_ce"]
        device_fields = (ce, ce, calibrated.scan_domain, calibrated.scan_noise, calibrated.calibrated_weight)
        self.host = [tuple(torch.empty_like(x, device="cpu", pin_memory=True) for x in device_fields)
                     for _ in range(2)]
        self.ready = [torch.cuda.Event() for _ in self.host]
        self.calls = 0

    def prepare(self, patch: Patch, acquisition: Acquisition, scans: np.ndarray, counts: np.ndarray):
        slot = self.calls % len(self.host)
        if self.calls >= len(self.host):
            self.ready[slot].synchronize()
        ce, constant, domain, noise, weight = self.host[slot]
        loc = patch.local_index(scans)
        n = len(loc)
        if (not np.array_equal(acquisition.weight_offsets[loc + 1] - acquisition.weight_offsets[loc], counts)
                or n > len(ce) or counts.sum() > len(weight)):
            raise ValueError("calibrated weights disagree with the held scan and packed peaks")
        ce.numpy()[:n] = patch.ce[loc]
        constant.numpy()[:n] = patch.constant_ce[loc]
        domain.numpy()[:n] = acquisition.domain[loc]
        noise.numpy()[:n] = acquisition.noise[loc]
        _copy_rows(weight.numpy(), acquisition.weights, acquisition.weight_offsets, loc, 1)
        return slot, loc

    def input_ce(self, slot: int, *, constant: bool):
        ce = self.host[slot][int(constant)]
        self.static.views["s_ce"].copy_(ce, non_blocking=True)

    def input_physics(self, slot: int):
        for dst, host in zip(
            (self.calibrated.scan_domain, self.calibrated.scan_noise, self.calibrated.calibrated_weight),
            self.host[slot][2:],
            strict=True,
        ):
            dst.copy_(host, non_blocking=True)

    def done(self, slot: int):
        self.ready[slot].record()
        self.calls += 1


def score_panel(net, panel, sidecar, patch: Patch, workers: int, device: torch.device):
    acquisition = Acquisition.bind(patch, panel.spectra, net)
    readers, calibrated, features, inputs = [], [], [], []
    for shape in panel.shapes:
        if shape.peak_feats:
            raise ValueError("native held tape unexpectedly has inline peak features")
        augmented = replace(shape, peak_feats=N_PEAK_FEATURES)
        static = StaticBatch(shape, device)
        peak = PeakBuffer(shape, device)
        static.views["p_feat"] = peak.output
        native = LikelihoodTile(net, augmented, panel.hits).eval()
        changed = CalibratedTile(net, augmented, panel.hits, acquisition).eval()
        replay = GraphedForward(native, compile_static(native, variants=1, fullgraph=True),
                                static, torch.bfloat16)
        readers.append(replay)
        calibrated.append(GraphedForward(changed, compile_static(changed, variants=1, fullgraph=True),
                                          static, torch.bfloat16, pool=replay.graph_pool))
        features.append(peak)
        inputs.append(PatchBuffer(static, changed))

    scores = torch.empty((len(ARMS), 2, len(panel.i_spec)), device=device)
    counts = torch.zeros((len(ARMS), 3), dtype=torch.int64, device=device)
    reform = {"constant_tiles": 0, "ce_tiles": 0, "physics_tiles": 0}

    def save(arm, start, end, result):
        native_ll, explained, *matching = result
        scores[arm, 0, start:end].copy_(native_ll[:end - start])
        scores[arm, 1, start:end].copy_(explained[:end - start])
        counts[arm].add_(torch.stack(matching))

    for step, bucket, raw in replay_buffers(panel.steps, len(panel), workers):
        a, b = map(int, panel.inst_off[step:step + 2])
        views = panel.shapes[bucket].views(raw)
        scans = physical_slots(views["i_spec"][:b - a].numpy(), panel.i_spec[a:b])
        peak_count = views["s_peaks"].numpy()
        if int(views["n"][1]) != b - a or np.count_nonzero(peak_count) != len(scans):
            raise ValueError(f"{panel.panel}: tile lost its physical scan or instance layout")
        peak_count = peak_count[:len(scans)]
        reader, adapter = readers[bucket], inputs[bucket]
        reader.batch.load(raw)
        features[bucket].load(sidecar, scans, peak_count)
        original = reader(None)
        save(0, a, b, original)
        slot, loc = adapter.prepare(patch, acquisition, scans, peak_count)
        observed = views["s_ce"][:len(scans)].numpy()
        constant = patch.constant_ce[loc]
        inferred = patch.ce[loc]
        const_changed = not np.array_equal(constant, observed, equal_nan=True)
        ce_changed = not np.array_equal(inferred, observed, equal_nan=True)
        physics_changed = np.any(patch.knobs[loc] != NULL_OBSERVATION)
        reform["constant_tiles"] += const_changed
        reform["ce_tiles"] += ce_changed
        reform["physics_tiles"] += bool(physics_changed)
        if not const_changed:
            save(1, a, b, original)
        if not ce_changed:
            save(2, a, b, original)
            if not physics_changed:
                save(3, a, b, original)
        if const_changed:
            adapter.input_ce(slot, constant=True)
            save(1, a, b, reader(None))
        loaded = constant if const_changed else observed
        if ce_changed or physics_changed:
            if not np.array_equal(inferred, loaded, equal_nan=True):
                adapter.input_ce(slot, constant=False)
            if physics_changed:
                adapter.input_physics(slot)
                base, full = calibrated[bucket](None)
                if ce_changed:
                    save(2, a, b, base)
                save(3, a, b, full)
            else:
                treated = reader(None)
                save(2, a, b, treated)
                save(3, a, b, treated)
        adapter.done(slot)
        if (step + 1) % 1024 == 0:
            print(f"{panel.panel} {step + 1}/{len(panel)} physical tiles", flush=True)

    matching = counts.cpu().numpy()
    if (matching[0, 0] <= 0 or np.any(matching[:, 1:]) or not np.all(matching[:, 0] == matching[0, 0])):
        raise ValueError(f"{panel.panel}: changed physical edge inventory, or match overflow: {matching.tolist()}")
    data = scores.cpu().numpy()
    cells = panel.cell_index
    rows = panel.rows.select(IDENTITY)
    n = rows.height
    population = np.bincount(cells, minlength=n)
    if (not np.isfinite(data).all() or len(population) != n or (population <= 0).any()
            or not np.array_equal(panel.rows["cell_index"].to_numpy(), np.arange(n))):
        raise ValueError(f"{panel.panel}: nonfinite or lost archive candidate and scan roles")
    table = rows.with_columns(
        pl.Series("scan_count", population.astype(np.uint32)),
        *(pl.Series(name, np.bincount(cells, data[i, 0], minlength=n))
          for i, name in enumerate(ARMS)),
        *(pl.Series(name, np.bincount(cells, data[i, 1], minlength=n) / population)
          for i, name in enumerate(EXPLAINED)),
    )
    return table, reform | {
        "monoisotopic_edges": int(matching[0, 0]), "edge_overflow": 0, "hit_overflow": 0,
        "archived_packing_edges": int(panel.edges.sum()),
    }


def native_parity(table: pl.DataFrame, archive_path: Path, matching: dict, archive: dict) -> dict:
    old = pl.read_parquet(archive_path)
    key = (*IDENTITY, "scan_count")
    ordered = table if old.select(key).equals(table.select(key)) else table.sort(key)
    old = old if ordered is table else old.sort(key)
    if not old.select(key).equals(ordered.select(key)) or any(
        matching[k] != v for k, v in archive["matching"].items()
    ):
        raise ValueError("native replay changed archived candidate, acquisition, or edge count")
    a, b = (frame.select(ARMS[0], EXPLAINED[0]).to_numpy() for frame in (ordered, old))
    error = np.abs(a - b)
    max_error, mean_error = error.max(axis=0), error.mean(axis=0)
    if np.any(max_error > [.003, .001]) or np.any(mean_error > [.0001, .00005]):
        raise ValueError(f"archive baseline parity failed: max {max_error}, mean {mean_error}")
    return {"max_abs_ll": float(max_error[0]), "mean_abs_ll": float(mean_error[0]),
            "max_abs_explained": float(max_error[1]), "mean_abs_explained": float(mean_error[1]),
            "bitwise_equal": bool(np.array_equal(a, b))}


def read_json(path: Path):
    return json.loads(path.read_text())


def run(data: Path, patches: Path, panels: tuple[str, ...], out: Path, workers: int) -> dict:
    archive, _ = forward_fit(data)
    endpoint = data.parent / FORWARD_RUN
    frozen, fit = checked_endpoint(endpoint, data / FORWARD_FIT)
    if fit["checkpoint"] != archive["binding"]["checkpoint"] or not panels or len(set(panels)) != len(panels):
        raise ValueError("wrong release checkpoint or held panel list")
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("the native replay requires BF16 CUDA")
    device = torch.device("cuda")
    net = ForwardModel(ForwardConfig(**frozen["config"]["model"])).to(device).eval()
    net.load_state_dict(frozen["weights"], strict=True)
    if not net.per_peak_noise:
        raise ValueError("acquisition probe requires the signed peak-noise checkpoint")
    out.mkdir(parents=True, exist_ok=True)
    release = archive["binding"] | {"tta_code": receipt.file_digest(Path(__file__))}
    calibrator = receipt.file_digest(Path(__file__).with_name("calibration.py"))
    seals = {}
    with usage.Scope() as measured:
        for name in panels:
            start = time.monotonic()
            stages = data / "tmp/path_ion_fit_20261126" / ("eval" if name == "w1" else "eval-bounded")
            stage = stages / name
            peaks = data / "tmp/forward_v3_20261126/held-peak-features" / name
            archived = read_json(signed(data / FORWARD / f"{name}.json", archive["panels"][name]))
            stored = signed(data / FORWARD / f"{name}.parquet", archived["output"])
            stage_digest = receipt.file_digest(stage / "manifest.json")
            peak_digest = receipt.file_digest(peaks / "manifest.json")
            if (archived["binding"] != archive["binding"] | {"stage": stage_digest, "peaks": peak_digest, "panel": name}
                    or archived["format"] != archive["format"]):
                raise ValueError(f"{name}: held geometry is not the native archive input")
            patch_seal_name = patches / f"{name}.json"
            patch_seal = read_json(patch_seal_name)
            config = patch_seal["config"]
            if (config["panel"] != name or config["stage"] != stage_digest or config["peak_sidecar"] != peak_digest
                    or patch_seal["inputs"]["calibrator"] != calibrator):
                raise ValueError(f"{name}: calibration differs in physical geometry or source")
            patch_path = signed(patches / f"{name}.npz", patch_seal["inputs"]["patch"])
            binding = release | {"stage": stage_digest, "peaks": peak_digest, "panel": name,
                                 "adaptation": receipt.file_digest(patch_seal_name), "patch": patch_seal["inputs"]["patch"]}
            tape, marker = out / f"{name}.parquet", out / f"{name}.json"
            if marker.exists():
                seal = read_json(marker)
                if seal["format"] != FORMAT or seal["binding"] != binding or seal["output"] != receipt.file_digest(tape):
                    raise ValueError(f"{name}: completed output no longer binds its inputs")
            else:
                panel = open_staged(stage)
                if tuple(frozen["config"]["adducts"]) != panel.adducts:
                    raise ValueError(f"{name}: different source adduct vocabulary")
                sidecar = PeakFeatureSidecar.open(peaks, packed_eval_path(stage))
                active = np.unique(panel.i_spec).astype(np.int64)
                patch = Patch.load(patch_path, active, panel.spectra.ce[active])
                torch.cuda.reset_peak_memory_stats()
                table, matching = score_panel(net, panel, sidecar, patch, workers, device)
                parity = native_parity(table, stored, matching, archived)
                pending = tape.with_suffix(".tmp")
                table.write_parquet(pending)
                pending.replace(tape)
                seal = {
                    "format": FORMAT, "binding": binding, "output": receipt.file_digest(tape), "parity": parity,
                    "rows": table.height, "instances": len(panel.i_spec), "steps": len(panel),
                    "matching": matching, "active_scans": len(active),
                    "peak_gib": torch.cuda.max_memory_reserved() / 2**30,
                    "wall_s": time.monotonic() - start,
                }
                receipt.write(marker, seal)
                del table, panel
                torch.cuda.empty_cache()
            seals[name] = receipt.file_digest(marker)
            print(json.dumps(seal), flush=True)
    summary = {"format": FORMAT, "binding": release, "panels": seals, "usage": measured.report()}
    publish(out, summary)
    return summary


def publish(out: Path, summary: dict):
    """Allow independent panel leases to accumulate in one score directory."""
    import fcntl

    manifest = out / "scores.json"
    with (out / ".scores.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        previous = read_json(manifest) if manifest.exists() else summary
        if previous["format"] != FORMAT or previous["binding"] != summary["binding"]:
            raise ValueError("held score leases use different frozen releases")
        panels = previous["panels"] | summary["panels"]
        slices = previous.get("usage_by_slice", {}) | {
            "+".join(sorted(summary["panels"])): summary["usage"]
        }
        receipt.write(manifest, summary | {"panels": panels, "usage_by_slice": slices})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--patches", type=Path, required=True)
    parser.add_argument("--panels", choices=PANELS, nargs="+", default=PANELS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run(args.data.resolve(), args.patches, tuple(args.panels), args.out, args.workers)


if __name__ == "__main__":
    main()
