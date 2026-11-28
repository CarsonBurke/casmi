"""Common device inputs, compilation and throughput accounting for SpecWorld fits."""

from __future__ import annotations

import os
import statistics
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from casmi import batchbuf
from casmi.cuda_graph import FAIL_PAST_LIMIT, GraphedStep, StaticBatch, compiled, use_expandable_segments
from casmi.training import EMA, device_lrs

V4_EPOCH_OWNERS = 240_400
V4_FIT_LIMIT_S = 720
V4_MIN_GPU_BUSY_PCT = 70


def training_device() -> torch.device:
    """Require the native CUDA training path and configure the FP32 matmuls it retains."""
    use_expandable_segments()
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else None
    if device is None or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("SpecWorld training requires native CUDA BF16")
    if not FAIL_PAST_LIMIT or torch._dynamo.config.suppress_errors:
        raise RuntimeError("SpecWorld training requires hard failures on compilation errors")
    torch.set_float32_matmul_precision("high")
    return device


def compile_objective(objective: Callable, *, buckets: int, dynamic: bool = False) -> Callable:
    """Compile a tensor-only objective with an explicit specialization budget."""
    if not FAIL_PAST_LIMIT or torch._dynamo.config.suppress_errors:
        raise RuntimeError("SpecWorld training requires hard failures on compilation errors")
    return compiled(objective, variants=buckets, mode="max-autotune-no-cudagraphs",
                    fullgraph=True, dynamic=dynamic)


@dataclass(frozen=True)
class PackedRows:
    """Views of registered packed columns on one device, sharing a first-axis offset array."""

    offsets: torch.Tensor
    columns: tuple[torch.Tensor, ...]

    @classmethod
    def upload(cls, offsets: np.ndarray, columns: tuple[np.ndarray, ...], device: torch.device):
        if (offsets.ndim != 1 or offsets.dtype.kind not in "iu" or not len(offsets)
                or offsets[0] != 0 or np.any(offsets[1:] < offsets[:-1])):
            raise ValueError("packed offsets must be monotone integers starting at zero")
        if not columns or any(len(column) != offsets[-1] for column in columns):
            raise ValueError("packed columns must share their offset extent")

        uploaded = []
        for column in columns:
            # Reserve a zero record so even an empty row can be gathered without an invalid read.
            source = np.asarray(column)
            if source.dtype.kind == "u" and source.itemsize > 1:
                source = source.view(f"i{source.itemsize}")
            values = torch.empty((len(column) + 1, *column.shape[1:]),
                                 dtype=torch.from_numpy(np.empty(0, dtype=source.dtype)).dtype, device=device)
            values[0].zero_()
            # A read-only mmap cannot be wrapped as a writable tensor. Stage in bounded chunks.
            chunk = max(1, (8 << 20) // max(1, source.nbytes // max(1, len(source))))
            for start in range(0, len(source), chunk):
                part = torch.from_numpy(source[start:start + chunk].copy(order="C"))
                values[start + 1:start + 1 + len(part)].copy_(part)
            uploaded.append(values)
        return cls(torch.from_numpy(offsets.astype(np.int64, copy=True)).to(device), tuple(uploaded))

    def bucket(self, rows: torch.Tensor, axis: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Gather into a bounded dense kernel input. Row -1 denotes an unused lane."""
        torch._assert_async(((rows >= -1) & (rows < len(self.offsets) - 1)).all(), "invalid packed row")
        safe = rows.clamp_min(0)
        begin = self.offsets[safe]
        end = self.offsets[(safe + 1).clamp_max(len(self.offsets) - 1)]
        length = (end - begin).masked_fill(rows < 0, 0)
        torch._assert_async((length <= len(axis)).all(), "packed row exceeds bucket capacity")
        valid = axis < length[..., None]
        index = torch.where(valid, begin[..., None] + axis + 1, 0)
        return valid, tuple(values[index] for values in self.columns)


    def ragged(self, rows: torch.Tensor, records: int) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Gather exact sequences into one packed stream and its int32 offsets."""
        begin, end = self.offsets[rows], self.offsets[rows + 1]
        cumulative = (end - begin).cumsum(0)
        offsets = torch.nn.functional.pad(cumulative, (1, 0)).to(torch.int32)
        positions = torch.arange(records, device=rows.device)
        owner = torch.searchsorted(cumulative, positions, right=True)
        index = begin[owner] + positions - offsets[owner] + 1  # zero record is reserved
        return offsets, tuple(values[index] for values in self.columns)

@dataclass(frozen=True)
class OwnerRows:
    """Static input for an update that gathers a resident owner-visit tape."""

    size: int

    def layout(self):
        return batchbuf.layout({"visits": (np.int32, (self.size,))})

    def views(self, buffer):
        layout, _ = self.layout()
        return batchbuf.views(buffer, layout)


class BucketStep(GraphedStep):
    """Replay a compiled BF16 objective, backward, optimizer and EMA on one fixed bucket."""

    def __init__(self, batch: StaticBatch, objective: Callable, optimizer: torch.optim.AdamW,
                 metrics: torch.Tensor, *, clip: float | None, ema: EMA | None = None,
                 pool: Callable = lambda: None):
        super().__init__(batch, warmup=2, pool=pool)
        if not all(group["fused"] and group["capturable"] for group in optimizer.param_groups):
            raise ValueError("a captured fit requires fused, capturable AdamW")
        if not all(isinstance(group["lr"], torch.Tensor) for group in optimizer.param_groups):
            device_lrs([optimizer])
        self.objective, self.optimizer = objective, optimizer
        self.params = [p for group in optimizer.param_groups for p in group["params"]]
        self.metrics, self.clip, self.ema = metrics, clip, ema

    def _prepare(self):
        self.optimizer.zero_grad(set_to_none=True)

    def _body(self):
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            loss, metrics = self.objective(self.batch.views)
        torch._assert_async(loss.isfinite(), "nonfinite SpecWorld training loss")
        loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.params, self.clip, foreach=True)
        self.optimizer.step()
        if self.ema is not None:
            self.ema.update()
        self.metrics.copy_(metrics.detach())


class FitThroughput:
    """Measure wall from fit entry and CUDA stream spans on sampled warm updates.

    The NVML process samples through nvidia-smi pmon measure kernel activity separately from CUDA event spans.
    A stream span can include launch gaps and is not an occupancy or busy-time estimate.
    """

    def __init__(self):
        self.start = time.perf_counter()
        self.samples: list[tuple[float, float]] = []
        self.observation: tuple[int, float, int] | None = None
        self.busy: list[tuple[float, float]] = []
        self.stop = threading.Event()
        self.poll = threading.Thread(target=self._poll, daemon=True)
        self.poll.start()

    def _poll(self):
        from scripts.host.casmi_admission import parse_pmon

        pid = os.getpid()
        while not self.stop.is_set():
            start = time.monotonic()
            try:
                reading = subprocess.run(["nvidia-smi", "pmon", "-c", "1", "-s", "u"],
                                         text=True, capture_output=True, check=True, timeout=4)
            except (OSError, subprocess.SubprocessError):
                return
            if not self.stop.is_set():
                timestamp = (start + time.monotonic()) / 2
                self.busy.append((timestamp, min(100., parse_pmon(reading.stdout).get(pid, 0.))))
            self.stop.wait(.25)

    def record(self, step: int, start: torch.cuda.Event, finish: torch.cuda.Event, *, warmup: int, graphs: int):
        """Measure wall between completed updates and CUDA span for the sampled update."""
        wall = time.perf_counter()
        previous = self.observation
        self.observation = step, wall, graphs
        if previous is not None:
            previous_step, previous_wall, previous_graphs = previous
            if previous_step >= warmup and previous_graphs == graphs:
                self.samples.append((1000 * (wall - previous_wall) / (step - previous_step),
                                     start.elapsed_time(finish)))

    def record_interval(self, start_wall: float, start: torch.cuda.Event, finish: torch.cuda.Event, steps: int):
        """Measure average wall and CUDA span over a warmed, synchronized replay interval."""
        if steps > 0:
            self.samples.append((1000 * (time.perf_counter() - start_wall) / steps,
                                 start.elapsed_time(finish) / steps))

    def close(self):
        self.stop.set()
        self.poll.join()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def report(self, visits: int, roster_size: int, *, profile: bool = False,
               completed_v4_epoch: bool = False, unit: str = "owner") -> dict:
        wall = time.perf_counter() - self.start
        busy_samples = tuple(value for _, value in self.busy)
        busy = statistics.mean(busy_samples) if busy_samples else None
        epochs = visits / roster_size
        return {
            "fit_wall_s": wall,
            f"{unit}_visits": visits,
            f"epoch_{unit}_count": roster_size,
            "epochs_reached": epochs,
            "completed_v4_epoch": completed_v4_epoch,
            "v4_epoch_equivalents": visits / V4_EPOCH_OWNERS if unit == "owner" else None,
            "samples_per_second": visits / wall,
            "peak_vram_gib": torch.cuda.max_memory_reserved() / 2**30,
            "gpu_busy_pct": busy,
            "gpu_busy_samples": len(busy_samples),
            "warm_wall_ms": statistics.median(x[0] for x in self.samples) if self.samples else None,
            "warm_cuda_ms": statistics.median(x[1] for x in self.samples) if self.samples else None,
            "warm_timing_intervals": len(self.samples),
            "measurement_scope": {
                "gpu_busy_pct": "NVML trainer process from fit entry",
                "peak_vram_gib": "PyTorch allocator reserve",
                "warm_wall_ms": "wall per update between completed observations",
                "warm_cuda_ms": "CUDA stream span",
            },
            "throughput_target_met": None if profile else (
                completed_v4_epoch and roster_size == V4_EPOCH_OWNERS
                and visits >= V4_EPOCH_OWNERS and wall <= V4_FIT_LIMIT_S
                and busy is not None and busy >= V4_MIN_GPU_BUSY_PCT
            ),
        }

    def packed_report(self, warm_windows: list[tuple[float, float, int, float]]) -> dict:
        """Report captured-window step times and independently sampled fit/process GPU activity."""
        busy = tuple(self.busy)
        warm_busy = [value for at, value in busy if any(start <= at < start + wall
                                                       for start, wall, _, _ in warm_windows)]
        steps = sum(steps for _, _, steps, _ in warm_windows)
        wall = sum(wall for _, wall, _, _ in warm_windows)
        cuda_ms = sum(cuda_ms for _, _, _, cuda_ms in warm_windows)
        return {
            "fit_wall_s": time.perf_counter() - self.start,
            "gpu_busy_pct": statistics.mean(value for _, value in busy) if busy else None,
            "gpu_busy_samples": len(busy),
            "warm_gpu_busy_pct": statistics.mean(warm_busy) if warm_busy else None,
            "warm_gpu_busy_samples": len(warm_busy),
            "warm_wall_ms_per_step": 1000 * wall / steps if steps else None,
            "warm_cuda_ms_per_step": cuda_ms / steps if steps else None,
            "warm_device_interval_share": cuda_ms / (1000 * wall) if wall else None,
            "warm_window_steps": steps,
        }
