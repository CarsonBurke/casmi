import pytest

from scripts.iso_unfreeze.trace_read import summarize


def event(cat, name, ts, dur, correlation=None):
    return {"ph": "X", "cat": cat, "name": name, "ts": ts, "dur": dur, "pid": 1, "tid": 7,
            "args": {"correlation": correlation}}


def test_trace_counts_interval_union_and_enqueue_gaps():
    events = [
        event("user_annotation", "iso-unfreeze/trace-window", 1000, 10000),
        event("user_annotation", "iso-unfreeze/axial", 1000, 6000),
        event("cuda_runtime", "cudaLaunchKernel", 2000, 100, 1),
        event("cuda_runtime", "cudaLaunchKernel", 3000, 100, 2),
        event("cuda_runtime", "cudaLaunchKernel", 6000, 100, 3),
        event("kernel", "first", 2500, 2000, 1),
        event("kernel", "overlap", 3500, 1000, 2),
        event("kernel", "last", 7000, 1000, 3),
        event("gpu_memcpy", "H2D", 2000, 1000),
    ]
    result = summarize(events)
    assert result["kernel_busy_share"] == .3
    assert result["kernel_or_transfer_busy_ms"] == 3.5
    assert result["phases"]["axial"] == {"kernels": 3, "kernel_busy_ms": 3.0}
    assert result["preceding_kernel_gap_ms"] == {"before_enqueue": 2.5, "after_enqueue": 1.5}


def test_trace_with_no_cuda_kernels_refuses_a_zero_busy_measurement():
    with pytest.raises(ValueError, match="unmeasured"):
        summarize([event("user_annotation", "iso-unfreeze/trace-window", 1, 3)])
