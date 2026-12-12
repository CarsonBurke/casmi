"""Report recorded CASMI job resources from the repository root. No model imports or tape reads."""

import json
import math
from pathlib import Path

# Freeze the read set. Never follow paths in receipts or discover new holdouts.
SLATE = "v34_slate_20261211"
JOBS = {
    f"{SLATE}/physics": "casmi.v34.slate-physics.v1",
    f"{SLATE}/physics_domains": "casmi.v34.slate-physics-domains.v1",
    **{
        f"{SLATE}/{name}": "casmi.v34.slate-scores.v1"
        for name in ("model", "model_domains", "combined", "combined_domains")
    },
    "v35_choices_20261211": "casmi.v35.fit.v1",
    "v35_provenance_20261211/fit": "casmi.v35.uniform-grid.v1",
    "v35_provenance_20261211/held": "casmi.v35.uniform-grid.v1",
    "v35_hold_controls_20261211": None,
}


def seconds(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("expected positive finite seconds")
    return value


def count(value):
    if type(value) is not int or value < 0:
        raise ValueError("expected nonnegative integer count")
    return value


def traffic(real, packed, passes, duration):
    """The trainer's padded_* counts include real cells."""
    extra = count(packed) - count(real)
    if extra < 0 or not packed:
        raise ValueError("invalid packed size")
    return dict(
        real=real * passes,
        padding=extra * passes,
        padding_fraction=extra / packed,
        real_per_s=real * passes / duration,
        padding_per_s=extra * passes / duration,
        packed_per_s=packed * passes / duration,
    )


def training(r):
    epochs = count(r["epochs"])
    arms = r["arms"]
    if not epochs or not arms or len(set(arms)) != len(arms) or set(arms) != set(r["stats"]):
        raise ValueError("incomplete training receipt")
    times = {arm: seconds(r["stats"][arm]["train_s"]) for arm in arms}

    def rates(duration, passes):
        return {unit: traffic(r[unit], r["padded_" + unit], passes, duration) for unit in ("slots", "ions")}

    total = sum(times.values())
    elapsed = seconds(r["elapsed_s"])
    load = seconds(r["load_s"])
    if total + load > elapsed:
        raise ValueError("training and loading exceed elapsed time")
    passes = epochs * len(arms)
    return dict(
        epochs_per_arm=epochs,
        batches_per_epoch=count(r["batches"]),
        load_s=load,
        load_fraction=load / elapsed,
        arms={arm: dict(train_s=t, **rates(t, epochs)) for arm, t in times.items()},
        training=dict(train_s=total, **rates(total, passes)),
        end_to_end=dict(elapsed_s=elapsed, **rates(elapsed, passes)),
    )


def summarize(job, r):
    schema = JOBS[job]
    if r.get("schema") != schema:
        raise ValueError(f"unexpected schema for {job}")
    run = r.get("run", r)
    result = dict(
        process_peak_rss_gib=r.get("usage", {}).get("peak_rss_gb"),
        gpu_peak_allocated_gib=run.get("peak_cuda_gib", run.get("allocated_gib")),
        gpu_peak_reserved_gib=run.get("peak_reserved_gib", run.get("reserved_gib")),
    )
    scope = r.get("scope", {})
    if scope.get("samples"):
        result["sampled_cgroup"] = dict(
            anon_peak_gib=scope["anon_peak_gb"],
            samples=scope["samples"],
            interval_s=scope["sampled_every_s"],
            dedicated=scope["dedicated"],
        )
    if schema == "casmi.v35.fit.v1":
        result.update(training(r))
    elif schema in (
        "casmi.v35.uniform-grid.v1",
        "casmi.v34.slate-physics.v1",
        "casmi.v34.slate-physics-domains.v1",
    ):
        # Only fresh model calls are inside score_s. Published axes include archive reuse.
        if schema == "casmi.v35.uniform-grid.v1":
            fresh = count(r["multiway"])
        else:
            fresh = count(r["n_forward_instances"])
            if fresh + count(r["reuse"]) != r["instances"]:
                raise ValueError("inconsistent forward census")
            result["load_s"] = run["load_s"]
        duration = seconds(run["score_s"])
        result["forward"] = dict(score_s=duration, fresh_instances=fresh, fresh_per_s=fresh / duration)
    return result


def report(root=Path("data/tmp")):
    jobs = {}
    for job in JOBS:
        path = root / job / "receipt.json"
        jobs[str(path)] = summarize(job, json.loads(path.read_bytes()))
    return dict(
        scope="Single recorded runs. Null means unreported. No imputed timings or pooled prediction rates.",
        training_units="Input cells across epochs. Padding fraction uses packed cells. Arm times include setup.",
        jobs=jobs,
    )


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
