import json

import pytest

from scripts.v34.resource_report import SLATE, summarize

FIT = "v35_choices_20261211"


def fit():
    return dict(
        schema="casmi.v35.fit.v1",
        epochs=2,
        batches=1,
        slots=8,
        padded_slots=10,
        ions=30,
        padded_ions=30,
        arms=["a", "b"],
        stats={"a": {"train_s": 1, "loss": ["private"]}, "b": {"train_s": 3}},
        elapsed_s=8,
        load_s=3,
        allocated_gib=1,
        reserved_gib=2,
        usage={"peak_rss_gb": 4},
        scope=dict(anon_peak_gb=3, samples=7, sampled_every_s=0.5, dedicated=False),
    )


def test_training_uses_total_work_over_total_time():
    out = summarize(FIT, fit())
    assert out["training"]["slots"] == dict(
        real=32, padding=8, padding_fraction=0.2, real_per_s=8, padding_per_s=2, packed_per_s=10
    )
    assert out["arms"]["a"]["slots"]["real_per_s"] == 16
    assert out["training"]["ions"]["padding"] == 0
    assert out["end_to_end"]["slots"]["real_per_s"] == 4
    assert out["load_fraction"] == 3 / 8
    assert out["gpu_peak_allocated_gib"] == 1
    assert out["gpu_peak_reserved_gib"] == 2
    assert out["sampled_cgroup"]["anon_peak_gib"] == 3
    assert out["process_peak_rss_gib"] == 4
    assert "private" not in json.dumps(out)


@pytest.mark.parametrize(
    "change",
    [
        dict(padded_slots=7),
        dict(epochs=False),
        dict(arms=["a"]),
        dict(elapsed_s=5),
        dict(load_s=float("nan")),
        dict(stats={"a": {"train_s": 0}, "b": {"train_s": 1}}),
    ],
)
def test_invalid_training(change):
    with pytest.raises(ValueError):
        summarize(FIT, fit() | change)


def test_forward_excludes_reused_work_and_load():
    r = dict(
        schema="casmi.v34.slate-physics.v1",
        instances=100,
        n_forward_instances=20,
        reuse=80,
        run=dict(score_s=2, load_s=3, peak_cuda_gib=2.5, peak_reserved_gib=4),
    )
    out = summarize(f"{SLATE}/physics", r)
    assert out["forward"]["fresh_per_s"] == 10
    assert out["process_peak_rss_gib"] is None
    assert out["gpu_peak_allocated_gib"] == 2.5
    with pytest.raises(ValueError):
        summarize(f"{SLATE}/physics", r | dict(reuse=79))


def test_grid_and_untimed_prediction():
    grid = dict(schema="casmi.v35.uniform-grid.v1", multiway=12, score_s=3)
    out = summarize("v35_provenance_20261211/held", grid)
    assert out["forward"]["fresh_per_s"] == 4
    assert out["gpu_peak_allocated_gib"] is None
    model = dict(schema="casmi.v34.slate-scores.v1", instances=100, usage={"cpu_s": 2})
    assert "forward" not in summarize(f"{SLATE}/model_domains", model)
