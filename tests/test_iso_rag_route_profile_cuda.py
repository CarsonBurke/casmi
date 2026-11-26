import pytest
import torch
from torch.profiler import ProfilerActivity

from casmi import receipt
from scripts.iso_rag import route_profile_cuda as runner


def _row():
    return {
        "lane": "fit", "geometry": {"fixture": 1}, "formula_stride": 1,
        "row_key": torch.tensor([0]), "pair_row": torch.tensor([0], dtype=torch.int32),
        "pair_frag": torch.tensor([0], dtype=torch.int32), "n_pairs": torch.tensor(1),
        "frag_lo": torch.tensor([1]), "frag_hi": torch.tensor([0]),
        "peak_spec": torch.tensor([0]), "table_row": torch.tensor([0]),
        "dead": torch.tensor([0]), "real": torch.tensor([True]), "pi": torch.tensor([1.]),
        "inst_peak": torch.tensor([[[0]]]), "active": torch.tensor([[[True]]]),
        "core": torch.tensor([[[[1, 0]]]]), "modified": torch.tensor([[[[0, 0]]]]),
        "pair_valid": torch.tensor([[[True]]]),
    }


def test_route_profile_replays_a_pinned_case_with_bitwise_vjp(tmp_path):
    path = tmp_path / "cases.pt"
    torch.save({"cases": [_row()]}, path)
    with pytest.raises(ValueError, match="pinned SHA-256"):
        runner.load_cases(path, "0" * 64)
    rows, digest = runner.load_cases(path, receipt.file_digest(path)["sha256"])
    assert digest["bytes"] == path.stat().st_size
    groups = runner.prepare_groups([runner.make_case(rows[0], torch.device("cpu"))])
    assert {group: cases[0].cached.selected.numel() for group, cases in groups.items()} == {
        "fit/supported": 1, "fit/masked-null": 0,
    }
    case = groups["fit/supported"][0]
    value, gradient = runner.replay(case, native=True, vjp=True)
    torch.testing.assert_close(value, torch.tensor([[1., 0.]]))
    torch.testing.assert_close(gradient, torch.tensor([1 / 17]))
    value, gradient = runner.replay(groups["fit/masked-null"][0], native=True, vjp=True)
    assert torch.count_nonzero(value) == torch.count_nonzero(gradient) == 0


def test_route_profile_attributes_disjoint_operator_calls_on_cpu():
    groups = runner.prepare_groups([runner.make_case(_row(), torch.device("cpu"))])
    report = runner._operator_profile(groups, [ProfilerActivity.CPU])
    assert report["unscoped_runtime_sync_calls"] == 0
    results = report["groups"]
    for group, calls in (("fit/supported", (2, 2, 1)), ("fit/masked-null", (1, 0, 0))):
        row = results[group]
        assert tuple(row["operators"][name]["calls"] for name in runner.OPS) == calls
        assert row["trace_cpu_us"] >= sum(values["inclusive_cpu_us"] for values in row["operators"].values())
