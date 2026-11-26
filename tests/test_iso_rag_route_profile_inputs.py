import json
from types import SimpleNamespace

import pytest
import torch

from casmi import receipt
from casmi.isoformer.library_routes import NativeRouteIndex
from casmi.isoformer.library_topology import AlignedSiteWeights
from casmi.omni.contracts import EdgeTable
from scripts.iso_rag import route_profile_inputs as profile


@pytest.fixture
def route_batch():
    peak = torch.tensor([0, 0, 2, 3, 4])
    row = torch.tensor([0, 1, 2, 0, 3])
    zeros = torch.zeros_like(peak)
    table = EdgeTable(peak, row, zeros, zeros, zeros.float(), zeros.float(), zeros.float(),
                      zeros.float(), torch.tensor(4))
    routes = NativeRouteIndex(torch.tensor([0, 1, 2]), torch.tensor([0, 1, 2]),
                              torch.tensor([0, 1, 2]), torch.tensor(3))
    backbone = SimpleNamespace(
        table=table,
        fragment_routes=routes,
        frag_lo=torch.tensor([1, 2, 4]),
        frag_hi=torch.zeros(3, dtype=torch.long),
        formula_vec=torch.zeros(3, 16),
        row_state=torch.zeros(3, 2),
        peak_w=torch.ones(4),
        peak_spec=torch.arange(4),
    )
    bag = SimpleNamespace(
        inst_peak=torch.tensor([[[0, 1, 2, -1, 3]]]),
        valid=torch.tensor([[True, True, True, True, False]]),
        cand_valid=torch.tensor([[True]]),
    )
    weights = AlignedSiteWeights(
        torch.tensor([[[[1, 0]]]]),
        torch.tensor([[[[2, 0]]]]),
        torch.ones(1, 1, 1, dtype=torch.bool),
        torch.tensor([[[[1.0], [1.0], [0.0], [1.0], [1.0]]]]),
        torch.zeros(1, 1, 5, 1),
    )
    readout = SimpleNamespace(eval=lambda: readout, aligned_site_weights=lambda *_: weights)
    geometry = {"bag_ids": [90], "instances": 4, "native_edges": 4, "physical_scans": 4}
    return (backbone, bag, None, geometry), readout


def test_profile_case_keeps_signed_native_matches_and_compact_copies(route_batch):
    batch, readout = route_batch
    case = profile.profile_case("fit", batch, readout)

    assert case["active"].tolist() == [[[True, False, False, False, False]]]
    assert case["formula_stride"] == 3
    assert case["inst_peak"].shape == (1, 1, 5)
    assert case["table_row"].tolist() == [0, 1, 2, 0]
    assert case["pi"].tolist() == [0.5, 0.5, 1.0, 1.0]
    assert case["table_row"].untyped_storage().nbytes() == 4 * case["table_row"].element_size()
    batch[0].table.table_row[0] = 2
    assert case["table_row"][0].item() == 0


def test_export_uses_prior_scope_and_writes_weights_only_archive(tmp_path, monkeypatch, route_batch):
    batch, readout = route_batch
    data = tmp_path / "data"
    prev = data / profile.DOSE_ROOT
    prev.mkdir(parents=True)
    panel = {"groups": 16, "p_max": 160, "s_max": 12}
    backbone = {"sha256": "test", "bytes": 12}
    dose = {"format": "iso-rag-route-dose-v1", "lane": "fit", "backbone": backbone,
            "panel": panel, "batches": [{"geometry": batch[3]}]}
    (prev / "fit.json").write_text(json.dumps(dose))

    monkeypatch.setattr(profile, "INDEPENDENT", ("fit",))
    monkeypatch.setattr(profile, "load_dose_backbone", lambda _: (None, backbone))
    monkeypatch.setattr(profile, "LibraryTopologyReadout", lambda: readout)
    monkeypatch.setattr(profile, "lane_batches", lambda *_, **__: (panel, iter([batch])))

    out = tmp_path / "fixtures" / "geometry.pt"
    report = profile.prepare(data, out)
    packed = torch.load(out, map_location="cpu", weights_only=True)
    assert packed["format"] == profile.FORMAT
    assert packed["cases"][0]["lane"] == "fit"
    assert report["artifact"] == receipt.file_digest(out)
    assert report["panels"]["fit"]["dose_receipt"] == receipt.file_digest(prev / "fit.json")
    assert json.loads(out.with_suffix(".json").read_text()) == report
    with pytest.raises(FileExistsError):
        profile.prepare(data, out)

    dose["batches"] = [{"geometry": batch[3] | {"native_edges": 3}}]
    (prev / "fit.json").write_text(json.dumps(dose))
    with pytest.raises(ValueError, match="counted profile batch differs"):
        profile.prepare(data, out.with_name("incoherent.pt"))
