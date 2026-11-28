"""Physical and generated-role alignment for the signed Judge provider."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi.specworld.contracts import PhysicsOut, SpecAnalogBatch
from scripts.specworld.judge_panels import _acquisitions, _join_tiles, _native_roles, _slot_tile
from scripts.specworld.physics_data import Caps


@dataclass(frozen=True)
class _WithDomain(SpecAnalogBatch):
    scan_domain: torch.Tensor | None = None


class _Spectra:
    def peak_width(self, scans):
        return 3

    def batch(self, scans, width):
        masses = {5: [10., 11.], 8: [14.], 13: [20., 21., 22.]}
        b = len(scans)
        mz = torch.zeros((b, width), dtype=torch.float64)
        valid = torch.zeros((b, width), dtype=torch.bool)
        for i, scan in enumerate(scans):
            values = masses[scan]
            mz[i, :len(values)] = torch.tensor(values)
            valid[i, :len(values)] = True
        coords = torch.tensor(scans)[:, None]
        ce = coords[..., None].float().expand(b, 1, 6)
        spec = _WithDomain(
            mz, mz.float(), torch.zeros_like(mz, dtype=torch.long), valid,
            coords, ce[..., :3], 100. + coords, torch.ones_like(coords), scan_domain=coords + 7,
        )
        return spec, coords[..., None], coords, ce, torch.stack((mz, mz * 2), dim=-1).float()


def test_native_roles_keep_equivalent_drawings_and_bind_exact_physics_rows():
    rows = pl.DataFrame({
        "bag_id": [1, 1, 1], "qid": [9, 9, 9], "ik14": ["x", "y", "z"],
        "row": [4, 5, 6], "key": ["truth", "truth", "other"], "formula": ["C3H8"] * 3,
        "rank": [2, 1, 3], "forward_v4": [-1., -2., -3.], "scan_count": [2, 2, 2],
    })
    panel = SimpleNamespace(name="np500-table", rows=rows)
    queries = pl.DataFrame({"qid": [9, 10], "truth_key": ["truth", "absent"]})
    physics = rows.with_columns(physics=pl.Series([-4., -5., -6.])).reverse()
    slate = _native_roles(panel, queries, physics)
    assert slate.select("ik14", "slot", "is_true", "baseline", "forward_v4").rows() == [
        ("y", 0, True, -5., -2.), ("x", 1, True, -4., -1.), ("z", 2, False, -6., -3.),
    ]
    with pytest.raises(ValueError, match="physical row sets"):
        _native_roles(panel, queries, physics.with_columns(pl.lit(4).alias("scan_count")))


def test_candidate_tiles_rejoin_native_order_and_pad_all_evidence_fields():
    def tile(scores):
        value = torch.tensor([scores], dtype=torch.float32)
        peak = value.unsqueeze(-1).expand(-1, -1, 2)
        atom = value.unsqueeze(-1).expand(-1, -1, 3)
        return PhysicsOut(value, value, value, peak, peak, atom, value)

    result = _join_tiles([tile([9, 7]), tile([8])], torch.tensor([1, 2, 0]), 4)
    result.validate(1, 4, 2, 3)
    assert result.ll_total.tolist() == [[7., 8., 9., 0.]]
    assert result.peak_residual[0].tolist() == [[7., 7.], [8., 8.], [9., 9.], [0., 0.]]
    assert result.atom_error[0, 1].tolist() == [8., 8., 8.]


def test_multiscan_physics_keeps_v3_features_and_scan_domain_aligned():
    spec, delta, charge, ce, features = _acquisitions(
        _Spectra(), [np.array([5, 8]), np.array([13])], Caps(),
    )
    spec.validate()
    assert spec.analog_peak_mz is None
    assert spec.peak_valid.sum(dim=-1).tolist() == [3, 3]
    assert spec.peak_mz[:, :3].tolist() == [[10., 11., 14.], [20., 21., 22.]]
    assert spec.peak_scan_id[:, :3].tolist() == [[0, 0, 1], [0, 0, 0]]
    assert charge.tolist() == [[5, 8], [13, 0]]
    assert delta[..., 0].tolist() == charge.tolist()
    assert spec.scan_domain.tolist() == [[12, 15], [20, 0]]
    assert ce[1, 1].isnan().all()
    assert features[:, :3, 1].tolist() == [[20., 22., 28.], [40., 42., 44.]]
    assert features[:, 3:].count_nonzero() == 0
    with pytest.raises(ValueError, match="signed acquisition"):
        _acquisitions(_Spectra(), [np.empty(0, dtype=np.int64)], Caps())


def test_positioned_roles_keep_generated_truth_and_exclude_wrong_donor_keys():
    queries = pl.DataFrame({"wrong_keys": [["a1", "a2"]]})
    slate = pl.DataFrame({
        "row": [100, 101, 205], "formula": ["C2H4", "C2H4", "C2H4"],
        "key": ["a1", "a2", "true"], "slot_row": [10, 11, 12],
        "is_true": [False, False, True], "from_db": [True, True, False],
    })
    ids, formula, valid, slots, exact, from_db, wrong = _slot_tile(queries, [slate], 4)
    assert ids.tolist() == [[100, 101, 205, 0]]
    assert formula.tolist() == [[0, 0, 0, -1]]
    assert valid.tolist() == [[True, True, True, False]]
    assert slots.tolist() == [[10, 11, 12, -1]]
    assert exact.tolist() == [[False, False, True, False]]
    assert from_db.tolist() == [[True, True, False, False]]
    assert wrong.tolist() == exact.tolist()
    with pytest.raises(ValueError, match="candidate budget"):
        _slot_tile(queries, [slate], 2)
