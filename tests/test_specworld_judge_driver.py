"""Data and evaluation invariants for the SpecWorld judge runner."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi import receipt
from scripts.specworld.train_judge import ComponentFitData, _bind, _summarize


def test_width_bucketing_preserves_selected_owners_and_scans():
    data = ComponentFitData.__new__(ComponentFitData)
    data.owners = np.arange(8)
    data.starts = np.arange(8)
    data.scans = np.arange(8)
    data.counts = np.ones(8, dtype=np.int64)
    data.args = SimpleNamespace(seed=0, atoms=0, fragments=0, peaks=0, batch_size=2, steps=3, candidates=4,
                                bucket_fragments=False)
    data.data = SimpleNamespace(
        owners=np.arange(100, 108),
        wrong_scan=np.arange(8)[::-1],
        spectra=SimpleNamespace(store=SimpleNamespace(peak_off=np.arange(9) * 16)),
        _select_slates=lambda owners, rivals: owners,
        _slate_widths=lambda owners: (owners, owners // 3),
        _batch=lambda indices, scans, rivals, caps, slates=None: (
            indices if slates is None else slates[indices], scans,
        ),
    )
    native = list(data._physical(0))
    data.args.bucket_fragments = True
    bucketed = list(data._physical(0))

    def rows(batches):
        return sorted((owner, i, scan) for owners, (indices, scans) in batches
                      for owner, i, scan in zip(owners, indices, scans, strict=True))

    assert len(native) == len(bucketed) == 3
    assert rows(native) == rows(bucketed)


def test_plan_binding_checks_digest_and_seal(tmp_path: Path) -> None:
    artifact = tmp_path / "table"
    artifact.write_bytes(b"bound")
    binding = {"path": str(artifact), "digest": receipt.file_digest(artifact)}
    assert _bind(binding) == artifact
    artifact.write_bytes(b"other")
    with pytest.raises(ValueError, match="changed registered input"):
        _bind(binding)
    with pytest.raises(ValueError, match="sealed H2"):
        _bind({"path": str(tmp_path / "h2_frozen_fixture" / "missing")})


def test_score_summary_keeps_unreached_and_collapses_duplicate_true_roles() -> None:
    query = pl.DataFrame({
        "qid": [1, 2], "family": [0, 1], "heavy": [True, False], "p_absent": [.2, .9],
    })
    rows = pl.DataFrame({
        "qid": [1, 1, 1, 2], "ik14": ["db", "gen", "rival", "wrong"],
        "key": ["target", "target", "other", "wrong"],
        "is_true": [True, True, False, False], "spec_logits": [0., 2., 1., 3.],
        "total_logits": [0., 2., 1., 3.], "baseline": [1., 0., 2., 3.],
    })
    report = _summarize(rows, query, pl.Series("qid", [1]))
    assert report["all"]["n"] == 2
    assert report["all"]["truth_reached"] == 1
    assert report["all"]["spec_logits"]["mrr25"] == .5
    assert report["all"]["baseline"]["mrr25"] == .25
    assert report["all"]["brier_absent"] == pytest.approx(.025)
    assert report["shared_top5_same_formula"]["spec_logits"]["strict_top5"] == 1


def test_wl_adapter_projects_cached_native_bonds_and_keeps_padding_zero() -> None:
    import numpy as np

    from casmi.chem import ELEMENTS
    from casmi.molstore import MAX_K
    from scripts.specworld.judge_graphs import WLGraphFragments
    from scripts.specworld.physics_data import Caps

    class FixtureStore:
        atom_feat = np.array([[0] * 9, [1] * 9, [0] * 9], dtype=np.int8)
        code_off = np.array([0, 9, 18])
        code = np.zeros(18, dtype=np.uint8)

        def atoms(self, row):
            return self.atom_feat if row == 0 else self.atom_feat[::-1]

        def bond_arrays(self, row):
            # Reversal permutes the same labeled molecular graph.
            endpoints = [[0, 1], [1, 2]] if row == 0 else [[2, 1], [1, 0]]
            return np.asarray(endpoints), np.asarray([[1], [2]])

        def fragments(self, row):
            return (np.array([7], dtype=np.uint64), np.zeros(1, dtype=np.uint64),
                    np.zeros(1, dtype=np.int8), np.full((1, MAX_K), -1, dtype=np.int16), np.zeros(1, dtype=np.int32))

        def formula_table(self, row):
            return np.zeros((1, len(ELEMENTS)), dtype=np.int16), np.ones(1)

    graph = WLGraphFragments(FixtureStore(), max_cuts=3)
    rows = np.array([[0, 1, 0]])
    formulas = np.array([[0, 0, -1]])
    valid = np.array([[True, True, False]])
    batch, _ = graph.batch(rows, formulas, valid, Caps(atoms=4, wl_radii=3))
    assert batch.frag_valid[0, :2, 0].all()
    assert not batch.frag_valid[0, 2].any()
    hashes = batch.wl_hash.numpy()
    np.testing.assert_array_equal(hashes[0, 0, :3], hashes[0, 1, :3][::-1])
    assert np.any(hashes[0, 0, :3])
    assert not hashes[0, 2].any()
    assert not hashes[..., 3, :].any()
    graph.batch(rows, formulas, valid, Caps(atoms=4, wl_radii=3))
    assert graph.wl_record.cache_info().hits == 2


def test_component_held_roles_do_not_duplicate_keys_or_select_by_truth():
    from types import SimpleNamespace

    from scripts.specworld.judge_panels import Generated, _roles

    panel = SimpleNamespace(
        rows=pl.DataFrame({
            "qid": [1, 1, 1], "ik14": ["draw1", "alias", "draw2"], "key": ["A", "A", "B"],
            "formula": ["C", "C", "F"], "row": [1, 2, 3], "rank": [1, 2, 3],
            "forward_v4": [1., 2., 3.],
        }),
        graph=SimpleNamespace(store=SimpleNamespace(atom_off=[0, 2, 4, 6, 8])),
    )
    gen = Generated(pl.DataFrame({
        "qid": [1, 1], "key": ["A", "C"], "ik14": ["dup", "novel"],
        "formula": ["C", "C"], "row": [9, 8], "gen_rank": [0, 1],
    }), SimpleNamespace(), {})
    query = pl.DataFrame({"qid": [1], "truth_key": ["C"]})
    roles = _roles(panel, query, gen, db_count=2, gen_count=1)
    assert roles.select("key", "row", "from_db", "is_true", "slot").rows() == [
        ("A", 1, True, False, 0), ("B", 3, True, False, 1), ("C", 12, False, True, 2),
    ]


def test_component_compacts_multiscan_peaks_without_moving_acquisition_identity():
    from types import SimpleNamespace

    from casmi.forward.data import N_PEAK_FEATURES
    from casmi.specworld.contracts import SpecAnalogBatch
    from scripts.specworld.judge_panels import _acquisition
    from scripts.specworld.physics_data import Caps

    class SpectraFixture:
        def peak_width(self, rows):
            return 3

        def batch(self, scans, width):
            mz = torch.zeros(2, width)
            mz[0, :2] = torch.tensor([10., 12.])
            mz[1, :1] = torch.tensor([20.])
            meta = torch.tensor([[1], [2]])
            ce = torch.arange(6.).reshape(2, 1, 3)
            spec = SpecAnalogBatch(
                mz, mz / 20, torch.zeros_like(mz, dtype=torch.long), mz > 0,
                meta, ce, meta.float() * 100, torch.ones_like(meta),
            )
            features = torch.zeros(2, width, N_PEAK_FEATURES)
            return spec, meta.unsqueeze(-1), meta, ce, features

    panel = SimpleNamespace(spectra=SpectraFixture())
    spectrum, delta, charge, ce, features = _acquisition(panel, np.array([11, 12]), Caps())
    assert features.shape == (1, spectrum.peak_mz.shape[1], N_PEAK_FEATURES)
    assert spectrum.peak_mz[spectrum.peak_valid].tolist() == [10., 12., 20.]
    assert spectrum.peak_scan_id[spectrum.peak_valid].tolist() == [0, 0, 1]
    assert spectrum.scan_pmz.tolist() == [[100., 200.]]
    assert delta.shape == (1, 2, 1)
    assert charge.tolist() == [[1, 2]]
    assert ce.shape == (1, 2, 3)


def test_component_scan_tiles_keep_peak_coordinates_and_exposure_means():
    from casmi.specworld.contracts import PhysicsOut, SpecAnalogState
    from scripts.specworld.judge_panels import _merge_views

    def view(value: float, valid: list[bool]):
        peaks = torch.full((1, len(valid), 2), value)
        scalar = torch.tensor([[value]])
        peak = scalar[..., None].expand(1, 1, len(valid))
        return (
            SpecAnalogState(peaks, peaks[:, 0], peaks, peaks.repeat(1, 1, 2), torch.tensor([valid]),
                            peaks[..., 0], peaks[..., 0], torch.ones(1)),
            PhysicsOut(scalar, scalar, scalar, peak, -peak, scalar[..., None], scalar),
        )

    spec, result = _merge_views([view(2., [True, False]), view(5., [True, True])], [1, 3])
    torch.testing.assert_close(spec.h_query, torch.full((1, 2), 4.))
    assert spec.peak_valid.tolist() == [[True, False, True, True]]
    assert result.peak_hit_prob.tolist() == [[[2., 2., 5., 5.]]]
    torch.testing.assert_close(result.ll_total, torch.tensor([[4.25]]))
    torch.testing.assert_close(result.atom_error, torch.tensor([[[4.25]]]))
