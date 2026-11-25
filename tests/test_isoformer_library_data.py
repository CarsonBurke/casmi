import dataclasses
import json

import numpy as np
import pytest
import torch

from casmi import receipt
from casmi.isoformer.data import PrecomputedBagCPU
from casmi.isoformer.library import DONOR_FEATURES, PAIR_FEATURES, PEAK_FEATURES
from casmi.isoformer.library_data import SPECTRA_INPUTS, LibrarySidecar, move_library

BIG = (1 << 60) + 7


def _sidecar():
    return LibrarySidecar(
        bag_ids=np.array([3, BIG]),
        donor=np.broadcast_to(np.array([1, 2], np.float16)[:, None, None], (2, 2, DONOR_FEATURES)),
        candidate_keys=np.array([[3, 99], [BIG, 11], [BIG, 99]]),
        pair=np.broadcast_to(np.array([5, 7, 9], np.float32)[:, None, None], (3, 2, PAIR_FEATURES)),
        same_key=np.array([[True, False], [False, False], [False, True]]),
        scan_keys=np.array([[3, 17], [BIG, 17], [BIG, 27]]),
        scan_sizes=np.array([3, 3, 3], dtype=np.int16),
        peak_keys=np.array([[3, 17, 2], [BIG, 17, 2], [BIG, 27, 0]]),
        peak=np.broadcast_to(np.array([21, 24, 31], np.float16)[:, None, None], (3, 2, PEAK_FEATURES)),
        peak_valid=np.array([[True, False], [True, True], [False, True]]),
        direct=np.array([[True, False], [True, True], [False, False]]),
    )


def _pre():
    valid = torch.tensor([[True, True, True], [True, False, False], [False, False, False]])
    z = torch.zeros_like(valid, dtype=torch.long)
    return PrecomputedBagCPU(
        bag_up=z.clone(), bag_valid=valid,
        bag_scan_idx=torch.tensor([[1, 0, 0], [0, 0, 0], [9, 9, 9]]),
        bag_local_pos=torch.tensor([[2, 0, 1], [2, 9, 9], [9, 9, 9]]),
        bag_rank_frac=z.float(), bag_log_rank=z.float(),
        scan_slot=torch.tensor([[2, 1], [0, 99], [99, 99]]),
        scan_valid=torch.tensor([[True, True], [True, False], [False, False]]),
        all_slot=torch.tensor([[1, 2], [0, 99], [99, 99]]),
        all_valid=torch.tensor([[True, True], [True, False], [False, False]]),
        n_scans_total=torch.tensor([2., 1., 0.]), n_inst=2, max_atoms=4,
    )


def _assemble(sidecar=None, pre=None, candidates=None):
    if sidecar is None:
        sidecar = _sidecar()
    if candidates is None:
        candidates = np.array([[99, 11], [99, -1], [-1, -1]])
    return sidecar.assemble(np.array([BIG, 3, -1]), candidates, np.array([17, 17, 27]),
                            _pre() if pre is None else pre)


def test_library_projection_uses_bag_physical_scan_and_native_peak_and_candidate_order():
    out = _assemble()
    # Different bags can have the same physical scan and candidate source row.
    assert out.peak[:, :, 0, 0].tolist() == [[24, 31, 0], [21, 0, 0], [0, 0, 0]]
    assert out.donor[:, 0, 0].tolist() == [2, 1, 0]
    assert out.pair[:, :, 0, 0].tolist() == [[9, 7], [5, 0], [0, 0]]
    assert out.same_key.tolist() == [
        [[False, True], [False, False]], [[True, False], [False, False]], [[False, False], [False, False]],
    ]
    assert out.peak_valid[0].tolist() == [[True, True], [False, True], [False, False]]
    assert out.direct[0].tolist() == [[True, True], [False, False], [False, False]]
    assert out.peak.dtype == torch.float16 and out.pair.dtype == torch.float32


def test_missing_sparse_rows_are_zero_but_wrong_physical_coordinates_raise():
    sidecar = _sidecar()
    empty = dataclasses.replace(sidecar, peak_keys=sidecar.peak_keys[:0], peak=sidecar.peak[:0],
                                peak_valid=sidecar.peak_valid[:0], direct=sidecar.direct[:0])
    out = _assemble(empty)
    assert out.peak.count_nonzero() == out.peak_valid.count_nonzero() == out.direct.count_nonzero() == 0

    pre = _pre()
    pre.all_slot[1, 1] = 2
    pre.all_valid[1, 1] = True
    with pytest.raises(ValueError, match=r"query scan missing.*\[3, 27\]"):
        _assemble(pre=pre)

    pre = _pre()
    pre.bag_local_pos[0, 0] = 3
    with pytest.raises(ValueError, match="outside"):
        _assemble(pre=pre)

    with pytest.raises(ValueError, match="candidate missing"):
        _assemble(candidates=np.array([[42, 11], [99, -1], [-1, -1]]))


def test_rejects_ambiguous_physical_key_or_nonphysical_direct_mask():
    sidecar = _sidecar()
    key = sidecar.candidate_keys.copy()
    key[2] = key[1]
    with pytest.raises(ValueError, match="unique"):
        dataclasses.replace(sidecar, candidate_keys=key)
    with pytest.raises(ValueError, match="valid measured"):
        dataclasses.replace(sidecar, direct=~sidecar.peak_valid)


def _signed(sidecar, tmp_path, version):
    spectra = tmp_path / "spectra"
    graph = tmp_path / "graph"
    pack = tmp_path / "pack"
    for path in (spectra, graph, pack):
        path.mkdir()
    input_paths = [tmp_path / name for name in ("bags.parquet", "lists_s3.parquet")]
    input_paths += [spectra / name for name in SPECTRA_INPUTS]
    for path in input_paths:
        path.write_bytes(b"fixture")
    (graph / "packed.json").write_text('{"rows_id":"fixture"}')
    input_paths.append(graph / "packed.json")
    for field in dataclasses.fields(sidecar):
        array = getattr(sidecar, field.name)
        if array is not None:
            np.save(pack / f"{field.name}.npy", array, allow_pickle=False)
    manifest = {
        "format": f"iso-rag-sidecar-v{version}",
        "width": sidecar.donor.shape[1],
        "peak_width": sidecar.peak.shape[1],
        "inputs": {str(path.relative_to(tmp_path)): receipt.file_digest(path) for path in input_paths},
        "outputs": {path.name: receipt.file_digest(path) for path in pack.glob("*.npy")},
    }
    receipt.write(pack / "manifest.json", manifest)
    return pack, spectra, graph, manifest


def test_wide_sidecar_signs_widths_and_presence_and_projects_native_peak_prefix(tmp_path):
    legacy = _sidecar()
    width = 25
    peak_width = 2
    tail = width - peak_width
    present = np.array([[True, False, *([False] * tail)], [True, True, *([False] * (tail - 1)), True]])
    wide = dataclasses.replace(
        legacy, donor=np.pad(legacy.donor, ((0, 0), (0, tail), (0, 0))),
        pair=np.pad(legacy.pair, ((0, 0), (0, tail), (0, 0))),
        same_key=np.pad(legacy.same_key, ((0, 0), (0, tail))), donor_present=present,
    )
    wide.donor[1, -1, 0] = 0.75
    wide.pair[2, -1, 0] = 0.8
    exact_tail = wide.same_key.copy()
    exact_tail[2, -1] = True
    with pytest.raises(ValueError, match="exact-key evidence requires"):
        dataclasses.replace(wide, same_key=exact_tail)

    pack, spectra, graph, manifest = _signed(wide, tmp_path, 2)
    with pytest.raises(ValueError, match="requires a model with library_donor_readout"):
        LibrarySidecar.open(pack, tmp_path, spectra, graph, donor_readout=False)
    with pytest.raises(ValueError, match="requires a v3 library sidecar"):
        LibrarySidecar.open(pack, tmp_path, spectra, graph, flash_analog=True)
    old = LibrarySidecar.open(pack, tmp_path, spectra, graph, donor_readout=True, flash_analog=False)
    out = move_library(_assemble(old), "cpu")
    assert out.peak.shape[2] == peak_width and out.pair.shape[2] == width
    assert out.donor_valid[:, -1].tolist() == [True, False, False]
    assert out.donor[0, -1, 0] == 0.75
    assert out.pair[0, 0, -1, 0] == 0.8
    torch.testing.assert_close(out.peak, _assemble(legacy).peak)
    assert move_library(_assemble(legacy), "cpu").donor_valid is None
    assert out.flash_entropy is None and out.same_metric_key is None

    seal = pack / "manifest.json"
    seal.write_text(json.dumps(manifest | {"peak_width": 4}))
    with pytest.raises(ValueError, match="peak_width differs"):
        LibrarySidecar.open(pack, tmp_path, spectra, graph)
    mask = pack / "donor_present.npy"
    np.save(mask, ~present, allow_pickle=False)
    seal.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="array changed.*donor_present"):
        LibrarySidecar.open(pack, tmp_path, spectra, graph)


@pytest.mark.parametrize("width", [4, 16, 25])
def test_v3_binds_flash_scores_and_projects_literal_identity_before_padding(tmp_path, width):
    legacy = _sidecar()
    donor_pad, peak_pad = width - 2, 4 - 2
    flash = np.zeros((2, width), dtype=np.float32)
    flash[:, -1] = [0.25, 0.75]
    same_key = np.pad(legacy.same_key, ((0, 0), (0, donor_pad)))
    literal = same_key.copy()
    literal[1, -1] = True
    present = flash > 0 if width > 4 else None
    side = dataclasses.replace(
        legacy, donor=np.pad(legacy.donor, ((0, 0), (0, donor_pad), (0, 0))),
        pair=np.pad(legacy.pair, ((0, 0), (0, donor_pad), (0, 0))),
        peak=np.pad(legacy.peak, ((0, 0), (0, peak_pad), (0, 0))),
        peak_valid=np.pad(legacy.peak_valid, ((0, 0), (0, peak_pad))),
        direct=np.pad(legacy.direct, ((0, 0), (0, peak_pad))),
        same_key=same_key, donor_present=present, flash_entropy=flash, same_metric_key=literal,
    )
    with pytest.raises(ValueError, match="provided together"):
        dataclasses.replace(side, same_metric_key=None)
    with pytest.raises(ValueError, match="literal metric-key equality"):
        dataclasses.replace(side, same_metric_key=literal & ~same_key)
    with pytest.raises(ValueError, match="finite and in"):
        dataclasses.replace(side, flash_entropy=flash + np.inf)
    with pytest.raises(ValueError, match="finite and in"):
        dataclasses.replace(side, flash_entropy=flash + 1)

    pack, spectra, graph, manifest = _signed(side, tmp_path, 3)
    with pytest.raises(ValueError, match="requires a model with library_flash_analog"):
        LibrarySidecar.open(pack, tmp_path, spectra, graph, flash_analog=False)
    loaded = LibrarySidecar.open(pack, tmp_path, spectra, graph, flash_analog=True)
    out = move_library(_assemble(loaded), "cpu")
    assert out.flash_entropy[:, -1].tolist() == [0.75, 0.25, 0.0]
    assert out.same_metric_key[:, :, -1].tolist() == [[False, True], [False, False], [False, False]]
    assert not out.same_key[:, :, -1].any()
    assert (out.donor_valid is not None) == (width > 4)

    seal = pack / "manifest.json"
    without_flash = {k: v for k, v in manifest["outputs"].items() if k != "flash_entropy.npy"}
    receipt.write(seal, manifest | {"outputs": without_flash})
    with pytest.raises(ValueError, match="Flash evidence does not match"):
        LibrarySidecar.open(pack, tmp_path, spectra, graph)
    receipt.write(seal, manifest)
    np.save(pack / "same_metric_key.npy", ~literal, allow_pickle=False)
    with pytest.raises(ValueError, match="array changed.*same_metric_key"):
        LibrarySidecar.open(pack, tmp_path, spectra, graph)
