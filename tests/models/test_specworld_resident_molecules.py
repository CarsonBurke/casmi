"""The resident path reconstructs the exact native molecule batch."""

from dataclasses import fields

import numpy as np
import polars as pl
import pytest
import torch

from casmi.e2s.kpack import PackedStore, pack_store
from casmi.molstore import MAX_K, MolStore, mol_cache
from casmi.specworld.data import SpecWorldMolCollator
from casmi.specworld.resident_molecules import build_geometry, upload_molecules


@pytest.mark.slow(reason="builds a small native molecular pack and exact derived geometry")
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_native_residency_matches_molecule_collator_on_wide_and_empty_slots(tmp_path, device):
    cache = mol_cache()
    rows = cache.rows(pl.Series(["CCO", "C" * 66, "CCC"], dtype=pl.String), workers=1)
    molstore = MolStore(cache)
    packed_dir = tmp_path / "packed"
    pack_store([(molstore, int(row)) for row in rows], packed_dir, threads=1)
    store = PackedStore(packed_dir)

    native_rows = np.array([0, 1], dtype=np.int64)
    geometry = tmp_path / "geometry"
    build_geometry(geometry, store, native_rows, wl_radii=3, workers=1)
    resident = upload_molecules(geometry, store, native_rows, wl_radii=3, device=torch.device(device))
    rows = np.array([[1, 2, 0, 0]])
    valid = np.array([[True, False, True, True]])
    formula_id = np.where(valid, 0, -1)
    source = np.zeros((*rows.shape, 3), dtype=np.float32)
    source[valid, 0] = 1
    reference = SpecWorldMolCollator(store, max_cuts=MAX_K)
    expected, counts = reference.collate(rows, formula_id, valid, source_feat=source)
    reps = reference.formula_item_representatives(rows, valid, expected.frag_valid.size(-1))
    actual, actual_counts, actual_reps = resident.batch(
        torch.from_numpy(np.where(valid, rows, -1)).to(device), torch.from_numpy(formula_id).to(device),
        torch.from_numpy(source).to(device),
        expected.atom_mask.size(-1), expected.frag_valid.size(-1), reps.size(-1),
    )
    actual.validate()
    for field in fields(expected):
        torch.testing.assert_close(getattr(actual, field.name).cpu(), getattr(expected, field.name), rtol=0, atol=0,
                                   msg=field.name)
    torch.testing.assert_close(actual_counts.cpu(), counts, rtol=0, atol=0)
    torch.testing.assert_close(actual_reps.cpu(), reps, rtol=0, atol=0)

    changed = np.load(geometry / "representatives.npy", mmap_mode="r+")
    changed[0] += 1
    changed.flush()
    with pytest.raises(ValueError, match="binds another native cohort"):
        upload_molecules(geometry, store, native_rows, wl_radii=3, device=torch.device(device))
