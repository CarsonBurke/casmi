"""Append-only cache provenance preserves exactly the bytes used by training."""
import pytest

from casmi.inverse.provenance import file_digest, file_stat, verify_data_inputs


def frozen(path, prefix=False):
    return {path.name: {'sha256': file_digest(path), 'stat': file_stat(path),
                        'append_only_prefix': prefix, 'verify_hash_each_session': True}}


def test_cache_append_preserves_frozen_prefix(tmp_path):
    path = tmp_path / 'idx.bin'
    path.write_bytes(b'old molecule bytes')
    inputs = frozen(path, True)
    with path.open('ab') as stream:
        stream.write(b'new molecule bytes')
    verify_data_inputs(tmp_path, inputs)


def test_modified_prefix_rejected_even_when_file_grows(tmp_path):
    path = tmp_path / 'idx.bin'
    path.write_bytes(b'original')
    inputs = frozen(path, True)
    path.write_bytes(b'modified and appended')
    with pytest.raises(ValueError, match='prefix changed'):
        verify_data_inputs(tmp_path, inputs)


def test_cache_truncation_rejected(tmp_path):
    path = tmp_path / 'off.bin'
    path.write_bytes(b'long original')
    inputs = frozen(path, True)
    path.write_bytes(b'short')
    with pytest.raises(ValueError, match='truncated'):
        verify_data_inputs(tmp_path, inputs)


def test_immutable_index_part_append_rejected(tmp_path):
    path = tmp_path / 'index.parquet'
    path.write_bytes(b'part')
    inputs = frozen(path)
    with path.open('ab') as stream:
        stream.write(b'bad')
    with pytest.raises(ValueError, match='immutable input changed'):
        verify_data_inputs(tmp_path, inputs)


def exclusion_fixture(tmp_path):
    import json

    import numpy as np
    owner = tmp_path / 'held.npy'
    np.save(owner, np.array([2, 7]))
    table = tmp_path / 'decoys.parquet'
    table.write_bytes(b'frozen table')
    mask = tmp_path / 'mask.npy'
    np.save(mask, np.array([False, True, False]))
    def record(path):
        return {'path': path.name, 'sha256': file_digest(path)}
    manifest = {'corrected_splits': {'train_excluded_mols.npy': record(owner)},
                'sources': {'decoys': {'rows': 3, 'table': record(table),
                                       'corrected_exclusion_mask': record(mask)}}}
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(manifest))
    return path


def test_negative_masks_bound_to_owner_ids_and_table_bytes(tmp_path):
    import numpy as np

    from casmi.inverse.provenance import negative_exclusion_masks
    path = exclusion_fixture(tmp_path)
    masks = negative_exclusion_masks(tmp_path, path, np.array([2, 7]), {'decoys': 3})
    assert masks['decoys'].tolist() == [False, True, False]
    with pytest.raises(ValueError, match='owner IDs'):
        negative_exclusion_masks(tmp_path, path, np.array([2]), {'decoys': 3})
    (tmp_path / 'decoys.parquet').write_bytes(b'edited table')
    with pytest.raises(ValueError, match='input changed'):
        negative_exclusion_masks(tmp_path, path, np.array([2, 7]), {'decoys': 3})


def test_selection_masks_are_separate_and_optional(tmp_path):
    """A source's `selection_exclusion_mask` is read beside its training mask, verified the same way; a source
    without one has none (validation then ranks against every usable row)."""
    import json

    import numpy as np

    from casmi.inverse.provenance import file_digest, negative_masks_and_selection
    path = exclusion_fixture(tmp_path)
    training, selection = negative_masks_and_selection(tmp_path, path, np.array([2, 7]), {'decoys': 3})
    assert training['decoys'].tolist() == [False, True, False] and selection == {}
    np.save(tmp_path / 'selection.npy', np.array([True, False, False]))
    manifest = json.loads(path.read_text())
    manifest['sources']['decoys']['selection_exclusion_mask'] = {'path': 'selection.npy',
                                                                 'sha256': file_digest(tmp_path / 'selection.npy')}
    path.write_text(json.dumps(manifest))
    training, selection = negative_masks_and_selection(tmp_path, path, np.array([2, 7]), {'decoys': 3})
    assert training['decoys'].tolist() == [False, True, False] and selection['decoys'].tolist() == [True, False, False]
    np.save(tmp_path / 'selection.npy', np.array([True, True, False]))
    with pytest.raises(ValueError, match='decoys/selection_exclusion_mask'):
        negative_masks_and_selection(tmp_path, path, np.array([2, 7]), {'decoys': 3})


def test_negative_masks_reject_nonboolean_masks(tmp_path):
    import json

    import numpy as np

    from casmi.inverse.provenance import negative_exclusion_masks
    path = exclusion_fixture(tmp_path)
    mask = tmp_path / 'mask.npy'
    np.save(mask, np.array([0, 1, 0], dtype=np.int32))
    manifest = json.loads(path.read_text())
    manifest['sources']['decoys']['corrected_exclusion_mask']['sha256'] = file_digest(mask)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='dtype or shape'):
        negative_exclusion_masks(tmp_path, path, np.array([2, 7]), {'decoys': 3})


def test_snapshot_inputs_get_logical_paths_across_data_symlink(tmp_path):
    from casmi.inverse.provenance import input_identifier
    root = tmp_path / 'snapshot'
    root.mkdir()
    physical = tmp_path / 'real_data'
    physical.mkdir()
    (root / 'data').symlink_to(physical, target_is_directory=True)
    mask = physical / 'corrected_mask.npy'
    mask.write_bytes(b'mask')
    assert input_identifier(root, mask) == 'data/corrected_mask.npy'
    external = tmp_path / 'outside.json'
    external.write_bytes(b'protocol')
    assert input_identifier(root, external) == str(external)


def test_checkpoint_storage_gate_covers_both_arms_temporary_common_and_reserve(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from casmi.inverse.provenance import checkpoint_storage_gate
    root = tmp_path
    target = root / 'runs/inverse'
    target.mkdir(parents=True)
    arms = [target / 'control', target / 'alternatives']
    gib = 1024**3
    free = [5 * gib + 256 * 1024**2]
    monkeypatch.setattr('shutil.disk_usage', lambda path: SimpleNamespace(free=free[0]))
    gate = checkpoint_storage_gate(root, arms, tmp_path / 'common.pt')
    assert gate['passes']
    assert gate['remaining_allocation_bytes'] == 3 * gib + 256 * 1024**2
    free[0] -= 1
    assert not checkpoint_storage_gate(root, arms, tmp_path / 'common.pt')['passes']
    arms[0].mkdir()
    retained = arms[0] / 'best.pt'
    retained.write_bytes(b'x' * 8192)
    updated = checkpoint_storage_gate(root, arms, tmp_path / 'common.pt')
    assert updated['passes']
    assert updated['remaining_allocation_bytes'] == gate['remaining_allocation_bytes'] - retained.stat().st_blocks * 512
    stale = arms[0] / 'last.pt.tmp'
    stale.write_bytes(b'x' * 8192)
    assert checkpoint_storage_gate(root, arms, tmp_path / 'common.pt')['remaining_allocation_bytes'] == updated['remaining_allocation_bytes']
