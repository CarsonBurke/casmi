"""Frozen inputs, including immutable prefixes of append-only molecule caches."""
from __future__ import annotations

import hashlib
from pathlib import Path


def file_stat(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'inode': stat.st_ino}


def file_digest(path: Path, length: int | None = None) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        remaining = length
        while remaining is None or remaining > 0:
            block = stream.read(8 << 20 if remaining is None else min(8 << 20, remaining))
            if not block:
                if remaining:
                    raise ValueError(f'frozen prefix truncated: {path}')
                break
            digest.update(block)
            if remaining is not None:
                remaining -= len(block)
    return digest.hexdigest()


def verify_data_inputs(root: Path, inputs: dict) -> None:
    for relative, entry in inputs.items():
        path = root / relative
        current, frozen = file_stat(path), entry['stat']
        if entry.get('append_only_prefix', False):
            if current['inode'] != frozen['inode'] or current['size'] < frozen['size']:
                raise ValueError(f'frozen cache replaced or truncated: {relative}')
            if current != frozen and file_digest(path, frozen['size']) != entry['sha256']:
                raise ValueError(f'frozen cache prefix changed: {relative}')
        else:
            if current != frozen:
                raise ValueError(f'frozen immutable input changed: {relative}')
            if entry.get('verify_hash_each_session', False) and file_digest(path) != entry['sha256']:
                raise ValueError(f'frozen immutable input hash changed: {relative}')


def negative_exclusion_masks(root: Path, manifest_path: Path, held_out, sizes: dict[str, int],
                             tables: dict[str, str] | None = None):
    """Verify corrected identity exclusions against exact tables and owner masks."""
    return negative_masks_and_selection(root, manifest_path, held_out, sizes, tables)[0]


def negative_masks_and_selection(root: Path, manifest_path: Path, held_out, sizes: dict[str, int],
                                 tables: dict[str, str] | None = None):
    """The training exclusion masks (`corrected_exclusion_mask`) and, where a source's record has one, its separate
    checkpoint-selection mask (`selection_exclusion_mask`: the rows validation must not rank against), from one
    verified receipt: per source name, (rows,) bool, True where excluded."""
    import json

    import numpy as np

    manifest = json.loads((root / manifest_path).read_text())
    splits = manifest['corrected_splits']
    for record in splits.values():
        if file_digest(root / record['path']) != record['sha256']:
            raise ValueError('corrected training split changed after identity audit')
    expected = np.load(root / splits['train_excluded_mols.npy']['path'])
    if not np.array_equal(np.asarray(held_out), expected):
        raise ValueError('training held-out owner IDs differ from corrected identity audit')
    training, selection = {}, {}
    fields = {"corrected_exclusion_mask": training, "selection_exclusion_mask": selection}
    for name, rows in sizes.items():
        source = manifest['sources'][name]
        if tables is not None and (root / source['table']['path']).resolve() != (root / tables[name]).resolve():
            raise ValueError(f'negative exclusion table binding differs: {name}')
        if source['rows'] != rows:
            raise ValueError(f'negative exclusion row count differs: {name}')
        record = source['table']
        if file_digest(root / record['path']) != record['sha256']:
            raise ValueError(f'frozen negative exclusion input changed: {name}/table')
        for field, masks in fields.items():
            if field == 'selection_exclusion_mask' and field not in source:
                continue
            record = source[field]
            path = root / record['path']
            if file_digest(path) != record['sha256']:
                raise ValueError(f'frozen negative exclusion input changed: {name}/{field}')
            mask = np.load(path, mmap_mode="r")
            if mask.dtype != np.bool_ or mask.shape != (rows,):
                raise ValueError(f'invalid negative exclusion mask dtype or shape: {name}/{field}')
            masks[name] = mask
    return training, selection


def exclusion_shortfall(root: Path, run_manifest: Path, initialiser_manifest: Path) -> list[str]:
    """Where the negative-exclusion manifest `run_manifest` fails to exclude what `initialiser_manifest` does.

    Empty when the run's manifest provably contains the initialiser's: the same corrected splits and, for every
    source the initialiser masks, the same table, and each of its masks (training and selection) a superset of
    the initialiser's. Then the run's negatives from those tables pass the initialiser's exclusions too; tables
    only the run masks are covered by the run's own masks alone. Every mask is verified against the digest its
    manifest records."""
    import json

    import numpy as np

    run, initial = (json.loads((root / path).read_text()) for path in (run_manifest, initialiser_manifest))

    def mask(record: dict, rows: int):
        if file_digest(root / record['path']) != record['sha256']:
            raise ValueError(f"frozen negative exclusion mask changed: {record['path']}")
        values = np.load(root / record['path'])
        if values.dtype != np.bool_ or values.shape != (rows,):
            raise ValueError(f"invalid negative exclusion mask dtype or shape: {record['path']}")
        return values

    def digests(manifest: dict) -> dict[str, str]:
        return {name: record['sha256'] for name, record in manifest['corrected_splits'].items()}

    shortfall = [] if digests(run) == digests(initial) else ['corrected splits differ']
    for name, source in initial['sources'].items():
        other = run['sources'].get(name)
        if other is None:
            shortfall.append(f'{name}: not in the run manifest')
            continue
        if (other['rows'], other['table']['sha256']) != (source['rows'], source['table']['sha256']):
            shortfall.append(f'{name}: another table')
            continue
        for field, record in source.items():
            if not field.endswith('_mask'):
                continue
            if field not in other:
                shortfall.append(f'{name}/{field}: not in the run manifest')
                continue
            if missed := int((mask(record, source['rows']) & ~mask(other[field], other['rows'])).sum()):
                shortfall.append(f'{name}/{field}: {missed} rows excluded only for the initialiser')
    return shortfall


def verify_corrected_splits(root: Path, manifest_path: Path, splits_dir: Path) -> None:
    import json
    manifest = json.loads((root / manifest_path).read_text())
    for name, record in manifest['corrected_splits'].items():
        if file_digest(root / splits_dir / name) != record['sha256']:
            raise ValueError(f'training split differs from exact identity audit: {name}')


def input_identifier(root: Path, path: Path) -> str:
    """Bind real-data paths through snapshot symlinks without losing external inputs."""
    if path.is_relative_to(root):
        return str(path.relative_to(root))
    physical = path.resolve()
    for name in ('data', 'runs'):
        folder = (root / name).resolve()
        if physical.is_relative_to(folder):
            return str(Path(name) / physical.relative_to(folder))
    return str(physical)


def checkpoint_storage_gate(repository: Path, run_dirs: list[Path], common_init: Path | None = None) -> dict:
    """Practical retained checkpoint envelopes, one atomic replacement, and disk reserve.

    These are conservative allowances, not measured future artifact sizes. Both
    arms retain their checkpoints; historical v3 best/last were 145/492 MiB.
    """
    import shutil

    gib = 1024**3
    target = repository / 'runs/inverse'
    remaining = 0
    allocated = {}
    target_device = target.stat().st_dev
    for destination in [*run_dirs, *([common_init] if common_init is not None else [])]:
        ancestor = destination
        while not ancestor.exists():
            ancestor = ancestor.parent
        if ancestor.stat().st_dev != target_device:
            raise ValueError('checkpoint destinations differ from the planned filesystem')
    for directory in run_dirs:
        files = list(directory.rglob('*')) if directory.exists() else []
        retained = sum(path.stat().st_blocks * 512 for path in files if path.is_file() and not path.name.endswith('.tmp'))
        allocated[str(directory)] = retained
        remaining += max(0, gib - retained)
    # Stale temporaries in another arm cannot fund the next atomic replacement.
    remaining += gib
    if common_init is not None:
        used = common_init.stat().st_blocks * 512 if common_init.exists() else 0
        remaining += max(0, 256 * 1024**2 - used)
    available = shutil.disk_usage(target).free
    return {'passes': available >= remaining + 2 * gib and all(n <= gib for n in allocated.values()),
            'scope': 'checkpoint/artifact allowances, actual allocated blocks credited; not quality evidence',
            'retained_bytes_per_arm': gib, 'atomic_temporary_bytes': gib, 'reserve_bytes': 2 * gib,
            'prospective_common_init_bytes': 256 * 1024**2 if common_init is not None else 0,
            'allocated_retained_bytes': allocated, 'remaining_allocation_bytes': remaining,
            'available_bytes': available, 'filesystem': str(target)}
