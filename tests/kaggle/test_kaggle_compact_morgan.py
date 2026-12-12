"""Exercise the compact reader through the frozen guided and inverse-cache entry points."""

import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = (ROOT.parent.parent if ROOT.parent.name == ".worktrees" else ROOT) / "data"
FROZEN = DATA / "kaggle/casmi-overlay-v10-guided/src"
UPDATES = ROOT / "kaggle/frozen_w1_updates/src"


@pytest.mark.skipif(not FROZEN.is_dir(), reason="the frozen W1 overlay is not staged")
@pytest.mark.slow(reason="imports the frozen W1 stack and compiles the compact decoder")
def test_compact_morgan_binds_and_scores_frozen_rows_without_repeated_block_reads(tmp_path):
    tree = tmp_path / "src"
    shutil.copytree(FROZEN, tree, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(UPDATES, tree, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    body = """
        import hashlib, json, os
        from collections import Counter
        from pathlib import Path

        import numpy as np
        import polars as pl
        import rdkit

        from casmi import cache
        from casmi.chem import _morgan_bits_chunk
        from casmi.generate import guided, morgan_rows
        from casmi.inverse import catalogue

        # This isolates read counts from multiprocessing. The actual append loop and file layout remain in use.
        cache._imap_tasks = lambda f, tasks, *args: map(f, tasks)
        names = ["CC", "C(C)O", "N#N", "CCC", "C=C", "CCCO", "c1ccccc1", "CO", "C", "O", "N", "CCN"]
        db = Path("db.parquet")
        pl.DataFrame({"smiles": names}).write_parquet(db)
        guided.pipeline.DB = db
        digest = hashlib.sha256(db.read_bytes()).hexdigest()
        draws = morgan_rows.STORE
        draws.mkdir(parents=True)
        bits, _, lengths = _morgan_bits_chunk(names)
        offsets = np.r_[0, np.cumsum(lengths)]
        gaps, starts = bytearray(), []
        for i in range(len(names)):
            if i % 4 == 0:
                starts.append(len(gaps))
            for gap in np.diff(np.r_[-1, bits[offsets[i]:offsets[i + 1]].astype(np.int64)]):
                gaps.extend([int(gap)] if gap < 255 else [255, int(gap) & 255, int(gap) >> 8])
        np.save(draws / "count.npy", lengths.astype(np.uint16))
        np.save(draws / "hash.npy", morgan_rows.smiles_hash(pl.Series(names)))
        np.save(draws / "block_start.npy", np.array([*starts, len(gaps)], np.uint64))
        (draws / "gaps.bin").write_bytes(gaps)

        def metadata(digest):
            (draws / "meta.json").write_text(json.dumps({
                "format": morgan_rows.FORMAT, "fingerprint": morgan_rows.FINGERPRINT, "rows": len(names), "block": 4,
                "source": {"database": {"sha256": digest, "rows": len(names)}},
            }))

        metadata(digest)
        # Kaggle's kernel links serving paths to its already-localized overlay files.
        localized = Path("localized").resolve()
        localized.mkdir()
        for name in morgan_rows.FILES:
            (draws / name).rename(localized / name)
            (draws / name).symlink_to(localized / name)
        mount = Path(os.environ["CASMI_INPUT"])
        mount.mkdir()
        (mount / "linked-hash.npy").write_bytes((localized / "hash.npy").read_bytes())
        foreign = Path("foreign")
        foreign.mkdir()
        for name in morgan_rows.FILES:
            (foreign / name).symlink_to(mount / "linked-hash.npy" if name == "hash.npy" else localized / name)
        assert morgan_rows.open_bound(foreign, digest) is None
        assert morgan_rows.open_bound(draws, "wrong-database") is None
        store = morgan_rows.open_bound(draws, digest)
        assert store is not None
        read, sizes = store.bits(np.arange(len(names)))
        assert np.array_equal(read, bits) and np.array_equal(sizes, lengths)
        seen = Counter()
        original = morgan_rows.decode_block

        def decode(view, *args):
            seen[view.ctypes.data - view.base.ctypes.data] += 1
            return original(view, *args)

        morgan_rows.decode_block = decode
        calls = []

        def computed(smiles):
            calls.extend(smiles)
            return _morgan_bits_chunk(smiles)

        def run_cache(path):
            return cache.FingerprintCache(Path(path) / catalogue.MORGAN, computed, val_dtype=None)

        release = Path("release")
        shard = release / "s"
        shard.mkdir(parents=True)
        for name in catalogue.SHARD_FILES:
            np.save(shard / name, np.zeros(0, np.int64))  # the Morgan path reads only the exact key index
        index = Path("000000000000.parquet")
        cache.write_part(pl.DataFrame({"smiles": names, "row": range(len(names))}), index)
        cache.KeyIndex(release).refresh([index], len(names), digest, workers=1)
        manifest = {"format": catalogue.FORMAT, "rdkit": rdkit.__version__, "catalogue_sha256": digest,
                    "catalogue_rows": len(names), "rows": len(names), "first_group": 0,
                    "shards": [{"path": "s", "rows": len(names)}],
                    "files": {p.relative_to(release).as_posix(): {"bytes": p.stat().st_size}
                              for p in release.rglob("*") if p.is_file()}}
        marker = release / catalogue.MANIFEST

        def bind():
            marker.write_text(json.dumps(manifest))
            os.environ[catalogue.ENV] = str(release)
            os.environ[catalogue.PIN] = hashlib.sha256(marker.read_bytes()).hexdigest()

        requested = pl.Series(["N", "C", "CC", "CC", "CCCl", *names[2:]])
        old, fast = run_cache("old"), run_cache("fast")
        baseline = old.rows(requested, workers=1, chunk=4)
        calls.clear()
        bind()
        mapped = fast.rows(requested, workers=1, chunk=4)
        assert calls == ["CCCl"], calls
        # Globally sorted append order visits each physically relevant compressed block at most twice.
        assert len(seen) == 3 and max(seen.values()) <= 2, seen
        fi, _, fo = fast.arrays()
        bi, _, bo = old.arrays()
        for f, r in zip(mapped, baseline, strict=True):
            np.testing.assert_array_equal(fi[fo[f]:fo[f + 1]], bi[bo[r]:bo[r + 1]])
        assert np.array_equal(fast.rows(requested, workers=1), mapped) and calls == ["CCCl"]

        # A partial catalogue cannot establish physical database rows for the compact store.
        manifest["first_group"] = 1
        bind()
        calls.clear()
        run_cache("partial").rows(requested, workers=1)
        assert sorted(calls) == sorted(set(requested)), calls
        manifest["first_group"] = 0
        bind()

        seeds = pl.DataFrame({"qid": [1, 1, 1, 4, 4, 9],
                              "db_row": [5, 0, 3, 5, 8, 0],
                              "seed_smiles": [names[5], names[0], "CCCl", names[5], names[8], names[0]]})
        refs = pl.DataFrame({"qid": [1, 1, 4], "smiles": ["CCF", "CCCC", "CCN"]})
        del os.environ[catalogue.ENV]
        ordinary = run_cache("guided_baseline")
        guided.morgan_cache = lambda: ordinary
        expected = guided.seed_similarities(seeds, refs, None, 1)
        compact = run_cache("guided_compact")
        guided.morgan_cache = lambda: compact
        guided.COMPACT_BATCH = 2
        selected = guided.catalogue_fingerprints(Path("no-dense"), draws)
        assert selected is not None
        actual = guided.seed_similarities(seeds, refs, selected, 1)
        assert actual.tobytes() == expected.tobytes()
        assert set(compact.index().collect()["smiles"]) == {"CCCl", *refs["smiles"]}
        print("compact parity and bounded reads")
    """
    done = subprocess.run([sys.executable, "-c", textwrap.dedent(body)], cwd=tmp_path, capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(tree), "CASMI_INPUT": str(tmp_path / "mount"),
                               "PYTHONDONTWRITEBYTECODE": "1"}, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "compact parity and bounded reads" in done.stdout
