"""casmi.generate.morgan_rows: gap encoding round trip into pack_morgan's layout, and the hash check."""

import numpy as np

from casmi.chem import MORGAN_BITS, pack_morgan
from casmi.generate import morgan_rows as mr


def test_round_trip_matches_pack_morgan():
    rng = np.random.default_rng(0)
    n = 300
    lists = [np.sort(rng.choice(MORGAN_BITS, rng.integers(0, 60), replace=False)) for _ in range(n)]
    lists[3] = np.array([0, 1, 2, 300, 2047])  # a gap of 1 from -1, gaps of 298 and 1747 (escaped)
    lists[4] = np.array([], np.int64)
    lists[5] = np.array([2047])
    rows = np.concatenate([np.full(len(x), i) for i, x in enumerate(lists)]).astype(np.int64)
    cols = np.concatenate(lists).astype(np.int64)
    buf = np.empty(len(cols) * 3, np.uint8)
    count, start = np.empty(n, np.int64), np.empty(n, np.int64)
    k = mr._encode(rows, cols, n, buf, count, start)
    off = np.r_[0, np.cumsum([len(x) for x in lists])]
    want_rows = np.array([3, 3, 4, 5, 10, 299])  # sorted, with a repeat
    want = pack_morgan(cols.astype(np.uint16), off, want_rows)
    first = 2  # decode from row 2 on
    out = np.zeros((len(want_rows), mr.WORDS), np.uint64)
    mr._decode(buf[start[first]:k], count[first:].astype(np.uint16), first, want_rows, out)
    np.testing.assert_array_equal(out, want)


def test_smiles_hash_is_fnv1a():
    def fnv(s: str) -> int:
        h = 2166136261
        for b in s.encode():
            h = ((h ^ b) * 16777619) & 0xFFFFFFFF
        return h

    smiles = ["CCO", "c1ccccc1", "", "C[C@H](N)C(=O)O"]
    np.testing.assert_array_equal(mr.smiles_hash(smiles), np.array([fnv(s) for s in smiles], np.uint32))


def test_store_reads_split_and_coalesced_stretches(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    n, block = 103, 4
    lists = [np.sort(rng.choice(MORGAN_BITS, rng.integers(0, 40), replace=False)) for _ in range(n)]
    rows = np.concatenate([np.full(len(x), i) for i, x in enumerate(lists)]).astype(np.int64)
    cols = np.concatenate(lists).astype(np.int64)
    buf = np.empty(len(cols) * 3, np.uint8)
    count, start = np.empty(n, np.int64), np.empty(n, np.int64)
    k = mr._encode(rows, cols, n, buf, count, start)
    smiles = [f"C{i}" for i in range(n)]
    (tmp_path / "gaps.bin").write_bytes(buf[:k].tobytes())
    np.save(tmp_path / "count.npy", count.astype(np.uint16))
    np.save(tmp_path / "hash.npy", mr.smiles_hash(smiles))
    np.save(tmp_path / "block_start.npy", np.r_[start[::block], k].astype(np.uint64))
    (tmp_path / "meta.json").write_text(__import__("json").dumps(
        {"format": mr.FORMAT, "fingerprint": mr.FINGERPRINT, "rows": n, "block": block}))
    off = np.r_[0, np.cumsum([len(x) for x in lists])]
    want_rows = np.array([102, 0, 5, 5, 6, 40, 41, 99, -1, 103, 7])
    names = [smiles[r] if 0 <= r < n else "x" for r in want_rows]
    names[-1] = "wrong"  # row 7 with another drawing
    for read, merge in ((1 << 30, 1 << 30), (1, 1 << 30), (1 << 30, 1), (60, 30)):
        monkeypatch.setattr(mr, "READ_BYTES", read)
        monkeypatch.setattr(mr, "MERGE_BYTES", merge)
        got, ok = mr.MorganRows(tmp_path).fingerprints(want_rows, names)
        np.testing.assert_array_equal(ok, [True] * 8 + [False, False, False])
        np.testing.assert_array_equal(got[:8], pack_morgan(cols.astype(np.uint16), off, want_rows[:8]))
        assert not got[8:].any()
