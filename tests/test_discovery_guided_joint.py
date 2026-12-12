import numpy as np
import pytest

from scripts.discovery import guided_joint_alias as alias
from scripts.discovery import guided_joint_store as store


def test_tokens_collapse_overlapping_sources_and_db():
    db = np.zeros((1, 128), np.int32)
    db[0, 127] = 8
    gen = np.array([[8, 8, 3, 3, 0, 0, 0]], np.int32)
    exact = np.array([[1, 2, 3, 4, 5, 5, 0]], np.uint64)
    np.testing.assert_array_equal(alias.classes(db, gen, exact), [[128, 128, 131, 131, 133, 133, 0]])
    db[0, 0] = 8
    with pytest.raises(ValueError, match="multiple public"):
        alias.classes(db, gen, exact)


def test_all_deletions_match_explicit_physical_resolution():
    n = 32
    counts = np.arange(97, 129, dtype=np.uint8)
    codes = (np.arange(28)[None, :] + 3 * np.arange(n)[:, None]) % 26
    codes = np.where(codes > 15, codes + 113, codes).astype(np.uint8)
    codes[:, 2] = 65
    codes[:, 13] = codes[:, 0]
    codes[:, 20] = codes[:, 4]
    tie = np.broadcast_to(np.arange(28, dtype=np.uint8)[::-1], codes.shape).copy()
    original = np.arange(n) % 16
    original[16:] = 128
    truth = codes == np.where(original < 128, original + 1, 131)[:, None]
    zero = np.zeros(n, bool)
    bank = store.Bank(
        np.arange(n), np.arange(n), np.arange(n), zero, zero, zero, original, zero, counts, codes, tie, truth
    )
    for k in range(16):
        removed = (np.arange(n) + k) % 16
        view = bank.view(removed)
        expected = np.full((n, 144), -1)
        label = np.full(n, 144)
        for i in range(n):
            db = [j for j in range(counts[i]) if j != removed[i] - 1]
            expected[i, : len(db)] = np.array(db) + i * 160
            seen = {j + 1 for j in db}
            if original[i] in db:
                label[i] = db.index(original[i])
            alt = [p * 4 + j for p in db[:2] for j in range(4)] + [12 + db[0] * 8 + j for j in range(8)]
            for j, p in sorted(enumerate(alt), key=lambda pair: tie[i, pair[1]]):
                key = codes[i, p]
                if not key or key in seen:
                    continue
                seen.add(key)
                expected[i, 128 + j] = i * 160 + (128 + p if p < 12 else 144 + p - 12)
                if truth[i, p]:
                    label[i] = 128 + j
        np.testing.assert_array_equal(view.position, expected)
        np.testing.assert_array_equal(view.target, label)
        np.testing.assert_array_equal(view.valid, expected >= 0)
        np.testing.assert_array_equal(view.target, bank.target(removed))
    with pytest.raises(ValueError):
        bank.view(16)
