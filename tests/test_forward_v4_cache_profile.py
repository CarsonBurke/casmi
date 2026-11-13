import zlib

import numpy as np

from casmi.forward.v4_cache_profile import profile_payload


def test_compression_roundtrip_preserves_padding_and_float_bit_patterns():
    values = np.array([0., -0., np.nan, np.inf, -np.inf, 1e-40], dtype=np.float32)
    raw = np.r_[values.view(np.uint8), np.zeros(1000, np.uint8)]
    report, compressed = profile_payload(memoryview(raw))
    assert zlib.decompress(compressed) == raw.tobytes()
    assert report["raw_bytes"] == raw.nbytes
    assert report["compressed_bytes"] < raw.nbytes
