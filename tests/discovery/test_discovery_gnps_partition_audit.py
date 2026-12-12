import hashlib
import io
import json

import pytest

from scripts.discovery.gnps_partition_audit import catalogue, census


def test_incremental_counts():
    def row(key, n, peaks):
        name = f"é (known isomers: {n}; isobaric peaks: {peaks})"
        return dict(
            compound_name=name,
            submitted_name=name.replace("peaks:", "peaks in run:"),
            inchikey=key * 14 + "-etc",
            instrument="Unknown",
        )

    rows = [row("A", 0, 2), row("A", 1, 1), row("B", 0, 1), row("C", 0, 1)]
    rows[-1]["submitted_name"] = rows[1]["submitted_name"]
    data = json.dumps(rows, ensure_ascii=False).encode()
    digest = hashlib.sha256()
    result = census(catalogue(io.BytesIO(data), digest, 3), {"A" * 14})
    assert digest.hexdigest() == hashlib.sha256(data).hexdigest()
    assert result["owner_keys"] == 3 and result["mixed"] == 1 and result["known_keys"] == 1
    assert result["single_only_with_one_peak_example_new"] == 1 and result["single_only"] == 1
    counts = result["assignments"]
    assert counts["single"] == 2 and counts["single_multiple_peaks"] == 1 and counts["unresolved"] == 1


@pytest.mark.parametrize("s", [b"[{}", b"[{} []]", b"[{},]", b"[{}] 1", b'[{"mz":[1]}]'])
def test_invalid_layout(s):
    with pytest.raises(ValueError):
        list(catalogue(io.BytesIO(s), hashlib.sha256(), 2))
