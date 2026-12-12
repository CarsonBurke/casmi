import hashlib
import json
import subprocess
import sys

import polars as pl
import pytest

from casmi.receipt import (
    BOOT_ID,
    IDENTITY_REBIND,
    differences,
    file_digest,
    file_identity,
    matches_file_identity,
    raw_file_identity,
    receipt,
    require,
)


def test_device_rebind_requires_exact_live_stamp_and_path(tmp_path, monkeypatch):
    recorded = tmp_path / "recorded"
    recorded.write_bytes(b"unchanged")
    ordinary = tmp_path / "ordinary"
    ordinary.write_bytes(b"unlisted")
    current = raw_file_identity(recorded)
    original = [current[0] + 1, *current[1:]]
    proof = tmp_path / "proof.json"
    proof.write_text(json.dumps({"format": "casmi-file-identity-rebind-v1", "boot_id": BOOT_ID.read_text().strip(),
                                 "files": {str(recorded): {"original": original, "current": current}}}))
    monkeypatch.setenv(IDENTITY_REBIND, str(proof))
    assert file_identity(recorded) == original
    assert file_identity(ordinary) == raw_file_identity(ordinary)
    recorded.write_bytes(b"rewritten")
    with pytest.raises(ValueError, match="rebound physical artifact changed"):
        file_identity(recorded)


def test_rebind_under_changed_ctime_requires_exact_bytes(tmp_path, monkeypatch):
    table = tmp_path / "adducts.txt"
    table.write_bytes(b"unchanged")
    live = raw_file_identity(table)
    original = [live[0] + 1, *live[1:4], live[4] - 1]
    alias = [live[0], *original[1:]]
    proof = tmp_path / "proof.json"
    entry = {"original": original, "current": live, "aliases": [alias], "content": file_digest(table)}
    proof.write_text(json.dumps({"format": "casmi-file-identity-rebind-v1", "boot_id": BOOT_ID.read_text().strip(),
                                 "files": {str(table): entry}}))
    monkeypatch.setenv(IDENTITY_REBIND, str(proof))
    assert file_identity(table) == original
    assert matches_file_identity(table, alias)
    assert not matches_file_identity(table, [live[0] + 2, *alias[1:]])
    proof = tmp_path / "other-proof.json"
    entry["content"] = {"bytes": len(b"unchanged"), "sha256": "0" * 64}
    proof.write_text(json.dumps({"format": "casmi-file-identity-rebind-v1", "boot_id": BOOT_ID.read_text().strip(),
                                 "files": {str(table): entry}}))
    monkeypatch.setenv(IDENTITY_REBIND, str(proof))
    with pytest.raises(ValueError, match="rebound physical artifact changed"):
        matches_file_identity(table, alias)


def test_receipt_binds_content_config_and_tables(tmp_path):
    a = tmp_path / "a.parquet"
    pl.DataFrame({"x": [1, 2]}).write_parquet(a)
    folds = pl.DataFrame({"qid": [0, 1], "fold": [0, 1]})
    base = receipt({"a": a, "many": [a, a]}, {"k": 1, "p": tmp_path}, {"folds": folds})
    assert base["inputs"]["many"][0] == base["inputs"]["a"]
    assert base["config"]["p"] == str(tmp_path)
    assert "casmi.core.receipt" in base["source"] and "polars" in base["versions"]
    path = tmp_path / "fits" / "receipt.json"
    require(path, base)
    require(path, receipt({"a": a, "many": [a, a]}, {"k": 1, "p": tmp_path}, {"folds": folds}))
    assert json.loads(path.read_text()) == base
    # Same size, new content: a size-and-mtime key would miss it.
    pl.DataFrame({"x": [3, 4]}).write_parquet(a)
    changed = receipt({"a": a, "many": [a, a]}, {"k": 2, "p": tmp_path}, {"folds": folds.with_columns(fold=pl.lit(0))})
    assert set(differences(base, changed)) >= {"inputs.a.sha256", "inputs.many", "config.k", "tables.folds"}
    with pytest.raises(ValueError, match=r"inputs\.a\.sha256.*config\.k|config\.k.*inputs\.a\.sha256"):
        require(path, changed)


def test_receipt_binds_the_running_script(tmp_path):
    """A driver script is `__main__`, not a `casmi` module, yet its code decides the output."""
    script = tmp_path / "drive.py"
    script.write_text("import json\nfrom casmi.receipt import receipt\nprint(json.dumps(receipt({}, {})['source']))\n")
    digest = hashlib.sha256(script.read_bytes()).hexdigest()
    for run, key in (([script], "drive.py"), (["-m", "drive"], "drive")):  # a script by its file, `-m` by its module
        source = json.loads(subprocess.run([sys.executable, *run], capture_output=True, text=True, check=True,
                                           cwd=tmp_path).stdout)
        assert source[key] == digest and "casmi.core.receipt" in source and "__main__" not in source


def test_frame_digest_needs_a_fixed_byte_form():
    from casmi.receipt import frame_digest

    a = pl.DataFrame({"qid": [0, 1], "fold": [0, 1]})
    assert frame_digest(a) == frame_digest(a.clone()) != frame_digest(a.with_columns(fold=pl.lit(0)))
    with pytest.raises(AssertionError, match="numeric non-null"):
        frame_digest(pl.DataFrame({"s": ["a", "b"]}))
    with pytest.raises(AssertionError, match="numeric non-null"):
        frame_digest(pl.DataFrame({"x": [1, None]}))


def test_jobs_starting_together_claim_one_receipt(tmp_path):
    """A bag split across jobs: one claims the receipt, the rest compare with it; none is lost or half-written."""
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / "fits" / "receipt.json"
    same = [{"config": {"k": 1}}] * 8
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda r: require(path, r), same))
    assert json.loads(path.read_text()) == same[0]
    assert [p.name for p in path.parent.iterdir()] == ["receipt.json"]

    other = tmp_path / "other" / "receipt.json"

    def claim(k):
        try:
            require(other, {"config": {"k": k}})
            return k
        except ValueError:
            return None

    with ThreadPoolExecutor(8) as pool:
        won = [k for k in pool.map(claim, range(8)) if k is not None]
    assert won == [json.loads(other.read_text())["config"]["k"]]
