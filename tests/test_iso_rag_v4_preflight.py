"""The V4 embargo changes the roster and the donor mask without shifting peak slots."""

import json
import shutil

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from casmi.isoformer import eval as iso_eval
from scripts.iso_rag import v4_preflight


def test_fit_view_rebinds_the_signed_exclusions(monkeypatch, tmp_path):
    monkeypatch.setattr(v4_preflight, "clone", shutil.copytree)
    source = tmp_path / "fit"
    source.mkdir()
    prior = {"sha256": "old", "bytes": 9}
    original = {"inputs": {"blocked-fit-bags.parquet": prior}, "outputs": {"pair.npy": "unchanged"}}
    receipt.write(source / "manifest.json", original)
    blocked = tmp_path / "blocked.parquet"
    pl.DataFrame({"bag_id": [10, 50]}).write_parquet(blocked)
    out = tmp_path / "out"
    v4_preflight.fit_view(source, out, prior, blocked, {"embargo": "v4"})
    assert json.loads((source / "manifest.json").read_text()) == original
    assert json.loads((out / "manifest.json").read_text()) == {
        "inputs": {"blocked-fit-bags.parquet": receipt.file_digest(blocked)},
        "outputs": original["outputs"],
        "v4_guard": {"embargo": "v4"},
    }
    with pytest.raises(ValueError, match="another Stage 3 exclusion roster"):
        v4_preflight.fit_view(source, tmp_path / "wrong", {}, blocked, {})


def test_v4_held_veto_clears_only_the_two_tail_slots(monkeypatch, tmp_path):
    monkeypatch.setattr(v4_preflight, "clone", shutil.copytree)
    source = tmp_path / "held"
    source.mkdir()
    np.save(source / "bag_ids.npy", np.array([23, 41, 99]))
    present = np.ones((3, 6), bool)
    np.save(source / "donor_present.npy", present)
    receipt.write(source / "manifest.json", {
        "width": 6, "peak_width": 4,
        "outputs": {name + ".npy": receipt.file_digest(source / (name + ".npy"))
                    for name in ("bag_ids", "donor_present")},
    })
    affected = pl.DataFrame({"bag_id": [23, 99], "rank": [4, 4]})
    out = tmp_path / "out"
    assert v4_preflight.held_view(source, out, affected, {"embargo": "v4"}) == 2
    updated = np.load(out / "donor_present.npy")
    np.testing.assert_array_equal(np.load(source / "donor_present.npy"), present)
    present[np.array([0, 2]), 4] = False
    np.testing.assert_array_equal(updated, present)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["outputs"]["donor_present.npy"] == receipt.file_digest(out / "donor_present.npy")
    with pytest.raises(ValueError, match="aligned"):
        v4_preflight.held_view(source, tmp_path / "wrong", affected.with_columns(rank=pl.lit(0)), {})


def test_score_bags_cli_preserves_the_relocated_backbone_binding(monkeypatch, tmp_path):
    calls = []

    def score_bags(*args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr(iso_eval, "score_bags", score_bags)
    backbone = tmp_path / "omni.pt"
    head = tmp_path / "head.pt"
    native = tmp_path / "native"
    bags = tmp_path / "bags"
    output = tmp_path / "scores.parquet"
    sidecar = tmp_path / "sidecar"
    sha = "0" * 64
    iso_eval.main(["score-bags", "--ckpt", str(head), "--table", str(native), "--bags-dir", str(bags),
                   "--out", str(output), "--library-sidecar", f"default={sidecar}", "--backbone-ckpt",
                   str(backbone), "--backbone-sha256", sha])
    [(args, options)] = calls
    assert args == (head, bags, {"default": native}, output)
    assert options["backbone_ckpt"] == backbone
    assert options["backbone_sha256"] == sha
    assert options["library_map"] == {"default": sidecar}
