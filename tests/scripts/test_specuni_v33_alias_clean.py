"""Unit tests for `SpecUni v33-AliasClean` fail-closed input audit and `su33_*` allowlist."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from casmi.specworld.clean_slim_issuer import is_allowed_extra_physics_col  # noqa: E402
from scripts.specuni.run_v33_alias_clean import (  # noqa: E402
    PINNED_H2_MASK_SHA256,
    verify_ckpt_provenance_binding,
    verify_stage1_resume_provenance,
    verify_v33_alias_clean_inputs,
)


def _make_fixture(tmp_path: Path, *, alias_leaks: int = 0, v4_leaks: int = 0, tan_h2_leaks: int = 0) -> tuple[Path, Path, str]:
    v5_dir = tmp_path / "fwd_clean"
    v5_dir.mkdir(parents=True)
    ckpt = v5_dir / "ema_best.pt"
    payload = b"clean-backbone-fixture"
    ckpt.write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()
    (v5_dir / "config.json").write_text(
        json.dumps(
            {
                "lineage": "forward-v6b-9p6m-libopen2-zeroce-v2-clean",
                "audit": {
                    "h2_alias_closure_leak_check": alias_leaks,
                    "h2_mask_leak_check": 0,
                    "v4_leak_check": v4_leaks,
                    "owner_leak_check": 0,
                    "copy_scan_leak_check": 0,
                    "h2_mask_sha256": PINNED_H2_MASK_SHA256,
                },
            }
        )
    )
    tan_dir = tmp_path / "tan_v2"
    tan_dir.mkdir()
    (tan_dir / "meta.json").write_text(
        json.dumps(
            {
                "version": "specuni_libopen2_tanimoto_hard_v4h2_k24_v2",
                "n_owners": 302540,
                "v4_leak_check": 0,
                "h2_mask_leak_check": tan_h2_leaks,
                "h2_embargo_mask_sha256": PINNED_H2_MASK_SHA256,
            }
        )
    )
    return v5_dir, tan_dir, sha


def test_verify_v33_alias_clean_inputs_accepts_clean(tmp_path: Path) -> None:
    v5_dir, tan_dir, sha = _make_fixture(tmp_path)
    rec = verify_v33_alias_clean_inputs(v5_dir, "ema_best.pt", tan_dir, expected_ckpt_sha256=sha)
    assert rec["backbone_ckpt_sha256"] == sha
    assert rec["backbone_audit"]["h2_alias_closure_leak_check"] == 0
    assert rec["tanimoto_n_owners"] == 302540


def test_verify_v33_alias_clean_inputs_rejects_alias_leak(tmp_path: Path) -> None:
    v5_dir, tan_dir, sha = _make_fixture(tmp_path, alias_leaks=1)
    with pytest.raises(ValueError, match="h2_alias_closure_leak_check"):
        verify_v33_alias_clean_inputs(v5_dir, "ema_best.pt", tan_dir, expected_ckpt_sha256=sha)


def test_verify_v33_alias_clean_inputs_rejects_v4_or_tan_leak_or_bad_sha(tmp_path: Path) -> None:
    v5_dir, tan_dir, sha = _make_fixture(tmp_path, v4_leaks=1)
    with pytest.raises(ValueError, match="v4_leak_check"):
        verify_v33_alias_clean_inputs(v5_dir, "ema_best.pt", tan_dir, expected_ckpt_sha256=sha)

    v5_dir2, tan_dir2, sha2 = _make_fixture(tmp_path / "b", tan_h2_leaks=1)
    with pytest.raises(ValueError, match="h2_mask_leak_check"):
        verify_v33_alias_clean_inputs(v5_dir2, "ema_best.pt", tan_dir2, expected_ckpt_sha256=sha2)

    v5_dir3, tan_dir3, _ = _make_fixture(tmp_path / "c")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_v33_alias_clean_inputs(v5_dir3, "ema_best.pt", tan_dir3, expected_ckpt_sha256="0" * 64)


def test_su33_allowlist_in_clean_slim_issuer() -> None:
    for col in ("su33_score", "su33_ll_fwd", "su33_r_cross", "su33_s_duel"):
        assert is_allowed_extra_physics_col(col, slim_engines=True)
    assert not is_allowed_extra_physics_col("su33_prior_leak", slim_engines=True)


def test_gate_and_resume_provenance_binding_fail_closed(tmp_path: Path) -> None:
    import torch

    v5_dir, tan_dir, _ = _make_fixture(tmp_path)
    bb_w = {"mol.global_tok": torch.tensor([1.0, 2.0, 3.0])}
    bb_ckpt = v5_dir / "ema_best.pt"
    torch.save({"weights": bb_w}, bb_ckpt)
    sha = hashlib.sha256(bb_ckpt.read_bytes()).hexdigest()
    rec = verify_v33_alias_clean_inputs(v5_dir, "ema_best.pt", tan_dir, expected_ckpt_sha256=sha)

    # Matching checkpoint passes provenance binding
    s1_dir = tmp_path / "s1_ok"
    s1_dir.mkdir()
    good_ckpt = s1_dir / "ema_stage2a.pt"
    torch.save({"model": {"forward_v5.mol.global_tok": bb_w["mol.global_tok"].clone()}}, good_ckpt)
    bind = verify_ckpt_provenance_binding(good_ckpt, rec)
    assert bind["verified"] is True
    assert bind["forward_v5_tensors_matched"] == 1

    # Mismatched checkpoint (e.g., old/unclean backbone weights) fails closed
    bad_ckpt = tmp_path / "ema_wrong_backbone.pt"
    torch.save({"model": {"forward_v5.mol.global_tok": torch.tensor([9.0, 9.0, 9.0])}}, bad_ckpt)
    with pytest.raises(ValueError, match="do NOT match verified clean backbone"):
        verify_ckpt_provenance_binding(bad_ckpt, rec)

    # Unverified ckpt_last.pt resume fails closed when v33_provenance.json is missing
    unverified_dir = tmp_path / "s1_unverified"
    unverified_dir.mkdir()
    torch.save({"model": {"forward_v5.mol.global_tok": bb_w["mol.global_tok"].clone()}}, unverified_dir / "ckpt_last.pt")
    with pytest.raises(ValueError, match="Refusing to resume from unverified"):
        verify_stage1_resume_provenance(unverified_dir, rec)
