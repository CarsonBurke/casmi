"""Unit tests for V4-clean SpecEmbed-v2 Union-RAG sidecar builder & Stage-2b/Eval CLI flags."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from casmi.specuni.eval import _resolve_panel_sidecar  # noqa: E402
from scripts.specuni.build_sev2_union_sidecars import (  # noqa: E402
    _copy_components_numba,
    merge_bag_union_donors,
    pick_lib_row,
)


def test_pick_lib_row_enforces_exclude_same_lib() -> None:
    row_canon_lib = np.asarray(["gnps", "massbank", "gnps", "mona"], dtype=object)
    valid_row_mask = np.asarray([True, True, True, True], dtype=bool)
    key_lib_rows = {
        "KEYAAAAAAAAAAA": [("gnps", 0, -1, 0), ("massbank", 1, -1, 1)],
        "KEYBBBBBBBBBBB": [("gnps", 2, -1, 2)],
        "KEYCCCCCCCCCCC": [("mona", -1, 3, 3)],
    }
    # Default row 0 is in forbidden_libs ("gnps"), so must pick independent-lib row 1 ("massbank")
    assert (
        pick_lib_row(
            "KEYAAAAAAAAAAA",
            neg_only=False,
            forbidden_libs={"gnps"},
            default_pos=0,
            default_neg=-1,
            default_rep=0,
            row_canon_lib=row_canon_lib,
            valid_row_mask=valid_row_mask,
            key_lib_rows=key_lib_rows,
        )
        == 1
    )
    # Only gnps exists -> must return -1 when gnps is forbidden
    assert (
        pick_lib_row(
            "KEYBBBBBBBBBBB",
            neg_only=False,
            forbidden_libs={"gnps"},
            default_pos=2,
            default_neg=-1,
            default_rep=2,
            row_canon_lib=row_canon_lib,
            valid_row_mask=valid_row_mask,
            key_lib_rows=key_lib_rows,
        )
        == -1
    )
    # Neg-only query prefers neg row 3 when library is allowed
    assert (
        pick_lib_row(
            "KEYCCCCCCCCCCC",
            neg_only=True,
            forbidden_libs={"gnps"},
            default_pos=-1,
            default_neg=3,
            default_rep=3,
            row_canon_lib=row_canon_lib,
            valid_row_mask=valid_row_mask,
            key_lib_rows=key_lib_rows,
        )
        == 3
    )


def test_merge_bag_union_donors_enforces_v4_and_self_exclusion() -> None:
    lib_keys = ["KEY_BLOCKED001", "KEY_SELFTRUTH1", "KEY_SHARED0001", "KEY_SEONLY0001", "KEY_FLONLY0001"]
    key_to_idx = {k: i for i, k in enumerate(lib_keys)}
    lib_pos = np.asarray([0, 1, 2, 3, 4], dtype=np.int64)
    lib_neg = np.full(5, -1, dtype=np.int64)
    lib_rep = np.asarray([0, 1, 2, 3, 4], dtype=np.int64)
    row_canon_lib = np.asarray(["massbank", "massbank", "massbank", "gnps", "mona"], dtype=object)
    valid_row_mask = np.ones(5, dtype=bool)
    key_lib_rows = {
        k: [(str(row_canon_lib[i]), i, -1, i)] for i, k in enumerate(lib_keys)
    }

    merged, counts = merge_bag_union_donors(
        np.asarray([0, 1, 2, 3], dtype=np.int32),
        np.asarray([0.99, 0.95, 0.70, 0.60], dtype=np.float32),
        lib_keys,
        ["KEY_BLOCKED001", "KEY_SELFTRUTH1", "KEY_SHARED0001", "KEY_FLONLY0001"],
        [0.95, 0.92, 0.80, 0.50],
        global_excl={"KEY_BLOCKED001"},
        se_bag_excl_key="KEY_SELFTRUTH1",
        neg_only=False,
        forbidden_libs={"massbank"},  # blocks same-lib Flash self-truth KEY_SELFTRUTH1 (row 1, massbank)
        key_to_idx=key_to_idx,
        lib_pos_rows=lib_pos,
        lib_neg_rows=lib_neg,
        lib_rep_rows=lib_rep,
        row_canon_lib=row_canon_lib,
        valid_row_mask=valid_row_mask,
        key_lib_rows=key_lib_rows,
    )
    keys_out = [k for k, _, _, _ in merged]
    assert "KEY_BLOCKED001" not in keys_out
    assert "KEY_SELFTRUTH1" not in keys_out
    assert set(keys_out) == {"KEY_SHARED0001", "KEY_SEONLY0001", "KEY_FLONLY0001"}
    assert counts == {"se_only": 1, "fl_only": 1, "both": 1}
    assert all(0.0 < sim <= 0.999 for _, _, sim, _ in merged)


def test_resolve_panel_sidecar_flat_and_legacy(tmp_path: Path) -> None:
    # Legacy v4-flash layout when flat manifest does not exist
    assert _resolve_panel_sidecar(tmp_path, "np500", "r25") == tmp_path / "np500-k128-r25"
    assert _resolve_panel_sidecar(tmp_path, "h1", "r25") == tmp_path / "h1-k128-r25"
    assert _resolve_panel_sidecar(tmp_path, "w1", "r25") == tmp_path / "w1-r25"
    # Flat layout when `{panel}/manifest.json` exists
    (tmp_path / "np500").mkdir()
    (tmp_path / "np500/manifest.json").write_text("{}")
    assert _resolve_panel_sidecar(tmp_path, "np500", "r25") == tmp_path / "np500"


def test_copy_components_numba_detects_exact_copy_per_bag() -> None:
    # 2 query scans (0, 1) + 2 ref scans (2=copy of scan 0, 3=distinct)
    mz = np.array([100.0, 200.0, 150.0, 250.0, 100.0, 200.0, 180.0, 280.0], dtype=np.float64)
    inten = np.array([1.0, 0.5, 1.0, 0.5, 1.0, 0.5, 1.0, 0.5], dtype=np.float32)
    off = np.array([0, 2, 4, 6, 8], dtype=np.int64)
    order = np.argsort(mz)
    post = np.repeat(np.arange(4, dtype=np.int32), np.diff(off))[order]
    roots = _copy_components_numba(off, mz, inten, mz[order], post)
    assert roots[2] == roots[0]  # ref scan 2 is copy of query scan 0
    assert roots[2] != roots[1]  # ref scan 2 is NOT copy of query scan 1
    assert roots[3] not in (roots[0], roots[1])  # ref scan 3 is distinct

