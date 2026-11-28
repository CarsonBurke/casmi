"""Bind the measured GRPO stream to the original writer's guarded fit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.receipt import file_digest

WRITER = Path("data/tmp/writer_analog_20261124")
CHECKPOINT = WRITER / "runs/analog_v5_24k/best.pt"
FIT_STATE = CHECKPOINT.with_name("last.pt")
PACK = WRITER / "wpack2_p128_guarded"
ANALOG = WRITER / "analog_store_v4_clean"
COHORT = "9d905f2a1a8c01cdd4dff52b39226631e53e08aaead7c4170bddb259b1863da2"
GUARD = Path("data/tmp/c3_search_20261124/inputs")
OUTER = Path("data/tmp/codex_fwd_v45_hybrid_dag_20261127/held-report/query_rr.parquet")
FREEZE_SCOPE = Path("data/aligned/wpack2/molecules.parquet")
PANELS = ("w1", "np500-k128", "h1-k128")
ANALOG_AUDIT = (
    "guarded_train_scans_in_cc", "v3_copy_closed_scans_in_cc", "v3_copy_closed_owners_in_clean_lib",
    "forbidden_keys_in_clean_lib", "train_nb_embargo_hits",
)


def assert_population(keys, train, clean, panels, freeze_scope):
    if not keys.filter(pl.Series(train | clean)).is_in(freeze_scope.implode()).fill_null(False).all():
        raise ValueError("a measured owner falls outside the frozen pack's exposure union")
    for name, held in panels.items():
        hit = keys.is_in(held.implode()).fill_null(False).to_numpy()
        if np.any(hit & train) or np.any(hit & clean):
            raise ValueError(f"{name} metric-key overlap in measured fit or analog donors")


def assert_bank(guard, bank):
    inputs = guard["inputs"]
    if (
        guard["cohort_sha256"] != COHORT or bank["pack_cohort_sha256"] != COHORT
        or bank["guard_rows_sha256"] != inputs["guard_rows"]["sha256"]
        or bank["guard_keys_sha256"] != inputs["guard_keys"]["sha256"]
        or bank["v3_copy_closure_sha256"] != inputs["v3_copy_closure"]["v3_proof"]["sha256"]
        or bank["holdout_sha256"] != inputs["holdout"]["sha256"]
        or any(bank["audit"][name] != 0 for name in ANALOG_AUDIT)
    ):
        raise ValueError("pack and measured analog bank do not share the original fit and copy closure")


def admit(pack) -> tuple[dict, dict[str, Path]]:
    """Use the frozen exposure union's measured-key scope and the V5 pack's scan guard."""
    from casmi.aligned.pack import ROLE_TRAIN

    if pack.guard is None or pack.path != PACK:
        raise ValueError("the original guarded V5 fit pack is required")
    bank_path = ANALOG / "meta.json"
    assert_bank(pack.guard, json.loads(bank_path.read_bytes()))

    train = pack.molecules["train"].to_numpy()
    clean_path = ANALOG / "clean_lib.npy"
    clean = np.load(clean_path, mmap_mode="r", allow_pickle=False)
    spectra_path = PACK / "spectra.parquet"
    spectra = pl.read_parquet(spectra_path, columns=["mol", "spec_id"])
    direct_path = GUARD / "guard_rows.npy"
    want = pack.guard["inputs"]["guard_rows"]
    if file_digest(direct_path) != {k: want[k] for k in ("sha256", "bytes")}:
        raise ValueError("measured scan exclusions differ from the original writer guard")
    blocked = np.isin(spectra["spec_id"].to_numpy(), np.load(direct_path, allow_pickle=False))
    is_train = (pack.s_role & ROLE_TRAIN) != 0
    if (
        not np.array_equal(spectra["mol"].to_numpy(), pack.s_mol)
        or np.any(blocked & is_train)
        or np.any(~train[pack.s_mol] & is_train)
        or np.any(clean[pack.s_mol[blocked]])
    ):
        raise ValueError("measured scan or owner overlap in fit or analog donors")

    queries = pl.read_parquet(OUTER, columns=["panel", "truth_key"])
    panels = {p: queries.filter(panel=p)["truth_key"].drop_nulls().str.slice(0, 14).unique() for p in PANELS}
    if [len(panels[p]) for p in PANELS] != [2750, 500, 154]:
        raise ValueError("outer panel key rosters changed")
    assert_population(pack.molecules["key"], train, clean, panels,
                      pl.read_parquet(FREEZE_SCOPE, columns=["key"])["key"].drop_nulls())
    inputs = {
        "checkpoint": CHECKPOINT, "fit_state": FIT_STATE, "fit_guard": PACK / "fit_guard.json",
        "analog_manifest": bank_path, "train_neighbors": ANALOG / "train_nb.npy", "clean_donors": clean_path,
        "spectra": spectra_path, "scan_embargo": direct_path, "outer_panel_keys": OUTER,
        "frozen_exposure_pack_scope": FREEZE_SCOPE,
    }
    return {
        "cohort_sha256": COHORT,
        "measured_train_scans": int(is_train.sum()),
        "measured_train_owners": int(train.sum()),
        "clean_analog_owners": int(clean.sum()),
        "outer_metric_key_overlap": dict.fromkeys(PANELS, 0),
        "measured_guard_scan_overlap": 0,
        "frozen_exposure_pack_scope_missing_keys": 0,
        "synthesized_rows": 0,
    }, inputs
