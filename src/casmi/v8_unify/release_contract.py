"""Shared pure-stdlib v14 release contract validators (build, commit-stub preflight, and rerun entry).

Zero third-party dependencies so Kaggle launchers can load this module BEFORE `install_runtime()`
as well as from `build_kaggle_release.py`, `formula_recall.py`, `run_v8_stage.py`, and
`serve_v8_on_v7fix.py`.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

FORMULA_INDEX_FILE_PAIRS: tuple[tuple[str, str], ...] = (
    ("group_mass.npy", "group_formula.npy"),
    ("f_mass.npy", "f_formula.npy"),
)

# Exact runtime files read by `ModularNPIndex.load_default(..., include_hydro_parts=False, v4_clean=True)`
# from `--data-root` (`load_v4_embargo_keys`). Nothing outside this allowlist is ever staged or read.
DATA_ROOT_REQUIRED_RELPATHS: tuple[str, ...] = (
    "tmp/writer_analog_20261124/analog_store_v4_clean/forbidden_keys.npy",
    "tmp/writer_analog_20261124/wpack2_p128_guarded/molecules.parquet",
    "tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet",
    "splits/queries.parquet",
    "tmp/c3_writer_next_20261129/phase1_v2/z_np_meta.parquet",
)
DATA_ROOT_OPTIONAL_RELPATHS: tuple[str, ...] = (
    "splits/panel_policy_fresh.parquet",
    "bench/series-guard/wfsr-tuebingen-v2/held-keys.parquet",
    "tmp/c3_writer_next_20261129/phase1_v2/np500_meta.parquet",
    "tmp/verifier_20261122/np500/queries.parquet",
)
DATA_ROOT_ALLOWLIST: frozenset[str] = frozenset(
    (*DATA_ROOT_REQUIRED_RELPATHS, *DATA_ROOT_OPTIONAL_RELPATHS)
)

C1_CORPUS_REQUIRED_RELPATHS: tuple[str, ...] = (
    "structures.parquet",
    "spectra_store",
)


def is_hex64(value: object) -> bool:
    """Return True iff `value` is a 64-character lowercase/uppercase hex SHA-256 string."""
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value.lower())


def _check_forbidden_path_parts(path: Path, *, context: str, label: str) -> None:
    """Reject any path touching sealed H2 (`h2_frozen*`, `splits/h2*`) or forbidden `nist*` artifacts."""
    parts = [p.lower() for p in path.parts]
    for idx, part in enumerate(parts):
        if part.startswith("h2_frozen"):
            raise ValueError(f"{context}: forbidden sealed H2 {label} path rejected: {path}")
        if part == "splits" and idx + 1 < len(parts) and parts[idx + 1].startswith("h2"):
            raise ValueError(f"{context}: forbidden splits/h2* {label} path rejected: {path}")
        if part.startswith("nist"):
            raise ValueError(f"{context}: forbidden NIST {label} path rejected: {path}")


def assert_safe_staging_path(
    path: Path,
    *,
    allow_root: Path | None = None,
    allowlist: frozenset[str] | set[str] | None = None,
    context: str = "staging",
) -> Path:
    """Fail-closed path & symlink guard enforced BEFORE opening, reading, or copying any file.

    Checks:
      1. Logical `path`, raw symlink target (if `path` is a symlink), and fully resolved target
         must NEVER address `h2_frozen*`, `splits/h2*`, or `nist*`.
      2. When `allow_root` is provided, resolved target must stay inside `allow_root.resolve()`.
      3. When `allowlist` is provided, BOTH the logical relative path AND the resolved relative
         path under `allow_root` must appear in `allowlist`.
    """
    raw_p = Path(path)
    _check_forbidden_path_parts(raw_p, context=context, label="logical")

    if raw_p.is_symlink():
        raw_link = Path(os.readlink(raw_p))
        _check_forbidden_path_parts(raw_link, context=context, label="symlink-target")

    resolved = raw_p.resolve(strict=False)
    _check_forbidden_path_parts(resolved, context=context, label="resolved")

    if allow_root is not None:
        root_p = Path(allow_root)
        _check_forbidden_path_parts(root_p, context=context, label="allow-root")
        root_res = root_p.resolve(strict=False)
        _check_forbidden_path_parts(root_res, context=context, label="allow-root-resolved")
        if not resolved.is_relative_to(root_res):
            raise ValueError(
                f"{context}: resolved path escapes allowed root {root_res}: {raw_p} -> {resolved}"
            )
        if allowlist is not None:
            try:
                logical_rel = raw_p.relative_to(root_p).as_posix()
            except ValueError:
                try:
                    logical_rel = raw_p.relative_to(root_res).as_posix()
                except ValueError as exc:
                    raise ValueError(
                        f"{context}: logical path escapes allowlist root {root_p}: {raw_p}"
                    ) from exc
            resolved_rel = resolved.relative_to(root_res).as_posix()
            if logical_rel not in allowlist:
                raise ValueError(
                    f"{context}: logical path {logical_rel!r} is outside explicit runtime allowlist"
                )
            if resolved_rel not in allowlist:
                raise ValueError(
                    f"{context}: resolved symlink target {resolved_rel!r} escapes explicit runtime allowlist"
                )
    elif allowlist is not None:
        raise ValueError(f"{context}: allowlist check requires allow_root")

    return resolved


def validate_formula_index_dir(path: str | Path, *, context: str = "formula_index") -> tuple[str, str]:
    """Verify `path` is a directory containing at least one complete supported FormulaHead index pair.

    Matches `casmi.v8_unify.formula_recall.load_formula_index`:
      - `package-v7/formula/index`: `("group_mass.npy", "group_formula.npy")`
      - `WriterPack` `FormulaIndex`: `("f_mass.npy", "f_formula.npy")`
    """
    p = Path(path)
    if not p.is_dir():
        raise FileNotFoundError(f"{context}: formula index directory does not exist: {p}")
    for mass_name, form_name in FORMULA_INDEX_FILE_PAIRS:
        mass_p = p / mass_name
        form_p = p / form_name
        if (
            mass_p.is_file()
            and form_p.is_file()
            and mass_p.stat().st_size > 0
            and form_p.stat().st_size > 0
        ):
            return mass_name, form_name
    pairs_desc = " or ".join(f"{a}/{b}" for a, b in FORMULA_INDEX_FILE_PAIRS)
    raise FileNotFoundError(
        f"{context}: Formula index not found in {p} (expected non-empty {pairs_desc})"
    )


@dataclass(frozen=True)
class V14BundleIdentity:
    """Typed verified identity & policy flags for a `v14-specworld-clean-issuer` release bundle."""

    bundle_version: str
    bundle_sha256: str | None
    displacement_enabled: bool
    c1_enabled: bool
    c1_gate_exact_eligible: bool
    c1_pinned_corpus: str | None
    pass2_enabled: bool


def resolve_pinned_c1_corpus_name(
    bundle_raw: Mapping[str, object] | None,
    *,
    c1_gate_exact_eligible: bool = False,
) -> str | None:
    """Return the pinned C1 corpus identifier (e.g. `'library_open_v2'`) when C1 gating requires one."""
    disp_obj = (bundle_raw or {}).get("displacement_policy")
    disp = disp_obj if isinstance(disp_obj, Mapping) else {}
    explicit = disp.get("c1_pinned_corpus")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    policy_gated = bool(
        disp.get("enabled", False)
        and disp.get("c1_enabled", False)
        and disp.get("c1_gate_exact_eligible", False)
    )
    if c1_gate_exact_eligible or policy_gated:
        return "library_open_v2"
    return None


def validate_v14_bundle_identity(
    *,
    bundle_raw: Mapping[str, object],
    v8_header: Mapping[str, object] | None = None,
    bundle_sha256: str | None = None,
    require_v14: bool = True,
    context: str = "v14",
) -> V14BundleIdentity:
    """Single shared v14 bundle identity check across build, commit-stub preflight, and rerun entry.

    Rejects legacy `v13` bundles (or mismatched header/bundle versions or digests) fail-closed.
    """
    if not isinstance(bundle_raw, Mapping):
        raise ValueError(f"{context}: model_bundle.json must be a JSON object")

    version = str(bundle_raw.get("version") or "").strip()
    disp_obj = bundle_raw.get("displacement_policy")
    disp = disp_obj if isinstance(disp_obj, Mapping) else {}
    disp_enabled = bool(disp.get("enabled", False))
    c1_enabled = bool(disp.get("c1_enabled", False)) if disp_enabled else False
    c1_gate = bool(disp.get("c1_gate_exact_eligible", False)) if c1_enabled else False
    pass2_enabled = bool(disp.get("pass2_enabled", False)) if disp_enabled else False
    c1_pinned = resolve_pinned_c1_corpus_name(bundle_raw, c1_gate_exact_eligible=c1_gate)

    if require_v14:
        if not version or not version.startswith("v14"):
            raise ValueError(
                f"{context}: expected v14 bundle version in model_bundle.json, got {version!r} "
                "(rejecting legacy/non-v14 release)"
            )
        if not disp_enabled:
            raise ValueError(
                f"{context}: v14 bundle {version!r} requires displacement_policy.enabled=True"
            )

    eff_sha = bundle_sha256.strip().lower() if isinstance(bundle_sha256, str) and bundle_sha256.strip() else None
    if eff_sha is not None and not is_hex64(eff_sha):
        raise ValueError(f"{context}: invalid model_bundle.json sha256 digest {bundle_sha256!r}")

    if v8_header is not None:
        hdr_ver = str(v8_header.get("bundle_version") or "").strip()
        if require_v14:
            if not hdr_ver or not hdr_ver.startswith("v14"):
                raise ValueError(
                    f"{context}: expected v14 bundle_version in casmi-v8-release.json, got {hdr_ver!r} "
                    "(rejecting legacy/non-v14 release)"
                )
            if hdr_ver != version:
                raise ValueError(
                    f"{context}: casmi-v8-release.json bundle_version={hdr_ver!r} != "
                    f"model_bundle.json version={version!r}"
                )
        hdr_sha_raw = v8_header.get("bundle_sha256")
        if hdr_sha_raw is not None or require_v14:
            hdr_sha = str(hdr_sha_raw or "").strip().lower()
            if not is_hex64(hdr_sha):
                raise ValueError(
                    f"{context}: casmi-v8-release.json missing valid bundle_sha256 (got {hdr_sha_raw!r})"
                )
            if eff_sha is not None and hdr_sha != eff_sha:
                raise ValueError(
                    f"{context}: casmi-v8-release.json bundle_sha256={hdr_sha[:12]} != "
                    f"model_bundle.json sha256={eff_sha[:12]}"
                )
            eff_sha = hdr_sha

    return V14BundleIdentity(
        bundle_version=version,
        bundle_sha256=eff_sha,
        displacement_enabled=disp_enabled,
        c1_enabled=c1_enabled,
        c1_gate_exact_eligible=c1_gate,
        c1_pinned_corpus=c1_pinned,
        pass2_enabled=pass2_enabled,
    )
