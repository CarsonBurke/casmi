"""Shared pure-stdlib v14 release contract validators (build, commit-stub preflight, and rerun entry).

Zero third-party dependencies so Kaggle launchers can load this module BEFORE `install_runtime()`
as well as from `build_kaggle_release.py`, `formula_recall.py`, `run_v8_stage.py`, and
`serve_v8_on_v7fix.py`.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

FORMULA_INDEX_FILE_PAIRS: tuple[tuple[str, str], ...] = (
    ("group_mass.npy", "group_formula.npy"),
    ("f_mass.npy", "f_formula.npy"),
)

# Exact source-tree staging allowlist for `src/casmi/`
SOURCE_TREE_ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".py", ".pyi"})
SOURCE_TREE_ALLOWED_FILENAMES: frozenset[str] = frozenset({"py.typed"})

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

# Authoritative on-disk SHA-256 of `data/library_open_v2/structures.parquet`
LIBRARY_OPEN_V2_STRUCTURES_SHA256 = "d2f5772f5af56ee992b1450f08f6d3145355da446da659790b0fb83dca5b59cc"
C1_PINNED_CORPUS_STRUCTURES_SHA256_BY_NAME: dict[str, str] = {
    "library_open_v2": LIBRARY_OPEN_V2_STRUCTURES_SHA256,
}

# Exact runtime inference files loaded by `casmi.writer.specgen_v4.SpecEmbedDonorStore.__init__` / `.donor_keys`
SPECGEN_DONOR_STORE_REQUIRED_FILES: tuple[str, ...] = (
    "meta.json",
    "adduct_carrier.npy",
    "donor_cc_mz.npy",
    "donor_cc_off.npy",
    "donor_cc_w.npy",
    "donor_emb.npy",
    "donor_formula.npy",
    "donor_keys.parquet",
    "donor_len.npy",
    "donor_mass.npy",
    "donor_tok.npy",
    "donor_tok_off.npy",
)

# Exact runtime files loaded by `casmi.generate.donor_retriever.DonorEmbeddingBank.load`
MODULAR_NP_BANK_REQUIRED_FILES: tuple[str, ...] = (
    "keys.npy",
    "masses.npy",
    "embeddings_fp16.npy",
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
    assert_safe_staging_path(p, context=context)
    if not p.is_dir():
        raise FileNotFoundError(f"{context}: formula index directory does not exist: {p}")
    for mass_name, form_name in FORMULA_INDEX_FILE_PAIRS:
        mass_p = p / mass_name
        form_p = p / form_name
        if mass_p.is_symlink() or mass_p.exists():
            assert_safe_staging_path(mass_p, allow_root=p, context=f"{context}:{mass_name}")
        if form_p.is_symlink() or form_p.exists():
            assert_safe_staging_path(form_p, allow_root=p, context=f"{context}:{form_name}")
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


def validate_specgen_donor_store_dir(
    path: str | Path,
    *,
    context: str = "specgen_donor_store",
) -> None:
    """Verify `path` contains every exact runtime file loaded by `SpecEmbedDonorStore.__init__` / `.donor_keys`."""
    p = Path(path)
    assert_safe_staging_path(p, context=context)
    if not p.is_dir():
        raise FileNotFoundError(f"{context}: SpecGen donor store directory does not exist: {p}")
    missing: list[str] = []
    for fname in SPECGEN_DONOR_STORE_REQUIRED_FILES:
        fp = p / fname
        if fp.is_symlink() or fp.exists():
            assert_safe_staging_path(fp, allow_root=p, context=f"{context}:{fname}")
        if not fp.is_file() or fp.stat().st_size <= 0:
            missing.append(fname)
    if missing:
        raise FileNotFoundError(
            f"{context}: SpecGen donor store {p} missing required runtime file(s): {missing}"
        )
    meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"{context}: SpecGen donor store meta.json must be a JSON object in {p}")
    missing_meta = [k for k in ("d_emb", "n_donors", "k_retrieve") if k not in meta]
    if missing_meta:
        raise ValueError(
            f"{context}: SpecGen donor store meta.json missing required key(s) {missing_meta} in {p}"
        )


def validate_modular_np_bank_dir(
    path: str | Path,
    *,
    context: str = "modular_np_bank",
) -> None:
    """Verify `path` contains every exact runtime file loaded by `DonorEmbeddingBank.load`."""
    p = Path(path)
    assert_safe_staging_path(p, context=context)
    if not p.is_dir():
        raise FileNotFoundError(f"{context}: Modular NP donor bank directory does not exist: {p}")
    missing: list[str] = []
    for fname in MODULAR_NP_BANK_REQUIRED_FILES:
        fp = p / fname
        if fp.is_symlink() or fp.exists():
            assert_safe_staging_path(fp, allow_root=p, context=f"{context}:{fname}")
        if not fp.is_file() or fp.stat().st_size <= 0:
            missing.append(fname)
    if missing:
        raise FileNotFoundError(
            f"{context}: Modular NP donor bank {p} missing required runtime file(s): {missing}"
        )


def _sha256_file_hex(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


@dataclass(frozen=True)
class V14BundleIdentity:
    """Typed verified identity & policy flags for a `v14-specworld-clean-issuer` release bundle."""

    bundle_version: str
    bundle_sha256: str | None
    displacement_enabled: bool
    c1_enabled: bool
    c1_gate_exact_eligible: bool
    c1_pinned_corpus: str | None
    c1_pinned_corpus_structures_sha256: str | None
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


def resolve_pinned_c1_corpus_structures_sha256(
    bundle_raw: Mapping[str, object] | None,
    *,
    c1_gate_exact_eligible: bool = False,
    pinned_corpus_name: str | None = None,
    context: str = "c1_corpus",
) -> str | None:
    """Resolve and validate the mandatory `structures.parquet` SHA-256 content pin for a pinned C1 corpus.

    For canonical `'library_open_v2'`, ALWAYS enforces `LIBRARY_OPEN_V2_STRUCTURES_SHA256` (rejecting
    any bundle that attempts to substitute a different digest under `'library_open_v2'`).
    For any other explicit `c1_pinned_corpus`, requires an explicit valid 64-hex
    `c1_pinned_corpus_structures_sha256` in `displacement_policy`.
    """
    eff_name = (
        pinned_corpus_name.strip()
        if isinstance(pinned_corpus_name, str) and pinned_corpus_name.strip()
        else resolve_pinned_c1_corpus_name(bundle_raw, c1_gate_exact_eligible=c1_gate_exact_eligible)
    )
    if eff_name is None:
        return None
    disp_obj = (bundle_raw or {}).get("displacement_policy")
    disp = disp_obj if isinstance(disp_obj, Mapping) else {}
    raw_sha = disp.get("c1_pinned_corpus_structures_sha256")
    canonical = C1_PINNED_CORPUS_STRUCTURES_SHA256_BY_NAME.get(eff_name)
    if raw_sha is not None and str(raw_sha).strip():
        norm_sha = str(raw_sha).strip().lower()
        if not is_hex64(norm_sha):
            raise ValueError(
                f"{context}: invalid c1_pinned_corpus_structures_sha256 {raw_sha!r} for pinned corpus {eff_name!r}"
            )
        if canonical is not None and norm_sha != canonical:
            raise ValueError(
                f"{context}: c1_pinned_corpus_structures_sha256={norm_sha[:12]} disagrees with canonical "
                f"{eff_name!r} digest {canonical[:12]}"
            )
        return norm_sha
    if canonical is not None:
        return canonical
    raise ValueError(
        f"{context}: pinned C1 corpus {eff_name!r} requires explicit c1_pinned_corpus_structures_sha256 content pin"
    )


def validate_c1_corpus_dir(
    path: str | Path,
    *,
    expected_structures_sha256: str | None = None,
    pinned_corpus_name: str | None = None,
    context: str = "c1_corpus",
) -> str:
    """Verify `path` has `spectra_store/` + non-empty `structures.parquet` matching the pinned SHA-256 digest."""
    p = Path(path)
    assert_safe_staging_path(p, context=context)
    if not p.is_dir():
        raise FileNotFoundError(f"{context}: C1 corpus directory does not exist: {p}")
    spectra_dir = p / "spectra_store"
    structs_p = p / "structures.parquet"
    if spectra_dir.is_symlink() or spectra_dir.exists():
        assert_safe_staging_path(spectra_dir, allow_root=p, context=f"{context}:spectra_store")
    if structs_p.is_symlink() or structs_p.exists():
        assert_safe_staging_path(structs_p, allow_root=p, context=f"{context}:structures.parquet")
    if not spectra_dir.is_dir() or not structs_p.is_file() or structs_p.stat().st_size <= 0:
        raise FileNotFoundError(
            f"{context}: C1 corpus {p} missing spectra_store or structures.parquet"
        )
    exp_sha = expected_structures_sha256
    if exp_sha is None and pinned_corpus_name is not None:
        exp_sha = C1_PINNED_CORPUS_STRUCTURES_SHA256_BY_NAME.get(str(pinned_corpus_name).strip())
    obs_sha = _sha256_file_hex(structs_p)
    if exp_sha is not None:
        norm_exp = str(exp_sha).strip().lower()
        if not is_hex64(norm_exp):
            raise ValueError(f"{context}: invalid expected C1 corpus structures.parquet SHA-256 {exp_sha!r}")
        if obs_sha != norm_exp:
            raise ValueError(
                f"{context}: C1 corpus structures.parquet SHA-256 mismatch for pinned corpus "
                f"{pinned_corpus_name!r} in {p} (got {obs_sha[:12]}, expected {norm_exp[:12]})"
            )
    return obs_sha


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
    c1_pinned_sha = (
        resolve_pinned_c1_corpus_structures_sha256(
            bundle_raw,
            c1_gate_exact_eligible=c1_gate,
            pinned_corpus_name=c1_pinned,
            context=context,
        )
        if c1_pinned is not None
        else None
    )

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
        hdr_c1_sha = v8_header.get("c1_pinned_corpus_structures_sha256")
        if hdr_c1_sha is not None and str(hdr_c1_sha).strip():
            norm_hdr_c1 = str(hdr_c1_sha).strip().lower()
            if not is_hex64(norm_hdr_c1):
                raise ValueError(
                    f"{context}: casmi-v8-release.json invalid c1_pinned_corpus_structures_sha256 {hdr_c1_sha!r}"
                )
            if c1_pinned_sha is not None and norm_hdr_c1 != c1_pinned_sha:
                raise ValueError(
                    f"{context}: casmi-v8-release.json c1_pinned_corpus_structures_sha256={norm_hdr_c1[:12]} != "
                    f"expected {c1_pinned_sha[:12]}"
                )

    return V14BundleIdentity(
        bundle_version=version,
        bundle_sha256=eff_sha,
        displacement_enabled=disp_enabled,
        c1_enabled=c1_enabled,
        c1_gate_exact_eligible=c1_gate,
        c1_pinned_corpus=c1_pinned,
        c1_pinned_corpus_structures_sha256=c1_pinned_sha,
        pass2_enabled=pass2_enabled,
    )
