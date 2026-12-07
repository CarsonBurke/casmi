"""Kaggle submission kernel for `v15-clean-5eng` (Clean 5-Engine Equal-Evidence Flagship).

Serves `UnifiedExactKeyIssuer v3.2` (`v32_5eng_coalesce_sawri`) over Stage-A (`fsi-fix` `w1.py` +
`writer_work`, generating the exact Stage-A shortlist via `s` matching offline `mlq 33648`) with 5
clean live FP16 physics engines + aux sensors on `2xT4`. Stage-B's 5 engines and `UnifiedExactKeyIssuer
v3.2` drop and never read `s2`, `pc_sids`, `in_library`, or `release` as model features; live Stage-B
scores `Forward-v6b-v2` and equal-evidence `E2E` directly without legacy `v6b-v1`/`E2E-legacy` passes
(validated by 10/10 Top-1 H1 parity). `library_open_v2` is the competition-allowed NIST-free open
reference library for live test inference (`kaggle_live_open_library`), with explicit
`--exclude-keys-global` / `--h2-embargo-mask` embargo for offline H1/H2 evaluation:
  - Engine 1: Forward-v6b-v2-AliasClean (`ema_best.pt`)
  - Engine 2: SpecUni v33-AliasClean (`ema_stage2a.pt`, `cap120k + chunk_k=24` + intact Top-32 duel)
  - Engine 3: SpecDelta v2 (`best.pt`) + SpecEmbed-v3 open-library analog bank
  - Engine 4: E2E-v10.2 + E2E-v2 Equal-Evidence (`max_scans=16`, `coalesce_sawri`)
  - Engine 5: C1BagGraphMatcher v5 (`bag_graph_v5/best.pt`) against pinned `library_open_v2`
  - Aux:      Stage1-Unified v5 (`s1u_v5`) + FormulaHead (`casmi-package-v7`)

Hardened with:
  1. Bulletproof `--commit-stub` weekly GPU quota protection:
     - `DEFAULT_COMMIT_STUB_ONLY = True` (billed non-rerun commits ALWAYS fail-closed into `<60s`
       preflight stub unless `CASMI_COMMIT_STUB_ONLY=0` is explicitly set; scoring reruns with
       `KAGGLE_IS_COMPETITION_RERUN` in `{"1", "true", "yes"}` ALWAYS bypass stub mode).
     - `CommitStubTimeout(BaseException)` + `SIGALRM(60)` hard wall-clock bound.
     - Single pruned scandir walk (`_scan_input_markers`), path confinement + symlink escape guard,
       manifest verification, syntax-compile, and real parse-only `argparse` validation of the exact
       staged `run_v15_stage.py` CLI argv.
  2. Fail-closed Stage-B publication on real scoring reruns:
     - Stage-A (`fsi-fix` `w1.py`) writes ONLY inside `TREE`, NEVER to `WORK/submission.csv`.
     - `WORK/submission.csv` is published atomically ONLY after Stage-B (`run_v15_stage.py`) exits 0
       AND `v15_stage_receipt.json` proves `nan_scores == 0`, `duplicate_metric_keys == 0`, and
       exact SHA-256 + byte-size match on `submission.csv`.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import csv
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath

INPUT = Path(os.environ.get("CASMI_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("CASMI_WORK", "/kaggle/working"))
TREE = Path(os.environ.get("CASMI_TREE", "/tmp/casmi"))

RERUN = "KAGGLE_IS_COMPETITION_RERUN"
COMMIT_STUB_REQUIRED_ENV = "CASMI_COMMIT_STUB_ONLY"
DEFAULT_COMMIT_STUB_ONLY = True
COMMIT_STUB_DEADLINE_S = 60

VISIBLE_TEST_SHA256 = "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0"
VISIBLE_TEST_BYTES = 4848729
VISIBLE_SAMPLE_SHA256 = "34c45718efeb03b9d130c7f1ed5a1a72f92c8818479a49d5feef08b5a9f18e04"
VISIBLE_SAMPLE_BYTES = 43619
STUB_SMALL_HASH_MAX_BYTES = 1024 * 1024

V15_RELEASE = "casmi-v15-release.json"
V7_PACKAGE = "casmi-c3-v7.json"
MAX_RANK = 25
FALLBACK = "CCO"
START = time.monotonic()

V15_REQUIRED_FILE_KEYS = (
    "run_stage_a_relpath",
    "run_stage_relpath",
    "fwd6b_v2_relpath",
    "specuni_v33_relpath",
    "specdelta_v2_relpath",
    "e2e_v2_relpath",
    "c1_v6_relpath",
    "s1u_v5_relpath",
    "s1u_adducts_relpath",
    "se3_relpath",
    "curated_flags_relpath",
)
V15_REQUIRED_DIR_KEYS = (
    "issuer_model_relpath",
    "se3_cache_relpath",
)
V7_REQUIRED_FILES = (
    "engines/e2e/ema_fixed.pt",
    "engines/e2e_backbone/ema_5176.pt",
    "engines/writer_v5/best_bf16.pt",
    "formula/index/group_formula.npy",
    "formula/index/group_mass.npy",
    "formula/index/meta.json",
)
FORBIDDEN_PATH_PARTS = frozenset({"nist", "h2_sealed", "sealed_h2", "pc_sids", "pcsid"})

_FIND_SKIP_DIRS = frozenset(
    {
        "__pycache__",
        "src",
        "wheels",
        "data",
        "engines",
        "fwd6b_v2",
        "specuni_v33",
        "specuni_v34",
        "specuni_v35p1",
        "specdelta_v2",
        "e2e_v2",
        "c1_v5",
        "c1_v6",
        "c1_v7",
        "s1u_v5",
        "se3",
        "se3_cache",
        "c1_corpus",
        "db",
        "issuer_v32",
        "issuer_secondary",
        "spectra_store",
    }
)


def stamp(msg: str) -> None:
    dt = time.monotonic() - START
    print(f"[{dt:7.1f}s] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _parse_rerun_flag() -> bool:
    """Strictly parse `KAGGLE_IS_COMPETITION_RERUN`: `'1'`/`'true'`/`'yes'` -> True,
    unset/empty -> False, ambiguous (`'0'`, `'false'`, `'no'`, etc.) -> raise ValueError."""
    raw = os.environ.get(RERUN)
    if raw is None or raw == "":
        return False
    low = raw.strip().lower()
    if low in {"1", "true", "yes"}:
        return True
    raise ValueError(
        f"commit_stub: ambiguous {RERUN}={raw!r} (expected unset/empty for commit or '1'/'true'/'yes' for scoring rerun); "
        "failing fast to protect weekly GPU quota"
    )


def _parse_commit_stub_required_flag() -> bool:
    raw = os.environ.get(COMMIT_STUB_REQUIRED_ENV)
    if raw is None or raw == "":
        return bool(DEFAULT_COMMIT_STUB_ONLY)
    low = raw.strip().lower()
    if low in {"1", "true", "yes"}:
        return True
    if low in {"0", "false", "no"}:
        return False
    raise ValueError(
        f"commit_stub: ambiguous {COMMIT_STUB_REQUIRED_ENV}={raw!r} (expected '1'/'0' or unset); "
        "failing fast to protect weekly GPU quota"
    )


class CommitStubTimeout(BaseException):
    """Dedicated non-OSError/non-Exception alarm so discovery `except OSError:` can never swallow SIGALRM."""


@contextlib.contextmanager
def _stub_deadline(seconds: int = COMMIT_STUB_DEADLINE_S):
    use_alarm = seconds > 0 and hasattr(signal, "SIGALRM")
    if not use_alarm:
        yield
        return

    def _on_alarm(_signum: int, _frame: object) -> None:
        raise CommitStubTimeout(f"commit-stub preflight exceeded hard {seconds}s deadline")

    prev = signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(int(seconds))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev)


def _assert_confined_relpath(root: Path, rel: str, *, context: str) -> Path:
    """Validate relative path is normalized, has no forbidden components, and resolves inside `root`."""
    if not rel or rel.startswith("/") or "\\" in rel:
        raise ValueError(f"[{context}] Invalid relpath: {rel!r}")
    parts = PurePosixPath(rel).parts
    if any(p in ("..", "", ".") for p in parts):
        raise ValueError(f"[{context}] Unsafe relpath components: {rel!r}")
    for p in parts:
        if p.lower() in FORBIDDEN_PATH_PARTS:
            raise ValueError(f"[{context}] Forbidden path component {p!r} in {rel!r}")
    root_res = root.resolve()
    cand = root / rel
    if cand.is_symlink():
        raise ValueError(f"[{context}] Refusing symlink in release bundle: {cand}")
    cand_res = cand.resolve()
    try:
        cand_res.relative_to(root_res)
    except ValueError as exc:
        raise ValueError(f"[{context}] Path escapes release root: {cand_res} not under {root_res}") from exc
    return cand


def _scan_input_markers(root: Path, wanted: set[str], max_depth: int = 3) -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = {w: [] for w in wanted}
    if not root.is_dir():
        return found

    def _walk(cur: Path, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    name = entry.name
                    if name in wanted and entry.is_file(follow_symlinks=False):
                        found[name].append(Path(entry.path))
                    elif depth < max_depth and name not in _FIND_SKIP_DIRS and entry.is_dir(follow_symlinks=False):
                        _walk(Path(entry.path), depth + 1)
        except OSError:
            return

    _walk(root, 0)
    return found


def _verify_stage_cli_compat(cmd: list[str], stage_source: str) -> list[str]:
    """Parse-only `argparse` validation of `cmd` against staged `run_v15_stage.py`'s `build_parser()`."""
    tree = ast.parse(stage_source, filename="run_v15_stage.py")
    build_def = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_parser"),
        None,
    )
    if build_def is None:
        raise RuntimeError("Staged run_v15_stage.py missing build_parser()")
    mod = ast.Module(body=[build_def], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict[str, object] = {"argparse": argparse, "Path": Path, "__doc__": "stage"}
    exec(compile(mod, "run_v15_stage.py", "exec"), ns)
    parser: argparse.ArgumentParser = ns["build_parser"]()  # type: ignore[operator]

    def _raise_err(msg: str) -> None:
        raise ValueError(f"CLI incompatibility in run_v15_stage.py: {msg}")

    parser.error = _raise_err  # type: ignore[assignment]
    # cmd is [python, script, ...args]
    argv = cmd[2:]
    parser.parse_args(argv)
    return argv


def _build_stage_a_cmd(
    *,
    v15_root: Path,
    v15_header: dict,
    test: Path,
    sample: Path,
    assets: Path,
    overlay: Path,
    writer: Path,
    tree: Path,
    work_root: Path,
    out_receipt: Path,
    runtime_marker: Path | None,
    isomers_marker: Path | None = None,
    workers: int,
    rerun: bool,
) -> list[str]:
    script = _assert_confined_relpath(v15_root, str(v15_header["run_stage_a_relpath"]), context="cmd:run_stage_a")
    cmd = [
        sys.executable,
        str(script),
        "--test", str(test),
        "--sample", str(sample),
        "--assets", str(assets),
        "--overlay", str(overlay),
        "--writer", str(writer),
        "--tree", str(tree),
        "--work-root", str(work_root),
        "--out-receipt", str(out_receipt),
        "--workers", str(int(workers)),
    ]
    if runtime_marker is not None:
        cmd.extend(["--runtime-marker", str(runtime_marker)])
    if isomers_marker is not None:
        cmd.extend(["--isomers-marker", str(isomers_marker)])
    if rerun:
        cmd.append("--rerun")
    return cmd


def _build_v15_stage_cmd(
    *,
    v15_root: Path,
    v15_header: dict,
    v7_root: Path,
    writer_work: Path,
    ranked: Path,
    queries: Path,
    spectra_store: Path,
    sample: Path,
    out_csv: Path,
    out_receipt: Path,
    work_dir: Path,
    db_structures: Path | None,
    devices: str,
    workers: int,
) -> list[str]:
    script = _assert_confined_relpath(v15_root, str(v15_header["run_stage_relpath"]), context="cmd:run_stage")
    c1_corpus_rel = str(v15_header.get("c1_corpus_relpath") or "")
    c1_corpus = (
        _assert_confined_relpath(v15_root, c1_corpus_rel, context="cmd:c1_corpus")
        if c1_corpus_rel
        else v15_root / "c1_corpus"
    )
    cmd = [
        sys.executable,
        str(script),
        "--writer-work", str(writer_work),
        "--ranked", str(ranked),
        "--queries", str(queries),
        "--spectra-store", str(spectra_store),
        "--sample-submission", str(sample),
        "--out-csv", str(out_csv),
        "--out-receipt", str(out_receipt),
        "--work-dir", str(work_dir),
        "--fwd6b-v2-ckpt", str(_assert_confined_relpath(v15_root, str(v15_header["fwd6b_v2_relpath"]), context="cmd:fwd6b_v2")),
        "--specuni-v33-ckpt", str(_assert_confined_relpath(v15_root, str(v15_header.get("specuni_relpath") or v15_header["specuni_v33_relpath"]), context="cmd:specuni")),
        "--specdelta-v2-ckpt", str(_assert_confined_relpath(v15_root, str(v15_header["specdelta_v2_relpath"]), context="cmd:specdelta_v2")),
        "--e2e-v10-ckpt", str(_assert_confined_relpath(v7_root, "engines/e2e/ema_fixed.pt", context="cmd:e2e_v10")),
        "--e2e-v2-ckpt", str(_assert_confined_relpath(v15_root, str(v15_header["e2e_v2_relpath"]), context="cmd:e2e_v2")),
        "--e2e-backbone-ckpt", str(_assert_confined_relpath(v7_root, "engines/e2e_backbone/ema_5176.pt", context="cmd:e2e_backbone")),
        "--c1-v6-ckpt", str(_assert_confined_relpath(v15_root, str(v15_header["c1_v6_relpath"]), context="cmd:c1_v6")),
        "--s1u-v5-ckpt", str(_assert_confined_relpath(v15_root, str(v15_header["s1u_v5_relpath"]), context="cmd:s1u_v5")),
        "--s1u-adducts-path", str(_assert_confined_relpath(v15_root, str(v15_header["s1u_adducts_relpath"]), context="cmd:s1u_adducts")),
        "--se3-ckpt", str(_assert_confined_relpath(v15_root, str(v15_header["se3_relpath"]), context="cmd:se3")),
        "--se3-cache-dir", str(_assert_confined_relpath(v15_root, str(v15_header["se3_cache_relpath"]), context="cmd:se3_cache")),
        "--c1-corpus-dir", str(c1_corpus),
        "--curated-flags", str(_assert_confined_relpath(v15_root, str(v15_header["curated_flags_relpath"]), context="cmd:curated_flags")),
        "--fh-writer-ckpt", str(_assert_confined_relpath(v7_root, "engines/writer_v5/best_bf16.pt", context="cmd:fh_writer")),
        "--fh-index-dir", str(_assert_confined_relpath(v7_root, "formula/index", context="cmd:fh_index")),
        "--issuer-model-dir", str(_assert_confined_relpath(v15_root, str(v15_header["issuer_model_relpath"]), context="cmd:issuer")),
        "--devices", str(devices),
        "--workers", str(int(workers)),
    ]
    if db_structures is not None:
        cmd.extend(["--db-structures", str(db_structures)])
    isodiff_rel = str(v15_header.get("isodiff_v3_relpath") or "")
    if isodiff_rel:
        cmd.extend(["--isodiff-v3-ckpt", str(_assert_confined_relpath(v15_root, isodiff_rel, context="cmd:isodiff_v3"))])
    su35p1_rel = str(v15_header.get("specuni_v35p1_relpath") or "")
    if su35p1_rel:
        cmd.extend(["--specuni-v35p1-ckpt", str(_assert_confined_relpath(v15_root, su35p1_rel, context="cmd:specuni_v35p1"))])
    c1_v7_rel = str(v15_header.get("c1_v7_relpath") or "")
    if c1_v7_rel:
        cmd.extend(["--c1-v7-ckpt", str(_assert_confined_relpath(v15_root, c1_v7_rel, context="cmd:c1_v7"))])
    sec_issuer_rel = str(v15_header.get("secondary_issuer_model_relpath") or "")
    if sec_issuer_rel:
        sec_w = float(v15_header.get("secondary_issuer_weight", 0.5))
        cmd.extend(
            [
                "--secondary-issuer-model-dir",
                str(_assert_confined_relpath(v15_root, sec_issuer_rel, context="cmd:secondary_issuer")),
                "--secondary-issuer-weight",
                str(sec_w),
            ]
        )
    return cmd


def validate_v15_release_bundle(
    v15_root: Path,
    v15_header: dict,
    *,
    v7_root: Path,
    full_hash: bool = False,
    allow_missing_corpus: bool = False,
) -> dict:
    """Validate `casmi-v15-clean-5eng` + `casmi-package-v7` integrity, confinement, and manifest."""
    if v15_header.get("schema_version") != "casmi_v15_clean_5eng_v1":
        raise ValueError(f"Unsupported v15 schema_version: {v15_header.get('schema_version')!r}")
    manifest_p = _assert_confined_relpath(v15_root, "casmi-release.json", context="v15:manifest")
    manifest = json.loads(manifest_p.read_text())
    files_map: dict = manifest.get("files", {})
    if not files_map:
        raise ValueError("Empty casmi-release.json manifest")

    for k in V15_REQUIRED_FILE_KEYS:
        rel = str(v15_header.get(k) or "")
        if rel not in files_map:
            raise ValueError(f"Required v15 file {k}={rel!r} missing from casmi-release.json")
        p = _assert_confined_relpath(v15_root, rel, context=f"v15:{k}")
        if not p.is_file() or p.stat().st_size <= 0:
            raise FileNotFoundError(f"Missing/empty required v15 file: {p}")

    for opt_k, opt_label in (
        ("isodiff_v3_relpath", "v16 IsoDiff-v3"),
        ("specuni_v35p1_relpath", "v17 SpecUni v35.1-Full"),
        ("c1_v7_relpath", "v17 C1 v7"),
    ):
        opt_rel = str(v15_header.get(opt_k) or "")
        if opt_rel:
            if opt_rel not in files_map:
                raise ValueError(f"Optional {opt_label} file {opt_k}={opt_rel!r} missing from casmi-release.json")
            p_opt = _assert_confined_relpath(v15_root, opt_rel, context=f"v15:{opt_k}")
            if not p_opt.is_file() or p_opt.stat().st_size <= 0:
                raise FileNotFoundError(f"Missing/empty {opt_label} file: {p_opt}")

    sec_issuer_rel = str(v15_header.get("secondary_issuer_model_relpath") or "")
    if sec_issuer_rel:
        d_sec = _assert_confined_relpath(v15_root, sec_issuer_rel, context="v15:secondary_issuer_model_relpath")
        if not d_sec.is_dir():
            raise FileNotFoundError(f"Missing secondary issuer directory: {d_sec}")
        sec_meta_rel = f"{sec_issuer_rel}/exact_key_meta.json"
        if sec_meta_rel not in files_map:
            raise ValueError(f"Secondary issuer metadata {sec_meta_rel!r} missing from casmi-release.json")

    for k in V15_REQUIRED_DIR_KEYS:
        rel = str(v15_header.get(k) or "")
        d = _assert_confined_relpath(v15_root, rel, context=f"v15:{k}")
        if not d.is_dir():
            raise FileNotFoundError(f"Missing required v15 directory: {d}")

    c1_corpus_rel = str(v15_header.get("c1_corpus_relpath") or "")
    if not allow_missing_corpus:
        if not c1_corpus_rel:
            raise ValueError("FAIL-CLOSED: c1_corpus_relpath is empty (refusing --skip-corpus release bundle)")
        c1_dir = _assert_confined_relpath(v15_root, c1_corpus_rel, context="v15:c1_corpus_relpath")
        if not c1_dir.is_dir():
            raise FileNotFoundError(f"FAIL-CLOSED: missing required c1_corpus directory: {c1_dir}")
        for req_sub in ("structures.parquet", "spectra_store/adducts.txt"):
            sub_p = _assert_confined_relpath(v15_root, f"{c1_corpus_rel}/{req_sub}", context=f"v15:c1_corpus:{req_sub}")
            if not sub_p.is_file() or sub_p.stat().st_size <= 0:
                raise FileNotFoundError(f"FAIL-CLOSED: missing/empty required c1_corpus file: {sub_p}")

    issuer_meta_rel = f"{v15_header['issuer_model_relpath']}/exact_key_meta.json"
    if issuer_meta_rel not in files_map:
        raise ValueError(f"Issuer v3.2 metadata {issuer_meta_rel!r} missing from casmi-release.json")

    # Stat + small-file SHA-256 verification (or full SHA-256 when full_hash=True).
    n_verified = 0
    n_hashed = 0
    for rel, rec in files_map.items():
        p = _assert_confined_relpath(v15_root, str(rel), context=f"manifest:{rel}")
        if str(rel) == "dataset-metadata.json" and not p.is_file():
            # Kaggle strips upload-only dataset-metadata.json when mounting datasets under /kaggle/input.
            continue
        if not p.is_file():
            raise FileNotFoundError(f"Manifest file missing: {p}")
        obs_sz = int(p.stat().st_size)
        exp_sz = int(rec["bytes"])
        if obs_sz != exp_sz:
            raise ValueError(f"Size mismatch for {rel}: observed={obs_sz} expected={exp_sz}")
        if full_hash or obs_sz <= STUB_SMALL_HASH_MAX_BYTES or str(rel).endswith((".py", ".json")):
            obs_sha = _sha256_file(p)
            if obs_sha != str(rec["sha256"]):
                raise ValueError(f"SHA-256 mismatch for {rel}: observed={obs_sha} expected={rec['sha256']}")
            n_hashed += 1
        n_verified += 1

    # Verify required casmi-package-v7 assets (E2E-v10.2, backbone, FormulaHead).
    for rel in V7_REQUIRED_FILES:
        p = _assert_confined_relpath(v7_root, rel, context=f"v7:{rel}")
        if not p.is_file() or p.stat().st_size <= 0:
            raise FileNotFoundError(f"Missing/empty required casmi-package-v7 asset: {p}")

    return {"n_manifest_files": n_verified, "n_hashed_files": n_hashed}


def atomic_publish(candidate: Path, out: Path, expected_sha256: str, expected_bytes: int) -> None:
    """Atomically publish verified `candidate` to `out` after verifying SHA-256 and byte-size."""
    obs_bytes = int(candidate.stat().st_size)
    if obs_bytes != int(expected_bytes):
        raise RuntimeError(f"atomic_publish size mismatch: {obs_bytes} != {expected_bytes}")
    obs_sha = _sha256_file(candidate)
    if obs_sha != expected_sha256:
        raise RuntimeError(f"atomic_publish SHA-256 mismatch: {obs_sha} != {expected_sha256}")
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".sub_", suffix=".tmp", dir=str(out.parent))
    os.close(fd)
    tmp_p = Path(tmp_name)
    try:
        shutil.copy2(candidate, tmp_p)
        os.replace(tmp_p, out)
    finally:
        if tmp_p.exists():
            tmp_p.unlink()


def validate_and_publish_stage_b(
    *,
    stage_b_csv: Path,
    receipt_path: Path,
    sample_path: Path,
    out_csv: Path,
) -> dict:
    """Fail-closed validation of Stage-B `v15_stage_receipt.json` + atomic publish to `out_csv`."""
    if not receipt_path.is_file():
        raise RuntimeError(f"FAIL-CLOSED: missing Stage-B receipt {receipt_path}")
    if not stage_b_csv.is_file():
        raise RuntimeError(f"FAIL-CLOSED: missing Stage-B submission CSV {stage_b_csv}")
    rec = json.loads(receipt_path.read_text())
    if int(rec.get("nan_scores", -1)) != 0:
        raise RuntimeError(f"FAIL-CLOSED: Stage-B reported nan_scores={rec.get('nan_scores')}")
    if int(rec.get("duplicate_metric_keys", -1)) != 0:
        raise RuntimeError(f"FAIL-CLOSED: Stage-B reported duplicate_metric_keys={rec.get('duplicate_metric_keys')}")
    if int(rec.get("duplicate_smiles_post_padding", -1)) != 0:
        raise RuntimeError(
            f"FAIL-CLOSED: Stage-B reported duplicate_smiles_post_padding={rec.get('duplicate_smiles_post_padding')}"
        )

    with sample_path.open("r", newline="") as fh:
        s_rows = list(csv.reader(fh))
    with stage_b_csv.open("r", newline="") as fh:
        c_rows = list(csv.reader(fh))
    if not s_rows or not c_rows:
        raise RuntimeError("FAIL-CLOSED: empty sample or candidate CSV")
    n_test = max(0, len(s_rows) - 1)
    n_fallback = int(rec.get("n_fallback_rows", -1))
    max_fallbacks = max(5, int(0.05 * n_test))
    if n_fallback < 0 or n_fallback > max_fallbacks:
        raise RuntimeError(
            f"FAIL-CLOSED: Stage-B reported n_fallback_rows={n_fallback} "
            f"(allowed <= {max_fallbacks} for n_test={n_test})"
        )
    if n_fallback > 0:
        stamp(f"Stage-B accepted {n_fallback}/{n_test} fallback rows (limit={max_fallbacks})")
    if s_rows[0] != ["molecule_id", "smiles"] or c_rows[0] != ["molecule_id", "smiles"]:
        raise RuntimeError(
            f"FAIL-CLOSED: CSV header must be ['molecule_id', 'smiles']: sample={s_rows[0]} cand={c_rows[0]}"
        )
    if len(c_rows) != len(s_rows):
        raise RuntimeError(f"FAIL-CLOSED: CSV row count mismatch: {len(c_rows)} != {len(s_rows)}")
    s_ids = [r[0] for r in s_rows[1:]]
    c_ids = [r[0] for r in c_rows[1:]]
    if c_ids != s_ids:
        raise RuntimeError("FAIL-CLOSED: molecule_id order mismatch vs sample_submission.csv")
    for row_i, row in enumerate(c_rows[1:], start=1):
        if len(row) != 2:
            raise RuntimeError(f"FAIL-CLOSED: row {row_i} has {len(row)} columns (expected 2)")
        parts = [p.strip() for p in row[1].split(";")]
        if len(parts) != MAX_RANK or any(not p for p in parts) or len(set(parts)) != MAX_RANK:
            raise RuntimeError(
                f"FAIL-CLOSED: row {row_i} ({row[0]}) must have {MAX_RANK} unique non-empty semicolon-delimited SMILES "
                f"(got len={len(parts)}, unique={len(set(parts))})"
            )

    atomic_publish(
        stage_b_csv,
        out_csv,
        expected_sha256=str(rec["submission_sha256"]),
        expected_bytes=int(rec["submission_bytes"]),
    )
    return rec


def run_commit_stub_preflight(
    *,
    input_root: Path,
    work_root: Path,
    allow_custom_sample: bool = False,
    allow_missing_corpus: bool = False,
) -> dict:
    """Fast (<60s) quota-protected commit-stub preflight verifying bundle, syntax, and CLI parity."""
    t0 = time.monotonic()
    with _stub_deadline(COMMIT_STUB_DEADLINE_S):
        markers = _scan_input_markers(
            input_root,
            {V15_RELEASE, V7_PACKAGE, "sample_submission.csv"},
            max_depth=4,
        )
        if not markers[V15_RELEASE]:
            raise FileNotFoundError(f"commit-stub: missing {V15_RELEASE} under {input_root}")
        if not markers[V7_PACKAGE]:
            raise FileNotFoundError(f"commit-stub: missing {V7_PACKAGE} under {input_root}")
        if not markers["sample_submission.csv"]:
            raise FileNotFoundError(f"commit-stub: missing sample_submission.csv under {input_root}")

        v15_marker = markers[V15_RELEASE][0]
        v7_marker = markers[V7_PACKAGE][0]
        sample_p = markers["sample_submission.csv"][0]
        v15_root = v15_marker.parent
        v7_root = v7_marker.parent

        v15_header = json.loads(v15_marker.read_text())
        if not allow_custom_sample:
            obs_s_bytes = int(sample_p.stat().st_size)
            obs_s_sha = _sha256_file(sample_p)
            exp_s_sha = str(v15_header.get("visible_sample_sha256", VISIBLE_SAMPLE_SHA256))
            if obs_s_sha != exp_s_sha or obs_s_bytes != VISIBLE_SAMPLE_BYTES:
                raise ValueError(
                    f"commit-stub: sample_submission.csv mismatch (bytes={obs_s_bytes}, sha={obs_s_sha}); "
                    "refusing to run stub on unexpected input"
                )

        bundle_stats = validate_v15_release_bundle(
            v15_root,
            v15_header,
            v7_root=v7_root,
            full_hash=False,
            allow_missing_corpus=allow_missing_corpus,
        )

        # Syntax-compile + parse-only argparse CLI compatibility check on BOTH Stage-A and Stage-B scripts
        stage_a_script = _assert_confined_relpath(v15_root, str(v15_header["run_stage_a_relpath"]), context="stub:stage_a")
        stage_a_src = stage_a_script.read_text()
        compile(stage_a_src, str(stage_a_script), "exec")
        dummy_stage_a_cmd = _build_stage_a_cmd(
            v15_root=v15_root,
            v15_header=v15_header,
            test=sample_p.parent / "test.parquet",
            sample=sample_p,
            assets=input_root / "casmi-assets",
            overlay=input_root / "casmi-overlay",
            writer=input_root / "casmi-writer",
            tree=TREE,
            work_root=work_root,
            out_receipt=TREE / "writer/stage_a_receipt.json",
            runtime_marker=None,
            workers=4,
            rerun=True,
        )
        _verify_stage_cli_compat(dummy_stage_a_cmd, stage_a_src)

        stage_script = _assert_confined_relpath(v15_root, str(v15_header["run_stage_relpath"]), context="stub:stage")
        stage_src = stage_script.read_text()
        compile(stage_src, str(stage_script), "exec")
        dummy_cmd = _build_v15_stage_cmd(
            v15_root=v15_root,
            v15_header=v15_header,
            v7_root=v7_root,
            writer_work=TREE / "writer/work",
            ranked=TREE / "writer/work/ranked.parquet",
            queries=TREE / "data/test/queries.parquet",
            spectra_store=TREE / "data/test/spectra_store",
            sample=sample_p,
            out_csv=TREE / "work/v15/submission.csv",
            out_receipt=TREE / "work/v15/v15_stage_receipt.json",
            work_dir=TREE / "work/v15",
            db_structures=TREE / "data/db/structures.parquet",
            devices="0,1",
            workers=4,
        )
        _verify_stage_cli_compat(dummy_cmd, stage_src)

        # Write valid stub submission.csv matching sample_submission.csv schema
        work_root.mkdir(parents=True, exist_ok=True)
        out_csv = work_root / "submission.csv"
        shutil.copy2(sample_p, out_csv)

        rep = {
            "mode": "commit_stub",
            "status": "ok",
            "wall_s": round(time.monotonic() - t0, 3),
            "v15_release": str(v15_header.get("release_name")),
            "git_head": str(v15_header.get("git_head")),
            "pass2_enabled": bool(v15_header.get("pass2_enabled", False)),
            "bundle_stats": bundle_stats,
            "submission_csv": str(out_csv),
            "submission_bytes": int(out_csv.stat().st_size),
        }
        (work_root / "commit_stub_receipt.json").write_text(json.dumps(rep, indent=2) + "\n")
        stamp(f"commit-stub preflight PASS in {rep['wall_s']}s: {json.dumps(bundle_stats)}")
        return rep


def _build_runtime_env(
    cache_root: Path,
    numba_dir: Path,
    *,
    extra_pythonpath: Path | None = None,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build hardened Kaggle runtime environment for both Stage-A and Stage-B subprocesses."""
    numba_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ if base_env is None else base_env)
    env["CASMI_CACHE_ROOT"] = str(cache_root)
    env["CASMI_RECOMPILE_FAIL"] = "0"
    env["TORCHINDUCTOR_COMPILE_THREADS"] = "2"
    env["NUMBA_CACHE_DIR"] = str(numba_dir)
    env["CASMI_NUMBA_CACHE"] = str(numba_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra_pythonpath is not None:
        env["PYTHONPATH"] = f"{extra_pythonpath}:{env.get('PYTHONPATH', '')}".rstrip(":")
    return env


def validate_stage_a_receipt(sa_rec: dict, *, n_test: int) -> int:
    """Fail closed on stage-wide Stage-A fallbacks; allow only explicit per-query fallbacks <= max(5, 5% * n_test)."""
    if sa_rec.get("status") != "ok":
        raise RuntimeError(f"FAIL-CLOSED: Stage-A status != 'ok': {sa_rec}")
    max_sa_fallbacks = max(5, int(0.05 * max(0, int(n_test))))
    sa_fallbacks = sa_rec.get("stage_a_fallbacks") or []
    total_affected = 0
    if isinstance(sa_fallbacks, list):
        for ev in sa_fallbacks:
            if not isinstance(ev, dict):
                raise RuntimeError(
                    f"FAIL-CLOSED: Stage-A recorded stage-wide fallback without explicit per-query count: {ev!r}"
                )
            explicit_count: int | None = None
            for k in ("n_affected_queries", "affected_queries", "n_queries"):
                v = ev.get(k)
                if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
                    explicit_count = int(v)
                    break
            if explicit_count is None and (ev.get("qid") is not None or ev.get("molecule_id") is not None):
                explicit_count = 1
            if explicit_count is None:
                raise RuntimeError(
                    f"FAIL-CLOSED: Stage-A recorded stage-wide fallback without explicit per-query count: {ev}"
                )
            total_affected += explicit_count
    else:
        raise RuntimeError(f"FAIL-CLOSED: invalid stage_a_fallbacks payload: {sa_fallbacks!r}")
    reported_q = sa_rec.get("stage_a_fallback_queries")
    if isinstance(reported_q, int) and not isinstance(reported_q, bool):
        total_affected = max(total_affected, int(reported_q))
    if total_affected > max_sa_fallbacks:
        raise RuntimeError(
            f"FAIL-CLOSED: Stage-A affected fallback queries={total_affected} > {max_sa_fallbacks} "
            f"(for n_test={n_test}): {sa_rec}"
        )
    return total_affected


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--commit-stub", action="store_true", help="Force fast quota-protected preflight stub")
    ap.add_argument("--allow-custom-sample", action="store_true", help="Allow non-visible sample_submission.csv in local tests")
    ap.add_argument("--allow-missing-corpus", action="store_true", help="Allow empty c1_corpus_relpath in local stub tests only")
    # parse_known_args: an interactive Kaggle session (Jupyter) passes its own `-f <kernel.json>` argv.
    args, _ = ap.parse_known_args(argv)

    rerun = _parse_rerun_flag()
    stub_required = _parse_commit_stub_required_flag()
    if not rerun and (args.commit_stub or stub_required):
        run_commit_stub_preflight(
            input_root=INPUT,
            work_root=WORK,
            allow_custom_sample=bool(args.allow_custom_sample),
            allow_missing_corpus=bool(args.allow_missing_corpus),
        )
        return 0

    # Real scoring rerun: Stage-A (fsi-fix w1.py) -> Stage-B (v15-clean-5eng 5-Engine Equal-Evidence FP16) -> atomic publish!
    (WORK / "submission.csv").unlink(missing_ok=True)  # FAIL-CLOSED: never leave a stale CSV in WORK
    markers = _scan_input_markers(
        INPUT,
        {
            V15_RELEASE,
            V7_PACKAGE,
            "sample_submission.csv",
            "test.parquet",
            "casmi-assets.json",
            "casmi-overlay.json",
            "casmi-writer.json",
            "casmi-torch.json",
            "casmi-isomers.json",
        },
        max_depth=4,
    )
    for req in (V15_RELEASE, V7_PACKAGE, "sample_submission.csv", "test.parquet", "casmi-assets.json", "casmi-overlay.json", "casmi-writer.json"):
        if not markers[req]:
            raise RuntimeError(f"FAIL-CLOSED rerun: missing required attachment marker {req!r} under {INPUT}")
    v15_marker = markers[V15_RELEASE][0]
    v7_marker = markers[V7_PACKAGE][0]
    sample_p = markers["sample_submission.csv"][0]
    test_p = markers["test.parquet"][0]
    assets_root = markers["casmi-assets.json"][0].parent
    overlay_root = markers["casmi-overlay.json"][0].parent
    writer_root = markers["casmi-writer.json"][0].parent
    runtime_marker = markers["casmi-torch.json"][0] if markers["casmi-torch.json"] else None
    isomers_marker = markers["casmi-isomers.json"][0] if markers["casmi-isomers.json"] else None

    v15_root = v15_marker.parent
    v7_root = v7_marker.parent
    v15_header = json.loads(v15_marker.read_text())
    validate_v15_release_bundle(v15_root, v15_header, v7_root=v7_root, full_hash=True)

    devices = os.environ.get("CASMI_V15_DEVICES", "0,1")
    workers = int(os.environ.get("CASMI_V15_WORKERS", "4"))

    # P0 #1 / P0 #3: Ensure writable CASMI_CACHE_ROOT & hardened runtime env vars are exported for Stage-A AND Stage-B!
    cache_root = TREE / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    stage_a_env = _build_runtime_env(cache_root, TREE / "writer/numba")

    # 1. Stage-A (`fsi-fix` `w1.py` writing ONLY into TREE, never WORK/submission.csv)
    stage_a_receipt_p = TREE / "writer/stage_a_receipt.json"
    stage_a_cmd = _build_stage_a_cmd(
        v15_root=v15_root,
        v15_header=v15_header,
        test=test_p,
        sample=sample_p,
        assets=assets_root,
        overlay=overlay_root,
        writer=writer_root,
        tree=TREE,
        work_root=WORK,
        out_receipt=stage_a_receipt_p,
        runtime_marker=runtime_marker,
        isomers_marker=isomers_marker,
        workers=workers,
        rerun=rerun,
    )
    stamp("Launching Stage-A (fsi-fix w1.py)...")
    subprocess.run(stage_a_cmd, env=stage_a_env, check=True)
    if not stage_a_receipt_p.is_file():
        raise RuntimeError(f"FAIL-CLOSED: missing Stage-A receipt {stage_a_receipt_p}")
    sa_rec = json.loads(stage_a_receipt_p.read_text())
    n_test_sample = max(0, sum(1 for line in sample_p.read_text().splitlines() if line.strip()) - 1) if sample_p.is_file() else 0
    n_sa_fallbacks = validate_stage_a_receipt(sa_rec, n_test=n_test_sample)
    if n_sa_fallbacks > 0:
        stamp(
            f"Stage-A accepted {n_sa_fallbacks} bounded per-query fallbacks "
            f"(limit={max(5, int(0.05 * n_test_sample))})"
        )

    # 2. Stage-B (`v15-clean-5eng` 5-Engine Equal-Evidence FP16 + Issuer v3.2)
    stage_b_work = TREE / "work/v15"
    stage_b_csv = stage_b_work / "submission.csv"
    stage_b_receipt = stage_b_work / "v15_stage_receipt.json"
    db_struct_str = str(sa_rec.get("db_structures") or "")
    db_struct = Path(db_struct_str) if db_struct_str and Path(db_struct_str).is_file() else None
    ranked_str = str(sa_rec.get("ranked") or "")
    ranked_p = Path(ranked_str) if ranked_str else (Path(sa_rec["writer_work"]) / "ranked.parquet")

    cmd = _build_v15_stage_cmd(
        v15_root=v15_root,
        v15_header=v15_header,
        v7_root=v7_root,
        writer_work=Path(sa_rec["writer_work"]),
        ranked=ranked_p,
        queries=Path(sa_rec["queries"]),
        spectra_store=Path(sa_rec["spectra_store"]),
        sample=sample_p,
        out_csv=stage_b_csv,
        out_receipt=stage_b_receipt,
        work_dir=stage_b_work,
        db_structures=db_struct,
        devices=devices,
        workers=workers,
    )
    env = _build_runtime_env(cache_root, stage_b_work / "numba", extra_pythonpath=v15_root / "src")
    stamp(f"Launching Stage-B v15-clean-5eng on devices={devices}...")
    subprocess.run(cmd, env=env, cwd=TREE, check=True)
    rec = validate_and_publish_stage_b(
        stage_b_csv=stage_b_csv,
        receipt_path=stage_b_receipt,
        sample_path=sample_p,
        out_csv=WORK / "submission.csv",
    )
    stamp(f"Stage-B published atomically: sha256={rec['submission_sha256']} bytes={rec['submission_bytes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
