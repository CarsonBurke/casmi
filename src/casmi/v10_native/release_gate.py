"""Two-tier pre-submit & Kaggle receipt invariant checker for CASMI releases.

Separates release verification cleanly into two distinct tiers:

1. **Tier 1 — Structural & Contract Invariants (`HARD_FAIL`, exit non-zero):**
   Always a concrete bug regardless of model architecture or test cohort:
     - Zero fallbacks (`fell_back == []`, `v10_rows == total_rows`, zero Stage-A/const fallback rows)
     - Zero NaNs / Infs and 100.0% finite coverage across all scored engines and decision outputs
     - Valid `submission.csv`: exact `molecule_id` order, 1..25 valid RDKit SMILES, 0 duplicate `metric_key`s
     - Zero `pc_sids` / DB popularity leak columns, zero disallowed NIST/proprietary files, `v4_leak_check == 0`
     - Valid SHA-256 `casmi-release.json` manifest & zero missing transitive `casmi.*` imports
     - Explicit config-vs-execution contracts:
       * Production mode (`production_mode=True`) must NEVER run copy-quarantine (`quarantine=False`,
         `n_quarantined == 0`, `vetoed_rows == 0`); dev/eval mode (`production_mode=False`) must NOT run
         with `quarantine=False`.
       * RAG configured (`LibrarySidecar` built or `tc_use_rag=True`) must NEVER silently drop RAG
         (`e2e_tta.has_library_sidecar == False`, `treecross.rag_enabled == False`, etc.).
       * Every orthogonal physics engine configured with `weight > 0` must actually execute with 100% coverage.
       * Hard physical hardware limits (e.g. T4 OOM ceiling or Kaggle 9h rerun wall ceiling).

2. **Tier 2 — Diagnostic Diff & Shift Report (`WARNING`, NO hardcoded numeric hard-blocks):**
   Surfaces an unmistakable side-by-side diff against the current incumbent (`v8-release` or user-supplied
   incumbent report/receipt) across `W1 ALL/C1/C2/C3/EnvNP/board_weighted`, `H1`, `NP500` (`overall`,
   `[M+Na]+`, `has_negative`, `Zero-CE`), `SwapGuard`, and Kaggle receipt distribution telemetry
   (`pi_p10/p50/p90`, `hyp@1/5/25`, `n_quarantined`, `peak_vram_gib`, wall time, `submission.csv` bytes).
   Emits loud `WARNING` flags when a slice drops or a channel shifts sharply vs incumbent, keeping final
   promotion decisions grounded in epistemic judgment rather than brittle numeric cutoffs.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import polars as pl

from casmi.v8_unify import FORBIDDEN_FEATURE_TOKENS

Tier = Literal["HARD_FAIL", "WARNING"]

VISIBLE_TEST_SHA256 = "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0"
VISIBLE_SAMPLE_SHA256 = "34c45718efeb03b9d130c7f1ed5a1a72f92c8818479a49d5feef08b5a9f18e04"

# Verified `v8-release` (ref 59145729, 0.526 Public LB) baseline metrics for side-by-side diffing.
V8_RELEASE_INCUMBENT: dict[str, float] = {
    "w1_all": 0.73912,
    "w1_c1": 0.82510,
    "w1_c2": 0.85329,
    "w1_c3": 0.58384,
    "w1_envnp": 0.87599,
    "w1_board_weighted": 0.81586,
    "h1": 0.55219,
    "np500_all": 0.83488,
    "np500_na": 0.79600,
    "np500_neg": 0.82000,
    "np500_zero_ce": 0.82000,
    "sg_right": 0.65925,
    "sg_perm": 0.09859,
    "sg_med_rho": 0.1379,
    "kaggle_pi_p50": 0.1905,
}

# Kaggle pandas NA strings (mirroring casmi_arm_v10_release.py / casmi.submit)
PANDAS_NA: frozenset[str] = frozenset(
    {
        "",
        "#N/A",
        "#N/A N/A",
        "#NA",
        "-1.#IND",
        "-1.#QNAN",
        "-NaN",
        "-nan",
        "1.#IND",
        "1.#QNAN",
        "<NA>",
        "N/A",
        "NA",
        "NULL",
        "NaN",
        "None",
        "n/a",
        "nan",
        "null",
    }
)

# Disallowed proprietary/NIST filename patterns (GNPS-NIST14-MATCHES is explicitly allowed by rules).
_FORBIDDEN_FILE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)(?:^|[^a-z0-9])nist(?:17|20|23|24|_|\b)"),
    re.compile(r"(?i)(?:^|[^a-z0-9])(wiley|mzcloud|metlin_pro|proprietary)(?:$|[^a-z0-9])"),
)
_ALLOWED_NIST14_RE = re.compile(r"(?i)gnps[-_]?nist14[-_]?matches")


@dataclass(frozen=True)
class Finding:
    tier: Tier
    code: str
    category: str
    message: str
    observed: Any = None
    expected: Any = None


@dataclass(frozen=True)
class ChannelDiff:
    channel: str
    arm: float | None
    incumbent: float | None
    delta: float | None
    ratio: float | None = None
    note: str = ""


@dataclass
class ReleaseGateReport:
    hard_fails: list[Finding] = field(default_factory=list)
    warnings: list[Finding] = field(default_factory=list)
    diffs: list[ChannelDiff] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return len(self.hard_fails) == 0

    def add_fail(
        self, code: str, category: str, message: str, *, observed: Any = None, expected: Any = None
    ) -> None:
        self.hard_fails.append(Finding("HARD_FAIL", code, category, message, observed, expected))

    def add_warn(
        self, code: str, category: str, message: str, *, observed: Any = None, expected: Any = None
    ) -> None:
        self.warnings.append(Finding("WARNING", code, category, message, observed, expected))

    def add_diff(
        self,
        channel: str,
        arm: float | None,
        incumbent: float | None,
        *,
        note: str = "",
    ) -> None:
        delta = (arm - incumbent) if (arm is not None and incumbent is not None) else None
        ratio = (
            (arm / incumbent)
            if (arm is not None and incumbent is not None and abs(incumbent) > 1e-12)
            else None
        )
        self.diffs.append(ChannelDiff(channel, arm, incumbent, delta, ratio, note))

    def merge(self, other: ReleaseGateReport) -> None:
        self.hard_fails.extend(other.hard_fails)
        self.warnings.extend(other.warnings)
        self.diffs.extend(other.diffs)
        self.metrics.update(other.metrics)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "n_hard_fails": len(self.hard_fails),
            "n_warnings": len(self.warnings),
            "hard_fails": [asdict(f) for f in self.hard_fails],
            "warnings": [asdict(w) for w in self.warnings],
            "diffs": [asdict(d) for d in self.diffs],
            "metrics": self.metrics,
        }

    def format_report(self) -> str:
        lines: list[str] = []
        status = "PASS" if self.passed else "HARD FAIL"
        lines.append(
            f"=== CASMI RELEASE INVARIANT GATE: {status} "
            f"({len(self.hard_fails)} hard fails, {len(self.warnings)} warnings) ==="
        )
        if self.hard_fails:
            lines.append("\n[TIER 1 — HARD FAILS (Structural / Contract Bugs)]")
            for f in self.hard_fails:
                extra = ""
                if f.observed is not None or f.expected is not None:
                    extra = f" | observed={f.observed!r} expected={f.expected!r}"
                lines.append(f"  - [{f.code}] ({f.category}): {f.message}{extra}")
        if self.warnings:
            lines.append("\n[TIER 2 — DIAGNOSTIC WARNINGS (Shifts / Regressions vs Incumbent)]")
            for w in self.warnings:
                extra = ""
                if w.observed is not None or w.expected is not None:
                    extra = f" | observed={w.observed!r} reference={w.expected!r}"
                lines.append(f"  - [{w.code}] ({w.category}): {w.message}{extra}")
        if self.diffs:
            lines.append("\n[SIDE-BY-SIDE DIFF VS INCUMBENT]")
            lines.append(f"  {'Channel':<24} {'Arm':>10} {'Incumbent':>10} {'Delta':>10} {'Ratio':>8}  Note")
            lines.append("  " + "-" * 78)
            for d in self.diffs:
                a_s = f"{d.arm:.5f}" if d.arm is not None else "n/a"
                i_s = f"{d.incumbent:.5f}" if d.incumbent is not None else "n/a"
                dl_s = f"{d.delta:+.5f}" if d.delta is not None else "n/a"
                rt_s = f"{d.ratio:.2f}x" if d.ratio is not None else ""
                lines.append(f"  {d.channel:<24} {a_s:>10} {i_s:>10} {dl_s:>10} {rt_s:>8}  {d.note}")
        return "\n".join(lines)


def _is_finite_num(v: Any) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    return math.isfinite(float(v))


def _is_hex64(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val.lower())


def is_commit_stub_receipt(receipt_data: Mapping[str, Any]) -> bool:
    """Return True if `receipt_data` is a `commit_stub_receipt.json` rather than a full stage scoring receipt."""
    return bool(
        isinstance(receipt_data, Mapping)
        and (
            receipt_data.get("stub_active") is True
            or receipt_data.get("format") == "casmi-commit-stub-receipt-v1"
        )
    )


def _iter_nested_key(obj: Any, key: str, path: str = ""):
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            cur = f"{path}.{k}" if path else str(k)
            if k == key:
                yield cur, v
            yield from _iter_nested_key(v, key, cur)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            yield from _iter_nested_key(item, key, f"{path}[{idx}]")


def _extract_decision_block(receipt: Mapping[str, Any]) -> Mapping[str, Any]:
    """Extract the active decision diagnostics dict (handles v10 top-level, v11_unify, and v12_common_key schemas)."""
    dec = receipt.get("decision")
    if isinstance(dec, Mapping):
        if isinstance(dec.get("v12_common_key"), Mapping):
            return dec["v12_common_key"]
        if isinstance(dec.get("v11_unify"), Mapping):
            return dec["v11_unify"]
        return dec
    return {}


def check_stage_receipt(
    receipt_data: Mapping[str, Any],
    *,
    production_mode: bool = True,
    incumbent_pi_p50: float = V8_RELEASE_INCUMBENT["kaggle_pi_p50"],
    max_vram_gib: float | None = None,
    max_wall_min: float | None = None,
    expected_rows: int | None = None,
    ledger_events: Sequence[Mapping[str, Any]] | None = None,
) -> ReleaseGateReport:
    """Verify Tier-1 structural/contract invariants & Tier-2 shift diagnostics on a stage receipt."""
    rep = ReleaseGateReport()
    rep.metrics["production_mode"] = bool(production_mode)

    if is_commit_stub_receipt(receipt_data):
        rep.add_fail(
            "COMMIT_STUB_RECEIPT_NOT_FULL_STAGE",
            "commit_stub",
            "Received a commit_stub_receipt.json (preflight-only commit stub); "
            "this is NOT a full scoring stage receipt and cannot pass full-stage release verification",
            observed=receipt_data.get("format") or "stub_active=True",
            expected="full v10_stage_receipt.json",
        )
        return rep

    # 1. Ledger / fallback checks
    fell_back: list[str] = []
    if isinstance(receipt_data.get("fell_back"), list):
        fell_back.extend(str(x) for x in receipt_data["fell_back"])
    if ledger_events is not None:
        for ev in ledger_events:
            if ev.get("event") in ("fell_back", "raised"):
                fell_back.append(str(ev.get("stage", "unknown")))
    if fell_back:
        rep.add_fail(
            "LEDGER_FALLBACK",
            "fallback",
            f"Run fell back in stage(s): {fell_back}",
            observed=fell_back,
            expected=[],
        )

    # 2. write_stats & row-count integrity (supports strict live-query checks under commit_subset mode)
    cs_blk = receipt_data.get("commit_subset")
    cs_active = isinstance(cs_blk, Mapping) and bool(cs_blk.get("active", False))
    rep.metrics["commit_subset_active"] = cs_active
    if cs_active:
        cs_live_req = cs_blk.get("live_queries")
        cs_pad = cs_blk.get("pad_rows")
        rep.add_warn(
            "COMMIT_SUBSET_ACTIVE",
            "commit_subset",
            f"Fast-commit subset mode active (live_queries={cs_live_req}, pad_rows={cs_pad}); "
            "verifying strict 0-fallback Tier-1 invariants on all live queries + valid full submission.csv",
            observed={"live_queries": cs_live_req, "pad_rows": cs_pad},
            expected="non-rerun commit run only (100% ignored on KAGGLE_IS_COMPETITION_RERUN=1)",
        )

    ws = receipt_data.get("write_stats")
    if isinstance(ws, Mapping):
        tot = ws.get("total_rows")
        v10_r = ws.get("v10_rows")
        sa_fb = ws.get("stage_a_fallback_rows", 0)
        c_fb = ws.get("const_fallback_rows", 0)
        rep.metrics["total_rows"] = tot
        rep.metrics["v10_rows"] = v10_r
        if cs_active:
            live_q = ws.get("live_queries", cs_blk.get("live_queries") if isinstance(cs_blk, Mapping) else None)
            req_m = cs_blk.get("requested_molecules") if isinstance(cs_blk, Mapping) else None
            live_v10 = ws.get("live_v10_rows", v10_r)
            live_sa_fb = ws.get("live_stage_a_fallback_rows", 0)
            live_c_fb = ws.get("live_const_fallback_rows", 0)
            pad_r = ws.get("commit_subset_pad_rows", 0)
            rep.metrics["live_queries"] = live_q
            rep.metrics["commit_subset_pad_rows"] = pad_r
            if tot is None or live_q is None or int(live_q) <= 0 or int(live_q) > int(tot):
                rep.add_fail(
                    "COMMIT_SUBSET_INVALID_COUNT",
                    "commit_subset",
                    f"Invalid commit_subset live_queries ({live_q}) for total_rows ({tot})",
                    observed=live_q,
                    expected=f"1..{tot}",
                )
            elif req_m is not None and int(req_m) > 0 and int(live_q) != int(req_m):
                rep.add_fail(
                    "COMMIT_SUBSET_DROPPED_QUERIES",
                    "commit_subset",
                    f"commit_subset live_queries ({live_q}) != requested_molecules ({req_m})",
                    observed=live_q,
                    expected=req_m,
                )
            if v10_r is None or live_q is None or int(v10_r) != int(live_q) or int(live_v10 or 0) != int(live_q):
                rep.add_fail(
                    "ROW_COVERAGE_MISMATCH",
                    "fallback",
                    f"commit_subset live v10 coverage mismatch: v10_rows={v10_r}, live_v10_rows={live_v10}, live_queries={live_q}",
                    observed={"v10_rows": v10_r, "live_v10_rows": live_v10},
                    expected=live_q,
                )
            if int(live_sa_fb or 0) > 0 or int(live_c_fb or 0) > 0:
                rep.add_fail(
                    "FALLBACK_ROWS_PRESENT",
                    "fallback",
                    f"Live commit-subset fallback rows emitted (live_stage_a={live_sa_fb}, live_const={live_c_fb})",
                    observed={"live_stage_a_fallback_rows": live_sa_fb, "live_const_fallback_rows": live_c_fb},
                    expected={"live_stage_a_fallback_rows": 0, "live_const_fallback_rows": 0},
                )
            if tot is not None and v10_r is not None and int(v10_r) + int(pad_r or 0) != int(tot):
                rep.add_fail(
                    "COMMIT_SUBSET_ROW_ACCOUNTING",
                    "submission",
                    f"v10_rows ({v10_r}) + commit_subset_pad_rows ({pad_r}) != total_rows ({tot})",
                    observed=int(v10_r) + int(pad_r or 0),
                    expected=tot,
                )
        else:
            if tot is None or v10_r is None or int(v10_r) != int(tot):
                rep.add_fail(
                    "ROW_COVERAGE_MISMATCH",
                    "fallback",
                    f"v10_rows ({v10_r}) != total_rows ({tot})",
                    observed=v10_r,
                    expected=tot,
                )
            if int(sa_fb or 0) > 0 or int(c_fb or 0) > 0:
                rep.add_fail(
                    "FALLBACK_ROWS_PRESENT",
                    "fallback",
                    f"Fallback rows emitted (stage_a={sa_fb}, const={c_fb})",
                    observed={"stage_a_fallback_rows": sa_fb, "const_fallback_rows": c_fb},
                    expected={"stage_a_fallback_rows": 0, "const_fallback_rows": 0},
                )
        if expected_rows is not None and tot is not None and int(tot) != int(expected_rows):
            rep.add_fail(
                "EXPECTED_ROWS_MISMATCH",
                "submission",
                f"total_rows ({tot}) != expected_rows ({expected_rows})",
                observed=tot,
                expected=expected_rows,
            )

    # 3. submission metadata integrity
    sub = receipt_data.get("submission")
    if isinstance(sub, Mapping):
        dup_mk = int(sub.get("duplicate_metric_keys", 0) or 0)
        min_ans = int(sub.get("min_answers", 0) or 0)
        max_ans = int(sub.get("max_answers", 0) or 0)
        sub_bytes = int(sub.get("bytes", 0) or 0)
        sub_rows = int(sub.get("rows", 0) or 0)
        rep.metrics["submission_rows"] = sub_rows
        rep.metrics["submission_bytes"] = sub_bytes
        if dup_mk != 0:
            rep.add_fail(
                "SUBMISSION_DUPLICATE_KEYS",
                "submission",
                f"Submission contains {dup_mk} duplicate metric_keys",
                observed=dup_mk,
                expected=0,
            )
        if min_ans < 1 or max_ans > 25 or max_ans < min_ans:
            rep.add_fail(
                "SUBMISSION_ANSWER_COUNT",
                "submission",
                f"Submission answers per row outside [1, 25]: min={min_ans}, max={max_ans}",
                observed={"min": min_ans, "max": max_ans},
                expected="1..25",
            )
        if sub_bytes <= 0 or sub_rows <= 0:
            rep.add_fail(
                "SUBMISSION_EMPTY",
                "submission",
                f"Submission appears empty: rows={sub_rows}, bytes={sub_bytes}",
                observed={"rows": sub_rows, "bytes": sub_bytes},
            )
        if isinstance(ws, Mapping) and ws.get("total_rows") is not None and sub_rows != int(ws["total_rows"]):
            rep.add_fail(
                "SUBMISSION_ROW_MISMATCH",
                "submission",
                f"submission.rows ({sub_rows}) != write_stats.total_rows ({ws['total_rows']})",
                observed=sub_rows,
                expected=ws["total_rows"],
            )

    # 4. Global NaN / coverage / leak checks anywhere in receipt
    for pth, val in _iter_nested_key(receipt_data, "nan_count"):
        if val is not None and int(val) > 0:
            rep.add_fail("NONFINITE_SCORES", "numerics", f"{pth} = {val} > 0", observed=val, expected=0)

    for pth, val in _iter_nested_key(receipt_data, "v4_leak_check"):
        if val is not None and int(val) != 0:
            rep.add_fail("V4_LEAK_VIOLATION", "compliance", f"{pth} = {val} != 0", observed=val, expected=0)

    for pth, val in _iter_nested_key(receipt_data, "dup_metric_key_qids"):
        if val is not None and int(val) > 0:
            rep.add_fail("DECISION_DUPLICATE_KEYS", "submission", f"{pth} = {val} > 0", observed=val, expected=0)

    # Check coverage on decision, consensus, specuni, orthogonal_physics
    for pth, val in _iter_nested_key(receipt_data, "coverage"):
        if pth.startswith("shards") and (".ana_c2." in pth):
            continue  # analog C2 can legitimately have <1.0 coverage when a query has 0 donors
        if _is_finite_num(val) and float(val) < 1.0 - 1e-9:
            rep.add_fail("PARTIAL_COVERAGE", "coverage", f"{pth} = {val} < 1.0", observed=val, expected=1.0)

    # 5. Shard-level contracts: Quarantine, RAG integrity, Orthogonal Engine execution, VRAM
    shards = receipt_data.get("shards")
    if not isinstance(shards, list):
        shards = [receipt_data] if "specuni" in receipt_data or "c1_live" in receipt_data else []

    total_quarantined = 0
    total_vetoed_rag = 0
    total_c1_active = 0
    peak_vram_gib = 0.0

    for s_idx, sh in enumerate(shards):
        if not isinstance(sh, Mapping):
            continue
        sh_cfg = sh.get("config") if isinstance(sh.get("config"), Mapping) else {}
        sh_quar_cfg = sh_cfg.get("quarantine") if isinstance(sh_cfg, Mapping) else None

        # 5a. Quarantine contract
        c1_live = sh.get("c1_live") if isinstance(sh.get("c1_live"), Mapping) else {}
        n_q_sh = int(c1_live.get("n_quarantined", 0) or 0)
        total_quarantined += n_q_sh
        total_c1_active += int(c1_live.get("n_active_c1", 0) or 0)

        lib_rep = sh.get("library_live") if isinstance(sh.get("library_live"), Mapping) else {}
        n_veto_sh = int(lib_rep.get("vetoed_rows", 0) or 0)
        total_vetoed_rag += n_veto_sh

        if production_mode:
            if sh_quar_cfg is True:
                rep.add_fail(
                    "PROD_QUARANTINE_ENABLED",
                    "quarantine",
                    f"Shard {s_idx} has config.quarantine=True in production mode",
                    observed=True,
                    expected=False,
                )
            if n_q_sh > 0:
                rep.add_fail(
                    "PROD_QUARANTINE_VETOED_C1",
                    "quarantine",
                    f"Shard {s_idx} quarantined {n_q_sh} C1 library scans in production mode",
                    observed=n_q_sh,
                    expected=0,
                )
            if n_veto_sh > 0:
                rep.add_fail(
                    "PROD_QUARANTINE_VETOED_RAG",
                    "quarantine",
                    f"Shard {s_idx} copy-vetoed {n_veto_sh} RAG donor rows in production mode",
                    observed=n_veto_sh,
                    expected=0,
                )
        else:
            if sh_quar_cfg is False:
                rep.add_fail(
                    "DEV_QUARANTINE_DISABLED",
                    "quarantine",
                    f"Shard {s_idx} has config.quarantine=False in dev/eval zero-exposure mode",
                    observed=False,
                    expected=True,
                )

        # 5b. RAG sidecar contract (never silently dropped!)
        su_tel = sh.get("specuni") if isinstance(sh.get("specuni"), Mapping) else {}
        lib_built = bool(su_tel.get("has_library_sidecar")) or float(sh.get("library_sidecar_s", 0.0) or 0.0) > 0.0
        if lib_built and su_tel and su_tel.get("has_library_sidecar") is False:
            rep.add_fail(
                "SPECUNI_RAG_DROPPED",
                "rag",
                f"Shard {s_idx} built LibrarySidecar yet specuni.has_library_sidecar=False",
                observed=False,
                expected=True,
            )

        ortho_cfg = (
            sh_cfg.get("orthogonal_physics")
            if isinstance(sh_cfg.get("orthogonal_physics"), Mapping)
            else (receipt_data.get("orthogonal_physics") if isinstance(receipt_data.get("orthogonal_physics"), Mapping) else {})
        )
        ortho_tel = sh.get("orthogonal_physics") if isinstance(sh.get("orthogonal_physics"), Mapping) else {}
        engines = ortho_tel.get("engines") if isinstance(ortho_tel.get("engines"), Mapping) else {}

        if isinstance(engines.get("e2e_tta"), Mapping):
            e2e_has_lib = engines["e2e_tta"].get("has_library_sidecar")
            if lib_built and e2e_has_lib is False:
                rep.add_fail(
                    "E2E_RAG_SILENTLY_DROPPED",
                    "rag",
                    f"Shard {s_idx} built LibrarySidecar yet e2e_tta.has_library_sidecar=False "
                    f"(chunks={engines['e2e_tta'].get('chunks')})",
                    observed=False,
                    expected=True,
                )

        if bool(ortho_cfg.get("tc_use_rag", False)):
            tc_tel = engines.get("treecross_tta_norag") or engines.get("treecross_v3")
            if not isinstance(tc_tel, Mapping) or tc_tel.get("rag_enabled") is not True:
                rep.add_fail(
                    "TREECROSS_RAG_SILENTLY_DROPPED",
                    "rag",
                    f"Shard {s_idx} configured tc_use_rag=True yet TreeCross rag_enabled != True",
                    observed=(tc_tel.get("rag_enabled") if isinstance(tc_tel, Mapping) else None),
                    expected=True,
                )

        # 5c. Orthogonal engine config-vs-execution contract
        if bool(ortho_cfg.get("enabled", False)):
            if float(ortho_cfg.get("w_e2e", 0.0) or 0.0) > 0.0 and "e2e_tta" not in engines:
                rep.add_fail("ORTHO_ENGINE_MISSING", "contract", f"Shard {s_idx}: w_e2e > 0 but e2e_tta missing")
            if float(ortho_cfg.get("w_tc", 0.0) or 0.0) > 0.0 and "treecross_tta_norag" not in engines:
                rep.add_fail("ORTHO_ENGINE_MISSING", "contract", f"Shard {s_idx}: w_tc > 0 but treecross missing")
            if float(ortho_cfg.get("w_tcv2", 0.0) or 0.0) > 0.0 and "treecross_v2_norag" not in engines:
                rep.add_fail("ORTHO_ENGINE_MISSING", "contract", f"Shard {s_idx}: w_tcv2 > 0 but treecross_v2 missing")
            if float(ortho_cfg.get("w_fwd40", 0.0) or 0.0) > 0.0 and not any(
                k in engines for k in ("forward_v5_physics", "forward_v4_0_tta_bilat")
            ):
                rep.add_fail(
                    "ORTHO_ENGINE_MISSING",
                    "contract",
                    f"Shard {s_idx}: w_fwd40 > 0 but forward_v5_physics / forward_v4_0_tta_bilat missing",
                )
            if float(ortho_cfg.get("w_fwd45", 0.0) or 0.0) > 0.0 and "forward_v4_5_tta" not in engines:
                rep.add_fail("ORTHO_ENGINE_MISSING", "contract", f"Shard {s_idx}: w_fwd45 > 0 but forward_v4_5_tta missing")

        # 5d. Peak VRAM tracking
        for _, v_val in _iter_nested_key(sh, "peak_vram_gib"):
            if _is_finite_num(v_val):
                peak_vram_gib = max(peak_vram_gib, float(v_val))

    # 5e. Optional v12 IsoDiff-v2 Top-8 arbitrator receipt checks
    iso_rec = receipt_data.get("isodiff_v2")
    if isinstance(iso_rec, Mapping) and bool(iso_rec.get("enabled", False)):
        iso_nans = int(iso_rec.get("nan_count", 0) or 0)
        iso_vram = iso_rec.get("peak_vram_gib")
        if _is_finite_num(iso_vram):
            peak_vram_gib = max(peak_vram_gib, float(iso_vram))
        rep.metrics["isodiff_v2_bags"] = int(iso_rec.get("bags_scored", 0) or 0)
        rep.metrics["isodiff_v2_rows"] = int(iso_rec.get("rows_scored", 0) or 0)
        if iso_nans > 0:
            rep.add_fail(
                "ISODIFF_V2_NANS",
                "integrity",
                f"IsoDiff-v2 emitted {iso_nans} NaN values",
                observed=iso_nans,
                expected=0,
            )

    rep.metrics["n_quarantined_total"] = total_quarantined
    rep.metrics["n_vetoed_rag_total"] = total_vetoed_rag
    rep.metrics["n_active_c1_total"] = total_c1_active
    rep.metrics["peak_vram_gib"] = round(peak_vram_gib, 3)

    # Hardware contracts (physical OOM / Kaggle 9h limits = hard fail; comfort budgets = Tier 2 warning)
    hard_vram_limit = float(max_vram_gib) if max_vram_gib is not None else 14.5
    if peak_vram_gib > hard_vram_limit:
        rep.add_fail(
            "VRAM_EXCEEDS_CONTRACT",
            "hardware",
            f"Peak FP16 VRAM {peak_vram_gib:.3f} GiB exceeds contract limit {hard_vram_limit:.2f} GiB",
            observed=round(peak_vram_gib, 3),
            expected=f"<= {hard_vram_limit:.2f}",
        )
    elif peak_vram_gib > 6.0:
        rep.add_warn(
            "VRAM_ABOVE_T4_COMFORT",
            "hardware",
            f"Peak FP16 VRAM {peak_vram_gib:.3f} GiB exceeds 6.0 GiB T4 comfort budget",
            observed=round(peak_vram_gib, 3),
            expected="<= 6.0",
        )

    wall_s = receipt_data.get("wall_s")
    if _is_finite_num(wall_s):
        wall_min = float(wall_s) / 60.0
        rep.metrics["wall_min"] = round(wall_min, 2)
        hard_wall_limit = float(max_wall_min) if max_wall_min is not None else 210.0
        if wall_min > hard_wall_limit:
            rep.add_fail(
                "WALL_EXCEEDS_CONTRACT",
                "hardware",
                f"Stage wall time {wall_min:.1f} min exceeds contract limit {hard_wall_limit:.1f} min",
                observed=round(wall_min, 1),
                expected=f"<= {hard_wall_limit:.1f}",
            )
        elif wall_min > 160.0:
            rep.add_warn(
                "WALL_ABOVE_COMFORT",
                "hardware",
                f"Stage wall time {wall_min:.1f} min exceeds 160 min comfort budget (proj 1000q={wall_min * 2.5 / 60:.1f}h)",
                observed=round(wall_min, 1),
                expected="<= 160.0",
            )

    # 6. Tier-2 Diagnostic Shift Report on Decision / C3 Channel Telemetry (NO hardcoded hard-blocks!)
    dec = _extract_decision_block(receipt_data)
    if dec:
        pi10 = dec.get("pi_p10")
        pi50 = dec.get("pi_p50")
        pi90 = dec.get("pi_p90")
        pabs_mean = dec.get("p_absent_mean")
        hyp_rows = dec.get("hyp_rows")
        written_rows = dec.get("written_rows")
        rep.metrics["decision"] = {
            "pi_p10": pi10,
            "pi_p50": pi50,
            "pi_p90": pi90,
            "p_absent_mean": pabs_mean,
            "hyp_rows": hyp_rows,
            "written_rows": written_rows,
        }
        if _is_finite_num(pi50):
            pi50_f = float(pi50)
            ratio = pi50_f / incumbent_pi_p50 if incumbent_pi_p50 > 1e-12 else None
            note = f"p10={pi10} p90={pi90}"
            if ratio is not None and (ratio < 0.40 or ratio > 2.50):
                dir_txt = f"{1.0 / max(ratio, 1e-9):.1f}x collapse" if ratio < 1.0 else f"{ratio:.1f}x surge"
                note = f"SHARP SHIFT ({dir_txt} vs incumbent); {note}"
                rep.add_warn(
                    "CHANNEL_SHIFT_PI_P50",
                    "c3_telemetry",
                    f"Kaggle decision pi_p50={pi50_f:.4f} shifted sharply ({dir_txt}) vs incumbent {incumbent_pi_p50:.4f}",
                    observed=pi50_f,
                    expected=incumbent_pi_p50,
                )
            rep.add_diff("kaggle.pi_p50", pi50_f, incumbent_pi_p50, note=note)

        hyp_at_1 = dec.get("hyp_at_1") or dec.get("nonmember_hyp_at_1")
        if _is_finite_num(hyp_at_1):
            h1_f = float(hyp_at_1)
            rep.metrics["decision"]["hyp_at_1"] = h1_f
            rep.add_diff("kaggle.hyp@1", h1_f, None, note="nonmember hypothesis rank-1 share")
            if h1_f < 0.04 and (hyp_rows is None or int(hyp_rows) > 0):
                rep.add_warn(
                    "LOW_HYP_AT_1_SHARE",
                    "c3_telemetry",
                    f"Nonmember hypothesis rank-1 share is very low ({h1_f:.4f}); verify C3 channel is not suppressed",
                    observed=h1_f,
                    expected="diagnostic (check vs incumbent)",
                )

    return rep


def check_submission_csv(
    sub_path: Path,
    sample_path: Path,
    *,
    workers: int = 4,
    scored_slate_path: Path | None = None,
    queries_path: Path | None = None,
) -> ReleaseGateReport:
    """Verify Tier-1 structural integrity of `submission.csv` + optional Tier-2 hyp@1/5/25 diagnostics."""
    from casmi import compile_cache
    from casmi.eval.candidates import metric_keys

    rep = ReleaseGateReport()
    if not sub_path.is_file():
        rep.add_fail("SUBMISSION_MISSING", "submission", f"Missing submission file: {sub_path}")
        return rep
    if not sample_path.is_file():
        rep.add_fail("SAMPLE_MISSING", "submission", f"Missing sample_submission file: {sample_path}")
        return rep

    with sample_path.open(newline="") as f:
        s_reader = csv.reader(f)
        s_hdr = next(s_reader)
        if "molecule_id" not in s_hdr:
            rep.add_fail("SAMPLE_BAD_HEADER", "submission", f"sample_submission missing molecule_id: {s_hdr}")
            return rep
        s_idx = s_hdr.index("molecule_id")
        expected_ids = [r[s_idx] for r in s_reader]

    got_ids: list[str] = []
    parsed_rows: list[tuple[str, list[str]]] = []
    uniq_smiles: set[str] = set()
    min_k = 10**9
    max_k = 0
    bad_count_rows = 0
    na_rows = 0
    const_cco_rows = 0

    with sub_path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["molecule_id", "smiles"]:
            rep.add_fail(
                "SUBMISSION_BAD_HEADER",
                "submission",
                f"Unexpected submission CSV header: {reader.fieldnames}",
                observed=reader.fieldnames,
                expected=["molecule_id", "smiles"],
            )
            return rep
        for row in reader:
            mid = row["molecule_id"]
            raw = (row["smiles"] or "").strip()
            got_ids.append(mid)
            if not raw or raw in PANDAS_NA:
                na_rows += 1
                parsed_rows.append((mid, []))
                min_k = min(min_k, 0)
                continue
            parts = [p.strip() for p in raw.split(";") if p.strip()]
            if any(p in PANDAS_NA for p in parts):
                na_rows += 1
            if not (1 <= len(parts) <= 25):
                bad_count_rows += 1
            if len(parts) == 1 and parts[0] == "CCO":
                const_cco_rows += 1
            uniq_smiles.update(parts)
            parsed_rows.append((mid, parts))
            min_k = min(min_k, len(parts))
            max_k = max(max_k, len(parts))

    if got_ids != expected_ids:
        rep.add_fail(
            "SUBMISSION_ID_ORDER_MISMATCH",
            "submission",
            f"molecule_id list/order mismatch (got {len(got_ids)}, expected {len(expected_ids)})",
            observed=len(got_ids),
            expected=len(expected_ids),
        )
    if na_rows > 0:
        rep.add_fail("SUBMISSION_NA_ROWS", "submission", f"{na_rows} rows contain empty or NA SMILES", observed=na_rows, expected=0)
    if bad_count_rows > 0:
        rep.add_fail(
            "SUBMISSION_ANSWER_COUNT",
            "submission",
            f"{bad_count_rows} rows have answer count outside [1, 25]",
            observed=bad_count_rows,
            expected=0,
        )

    if uniq_smiles:
        mk_df = metric_keys(sorted(uniq_smiles), workers=compile_cache.pool_size(workers))
        mk_map = {str(s): (str(k) if k is not None else "") for s, k in mk_df.select("smiles", "key").iter_rows()}
    else:
        mk_map = {}

    unparseable = 0
    dup_total = 0
    for _mid, parts in parsed_rows:
        mkeys = [mk_map.get(p, "") for p in parts]
        bad_m = sum(1 for mk in mkeys if not mk)
        unparseable += bad_m
        valid_m = [mk for mk in mkeys if mk]
        dup_total += len(valid_m) - len(set(valid_m))

    if unparseable > 0:
        rep.add_fail(
            "SUBMISSION_INVALID_SMILES",
            "submission",
            f"Found {unparseable} unparseable RDKit SMILES entries",
            observed=unparseable,
            expected=0,
        )
    if dup_total > 0:
        rep.add_fail(
            "SUBMISSION_DUPLICATE_KEYS",
            "submission",
            f"Found {dup_total} duplicate metric_keys within top-25 rows",
            observed=dup_total,
            expected=0,
        )

    if const_cco_rows > 0:
        rep.add_warn(
            "SUBMISSION_CONST_CCO_ROWS",
            "submission",
            f"{const_cco_rows}/{len(parsed_rows)} rows have single fallback answer 'CCO'",
            observed=const_cco_rows,
            expected=0,
        )

    rep.metrics["submission_csv"] = {
        "rows": len(got_ids),
        "min_answers": 0 if min_k == 10**9 else min_k,
        "max_answers": max_k,
        "bytes": sub_path.stat().st_size,
        "sha256": hashlib.sha256(sub_path.read_bytes()).hexdigest(),
        "const_cco_rows": const_cco_rows,
        "duplicate_metric_keys": dup_total,
        "unparseable_smiles": unparseable,
    }

    # Optional Tier-2 hyp@1/5/25 diagnostic when scored_slate & queries.parquet are supplied
    if scored_slate_path is not None and scored_slate_path.is_file() and queries_path is not None and queries_path.is_file():
        from casmi.queries import read_queries

        q_meta = read_queries(queries_path).select(pl.col("qid").cast(pl.Int64), pl.col("molecule_id").cast(pl.String))
        mid_to_qid = {str(m): int(q) for q, m in q_meta.iter_rows()}
        sl = pl.read_parquet(scored_slate_path)
        if "hyp" in sl.columns and "smiles" in sl.columns:
            hyp_by_q: dict[int, set[str]] = {}
            for q_val, smi in sl.filter(pl.col("hyp").fill_null(False)).select(pl.col("qid").cast(pl.Int64), "smiles").iter_rows():
                mk = mk_map.get(str(smi), "")
                if mk:
                    hyp_by_q.setdefault(int(q_val), set()).add(mk)
            n_eval = 0
            h1 = h5 = h25 = 0
            for mid, parts in parsed_rows:
                qv = mid_to_qid.get(mid)
                if qv is None or qv not in hyp_by_q:
                    continue
                n_eval += 1
                hset = hyp_by_q[qv]
                mks = [mk_map.get(p, "") for p in parts]
                if mks and mks[0] in hset:
                    h1 += 1
                if any(m in hset for m in mks[:5]):
                    h5 += 1
                if any(m in hset for m in mks[:25]):
                    h25 += 1
            if n_eval > 0:
                frac1, frac5, frac25 = h1 / n_eval, h5 / n_eval, h25 / n_eval
                rep.metrics["submission_csv"]["hyp_channel"] = {
                    "queries_with_hyps": n_eval,
                    "hyp_at_1": round(frac1, 4),
                    "hyp_at_5": round(frac5, 4),
                    "hyp_at_25": round(frac25, 4),
                }
                rep.add_diff("submission.hyp@1", frac1, None, note=f"hyp@5={frac5:.3f} hyp@25={frac25:.3f} (n={n_eval})")
                if frac1 < 0.04:
                    rep.add_warn(
                        "LOW_SUBMISSION_HYP_AT_1",
                        "c3_telemetry",
                        f"Issued submission hyp@1={frac1:.4f} over {n_eval} queries with hypotheses",
                        observed=round(frac1, 4),
                        expected="diagnostic (check C3 health)",
                    )

    return rep


def _extract_metric_pair(block: Any, default_inc: float | None = None) -> tuple[float | None, float | None, bool]:
    """Return `(arm, incumbent, sig_negative)` from either a bootstrap dict or scalar value."""
    if isinstance(block, Mapping):
        arm = float(block["arm"]) if _is_finite_num(block.get("arm")) else (
            float(block["mrr25"]) if _is_finite_num(block.get("mrr25")) else None
        )
        base = float(block["base"]) if _is_finite_num(block.get("base")) else default_inc
        ci = block.get("ci95")
        sig_neg = bool(isinstance(ci, Sequence) and len(ci) == 2 and _is_finite_num(ci[1]) and float(ci[1]) < 0.0)
        return arm, base, sig_neg
    if _is_finite_num(block):
        return float(block), default_inc, False
    return None, default_inc, False


def check_benchmark_report(
    report_data: Mapping[str, Any],
    *,
    arm_name: str | None = None,
    incumbent: Mapping[str, float] | None = None,
) -> ReleaseGateReport:
    """Audit a multi-channel benchmark report (Tier-1 integrity + Tier-2 incumbent diff & warnings)."""
    rep = ReleaseGateReport()
    inc = dict(V8_RELEASE_INCUMBENT)
    if incumbent:
        inc.update({k: float(v) for k, v in incumbent.items() if _is_finite_num(v)})

    # Select target arm if report wraps multiple arms (e.g., v11_unify_gate_report.json)
    arm_rep: Mapping[str, Any] = report_data
    if isinstance(report_data.get("arms"), Mapping):
        arms_map = report_data["arms"]
        if arm_name is not None:
            if arm_name not in arms_map:
                rep.add_fail(
                    "BENCHMARK_ARM_NOT_FOUND",
                    "benchmark",
                    f"Requested arm {arm_name!r} not in report arms: {sorted(arms_map.keys())}",
                )
                return rep
            arm_rep = arms_map[arm_name]
        elif len(arms_map) == 1:
            arm_name = next(iter(arms_map.keys()))
            arm_rep = arms_map[arm_name]
        else:
            rep.add_fail(
                "BENCHMARK_ARM_AMBIGUOUS",
                "benchmark",
                f"Multi-arm report requires --arm; available: {sorted(arms_map.keys())}",
            )
            return rep
    rep.metrics["arm"] = arm_name or arm_rep.get("arm") or arm_rep.get("arm_name")

    # Tier 1: integrity checks (leaks, NaNs, duplicate metric keys)
    for pth, val in _iter_nested_key(arm_rep, "v4_leak_check"):
        if val is not None and int(val) != 0:
            rep.add_fail("V4_LEAK_VIOLATION", "compliance", f"{pth} = {val} != 0", observed=val, expected=0)
    for pth, val in _iter_nested_key(arm_rep, "nonfinite_counts"):
        if isinstance(val, Mapping) and any(int(v or 0) > 0 for v in val.values()):
            rep.add_fail("NONFINITE_SCORES", "numerics", f"{pth} has non-finite counts: {dict(val)}", observed=dict(val))
    for pth, val in _iter_nested_key(arm_rep, "dup_metric_keys"):
        if isinstance(val, Mapping) and any(int(v or 0) > 0 for v in val.values()):
            rep.add_fail("BENCHMARK_DUPLICATE_KEYS", "submission", f"{pth} has duplicate keys: {dict(val)}", observed=dict(val))
        elif isinstance(val, int) and val > 0:
            rep.add_fail("BENCHMARK_DUPLICATE_KEYS", "submission", f"{pth} = {val} > 0", observed=val, expected=0)

    # Tier 2: side-by-side multi-channel diff & regression warnings (NO hardcoded hard-blocks!)
    w1_blk = arm_rep.get("w1_oof_vs_v8") or arm_rep.get("w1") or {}
    np_strata = arm_rep.get("np500_strata_vs_v8") or arm_rep.get("np500_strata") or {}

    channel_specs: list[tuple[str, Any, str, float]] = [
        ("W1 ALL", w1_blk.get("all") if isinstance(w1_blk, Mapping) else None, "w1_all", 0.003),
        ("W1 C1", w1_blk.get("C1") if isinstance(w1_blk, Mapping) else None, "w1_c1", 0.005),
        ("W1 C2", w1_blk.get("C2") if isinstance(w1_blk, Mapping) else None, "w1_c2", 0.005),
        ("W1 C3", w1_blk.get("C3") if isinstance(w1_blk, Mapping) else None, "w1_c3", 0.005),
        ("W1 EnvNP", w1_blk.get("envnp") if isinstance(w1_blk, Mapping) else None, "w1_envnp", 0.005),
        (
            "W1 board_weighted",
            w1_blk.get("board_weighted") if isinstance(w1_blk, Mapping) else None,
            "w1_board_weighted",
            0.003,
        ),
        ("H1 (0%-CE)", arm_rep.get("h1_vs_v8") or arm_rep.get("h1"), "h1", 0.005),
        ("NP500 overall", arm_rep.get("np500_vs_v8") or arm_rep.get("np500"), "np500_all", 0.005),
        (
            "NP500 [M+Na]+",
            np_strata.get("has_na") if isinstance(np_strata, Mapping) else None,
            "np500_na",
            0.005,
        ),
        (
            "NP500 has_negative",
            np_strata.get("has_negative") if isinstance(np_strata, Mapping) else None,
            "np500_neg",
            0.005,
        ),
        (
            "NP500 Zero-CE",
            (np_strata.get("ce_absent") or np_strata.get("zero_ce")) if isinstance(np_strata, Mapping) else None,
            "np500_zero_ce",
            0.005,
        ),
    ]

    for label, blk, inc_key, warn_drop in channel_specs:
        if blk is None:
            continue
        arm_v, base_v, sig_neg = _extract_metric_pair(blk, inc.get(inc_key))
        if arm_v is None:
            rep.add_fail("NONFINITE_METRIC", "numerics", f"Channel {label} has non-finite metric value", observed=blk)
            continue
        delta = (arm_v - base_v) if base_v is not None else None
        note = "SIG NEGATIVE CI" if sig_neg else ""
        if delta is not None and (sig_neg or delta <= -warn_drop):
            rep.add_warn(
                "CHANNEL_REGRESSION",
                "benchmark",
                f"{label} dropped {delta:+.5f} vs incumbent ({arm_v:.5f} vs {base_v:.5f})"
                + (" [95% CI < 0]" if sig_neg else ""),
                observed=round(arm_v, 5),
                expected=round(base_v, 5),
            )
            if not note:
                note = f"DROP {delta:+.5f}"
        rep.add_diff(label, arm_v, base_v, note=note)

    # W1 C3 diagnostics (pi_p50 & hyp@1)
    c3d = arm_rep.get("w1_c3_diag")
    if isinstance(c3d, Mapping):
        pi50 = c3d.get("pi_p50")
        h1_c3 = c3d.get("hyp_at_1_c3")
        if _is_finite_num(pi50):
            pi50_f = float(pi50)
            ref_pi = inc["kaggle_pi_p50"]
            ratio = pi50_f / ref_pi if ref_pi > 1e-12 else None
            note = f"hyp@1(C3)={float(h1_c3):.3f}" if _is_finite_num(h1_c3) else ""
            if ratio is not None and (ratio < 0.40 or ratio > 2.50):
                rep.add_warn(
                    "W1_C3_PI_SHIFT",
                    "c3_telemetry",
                    f"W1 C3 pi_p50={pi50_f:.4f} shifted sharply ({ratio:.2f}x) vs reference {ref_pi:.4f}",
                    observed=pi50_f,
                    expected=ref_pi,
                )
            rep.add_diff("W1 C3 pi_p50", pi50_f, ref_pi, note=note)

    # SwapGuard diagnostics (surface prominently as Tier-2 warning if perm > 0.100 or med_rho > 0.250)
    sg = arm_rep.get("swapguard")
    if isinstance(sg, Mapping):
        r_mrr = float(sg["right_mrr"]) if _is_finite_num(sg.get("right_mrr")) else None
        p_mrr = float(sg["perm_mrr"]) if _is_finite_num(sg.get("perm_mrr")) else None
        m_rho = float(sg["median_rho"]) if _is_finite_num(sg.get("median_rho")) else None
        rep.add_diff("SwapGuard right", r_mrr, inc.get("sg_right"))
        sg_note = ""
        if (p_mrr is not None and p_mrr > 0.100) or (m_rho is not None and m_rho > 0.250) or sg.get("gate_pass") is False:
            sg_note = "ABOVE SWAPGUARD BAND (perm<=0.100, rho<=0.250)"
            rep.add_warn(
                "SWAPGUARD_DRIFT",
                "swapguard",
                f"SwapGuard outside reference band: right={r_mrr}, perm={p_mrr}, med_rho={m_rho}",
                observed={"perm_mrr": p_mrr, "median_rho": m_rho},
                expected={"perm_mrr": "<=0.100", "median_rho": "<=0.250"},
            )
        rep.add_diff("SwapGuard perm", p_mrr, inc.get("sg_perm"), note=sg_note)
        rep.add_diff("SwapGuard med_rho", m_rho, inc.get("sg_med_rho"))

    return rep


def _is_forbidden_filename(rel_posix: str) -> bool:
    if _ALLOWED_NIST14_RE.search(rel_posix):
        return False
    return any(pat.search(rel_posix) for pat in _FORBIDDEN_FILE_PATTERNS)


def check_staged_dataset(
    dataset_dir: Path,
    *,
    verify_sha256: bool = True,
    entry_scripts: Sequence[Path] | None = None,
    production_mode: bool = True,
) -> ReleaseGateReport:
    """Verify Tier-1 compliance, SHA-256 manifest, zero `pc_sids`, and transitive imports on a staged dataset."""
    rep = ReleaseGateReport()
    root = Path(dataset_dir)
    if not root.is_dir():
        rep.add_fail("DATASET_DIR_MISSING", "dataset", f"Staged dataset directory not found: {root}")
        return rep

    # 1. Forbidden NIST / proprietary filename scan
    all_files = sorted(p for p in root.rglob("*") if p.is_file())
    bad_files = [
        p.relative_to(root).as_posix()
        for p in all_files
        if _is_forbidden_filename(p.relative_to(root).as_posix())
    ]
    if bad_files:
        rep.add_fail(
            "FORBIDDEN_NIST_FILES",
            "compliance",
            f"Staged dataset contains forbidden NIST/proprietary filenames: {bad_files[:5]}",
            observed=bad_files[:10],
            expected=[],
        )

    # 2. Zero pc_sids / forbidden feature column check across ALL staged parquet schemas (footer-only scan)
    leaked_cols: dict[str, list[str]] = {}
    for p in all_files:
        if p.suffix.lower() != ".parquet":
            continue
        try:
            cols = pl.scan_parquet(p).collect_schema().names()
        except Exception as exc:  # noqa: BLE001
            rep.add_fail("PARQUET_UNREADABLE", "dataset", f"Could not read schema of {p.relative_to(root)}: {exc}")
            continue
        hit = sorted(c for c in cols if any(tok in c.lower() for tok in FORBIDDEN_FEATURE_TOKENS))
        if hit:
            leaked_cols[p.relative_to(root).as_posix()] = hit
    if leaked_cols:
        rep.add_fail(
            "FORBIDDEN_PC_SIDS_COLUMNS",
            "compliance",
            f"Staged parquet file(s) contain forbidden popularity/pc_sids columns: {leaked_cols}",
            observed=leaked_cols,
            expected={},
        )

    # 3. SHA-256 manifest verification (`casmi-release.json`)
    manifest_p = root / "casmi-release.json"
    if not manifest_p.is_file():
        rep.add_fail("MANIFEST_MISSING", "integrity", f"Missing casmi-release.json in {root}")
    else:
        expected = json.loads(manifest_p.read_text()).get("files", {})
        actual = {
            p.relative_to(root).as_posix()
            for p in all_files
            if p.relative_to(root).as_posix() not in {"casmi-release.json", "dataset-metadata.json"}
        }
        missing_f = sorted(set(expected) - actual)
        extra_f = sorted(actual - set(expected))
        if missing_f or extra_f:
            rep.add_fail(
                "MANIFEST_FILE_MISMATCH",
                "integrity",
                f"Manifest file set mismatch: missing={missing_f[:5]}, unexpected={extra_f[:5]}",
                observed={"missing": len(missing_f), "unexpected": len(extra_f)},
                expected={"missing": 0, "unexpected": 0},
            )
        elif verify_sha256:
            bad_digests: list[str] = []
            for rel, rec in expected.items():
                fp = root / rel
                if fp.stat().st_size != int(rec["bytes"]):
                    bad_digests.append(f"{rel} (size)")
                    continue
                with fp.open("rb") as fh:
                    obs = hashlib.file_digest(fh, "sha256").hexdigest()
                if obs != rec["sha256"]:
                    bad_digests.append(f"{rel} (sha256)")
            if bad_digests:
                rep.add_fail(
                    "MANIFEST_SHA256_MISMATCH",
                    "integrity",
                    f"SHA-256/size mismatch on {len(bad_digests)} staged file(s): {bad_digests[:5]}",
                    observed=bad_digests[:10],
                    expected=[],
                )

    # 4. Header contract checks (`casmi-v10-release.json`)
    hdr_p = root / "casmi-v10-release.json"
    if hdr_p.is_file():
        hdr = json.loads(hdr_p.read_text())
        if hdr.get("zero_nist") is not True:
            rep.add_fail("HEADER_ZERO_NIST_FALSE", "compliance", "casmi-v10-release.json zero_nist is not True")
        if hdr.get("zero_pc_sids") is not True:
            rep.add_fail("HEADER_ZERO_PC_SIDS_FALSE", "compliance", "casmi-v10-release.json zero_pc_sids is not True")
        if production_mode and hdr.get("quarantine") is True:
            rep.add_fail(
                "HEADER_PROD_QUARANTINE_TRUE",
                "quarantine",
                "casmi-v10-release.json sets quarantine=True for production dataset",
                observed=True,
                expected=False,
            )
        cq_hdr = hdr.get("commit_queries")
        if cq_hdr is not None:
            if not isinstance(cq_hdr, Mapping):
                rep.add_fail(
                    "HEADER_COMMIT_QUERIES_INVALID",
                    "commit_subset",
                    f"casmi-v10-release.json commit_queries must be a mapping, got {type(cq_hdr).__name__}",
                    observed=cq_hdr,
                )
            else:
                cq_m = cq_hdr.get("molecules")
                cq_sha = cq_hdr.get("test_sha256")
                if not isinstance(cq_m, int) or isinstance(cq_m, bool) or cq_m <= 0:
                    rep.add_fail(
                        "HEADER_COMMIT_QUERIES_INVALID",
                        "commit_subset",
                        f"commit_queries.molecules must be a positive int, got {cq_m!r}",
                        observed=cq_m,
                    )
                if not _is_hex64(cq_sha):
                    rep.add_fail(
                        "HEADER_COMMIT_QUERIES_UNPINNED",
                        "commit_subset",
                        "commit_queries.test_sha256 must be a 64-hex SHA-256 pinning the visible commit test.parquet",
                        observed=cq_sha,
                    )
                else:
                    rep.add_warn(
                        "HEADER_COMMIT_QUERIES_CONFIGURED",
                        "commit_subset",
                        f"Dataset enables fast-commit mode (molecules={cq_m}, stratified={cq_hdr.get('stratified', True)}, "
                        f"pinned test_sha256={cq_sha[:12]}...; 100% ignored on KAGGLE_IS_COMPETITION_RERUN=1)",
                        observed={"molecules": cq_m, "test_sha256": cq_sha[:12]},
                    )
        cs_hdr = hdr.get("commit_stub")
        cs_enabled = False
        if cs_hdr is not None:
            if not isinstance(cs_hdr, Mapping):
                rep.add_fail(
                    "HEADER_COMMIT_STUB_UNPINNED",
                    "commit_stub",
                    f"casmi-v10-release.json commit_stub must be a mapping, got {type(cs_hdr).__name__}",
                    observed=cs_hdr,
                )
            elif bool(cs_hdr.get("enabled", False)):
                cs_enabled = True
                cs_test_sha = cs_hdr.get("test_sha256")
                cs_sample_sha = cs_hdr.get("sample_sha256")
                if (
                    cs_hdr.get("enabled") is not True
                    or not _is_hex64(cs_test_sha)
                    or not _is_hex64(cs_sample_sha)
                    or str(cs_test_sha).lower() != VISIBLE_TEST_SHA256
                    or str(cs_sample_sha).lower() != VISIBLE_SAMPLE_SHA256
                ):
                    rep.add_fail(
                        "HEADER_COMMIT_STUB_UNPINNED",
                        "commit_stub",
                        "commit_stub must set enabled=True with exact canonical visible test_sha256 and sample_sha256 pins",
                        observed={
                            "enabled": cs_hdr.get("enabled"),
                            "test_sha256": cs_test_sha,
                            "sample_sha256": cs_sample_sha,
                        },
                        expected={
                            "enabled": True,
                            "test_sha256": VISIBLE_TEST_SHA256,
                            "sample_sha256": VISIBLE_SAMPLE_SHA256,
                        },
                    )
                else:
                    rep.add_warn(
                        "COMMIT_STUB_ACTIVE",
                        "commit_stub",
                        f"Dataset enables ~30-60s Kaggle commit stub + preflight mode "
                        f"(pinned test_sha256={cs_test_sha[:12]}..., sample_sha256={cs_sample_sha[:12]}...; "
                        "100% ignored on KAGGLE_IS_COMPETITION_RERUN=1 or non-visible test/sample)",
                        observed={"test_sha256": cs_test_sha[:12], "sample_sha256": cs_sample_sha[:12]},
                    )
        if cs_enabled and cq_hdr is not None:
            rep.add_fail(
                "HEADER_COMMIT_MODE_CONFLICT",
                "commit_stub",
                "casmi-v10-release.json cannot enable both commit_stub and commit_queries simultaneously",
                observed={"commit_stub": cs_hdr, "commit_queries": cq_hdr},
                expected="at most one of commit_stub or commit_queries",
            )
        # Verify all referenced relpaths in header actually exist inside the staged dataset
        ref_relpaths: list[tuple[str, str]] = []
        for k in (
            "c1_relpath",
            "v11_unify_bundle_relpath",
            "slot_fill_weights_relpath",
            "specembed_relpath",
        ):
            if hdr.get(k):
                ref_relpaths.append((k, str(hdr[k])))
        for rp in hdr.get("specuni_relpaths") or []:
            ref_relpaths.append(("specuni_relpaths", str(rp)))
        ortho_hdr = hdr.get("orthogonal_physics") or {}
        if isinstance(ortho_hdr, Mapping):
            for k in ("e2e_relpath", "tcv3_relpath", "tcv2_relpath", "fwd5_relpath", "fwd45_relpath", "v11_pl_relpath"):
                if ortho_hdr.get(k):
                    ref_relpaths.append((f"orthogonal_physics.{k}", str(ortho_hdr[k])))
        sg_hdr = hdr.get("specgen_v4") or {}
        if isinstance(sg_hdr, Mapping) and bool(sg_hdr.get("enabled", False)):
            from casmi.writer.specgen_v4 import SPECGEN_DONOR_STORE_INFER_FILES

            fh_hdr = hdr.get("formula_head") or {}
            if not (isinstance(fh_hdr, Mapping) and bool(fh_hdr.get("enabled", False))):
                rep.add_fail(
                    "SPECGEN_REQUIRES_FORMULA_HEAD",
                    "integrity",
                    "specgen_v4.enabled=True requires formula_head.enabled=True for blind formula prediction",
                    observed=bool(fh_hdr.get("enabled", False)) if isinstance(fh_hdr, Mapping) else False,
                    expected=True,
                )

            sg_ckpt_rel = sg_hdr.get("ckpt_relpath")
            if not (isinstance(sg_ckpt_rel, str) and sg_ckpt_rel.strip()):
                rep.add_fail(
                    "SPECGEN_HEADER_INCOMPLETE",
                    "integrity",
                    "specgen_v4.enabled=True requires non-empty specgen_v4.ckpt_relpath",
                    observed=sg_ckpt_rel,
                    expected="non-empty relpath",
                )
            else:
                ref_relpaths.append(("specgen_v4.ckpt_relpath", sg_ckpt_rel))

            d_rel = sg_hdr.get("donor_store_relpath")
            if not (isinstance(d_rel, str) and d_rel.strip()):
                rep.add_fail(
                    "SPECGEN_HEADER_INCOMPLETE",
                    "integrity",
                    "specgen_v4.enabled=True requires non-empty specgen_v4.donor_store_relpath",
                    observed=d_rel,
                    expected="non-empty relpath",
                )
            else:
                for fn in SPECGEN_DONOR_STORE_INFER_FILES:
                    ref_relpaths.append((f"specgen_v4.donor_store/{fn}", f"{d_rel.rstrip('/')}/{fn}"))

            if sg_hdr.get("trunk_relpath"):
                ref_relpaths.append(("specgen_v4.trunk_relpath", str(sg_hdr["trunk_relpath"])))

            # Verify SpecGen v4 SpecEmbed encoder binding (prevents ANN v1 / ANN v2 mismatch and incomplete headers)
            sg_se_rel = sg_hdr.get("specembed_relpath") or hdr.get("specembed_relpath")
            if not (isinstance(sg_se_rel, str) and sg_se_rel.strip()):
                rep.add_fail(
                    "SPECGEN_HEADER_MISSING_SPECEMBED",
                    "integrity",
                    "specgen_v4.enabled=True requires specgen_v4.specembed_relpath (or top-level specembed_relpath)",
                    observed=sg_se_rel,
                    expected="non-empty relpath",
                )
            elif sg_hdr.get("specembed_relpath"):
                ref_relpaths.append(("specgen_v4.specembed_relpath", str(sg_hdr["specembed_relpath"])))

            sg_se_sha_hdr = sg_hdr.get("specembed_ckpt_sha256")
            if not (isinstance(sg_se_sha_hdr, str) and len(sg_se_sha_hdr.strip()) == 64):
                rep.add_fail(
                    "SPECGEN_HEADER_MISSING_DIGEST",
                    "integrity",
                    "specgen_v4.enabled=True requires a 64-char SHA-256 specgen_v4.specembed_ckpt_sha256 binding",
                    observed=sg_se_sha_hdr,
                    expected="64-char hex sha256",
                )

            sg_se_arch = sg_hdr.get("specembed_arch")
            if str(sg_se_arch or "") != "specembed_ann_v2":
                rep.add_fail(
                    "SPECGEN_SPECEMBED_ARCH_MISMATCH",
                    "integrity",
                    f"specgen_v4.specembed_arch must be 'specembed_ann_v2', got {sg_se_arch!r}",
                    observed=sg_se_arch,
                    expected="specembed_ann_v2",
                )

            if isinstance(sg_se_rel, str) and sg_se_rel.strip() and (root / sg_se_rel).is_file():
                with (root / sg_se_rel).open("rb") as fh:
                    obs_sg_se_sha = hashlib.file_digest(fh, "sha256").hexdigest()
                if isinstance(sg_se_sha_hdr, str) and len(sg_se_sha_hdr.strip()) == 64 and sg_se_sha_hdr != obs_sg_se_sha:
                    rep.add_fail(
                        "SPECGEN_SPECEMBED_HASH_MISMATCH",
                        "integrity",
                        "specgen_v4.specembed_ckpt_sha256 does not match staged specembed_relpath SHA-256",
                        observed=obs_sg_se_sha[:16],
                        expected=sg_se_sha_hdr[:16],
                    )
                if isinstance(d_rel, str) and d_rel.strip() and (root / f"{d_rel.rstrip('/')}/meta.json").is_file():
                    dm = json.loads((root / f"{d_rel.rstrip('/')}/meta.json").read_text())
                    dm_rec_sha = dm.get("se_ckpt_sha256") or (
                        (dm.get("se_model") or {}).get("ckpt_sha256")
                        if isinstance(dm.get("se_model"), Mapping)
                        else None
                    )
                    dm_cache_sha = dm.get("se_cache_ckpt_sha256")
                    if dm_rec_sha and dm_cache_sha and str(dm_rec_sha) != str(dm_cache_sha):
                        rep.add_fail(
                            "SPECGEN_DONOR_SPECEMBED_HASH_MISMATCH",
                            "integrity",
                            "SpecGen v4 donor_store/meta.json se_ckpt_sha256 disagrees with se_cache_ckpt_sha256",
                            observed=str(dm_rec_sha)[:16],
                            expected=str(dm_cache_sha)[:16],
                        )
                    dm_sha = dm_rec_sha or dm_cache_sha
                    if not (isinstance(dm_sha, str) and len(dm_sha.strip()) == 64):
                        rep.add_fail(
                            "SPECGEN_DONOR_MISSING_DIGEST",
                            "integrity",
                            "SpecGen v4 donor_store/meta.json is missing recorded se_ckpt_sha256 digest",
                            observed=dm_sha,
                            expected="64-char hex sha256",
                        )
                    elif dm_sha != obs_sg_se_sha:
                        rep.add_fail(
                            "SPECGEN_DONOR_SPECEMBED_HASH_MISMATCH",
                            "integrity",
                            "SpecGen v4 donor_store/meta.json se_ckpt_sha256 does not match staged specembed checkpoint",
                            observed=obs_sg_se_sha[:16],
                            expected=dm_sha[:16],
                        )
                    dm_arch = dm.get("se_arch") or (
                        (dm.get("se_model") or {}).get("arch")
                        if isinstance(dm.get("se_model"), Mapping)
                        else None
                    )
                    if dm_arch and sg_se_arch and str(dm_arch) != str(sg_se_arch):
                        rep.add_fail(
                            "SPECGEN_DONOR_SPECEMBED_ARCH_MISMATCH",
                            "integrity",
                            f"SpecGen v4 donor_store/meta.json arch={dm_arch!r} != header arch={sg_se_arch!r}",
                            observed=str(sg_se_arch),
                            expected=str(dm_arch),
                        )

        # Also validate Union-RAG SpecEmbed index <-> encoder SHA-256 digest & arch binding when staged
        se_top_rel = hdr.get("specembed_relpath")
        se_idx_rel = hdr.get("specembed_index_relpath")
        if se_top_rel and se_idx_rel:
            idx_base = str(se_idx_rel).rstrip("/")
            idx_meta_rel = f"{idx_base}/meta.json"
            ref_relpaths.append(("specembed_index.meta.json", idx_meta_rel))
            ref_relpaths.append(("specembed_index.embeddings.npy", f"{idx_base}/embeddings.npy"))
            ref_relpaths.append(("specembed_index.keys.parquet", f"{idx_base}/keys.parquet"))
            se_top_p = root / str(se_top_rel)
            idx_meta_p = root / idx_meta_rel
            if se_top_p.is_file() and idx_meta_p.is_file():
                with se_top_p.open("rb") as fh:
                    obs_se_sha = hashlib.file_digest(fh, "sha256").hexdigest()
                im = json.loads(idx_meta_p.read_text())
                im_sha = (
                    (im.get("ckpt_digest") or {}).get("sha256")
                    if isinstance(im.get("ckpt_digest"), Mapping)
                    else None
                ) or im.get("se_ckpt_sha256") or im.get("ckpt_sha256") or (
                    (im.get("model") or {}).get("ckpt_sha256")
                    if isinstance(im.get("model"), Mapping)
                    else None
                )
                if not (isinstance(im_sha, str) and len(im_sha.strip()) == 64):
                    rep.add_fail(
                        "SPECEMBED_INDEX_MISSING_DIGEST",
                        "integrity",
                        f"{idx_meta_rel} is missing recorded encoder SHA-256 digest (ckpt_digest.sha256)",
                        observed=im_sha,
                        expected="64-char hex sha256",
                    )
                elif im_sha != obs_se_sha:
                    rep.add_fail(
                        "SPECEMBED_INDEX_HASH_MISMATCH",
                        "integrity",
                        f"{idx_meta_rel} encoder sha256 does not match staged {se_top_rel}",
                        observed=obs_se_sha[:16],
                        expected=im_sha[:16],
                    )
                hdr_se_sha = hdr.get("specembed_ckpt_sha256")
                if hdr_se_sha and str(hdr_se_sha) != obs_se_sha:
                    rep.add_fail(
                        "SPECEMBED_HEADER_HASH_MISMATCH",
                        "integrity",
                        f"specembed_ckpt_sha256 does not match staged {se_top_rel}",
                        observed=obs_se_sha[:16],
                        expected=str(hdr_se_sha)[:16],
                    )
                im_arch = (
                    (im.get("model") or {}).get("arch")
                    if isinstance(im.get("model"), Mapping)
                    else None
                ) or im.get("arch")
                hdr_se_arch = hdr.get("specembed_arch")
                if hdr_se_arch and im_arch and str(hdr_se_arch) != str(im_arch):
                    rep.add_fail(
                        "SPECEMBED_ARCH_MISMATCH",
                        "integrity",
                        f"specembed_arch={hdr_se_arch!r} disagrees with {idx_meta_rel} arch={im_arch!r}",
                        observed=str(hdr_se_arch),
                        expected=str(im_arch),
                    )
        if not (isinstance(sg_hdr, Mapping) and bool(sg_hdr.get("enabled", False))):
            pass

        ir_hdr = hdr.get("isorefine_v2") or {}
        if isinstance(ir_hdr, Mapping) and bool(ir_hdr.get("enabled", False)):
            fh_hdr_ir = hdr.get("formula_head") or {}
            if not (isinstance(fh_hdr_ir, Mapping) and bool(fh_hdr_ir.get("enabled", False))):
                rep.add_fail(
                    "ISOREFINE_REQUIRES_FORMULA_HEAD",
                    "integrity",
                    "isorefine_v2.enabled=True requires formula_head.enabled=True for blind formula prediction",
                    observed=bool(fh_hdr_ir.get("enabled", False)) if isinstance(fh_hdr_ir, Mapping) else False,
                    expected=True,
                )
            ir_rel = ir_hdr.get("ckpt_relpath")
            if not (isinstance(ir_rel, str) and ir_rel.strip()):
                rep.add_fail(
                    "ISOREFINE_HEADER_INCOMPLETE",
                    "integrity",
                    "isorefine_v2.enabled=True requires non-empty isorefine_v2.ckpt_relpath",
                    observed=ir_rel,
                    expected="non-empty relpath",
                )
            else:
                ref_relpaths.append(("isorefine_v2.ckpt_relpath", ir_rel))
                ir_sha = ir_hdr.get("ckpt_sha256")
                if not (isinstance(ir_sha, str) and len(ir_sha.strip()) == 64):
                    rep.add_fail(
                        "ISOREFINE_HEADER_MISSING_DIGEST",
                        "integrity",
                        "isorefine_v2.enabled=True requires a 64-char SHA-256 isorefine_v2.ckpt_sha256",
                        observed=ir_sha,
                        expected="64-char hex sha256",
                    )
                elif (root / ir_rel).is_file():
                    with (root / ir_rel).open("rb") as fh:
                        obs_ir_sha = hashlib.file_digest(fh, "sha256").hexdigest()
                    if obs_ir_sha != ir_sha:
                        rep.add_fail(
                            "ISOREFINE_CKPT_HASH_MISMATCH",
                            "integrity",
                            "isorefine_v2.ckpt_sha256 does not match staged checkpoint SHA-256",
                            observed=obs_ir_sha[:16],
                            expected=ir_sha[:16],
                        )
            if ir_hdr.get("trunk_relpath"):
                ref_relpaths.append(("isorefine_v2.trunk_relpath", str(ir_hdr["trunk_relpath"])))
            ir_kw = ir_hdr.get("k_written", 32)
            if not isinstance(ir_kw, int) or ir_kw < 1 or ir_kw > 32:
                rep.add_fail(
                    "ISOREFINE_K_WRITTEN_OUT_OF_RANGE",
                    "integrity",
                    f"isorefine_v2.k_written must be in [1, 32], got {ir_kw!r}",
                    observed=ir_kw,
                    expected="1..32",
                )

        mn_hdr = hdr.get("modular_np_v2") or {}
        if isinstance(mn_hdr, Mapping) and bool(mn_hdr.get("enabled", False)):
            from casmi.v10_native.specgen_serve import MODULAR_NP_DONOR_BANK_FILES

            fh_hdr_mn = hdr.get("formula_head") or {}
            if not (isinstance(fh_hdr_mn, Mapping) and bool(fh_hdr_mn.get("enabled", False))):
                rep.add_fail(
                    "MODULAR_NP_REQUIRES_FORMULA_HEAD",
                    "integrity",
                    "modular_np_v2.enabled=True requires formula_head.enabled=True for blind formula prediction",
                    observed=bool(fh_hdr_mn.get("enabled", False)) if isinstance(fh_hdr_mn, Mapping) else False,
                    expected=True,
                )
            mn_ckpt_rel = mn_hdr.get("retriever_ckpt_relpath")
            if not (isinstance(mn_ckpt_rel, str) and mn_ckpt_rel.strip()):
                rep.add_fail(
                    "MODULAR_NP_HEADER_INCOMPLETE",
                    "integrity",
                    "modular_np_v2.enabled=True requires non-empty modular_np_v2.retriever_ckpt_relpath",
                    observed=mn_ckpt_rel,
                    expected="non-empty relpath",
                )
            else:
                ref_relpaths.append(("modular_np_v2.retriever_ckpt_relpath", mn_ckpt_rel))
                mn_sha = mn_hdr.get("retriever_ckpt_sha256")
                if not (isinstance(mn_sha, str) and len(mn_sha.strip()) == 64):
                    rep.add_fail(
                        "MODULAR_NP_HEADER_MISSING_DIGEST",
                        "integrity",
                        "modular_np_v2.enabled=True requires a 64-char SHA-256 modular_np_v2.retriever_ckpt_sha256",
                        observed=mn_sha,
                        expected="64-char hex sha256",
                    )
                elif (root / mn_ckpt_rel).is_file():
                    with (root / mn_ckpt_rel).open("rb") as fh:
                        obs_mn_sha = hashlib.file_digest(fh, "sha256").hexdigest()
                    if obs_mn_sha != mn_sha:
                        rep.add_fail(
                            "MODULAR_NP_CKPT_HASH_MISMATCH",
                            "integrity",
                            "modular_np_v2.retriever_ckpt_sha256 does not match staged checkpoint SHA-256",
                            observed=obs_mn_sha[:16],
                            expected=mn_sha[:16],
                        )
            mn_bank_rel = mn_hdr.get("donor_bank_relpath")
            if not (isinstance(mn_bank_rel, str) and mn_bank_rel.strip()):
                rep.add_fail(
                    "MODULAR_NP_HEADER_INCOMPLETE",
                    "integrity",
                    "modular_np_v2.enabled=True requires non-empty modular_np_v2.donor_bank_relpath",
                    observed=mn_bank_rel,
                    expected="non-empty relpath",
                )
            else:
                for fn in MODULAR_NP_DONOR_BANK_FILES:
                    ref_relpaths.append((f"modular_np_v2.donor_bank/{fn}", f"{mn_bank_rel.rstrip('/')}/{fn}"))
            mn_kw = mn_hdr.get("k_written", 16)
            if not isinstance(mn_kw, int) or mn_kw < 1 or mn_kw > 16:
                rep.add_fail(
                    "MODULAR_NP_K_WRITTEN_OUT_OF_RANGE",
                    "integrity",
                    f"modular_np_v2.k_written must be in [1, 16], got {mn_kw!r}",
                    observed=mn_kw,
                    expected="1..16",
                )

        iso_hdr = hdr.get("isodiff_v2") or {}
        if isinstance(iso_hdr, Mapping) and bool(iso_hdr.get("enabled", False)):
            iso_rel = iso_hdr.get("ckpt_relpath")
            if not (isinstance(iso_rel, str) and iso_rel.strip()):
                rep.add_fail(
                    "ISODIFF_HEADER_INCOMPLETE",
                    "integrity",
                    "isodiff_v2.enabled=True requires non-empty isodiff_v2.ckpt_relpath",
                    observed=iso_rel,
                    expected="non-empty relpath",
                )
            else:
                ref_relpaths.append(("isodiff_v2.ckpt_relpath", iso_rel))
            if not (isinstance(ortho_hdr, Mapping) and bool(ortho_hdr.get("enabled", False)) and ortho_hdr.get("fwd5_relpath")):
                rep.add_fail(
                    "ISODIFF_REQUIRES_FWD5",
                    "integrity",
                    "isodiff_v2.enabled=True requires orthogonal_physics.enabled=True and fwd5_relpath",
                    observed=(ortho_hdr.get("fwd5_relpath") if isinstance(ortho_hdr, Mapping) else None),
                    expected="staged Forward-v5 checkpoint relpath",
                )
            iso_tk = int(iso_hdr.get("top_k", 8) or 0)
            if iso_tk < 2:
                rep.add_fail(
                    "ISODIFF_INVALID_TOP_K",
                    "integrity",
                    f"isodiff_v2.top_k must be >= 2, got {iso_tk}",
                    observed=iso_tk,
                    expected=">= 2",
                )

        # Validate staged v11-Unify / v12-CommonKey bundle contract consistency with dataset header
        bun_rel = hdr.get("v11_unify_bundle_relpath")
        if isinstance(bun_rel, str) and bun_rel.strip() and (root / bun_rel).is_file():
            try:
                bun_raw = json.loads((root / bun_rel).read_text())
            except Exception as exc:  # noqa: BLE001
                rep.add_fail(
                    "BUNDLE_JSON_INVALID",
                    "integrity",
                    f"Failed to parse staged bundle {bun_rel}: {exc}",
                )
                bun_raw = None
            if isinstance(bun_raw, Mapping):
                is_ck_bun = (
                    str(bun_raw.get("format", "")) == "v12_common_key_v1"
                    or "common_key_posterior" in bun_raw
                )
                rep.metrics["bundle_format"] = "v12_common_key_v1" if is_ck_bun else "v11_unify_v1"
                if is_ck_bun:
                    req_ck_keys = ("pure_physics", "arm1_within_formula", "novelty_model", "common_key_posterior")
                    miss_ck = [k for k in req_ck_keys if k not in bun_raw]
                    if miss_ck:
                        rep.add_fail(
                            "COMMONKEY_BUNDLE_INCOMPLETE",
                            "integrity",
                            f"Staged v12-CommonKey bundle {bun_rel} missing section(s): {miss_ck}",
                            observed=miss_ck,
                            expected=[],
                        )
                    iso_bun = bun_raw.get("isodiff_arbitration")
                    iso_bun_on = isinstance(iso_bun, Mapping) and bool(iso_bun.get("enabled", False))
                    iso_hdr_on = isinstance(iso_hdr, Mapping) and bool(iso_hdr.get("enabled", False))
                    if iso_bun_on and not iso_hdr_on:
                        rep.add_fail(
                            "BUNDLE_ISODIFF_NOT_STAGED",
                            "integrity",
                            f"Staged bundle {bun_rel} enables isodiff_arbitration but casmi-v10-release.json has isodiff_v2.enabled!=True",
                            observed=False,
                            expected=True,
                        )
                    elif iso_hdr_on and not iso_bun_on:
                        rep.add_fail(
                            "STAGED_ISODIFF_UNUSED",
                            "integrity",
                            f"casmi-v10-release.json stages isodiff_v2.enabled=True but bundle {bun_rel} disables isodiff_arbitration (would waste GPU time)",
                            observed=True,
                            expected=False,
                        )
                    elif iso_bun_on and iso_hdr_on:
                        bun_tk = int(iso_bun.get("top_k", 8))
                        hdr_tk = int(iso_hdr.get("top_k", 8))
                        if bun_tk != hdr_tk:
                            rep.add_fail(
                                "BUNDLE_ISODIFF_TOPK_MISMATCH",
                                "integrity",
                                f"Bundle isodiff_arbitration.top_k={bun_tk} != header isodiff_v2.top_k={hdr_tk}",
                                observed=hdr_tk,
                                expected=bun_tk,
                            )
                pp_raw = bun_raw.get("pure_physics")
                req_lce = bool(bun_raw.get("require_fwd5_latent_ce", False))
                if isinstance(pp_raw, Mapping):
                    r_feats = pp_raw.get("regime_feature_names") or []
                    if "fwd5_lce_shift" in r_feats:
                        req_lce = True
                if req_lce and not (isinstance(ortho_hdr, Mapping) and bool(ortho_hdr.get("fwd5_latent_ce", False))):
                    rep.add_fail(
                        "BUNDLE_REQUIRES_FWD5_LCE",
                        "integrity",
                        f"Staged bundle {bun_rel} requires Forward-v5 Latent-CE but orthogonal_physics.fwd5_latent_ce!=True",
                        observed=False,
                        expected=True,
                    )

        missing_refs = [f"{k}={rel}" for k, rel in ref_relpaths if not (root / rel).is_file()]
        if missing_refs:
            rep.add_fail(
                "HEADER_MISSING_STAGED_FILES",
                "integrity",
                f"casmi-v10-release.json references missing file(s): {missing_refs[:5]}",
                observed=missing_refs[:10],
                expected=[],
            )

    # 5. AST transitive import audit on staged `src/`
    src_root = root / "src"
    if src_root.is_dir():
        if entry_scripts is not None:
            entries = [Path(e) for e in entry_scripts]
        else:
            default_stage = root / "scripts/v10_release/run_v10_stage.py"
            entries = [default_stage] if default_stage.is_file() else []
        if entries:
            missing_imports = audit_transitive_casmi_imports(entries, src_root)
            if missing_imports:
                rep.add_fail(
                    "MISSING_TRANSITIVE_IMPORTS",
                    "integrity",
                    f"Unresolved casmi.* imports in staged bundle ({len(missing_imports)}): {missing_imports[:5]}",
                    observed=missing_imports[:10],
                    expected=[],
                )
            rep.metrics["missing_transitive_imports"] = len(missing_imports)

    rep.metrics["staged_files"] = len(all_files)
    return rep


def _module_file(mod: str, src_root: Path) -> Path | None:
    parts = mod.split(".")
    if not parts or parts[0] != "casmi":
        return None
    cand_py = src_root.joinpath(*parts).with_suffix(".py")
    if cand_py.is_file():
        return cand_py.resolve()
    cand_pkg = src_root.joinpath(*parts, "__init__.py")
    if cand_pkg.is_file():
        return cand_pkg.resolve()
    return None


def _resolve_relative_mod(cur_file: Path, src_root: Path, level: int, module: str | None) -> str | None:
    try:
        rel = cur_file.resolve().relative_to(src_root.resolve())
    except ValueError:
        return None
    pkg_parts = list(rel.parts[:-1])
    if not pkg_parts or pkg_parts[0] != "casmi":
        return None
    up = level - 1
    if up > len(pkg_parts):
        return None
    base = pkg_parts[: len(pkg_parts) - up] if up > 0 else pkg_parts
    return ".".join([*base, *module.split(".")]) if module else ".".join(base)


def _extract_target_names(target: ast.AST, out: set[str]) -> None:
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _extract_target_names(elt, out)
    elif isinstance(target, ast.Starred):
        _extract_target_names(target.value, out)


def _collect_block_exports(stmts: list[ast.stmt], names: set[str], star_mods: list[tuple[int, str | None]]) -> bool:
    has_getattr = False
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(stmt.name)
            if stmt.name == "__getattr__":
                has_getattr = True
        elif isinstance(stmt, ast.ClassDef):
            names.add(stmt.name)
        elif isinstance(stmt, ast.Assign):
            for t in stmt.targets:
                _extract_target_names(t, names)
                if isinstance(t, ast.Name) and t.id == "__all__" and isinstance(stmt.value, (ast.List, ast.Tuple, ast.Set)):
                    for elt in stmt.value.elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                            names.add(elt.value)
        elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
            _extract_target_names(stmt.target, names)
        elif isinstance(stmt, ast.Import):
            for a in stmt.names:
                names.add(a.asname or a.name.split(".")[0])
        elif isinstance(stmt, ast.ImportFrom):
            for a in stmt.names:
                if a.name == "*":
                    star_mods.append((stmt.level, stmt.module))
                else:
                    names.add(a.asname or a.name)
        elif isinstance(stmt, ast.If):
            has_getattr |= _collect_block_exports(stmt.body, names, star_mods)
            has_getattr |= _collect_block_exports(stmt.orelse, names, star_mods)
        elif isinstance(stmt, ast.Try):
            has_getattr |= _collect_block_exports(stmt.body, names, star_mods)
            for h in stmt.handlers:
                if h.name:
                    names.add(h.name)
                has_getattr |= _collect_block_exports(h.body, names, star_mods)
            has_getattr |= _collect_block_exports(stmt.orelse, names, star_mods)
            has_getattr |= _collect_block_exports(stmt.finalbody, names, star_mods)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                if item.optional_vars is not None:
                    _extract_target_names(item.optional_vars, names)
            has_getattr |= _collect_block_exports(stmt.body, names, star_mods)
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            _extract_target_names(stmt.target, names)
            has_getattr |= _collect_block_exports(stmt.body, names, star_mods)
            has_getattr |= _collect_block_exports(stmt.orelse, names, star_mods)
        elif hasattr(ast, "TypeAlias") and isinstance(stmt, ast.TypeAlias):
            names.add(stmt.name.id)
    return has_getattr


def audit_transitive_casmi_imports(entry_scripts: Sequence[Path], src_root: Path) -> list[str]:
    """Verify every transitively imported `casmi.*` module AND symbol from `entry_scripts` exists under `src_root`."""
    visited: set[Path] = set()
    queue: list[Path] = [Path(p).resolve() for p in entry_scripts]
    missing: list[str] = []
    exports_cache: dict[Path, tuple[set[str], bool]] = {}
    imports_cache: dict[Path, list[tuple[str, list[str] | None]]] = {}

    def _scan_file(path: Path) -> tuple[set[str], list[tuple[int, str | None]], bool, list[tuple[str, list[str] | None]]]:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        names: set[str] = set()
        star_mods: list[tuple[int, str | None]] = []
        has_dynamic = _collect_block_exports(tree.body, names, star_mods)
        out_imports: list[tuple[str, list[str] | None]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name == "casmi" or a.name.startswith("casmi."):
                        out_imports.append((a.name, None))
            elif isinstance(node, ast.ImportFrom):
                base_mod = (
                    _resolve_relative_mod(path, src_root, node.level, node.module)
                    if node.level > 0
                    else node.module
                )
                if base_mod and (base_mod == "casmi" or base_mod.startswith("casmi.")):
                    syms = [a.name for a in node.names if a.name != "*"]
                    out_imports.append((base_mod, syms))
        del tree
        return names, star_mods, has_dynamic, out_imports

    def _ensure_scanned(path: Path, seen: set[Path] | None = None) -> tuple[set[str], bool]:
        if path in exports_cache:
            return exports_cache[path]
        seen_set = seen if seen is not None else set()
        if path in seen_set:
            return set(), False
        seen_set.add(path)
        names, star_mods, has_dynamic, out_imports = _scan_file(path)
        imports_cache[path] = out_imports
        for lvl, smod in star_mods:
            abs_m = _resolve_relative_mod(path, src_root, lvl, smod) if lvl > 0 else smod
            if abs_m and (abs_m == "casmi" or abs_m.startswith("casmi.")):
                sub_f = _module_file(abs_m, src_root)
                if sub_f is not None:
                    sub_names, sub_dyn = _ensure_scanned(sub_f, seen_set)
                    names.update(sub_names)
                    has_dynamic |= sub_dyn
            else:
                has_dynamic = True
        exports_cache[path] = (names, has_dynamic)
        return names, has_dynamic

    while queue:
        cur = queue.pop()
        if cur in visited or not cur.is_file():
            continue
        visited.add(cur)
        _ensure_scanned(cur)
        for base_mod, syms in imports_cache.get(cur, ()):
            mod_file = _module_file(base_mod, src_root)
            if mod_file is None:
                missing.append(f"{cur.name}: {base_mod}")
                continue
            if mod_file not in visited:
                queue.append(mod_file)
            if syms:
                exports, has_dynamic = _ensure_scanned(mod_file)
                for sym in syms:
                    sub_mod = f"{base_mod}.{sym}"
                    sub_file = _module_file(sub_mod, src_root)
                    if sub_file is not None:
                        if sub_file not in visited:
                            queue.append(sub_file)
                    elif not has_dynamic and sym not in exports:
                        missing.append(f"{cur.name}: {sub_mod} (symbol {sym!r} not found in {mod_file.name})")
    return sorted(set(missing))
