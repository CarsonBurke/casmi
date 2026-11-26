"""Score a calibrated nominee window under a pinned serving contract.

The calibrated score is only comparable within one query's nominated window.
Use the incumbent slot allocator to reorder that window. The caller retains
the scores and positions of every nonnominee and every inactive query, and
falls back to the incumbent if a structural or artifact check fails.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import polars as pl

from casmi.receipt import file_digest

FORMAT = "casmi.isoformer.anchor_calibration.v1"
MAX_NOMINEES = 128
KEY = ("qid", "ik14")
ISO_COLUMNS = {"score": "e2e", "ll_weighted": "e2e_ll", "r_iso": "e2e_r"}
MODEL_ROLES = frozenset({
    "isoformer", "isoformer_backbone", "writer", "stage2_contract", *(f"stage2_fold{fold}" for fold in range(5)),
})
NEURAL_WEIGHTS = (*ISO_COLUMNS.values(), "writer_analog_mixed")
WEIGHT_NAMES = ("full", *NEURAL_WEIGHTS)


@dataclass(frozen=True)
class AnchorCalibration:
    weights: Mapping[str, float]
    domain_support: tuple[str, ...]
    min_finite_fraction: float


@dataclass(frozen=True)
class CalibratedWindow:
    """Active nominees and admissions. Queries absent from scores are unchanged."""

    scores: pl.DataFrame
    admissions: pl.DataFrame


def load_calibration(path: Path, *, expected_sha256: str, models: Mapping[str, Path]) -> AnchorCalibration:
    """Verify the control-plane digest and the exact model files before use."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("anchor calibration digest mismatch")
    manifest = json.loads(data)
    if manifest.get("format") != FORMAT or manifest.get("max_nominees") != MAX_NOMINEES:
        raise ValueError("unsupported anchor calibration format or nomination window")
    bindings = manifest.get("models", {})
    if set(bindings) != MODEL_ROLES or set(models) != MODEL_ROLES:
        raise ValueError("anchor calibration requires every model binding")
    for role, model_path in models.items():
        if file_digest(model_path) != bindings[role]:
            raise ValueError(f"anchor calibration model mismatch for {role}")
    weights = manifest["weights"]
    if set(weights) != set(WEIGHT_NAMES) or any(
        type(value) not in (int, float) or not math.isfinite(value) for value in weights.values()
    ) or weights["full"] <= 0:
        raise ValueError("invalid anchor score coefficients")
    guard = manifest["guard"]
    domains = guard["domain_support"]
    if (not isinstance(domains, list) or not domains or any(type(x) is not str or not x for x in domains)
            or len(set(domains)) != len(domains)):
        raise ValueError("invalid anchor acquisition domains")
    fraction = guard["min_finite_fraction"]
    if type(fraction) not in (int, float) or not 0 < fraction <= 1:
        raise ValueError("invalid anchor coverage threshold")
    return AnchorCalibration(MappingProxyType(dict(weights)), tuple(domains), float(fraction))


def _unique_keys(table: pl.DataFrame, fields: tuple[str, ...], role: str) -> None:
    key = table.select(fields)
    if any(key.null_count().row(0)) or key.is_duplicated().any():
        raise ValueError(f"{role} must have unique non-null keys")


def _align(roster: pl.DataFrame, reader: pl.DataFrame, role: str) -> pl.DataFrame:
    _unique_keys(reader, KEY, role)
    if reader.height != roster.height or reader.join(roster.select(KEY), on=KEY, how="anti").height:
        raise ValueError(f"{role} does not exactly cover the nominee keys")
    return roster.join(reader, on=KEY, how="left", validate="1:1", maintain_order="left")


def _zscore(column: str) -> pl.Expr:
    value = pl.col(column).cast(pl.Float64)
    finite = pl.when(value.is_finite()).then(value)
    std = finite.std(ddof=0).over("qid")
    return pl.when(std > 0).then((finite - finite.mean().over("qid")) / std).otherwise(0.0).fill_null(0.0)


def calibrate(incumbent: pl.DataFrame, nominees: pl.DataFrame, iso: pl.DataFrame,
              writer: pl.DataFrame, scans: pl.DataFrame, calibration: AnchorCalibration) -> CalibratedWindow:
    """Read active K128 scores while retaining raw incumbent ranking on guard failures.

    Inputs use physical (qid, ik14) drawing identities. Incumbent has
    stage2_score. Nominees have ok and optionally draws for the slot allocator.
    The v7 columns are score, ll_weighted and r_iso. Writer supplies
    its canonical likelihood as writer_score. Both readers include one row
    per nominee and use null for a missing score. Scans have (qid, scan),
    domain and has_measured_ce, computed from the original acquisitions.
    No query or target labels are used.
    """
    _unique_keys(incumbent, KEY, "incumbent")
    _unique_keys(nominees, KEY, "nominees")
    _unique_keys(scans, ("qid", "scan"), "acquisitions")
    if (nominees.group_by("qid").len()["len"] > MAX_NOMINEES).any():
        raise ValueError("anchor candidate window exceeds K128")
    if nominees["ok"].dtype != pl.Boolean or nominees["ok"].null_count():
        raise ValueError("anchor nominates only rows with recorded readability")
    if scans["has_measured_ce"].dtype != pl.Boolean:
        raise ValueError("anchor requires measured collision-energy presence")
    extras = ["draws"] if "draws" in nominees.columns else []
    source = incumbent.select(*KEY, pl.col("stage2_score").alias("full"))
    table = nominees.select(*KEY, "ok", *extras).join(
        source, on=KEY, how="left", validate="1:1", maintain_order="left"
    )
    if not table["full"].is_finite().fill_null(False).all():
        raise ValueError("nominee missing a finite incumbent score")
    table = _align(table, iso.select(*KEY, *ISO_COLUMNS).rename(ISO_COLUMNS), "IsoFormer")
    table = _align(
        table, writer.select(*KEY, pl.col("writer_score").alias("writer_analog_mixed")), "writer"
    )

    supported = scans.group_by("qid").agg(
        (pl.col("has_measured_ce").fill_null(False).any()
         | pl.col("domain").is_in(calibration.domain_support).fill_null(False).all()).alias("acquisition_ok")
    )
    readable = pl.col("ok")
    count = [f"{name}_finite" for name in NEURAL_WEIGHTS]
    coverage = table.group_by("qid").agg(
        readable.sum().alias("readable"),
        *((pl.col(name).is_finite().fill_null(False) & readable).sum().alias(alias)
          for name, alias in zip(NEURAL_WEIGHTS, count, strict=True))
    ).join(supported, on="qid", how="left", validate="1:1").with_columns(
        pl.col("acquisition_ok").fill_null(False),
        coverage_ok=(pl.col("readable") > 0) & pl.all_horizontal(
            *(pl.col(c) >= calibration.min_finite_fraction * pl.col("readable") for c in count)
        ),
    ).with_columns(active=pl.col("acquisition_ok") & pl.col("coverage_ok")).sort("qid")
    active = table.join(coverage.filter("active").select("qid"), on="qid", how="semi", maintain_order="left")
    score = pl.sum_horizontal(*(calibration.weights[name] * _zscore(name) for name in WEIGHT_NAMES))
    result = active.select(*KEY, score.alias("score"), *extras)
    if not result["score"].is_finite().all():
        raise ValueError("anchor scores are nonfinite")
    return CalibratedWindow(result, coverage)
