"""Private reconstruction of the frozen primary roles. Only the fit pairs leave this process."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from casmi import receipt, usage
from casmi.eval.replay import require
from scripts.discovery import panel_allowlist as public
from scripts.discovery import panel_feasibility as plan

# Derived from the SHA-verified 37422 aggregate (37602). Include the complete
# code and census ancestry, four full roles and the independent stratum hash.
LOCK = "c4e4461e2967f5fac5afda3fe67c7ca5ccffc7c67949d226a3b807f51c4c433b"
LINEAGE = "80a99b078c893c001b5621973eda9b7c8f395c67e718ed463c9efad001466482"
PROJECTION = "446681bd37053bbfec5222cd57537e03a953e613b8706a189e1c26e7db99afa9"


def contract() -> dict:
    panel = plan.panel
    source = panel.source
    modules = (plan, plan.lineage, panel, source, panel.power)
    lineage = dict(
        census=source.CENSUS,
        routes=source.MANIFEST,
        labels=source.LABEL_SHA,
        bindings={str(k): v for k, v in plan.lineage.PINS.items()},
        code={Path(m.__file__).name: receipt.file_digest(Path(m.__file__))["sha256"] for m in modules},
    )
    plan.signature(lineage, LINEAGE)
    require(public.LOCK == LOCK and plan.PRIMARY == "np_like/natural/refit", "wrong primary plan")
    require(
        plan.PROTOCOL["allow_evaluation"] is False and plan.PROTOCOL["allow_promotion"] is False,
        "wrong scope",
    )
    raw = (source.ELIGIBLE / "census.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == source.CENSUS, "changed training census")
    census = json.loads(raw)
    require(
        census["meta"] == public.METADATA_SHA
        and census["inputs"]["data/library_open_v2/structures.parquet"] == public.STRUCTURES_SHA,
        "changed acquisition namespace",
    )
    return dict(schema="casmi.board.v34.prospective.v1", protocol=plan.PROTOCOL, lineage=lineage)


def partition(frame: pl.DataFrame, representatives, n: int) -> tuple[dict, pl.DataFrame]:
    selected, fit, _ = plan.panel.split(frame, representatives, n)
    require(selected["missing"].equals(selected["test_absence"]), "wrong natural stratum")
    held, quarantine = plan.partition(frame, selected, fit)
    cases = selected.select("mol_id", "family", pl.col("test_absence").cast(pl.UInt8)).sort("mol_id")
    primary = dict(
        members=n,
        absent=len(selected) - n,
        stratum_sha256=receipt.frame_digest(cases),
        held=plan.role(held),
        fit=plan.role(fit),
        quarantine=plan.role(quarantine),
    )
    return dict(primary=primary, roster=plan.role(frame)), fit.select("scan", "mol_id")


def rebuild() -> bytes:
    header = contract()
    panel = plan.panel
    owners, scans, _ = panel.source.cohort()
    # The primary draw uses no response history, instrument support or scores.
    frame = panel.observations(owners, scans).sort("scan")
    eligible = panel.scopes(frame)["np_like"]
    slots = panel.Slots.collect(frame, eligible)
    counts = slots.minimum(plan.EFFECT, plan.DESIGN, True)
    require(counts is not None, "primary design unavailable")
    index = slots.select(*counts, natural=True)
    require(eligible[index].all(), "ineligible selection")
    roles, pairs = partition(frame, index, counts[0])
    plan.signature(header | roles, PROJECTION)
    require(
        pairs.dtypes == [pl.UInt32, pl.UInt32] and not any(pairs.null_count().row(0)),
        "wrong physical id types",
    )
    return pairs.to_numpy(order="c").astype("<u4", copy=False).tobytes()


def publish(raw: bytes) -> None:
    root = public.ROOT
    require(hashlib.sha256(raw).hexdigest() == public.PAIRS_SHA, "unapproved training rows")
    if not root.exists():
        with TemporaryDirectory(dir=root.parent, prefix=".train-pairs-") as tmp:
            stage = Path(tmp)
            (stage / public.PAIRS).write_bytes(raw)
            (stage / public.RECEIPT).write_bytes(public._receipt())
            public._read(stage)
            stage.rename(root)
    # Never overwrite a conflicting release, even after successful reconstruction.
    public.Allowlist()


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(rebuild())
    print(
        json.dumps(
            dict(
                receipt=receipt.file_digest(public.ROOT / public.RECEIPT),
                pairs=receipt.file_digest(public.ROOT / public.PAIRS),
                process=usage.process(),
                scope=scope.report(),
            )
        )
    )
