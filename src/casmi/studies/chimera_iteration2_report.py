"""Additive interpretation of the explicitly authorized mixed-producer assay.

Reads completed 7b9 reports and preserves every core report, score and failed
calibration artifact. Parity status is evidence here, never an acceptance gate.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "data/tmp/refactor_20261106"
STAGE2 = BASE / "chimera_stage2"
CELLS = ("np/C1", "pub/C2", "pub/C3", "np/C3")
COMPARISONS = ("control_vs_frozen", "generator_increment", "treatment_vs_frozen")
SCOPE = ("Iteration 2 Parts 2A/B: explicitly authorized current mixed-producer conditional assay; "
         "fixed admitted C3 candidate policy and original folds/weights; not a pure generator causal effect")
INTERPRETATIONS = {
    "control_vs_frozen": "readout policy/reproduction and ranker refit shift relative to the mandatory frozen reference",
    "generator_increment": ("conditional expanded-pool and refit increment; includes new-only neural-producer drift "
                            "that the matched readout control does not remove"),
    "treatment_vs_frozen": "total conditional assay shift relative to the mandatory frozen reference",
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bind(paths) -> dict[str, str]:
    return {str(path.resolve()): digest(path) for path in paths}


def verify(bindings) -> None:
    for name, expected in bindings.items():
        if digest(Path(name)) != expected:
            raise ValueError(f"changed core report input/output: {name}")


def core_report(path: Path) -> dict:
    report = json.loads(path.read_text())
    verify(report["bindings"])
    for name in report["bindings"]:
        if name.endswith("_paired.json"):
            paired = json.loads(Path(name).read_text())
            verify(paired["bindings"])
            verify(paired["outputs"])
    if set(report["protocols"]) != {"full", "route_free"}:
        raise ValueError("both complete mandatory protocols are required")
    for protocol in report["protocols"].values():
        for key in COMPARISONS:
            result = protocol[key]
            if result.get("nboot") != 2000 or not set(CELLS) <= set(result["cells"]):
                raise ValueError("paired 2,000-draw readouts and all required cells must be present")
            if len(result["delta_ci90"]) != 2 or len(result["lb_mix"]["delta_ci90"]) != 2:
                raise ValueError("headline and LB paired 90% intervals are required")
            if any(len(result["cells"][cell]["delta_ci90"]) != 2 for cell in CELLS):
                raise ValueError("cell paired 90% intervals are required")
    return report


def parity_fact(path: Path) -> dict:
    """Record failure, success or absence without imposing an obsolete execution gate."""
    if not path.exists():
        return {"path": str(path.resolve()), "status": "not_available", "acceptance_gate": False}
    record = json.loads(path.read_text())
    return {"path": str(path.resolve()), "sha256": digest(path), "acceptance_gate": False,
            **{k: record[k] for k in ("complete", "status", "passed", "limits", "pooled", "density", "pair_order", "metrics")
               if k in record}}


def protect_sources(output: Path, sources) -> None:
    """Protect the core provenance graph, including the atomic temporary pathname."""
    pending = [*sources, Path(__file__)]
    protected = set()
    while pending:
        path = pending.pop().resolve()
        if path in protected:
            continue
        protected.add(path)
        if not path.exists() or path.suffix != ".json":
            continue
        record = json.loads(path.read_text())
        if isinstance(record, dict):
            for group in ("bindings", "outputs", "references"):
                if isinstance(record.get(group), dict):
                    pending.extend(Path(name) for name in record[group] if Path(name).is_absolute())
    if output.resolve() in protected or output.with_suffix(".tmp.json").resolve() in protected:
        raise ValueError("the additive sidecar and temporary file must never overwrite a core provenance artifact")


def build(restored_path: Path, no_readout_path: Path, forward_parity: Path,
          legacy_parity: Path, inverse_parity: Path) -> dict:
    reports = {"restored_readout": core_report(restored_path), "no_readout": core_report(no_readout_path)}
    if reports["restored_readout"].get("restored_readout") is not True \
            or reports["no_readout"].get("restored_readout") is not False:
        raise ValueError("core reports do not match the requested readout policies")
    if not forward_parity.exists():
        raise ValueError("the original current-producer f9 artifact must remain available")
    result = {
        "scope": SCOPE,
        "authorization": {
            "authority": "explicit user instruction for Iteration 2 Parts 2A/B, relayed by the orchestrator",
            "requested_execution": "four restored-readout and four no-readout PoE fits under both protocols",
            "parity_override": "execute the conditional assay despite known parity failures; failures remain failures",
            "compatibility_not_asserted": True,
        },
        "comparison_interpretation": INTERPRETATIONS,
        "parity_facts": {"current_forward": parity_fact(forward_parity),
                         "archived_forward_probe": parity_fact(legacy_parity),
                         "current_inverse": parity_fact(inverse_parity)},
        "policies": {},
        "limitations": [
            "Matched readout controls do not remove the new-only neural-producer shift.",
            "Generation is conditional on known C3 class and its policy was selected on an overlapping reach screen.",
            "A3 seed/pool/ranker dependencies are not fully nested; bootstrap intervals condition on selected fitted arms.",
            "Candidate support is not achieved MRR; e180 has zero headline weight, so raw cohort gains are not leaderboard gains.",
        ],
        "bindings": bind([restored_path, no_readout_path, forward_parity, Path(__file__),
                          *(p for p in (legacy_parity, inverse_parity) if p.exists())]),
    }
    for policy, report in reports.items():
        annotated = copy.deepcopy(report)
        annotated["scope"] = SCOPE
        for protocol in annotated["protocols"].values():
            for key in COMPARISONS:
                protocol[key]["scope"] = SCOPE
                protocol[key]["interpretation"] = INTERPRETATIONS[key]
        result["policies"][policy] = annotated
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--restored", type=Path, default=STAGE2 / "stage2_readout_report.json")
    ap.add_argument("--no-readout", type=Path, default=STAGE2 / "stage2_report.json")
    ap.add_argument("--forward-parity", type=Path, default=BASE / "chimera_readout/calibration/comparison.json")
    ap.add_argument("--legacy-parity", type=Path, default=BASE / "chimera_readout_legacy_probe/calibration/comparison.json")
    ap.add_argument("--inverse-parity", type=Path, default=BASE / "chimera_inverse_parity/current/comparison.json")
    ap.add_argument("--out", type=Path, default=STAGE2 / "iteration2_conditional_report.json")
    args = ap.parse_args()
    source_paths = (args.restored, args.no_readout, args.forward_parity, args.legacy_parity, args.inverse_parity)
    try:
        protect_sources(args.out, source_paths)
    except ValueError as error:
        ap.error(str(error))
    report = build(*source_paths)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(args.out)
    print(json.dumps({"out": str(args.out), "scope": SCOPE, "policies": list(report["policies"])}))


if __name__ == "__main__":
    main()
