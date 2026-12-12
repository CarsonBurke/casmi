"""Issue an independent production acquisition projection after capacity review."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from casmi import usage
from scripts.discovery import deployment_census as census
from scripts.discovery import deployment_inputs as reader
from scripts.discovery import deployment_pack as pack
from scripts.discovery.prospective_frame import require, sha

CAPACITY = None  # Pin a reviewed capacity receipt before issue.


def authority():
    require(type(CAPACITY) is str and len(CAPACITY) == 64, "no deployment authority")
    doc = json.loads(census.cap.multiplex.file(census.OUTPUT, CAPACITY).read_text())
    require(
        all(doc[k] is False for k in ("allow_training", "allow_evaluation", "allow_promotion"))
        and doc["role"] == "deployment_capacity",
        "different exposure",
    )
    return doc


def issue(scope):
    root = reader.ROOT.parent
    require(not root.exists() and not root.is_symlink(), "already issued")
    doc = authority()
    rows, _, keys, vectors, groups, report, binding = census.stage()
    require(doc["binding"] == binding and doc["counts"] == report, "changed projected population")
    census_count = report["unique_assignment"]
    with TemporaryDirectory(dir=root.parent) as d:
        path = Path(d) / "bundle"
        observed, provenance = pack.project(path, rows, vectors, keys, groups, census_count)
        observed.update(
            capacity=CAPACITY,
            custody=census.CONTROL,
            recordings=census.RECORDS,
            issue=sha(__file__),
        )
        pin = pack.record(path / "measurements", observed)
        verified = reader._open(path / "measurements", pin)
        require(
            len(verified.batch) == census_count["scans"]
            and len(verified.owners) == census_count["keys"]
            and len(verified.batch.mz) == doc["pricing"]["peaks"],
            "incomplete physical issue",
        )
        provenance.update(
            capacity=CAPACITY,
            binding=binding,
            measurements=pin,
            process=usage.process(),
            cost=scope.report(),
            issue=sha(__file__),
        )
        audit = pack.record(path / "provenance", provenance)
        require(authority() == doc, "changed authority during issue")
        path.rename(root)
    print(pin, audit, observed["geometry"], usage.process(), flush=True)


if __name__ == "__main__":
    with usage.Scope() as budget:
        issue(budget)
    print(budget.report())
