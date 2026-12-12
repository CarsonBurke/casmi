"""Issue an independent production acquisition projection after capacity review."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from casmi import usage
from scripts.discovery import deployment_census as census
from scripts.discovery import deployment_eligible as release
from scripts.discovery import deployment_inputs as reader
from scripts.discovery import deployment_pack as pack
from scripts.discovery.prospective_frame import require, sha

CAPACITY = release.CAPACITY


def issue(scope):
    root = reader.ROOT.parent
    require(not root.exists() and not root.is_symlink(), "already issued")
    rows, _, keys, vectors, groups, binding = release.stage()
    census_count = binding["eligible"]
    pricing = census.cap.pricing(keys, vectors, rows)
    print("Final price", census_count, pricing["geometry"], flush=True)
    with TemporaryDirectory(dir=root.parent) as d:
        path = Path(d).resolve().relative_to(Path.cwd()) / "bundle"
        observed, provenance = pack.project(path, rows, vectors, keys, groups, census_count)
        observed.update(
            capacity=CAPACITY,
            custody=census.CONTROL,
            extra=release.EXTENDED,
            polarity=release.SIGN,
            recordings=census.RECORDS,
            issue=sha(__file__),
        )
        pin = pack.record(path / "measurements", observed)
        verified = reader._open(path / "measurements", pin)
        require(
            len(verified.batch) == census_count["scans"]
            and len(verified.owners) == census_count["keys"]
            and len(verified.batch.mz) == pricing["peaks"],
            "incomplete physical issue",
        )
        provenance.update(
            capacity=CAPACITY,
            binding=binding,
            pricing=pricing,
            unfiltered=release.corrected(),
            measurements=pin,
            process=usage.process(),
            cost=scope.report(),
            issue=sha(__file__),
        )
        audit = pack.record(path / "provenance", provenance)
        require(release.authority()["binding"]["control"] == census.CONTROL, "changed authority during issue")
        path.rename(root)
    print(pin, audit, observed["geometry"], usage.process(), flush=True)


if __name__ == "__main__":
    with usage.Scope() as budget:
        issue(budget)
    print(budget.report())
