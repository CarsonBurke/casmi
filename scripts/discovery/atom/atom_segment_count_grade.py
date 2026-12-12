"""Paired assignment-count comparison with independent signed primary."""

import sys

from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_menu_issue as issue
from scripts.discovery import atom_segment_counts as counts
from scripts.discovery import atom_segment_grade as grade
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

if __name__ == "__main__":
    pin = sys.argv[1]
    path = issue.directory("segment_counts")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        base = issue.load("segment", counts.MAIN)
        controls = issue.load("segment_counts", pin)
        primary = read_receipt(issue.directory("segment") / "receipt.json", counts.MAIN)["proof"]
        proof = read_receipt(path / "receipt.json", pin)["proof"]
        names = dict(atom="single", ion="conditional", joint="count")
        require(
            proof == dict(primary, main=counts.MAIN, code=digest(counts.__file__), arms=names),
            "different model",
        )
        reports = {k: grade.compare(v, controls[k], names) for k, v in base.items()}
    issue.inputs.archive.publish(
        path / "grade.json",
        scope,
        pins=[counts.MAIN, pin],
        reports=reports,
        code=digest(__file__),
        allow_evaluation=False,
        allow_promotion=False,
    )
