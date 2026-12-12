"""Timing only. Pilot complements are excluded from official menu issuance."""

from casmi import usage
from scripts.discovery import fit_prior, fit_routes_sweep, rel_issue_release, rel_oof

PRIOR = "c2ab12e9f93a5ff89e4d54420823ce4d9edb75152dfb035b71e81310e7ca97df"


if __name__ == "__main__":
    with usage.Scope() as scope:
        fit_routes_sweep.run(rel_oof, rel_issue_release.OOF, fit_prior, PRIOR, None, profile=True)
    print(usage.process(), scope.report())
