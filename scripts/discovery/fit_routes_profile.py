"""Timing only. Nominations always require full receipt-bound product prices."""

from casmi import usage
from scripts.discovery import fit_prior_honest, fit_routes_nominate, fit_routes_sweep, fit_structure

PRIOR = "be2f63c1046e335e3da2950f639764d0052966ac79ccc204379a0bda34e0278a"


if __name__ == "__main__":
    with usage.Scope() as scope:
        fit_routes_sweep.run(
            fit_structure, fit_routes_nominate.TEACHER, fit_prior_honest, PRIOR, None, profile=True
        )
    print(usage.process(), scope.report())
