"""Bench's packed inverse read (scripts.bench.refit_inverse_scores read) with every spectrum conditioned as one
instrument domain.

The pack is domain-free: the domain token is chosen inside SpectrumEncoder from the `domain_as` buffer, so the same
packed blocks read under another conditioning give a like-for-like rescore. Usage:

    domain_read.py DOMAIN read --data ... --pack ... --checkpoint ... --out ... [--next-part PACK OUT ...]

Run with PYTHONPATH=<sealed runtime src>:<bench worktree> exactly as bench's reads. The domain is recorded in each
output manifest under "domain".
"""

import sys

from casmi.data.domains import DOMAIN_INDEX
from scripts.bench import refit_inverse_scores as bench

DOMAIN = sys.argv.pop(1)
if DOMAIN not in DOMAIN_INDEX:
    raise SystemExit(f"unknown domain {DOMAIN!r}; choose from {sorted(DOMAIN_INDEX)}")
_load_reader, _read = bench.load_reader, bench.read


def load_reader(checkpoint, device_name):
    model, cfg, device = _load_reader(checkpoint, device_name)
    model.spec.condition_domain_as(DOMAIN)
    assert int(model.spec.domain_as) == DOMAIN_INDEX[DOMAIN]
    return model, cfg, device


def read(*args, **kwargs):
    return _read(*args, **kwargs) | {"domain": DOMAIN}


bench.load_reader, bench.read = load_reader, read

if __name__ == "__main__":
    bench.main()
