"""Compare immutable role-local mappings and axes, never read outcomes."""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import cleavage_base, ion_bridge, ion_two_cut, path_archive, rel_site_inputs
from scripts.discovery.refit_model_data import digest, require


def equivalent(a, b):
    require(type(a) is type(b), "incompatible projections")
    for field in fields(a):
        x = getattr(a, field.name)
        y = getattr(b, field.name)
        if isinstance(x, np.ndarray):
            require(
                x.dtype == y.dtype
                and x.shape == y.shape
                and x.strides == y.strides
                and not x.flags.writeable,
                f"changed layout {field.name}",
            )
            if isinstance(x, np.memmap) and isinstance(y, np.memmap):
                # The two calls authenticated every byte. Same file, shape,
                # dtype, strides and offset certify the complete contents.
                require(x.filename == y.filename and x.offset == y.offset, f"changed backing {field.name}")
            else:
                require(np.array_equal(x, y), f"changed input {field.name}")
        else:
            require(x == y, f"different binding {field.name}")


def run(role, oracle):
    stats = {"source": digest(path_archive.__file__)}
    data = path_archive.load(role, stats=stats)
    stats.update(proof=data.proof)
    print(json.dumps(stats), flush=True)
    if oracle:
        now = perf_counter()
        energy = cleavage_base.load(role)
        one = ion_bridge.load(role)
        sites = rel_site_inputs.load(role)
        two = ion_two_cut.load(role, one)
        seconds = perf_counter() - now
        for x, y in ((data.offsets, energy), (data.bridge, one), (data.sites, sites), (data.paths, two)):
            equivalent(x, y)
        print("verified all four records", "original_s", seconds)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=path_archive.ROLES)
    p.add_argument("--oracle", action="store_true")
    args = p.parse_args()
    with usage.Scope() as scope:
        run(args.role, args.oracle)
    print(usage.process(), scope.report())
