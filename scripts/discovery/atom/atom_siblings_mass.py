"""Check route mass accessibility under the nominated composition, without archived roster masses."""

import numpy as np
import polars as pl

from casmi import usage
from casmi.generate import edits
from scripts.discovery import atom_siblings_lookup as lookup
from scripts.discovery import atom_siblings_release as release
from scripts.discovery.refit_model_data import digest, require

routes = lookup.routes

if __name__ == "__main__":
    with usage.Scope() as scope:
        require(
            digest(edits.__file__) == "a084b6dbe322f69fa4c9130a7d6eb4fdf0b7e3240809de05fd8b87c7bdb8cc5f",
            "changed edits",
        )
        seeds = pl.read_parquet(routes.path("seeds.parquet"), columns=["mono"])["mono"].to_numpy()
        delta = np.asarray([e.mass for e in edits.EDITS])
        require(len(delta) == 38, "wrong edit list")
        extra = release.load()
        x, _ = lookup.offers()
        select = extra.group >= 0
        route = x.route[select]
        local = extra.anchor[select] >= 0
        mass = routes.catalogue._read("group_mass")[extra.group[select]]
        offered = seeds[route % len(seeds)] + delta[route // len(seeds)]
        diff = abs(offered / mass - 1) * 1e6
        require(np.isfinite(diff).all(), "missing masses")
        report = dict(
            maximum=float(diff.max()),
            n=len(route),
            outside=int((diff > 10).sum()),
            direct_outside=int((local & (diff > 10)).sum()),
            direct=int(local.sum()),
            routes=len(np.unique(route)),
        )
        print(report, flush=True)
        routes.archive.publish(
            routes.ROOT / "mass.json",
            scope,
            code=digest(__file__),
            source=release.PIN,
            report=report,
            allow_evaluation=False,
            allow_promotion=False,
        )
