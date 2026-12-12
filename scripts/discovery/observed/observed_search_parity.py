"""Prove fresh raw projection parity and reuse those authenticated bytes for a GPU check."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import observed_search as obs
from scripts.discovery import observed_search_chemistry as chemistry
from scripts.discovery import observed_search_data as issued
from scripts.discovery import observed_search_deploy as deploy
from scripts.discovery import observed_search_release as release
from scripts.discovery.refit_model_data import digest, require, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("projection", "score"))
    mode = parser.parse_args().mode
    path = chemistry.ROOT / ("parity-" + mode + ".json")
    require(not path.exists(), "already checked")
    with usage.Scope() as scope:
        grid = obs.catalogue()
        coeff = deploy.weights(release.fit.ROOT / "products.npy")
        x = next(issued.raw("test"))[1]
        panel = obs.from_parquet(obs.TEST, grid=grid)
        require(
            np.array_equal(x.group, panel.routes.group)
            and np.array_equal(np.diff(panel.routes.offsets), x.counts),
            "mismatched physical order",
        )
        binding = dict(
            raw=digest(obs.TEST),
            features=issued.PINS["test"],
            score=release.PIN,
            weights=deploy.SHA256,
            model=digest(deploy.model.__file__),
            adapter=digest(deploy.__file__),
            code=digest(__file__),
        )
        if mode == "projection":
            start = perf_counter()
            context, values = deploy.prepare(panel, grid)
            elapsed = perf_counter() - start
            require(
                np.array_equal(context[:, :4], x.features.context[:, :4])
                and np.array_equal(values, x.features.values),
                "different chemistry projection",
            )
            check = dict(context=sha(context), values=sha(values), rows=len(values))
        else:
            import torch

            torch.use_deterministic_algorithms(True)
            prefix = chemistry.ROOT / "parity-projection.json"
            doc = json.loads(prefix.read_bytes())
            context = x.features.context.copy()
            context[:, 4:] = 0
            require(
                doc["binding"] == binding
                and doc["check"]["context"] == sha(context)
                and doc["check"]["values"] == sha(x.features.values),
                "different raw witness",
            )
            start = perf_counter()
            price = deploy.apply(panel.routes, grid, context, x.features.values, coeff)
            elapsed = perf_counter() - start
            reference = release.adjustments("test", panel.routes)["products"]
            check = dict(
                changed=int((price != reference).sum()),
                max_diff=float(np.max(np.abs(price - reference))),
                prices=sha(price),
                peak_gb=float(torch.cuda.max_memory_reserved() / 2**30),
                projection=digest(prefix),
            )
        result = dict(
            binding=binding,
            seconds=elapsed,
            check=check,
            usage=usage.process(),
            scope=scope.report(),
        )
        with path.open("x") as out:
            json.dump(result, out, indent=2, allow_nan=False)
        print(digest(path), elapsed, check, result["usage"], result["scope"])


if __name__ == "__main__":
    main()
