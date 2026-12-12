"""Time the production event kernel on complete physical owner blocks."""

import argparse
import json
from time import perf_counter, process_time

import numpy as np

from casmi import usage
from casmi.inverse import observed_search_lattice as lattice
from scripts.discovery import observed_search as obs
from scripts.discovery import observed_search_chemistry as arms
from scripts.discovery import observed_search_inventory as inventory
from scripts.discovery import observed_search_training as training


def profile(role, batch, grid, owner, group):
    row = inventory.count(batch, grid, owner, group)
    start, cpu = perf_counter(), process_time()
    values, counters = lattice.project(batch, grid, owner, group)
    row.update(states=int(counters[0]), requests=int(counters[1]), events=int(counters[2]))
    row.update(cpu_s=process_time() - cpu, elapsed_s=perf_counter() - start)
    row.update(positions=len(values), density=float((values > 0).mean()))
    print(role, row, flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key")
    args = parser.parse_args()
    with usage.Scope() as scope:
        grid = obs.catalogue()
        stats = {}
        batch, _ = next(training.blocks())
        stats["fit"] = profile("fit", batch, grid, *training.declared(batch, grid))
        for role in ("history", "prospective"):
            panel, batch = arms.load(role, "all", inventory.PIN, batch=True)
            n = 256
            rows = panel.routes.owner < n
            stats[role] = profile(
                role,
                training.take(batch, np.arange(n)),
                grid,
                panel.routes.owner[rows],
                panel.routes.group[rows],
            )
        proof = dict(
            source=obs.data.digest(lattice.__file__),
            reports=stats,
            usage=usage.process(),
            scope=scope.report(),
        )
        with (arms.ROOT / f"profile-{args.key}.json").open("x") as f:
            json.dump(proof, f, indent=2)
        print(usage.process(), scope.report(), flush=True)


if __name__ == "__main__":
    main()
