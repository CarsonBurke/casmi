"""Issue only additional FIT support, aligned to the signed 38696 native cuts."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import ion_bridge, rel_issue
from scripts.discovery import trajectory_ladder as op
from scripts.discovery import trajectory_ladder_inputs as inputs
from scripts.discovery import trajectory_ladder_marks as marks
from scripts.discovery.refit_model_data import require

BLOCK = 64


def group(b, ids):
    count = np.zeros(6, np.int64)
    values, indices = [], []
    for i in ids:
        alias, mass = marks.fit_groups(b, i)
        hits = op.direct(mass, b.values[i])
        nc, nh = marks.verify_fit(b, i, alias, hits)
        v, pairs = marks.moments(mass, b.values[i])
        require(len(alias) == nc, "misaligned FIT mass groups")
        indices.append(alias + np.int32(count[2]))
        values.append(v)
        count += (nc, nh, len(mass), len(hits.data), pairs, np.count_nonzero(b.index[i]))
    return count, np.concatenate(indices), np.concatenate(values)


def run(sink, profile):
    begin = perf_counter()
    b = ion_bridge.load("fit")
    require(
        b.role == "fit"
        and b.sha256 == inputs.binding("fit")["bridge"]
        and b.index.shape == (70902, rel_issue.DEPTH),
        "wrong FIT parent",
    )
    ids = np.arange(0, len(b.index), 64 if profile else 1, dtype=np.int32)
    workers = min(4, grant())
    count = np.zeros(6, np.int64)
    lo = perf_counter()
    # Compile once. All worker results are consumed in signed owner order.
    warm = group(b, ids[:BLOCK])

    def write(result):
        n, alias, y = result
        if not profile:
            require(count[2] + n[2] < 2**31, "FIT capacity")
            alias += np.int32(count[2])
            sink.write("alias", alias)
            sink.write("moments", y)
        count[:] += n

    write(warm)
    ready = perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        starts = range(BLOCK, len(ids), BLOCK)
        for a in range(0, len(starts), 3 * workers):
            jobs = [pool.submit(group, b, ids[j : j + BLOCK]) for j in starts[a : a + 3 * workers]]
            for job in jobs:
                write(job.result())
    nc, ne, nu, nh, nl, v = map(int, count)
    return dict(
        owners=len(ids),
        physical=nc,
        direct=ne,
        groups=nu,
        unique_marks=nh,
        ladder=nl,
        verified=v,
        load_s=lo - begin,
        startup_s=ready - lo,
        project_s=perf_counter() - ready,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "issue", "verify"))
    parser.add_argument("--pin")
    args = parser.parse_args()
    inputs.ROOT.mkdir(exist_ok=True, parents=True)
    with usage.Scope() as scope, TemporaryDirectory(dir=inputs.ROOT) as directory:
        if args.mode == "verify":
            _, doc = inputs.load("fit", args.pin, verify=True)
            print(doc["stats"], usage.process(), scope.report())
            return
        proof = inputs.binding("fit")
        stage = Path(directory) / "fit"
        stage.mkdir()
        with inputs.Sink(stage, "fit") as sink:
            stats = run(sink, args.mode == "profile")
        if args.mode == "issue":
            sink.publish(proof, stats, usage.process(), scope.report())
        else:
            print(json.dumps(dict(stats=stats, process=usage.process(), scope=scope.report())))


if __name__ == "__main__":
    main()
