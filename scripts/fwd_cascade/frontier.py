"""Substitute Forward-v4-cascade into the copy-qualified 4-engine frontier (W1 disjoint, NP500, H1)."""

from __future__ import annotations

import argparse
import json
from itertools import chain
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.forward.refit import signed
from scripts.frontier_autopsy.ranking import BASES, ENGINES, cross_fit
from scripts.frontier_autopsy.run import quarantine
from scripts.frontier_autopsy.sources import FORWARD, FORWARD_ENDPOINT, FORWARD_FIT, _read, panels
from scripts.fwd_cascade.eval_run import resolve_endpoint
from scripts.shared_yield.fusion import FOUR, FRONTIER, compare, np_gates, replace_forward, replay_weights


def cascade_tape(data: Path, root: Path, run: Path):
    guard = data / FORWARD_FIT
    saved, result = resolve_endpoint(run, guard)
    seal = _read(root / "scores.json")
    key = seal["binding"]
    old = _read(data / FORWARD / "scores.json")
    if (
        key["checkpoint"] != result["checkpoint"]
        or key["fit_result"] != receipt.file_digest(run / "result.json")
        or key["endpoint_admission"] != saved["config"]["endpoint_admission"]
        or any(key[item] != old["binding"][item] for item in ("guard", "endpoint_admission", "matching_law"))
    ):
        raise ValueError("Forward-v4-cascade scores do not bind the sealed zero-exposure endpoint and held geometry")
    signed(data / FORWARD_ENDPOINT, key["endpoint_admission"])
    paths = [
        root / "scores.json",
        run / "result.json",
        run / "ema_fixed.pt",
        run / "schedule.npy",
        guard,
        data / FORWARD_ENDPOINT,
    ]
    return seal, old, paths


def replay(data: Path, root: Path, run: Path, frontier: Path, out: Path) -> dict:
    old_root = frontier / "copy-qualified"
    veto = frontier / "treecross-copy-veto.json"
    seal, original, source_paths = cascade_tape(data, root, run)
    audit = _read(veto)["config"]
    sources = iter(panels(data))
    right = next(sources)
    swap = next(sources)
    if (right.name, swap.name) != ("np500-table", "np500-table_perm"):
        raise ValueError("expected the frozen paired K64 lanes first")
    frozen_swap = quarantine(swap, veto, audit, right)
    frozen_right = quarantine(right, veto, audit)
    new_swap, perm_proof = replace_forward(data, root, frozen_swap, seal, original)
    out.mkdir(parents=True, exist_ok=False)
    result = {}
    for base in chain((frozen_right,), (quarantine(p, veto, audit) for p in sources)):
        name = base.name
        member = old_root / f"{name}.json"
        saved = _read(member)
        paths = [*base.inputs, *(frozen_swap.inputs if name == right.name else [])]
        original_digests = saved["inputs"]["inputs"]
        if any(receipt.file_digest(p) not in original_digests for p in set(paths)):
            raise ValueError(f"{name}: comparator source changed since the copy-qualified run")
        previous_path = signed(old_root / f"{name}-queries.parquet", saved["inputs"]["outputs"][0])
        previous = pl.read_parquet(previous_path)
        current, newer = replace_forward(data, root, base, seal, original)
        config, per, _ = cross_fit(current, new_swap if name == right.name else None)
        fits = saved["config"]["fits"]
        before, before_rows = replay_weights(base, fits)
        after, _ = replay_weights(current, fits)
        columns = (FOUR, *(f"{c}_plus_four" for c in BASES[name]))
        for col, summary in compare(before, previous, columns).items():
            if summary["delta"] != 0.0 or not np.allclose(summary["ci95"], [0.0, 0.0], atol=1e-14, rtol=0.0):
                raise ValueError(f"{name}: archived {col} differs under its original weights")
        result[name] = {
            "rank": config,
            "refit_vs_previous": compare(per, previous, ("forward", *columns)),
            "frozen_vs_previous": compare(after, previous, columns),
        }
        if name == right.name:
            paths += perm_proof
            old_swap_per, old_swap_rows = replay_weights(frozen_swap, fits)
            perm, swap_rows = replay_weights(new_swap, config["fits"])
            frozen_perm, frozen_swap_rows = replay_weights(new_swap, fits)
            _, refit_rows = replay_weights(current, config["fits"])
            _, frozen_rows = replay_weights(current, fits)
            for observed, expected in ((perm[FOUR], per["swap_four_oof"]), (old_swap_per[FOUR], previous["swap_four_oof"])):
                if not observed.equals(expected, check_names=False):
                    raise ValueError("held swap replay changed reciprocal ranks")
            old_swap_per = old_swap_per.with_columns(pl.lit(saved["config"]["swap_standalone"]["forward"]).alias("forward"))
            perm = perm.with_columns(pl.lit(config["swap_standalone"]["forward"]).alias("forward"))
            frozen_perm = frozen_perm.with_columns(perm["forward"])
            result[name]["gates"] = {
                "original": np_gates(before_rows, old_swap_rows, old_swap_per),
                "refit": np_gates(refit_rows, swap_rows, perm),
                "frozen": np_gates(frozen_rows, frozen_swap_rows, frozen_perm),
            }
        ranks_path = out / f"{name}-queries.parquet"
        refit = [*columns, *ENGINES]
        per.select("qid", "family", *refit).join(
            after.select("qid", *(pl.col(c).alias(f"{c}_frozen") for c in columns)),
            on="qid",
            validate="1:1",
        ).write_parquet(ranks_path)
        result[name]["binding"] = receipt.receipt(
            {
                "inputs": sorted(set([*paths, *newer, *source_paths, member, previous_path])),
                "outputs": [ranks_path],
                "scripts": [Path(__file__), *sorted((Path(__file__).parents[1] / "frontier_autopsy").glob("*.py"))],
            },
            {"checkpoint": seal["binding"]["checkpoint"], "frozen_coefficients": fits},
        )
        print(
            json.dumps({"panel": name, **{k: result[name][k] for k in ("refit_vs_previous", "frozen_vs_previous")}}),
            flush=True,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    with usage.Scope() as scope:
        result = replay(opts.data.resolve(), opts.scores.resolve(), opts.run.resolve(), opts.data.resolve() / FRONTIER, opts.out)
    receipt.write(opts.out / "report.json", {"panels": result, "usage": scope.report()})


if __name__ == "__main__":
    main()
