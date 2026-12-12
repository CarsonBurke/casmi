"""Measure cold and steady unlabelled stage-6 export cost on fixed training inputs.

Use prepare under cpujob. Run under mlq from main, optionally passing the
absolute path to this script in a detached worktree. The runner and source
always come from that tree. The current working directory supplies data/runs.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections import defaultdict
from itertools import batched
from pathlib import Path

import numpy as np
import polars as pl

TREE = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path[:0] = [str(TREE), str(TREE / "src")]

from casmi.eval.replay import require  # noqa: E402
from casmi.usage import Scope, process  # noqa: E402
from scripts.v33 import training_slates as train  # noqa: E402

PLAN = "aaa18c64b1e0dbd3c739c22eea7fa38763ba823e95fc2a54d041ac4769f756c5"
SAMPLE = "1db42c4e6702a649441471cc6226e74b6b79b920ea860776d3c604d85a00ac09"
ROOT = train.ROOT
SPEC = Path("runs/spec2fp_v4_oof_4fold/fold_1/spec2fp_v4_final.pt")
CHUNK, N, TOTAL = 32, 96, 6810
DESIGN = ROOT / "cost_sample.json"
RESULT = ROOT / "cost_profile.json"


def _inputs() -> dict:
    import casmi

    require(
        Path(casmi.__file__).resolve().is_relative_to(TREE / "src")
        and Path(train.__file__).resolve().is_relative_to(TREE / "scripts"),
        "profile imported a different checkout",
    )
    train._check_hash(ROOT / "plan.json", PLAN)
    plan = json.loads((ROOT / "plan.json").read_text())
    train._check_hash(SPEC, plan["spec2fp_sha256"])
    require(plan["provenance"] == train._provenance(ROOT / "inputs"), "changed training inputs")
    return plan


def sample(measurements, n):
    """Allocate the requested total, then choose within each stratum by measured mass."""
    groups = defaultdict(list)
    for uid, pmz in measurements:
        require(len(pmz) and np.isfinite(pmz).all(), "invalid measured precursor")
        cell = (len(pmz), bool(np.ptp(pmz) > 0.05))
        groups[cell].append((float(np.median(pmz)), uid))
    groups = dict(sorted(groups.items()))
    total = sum(map(len, groups.values()))
    require(len(groups) <= n < total, "need a strict sample covering all strata")
    take = dict.fromkeys(groups, 1)
    for _ in range(n - len(groups)):
        cell = max(groups, key=lambda k: len(groups[k]) * n - total * take[k])
        take[cell] += 1
    chosen = set()
    cells = []
    for (scans, multi), values in groups.items():
        values.sort()
        k = take[scans, multi]
        chosen.update(values[((2 * j + 1) * len(values)) // (2 * k)][1] for j in range(k))
        cells.append(dict(n_scans=scans, multi_pmz=multi, owners=len(values), sample=k))
    require(len(chosen) == n, "nonunique owner")
    return chosen, cells


def prepare() -> dict:
    from casmi.v32.input import bag_to_serve_scans, load_test_bags
    from casmi.v33.serve_pipeline import ServeSpectraPacker

    _inputs()
    queries = load_test_bags(ROOT / "inputs/test.parquet")
    packer = ServeSpectraPacker()
    measures = []
    for block in batched(queries, CHUNK):
        spectra, ids, _, _ = packer.pack_chunk([bag_to_serve_scans(q) for q in block])
        measures.extend((q.molecule_id, spectra.precursor_mz[idx]) for q, idx in zip(block, ids, strict=True))
    chosen, cells = sample(measures, N)
    require(
        len(measures) == TOTAL and sum(c["owners"] for c in cells if c["multi_pmz"]) == 636,
        "different training population",
    )
    design = dict(
        version=1,
        plan_sha256=PLAN,
        cells=cells,
        allow_promotion=False,
        positions=[i for i, (uid, _) in enumerate(measures) if uid in chosen],
    )
    if DESIGN.exists():
        require(json.loads(DESIGN.read_text()) == design, "different profile design")
    else:
        train._write(DESIGN, design)
    return dict(cells=cells, design_sha256=train._sha(DESIGN), usage=process())


def profile_inputs(inputs: Path, dest: Path, positions: list[int]):
    """All exclusions stay global. Only the opaque roster and its two hashes change."""
    raw = pl.read_parquet(inputs / "test.parquet")
    refs = json.loads((inputs / "references.json").read_bytes())
    mask = json.loads((inputs / "catalogue.json").read_bytes())
    ids = raw["molecule_id"].unique(maintain_order=True).to_list()
    require(
        ids == refs["roster"]
        and set(refs) == {"version", "roster", "global_rows"}
        and positions == sorted(set(positions))
        and 0 < len(positions) < len(ids)
        and 0 <= positions[0] <= positions[-1] < len(ids),
        "invalid profile roster",
    )
    picked = [ids[i] for i in positions]
    pq, withheld = dest / "test.parquet", dest / "references.json"
    raw.filter(pl.col("molecule_id").is_in(picked)).write_parquet(pq)
    train._write(withheld, dict(refs, roster=picked))
    mask["sha256"].update(test_pq=train._sha(pq), reference_exclusions=train._sha(withheld))
    train._write(dest / "catalogue.json", mask)
    return picked


def _cli(dest: Path):
    from scripts.kaggle.run_v33_serve import build_parser

    cli = train._cli(ROOT, SPEC, output=dest)
    for flag, name in [
        ("--test-parquet", "test.parquet"),
        ("--reference-exclusions", "references.json"),
        ("--catalogue-exclusions", "catalogue.json"),
    ]:
        cli[cli.index(flag) + 1] = str(dest / name)
    args = build_parser().parse_args(cli)
    require(
        args.chunk_size == CHUNK
        and args.max_queries is None
        and args.export_slates == dest / "export"
        and args.training_export_cache is not None
        and args.strict_no_failsafe
        and args.pin_ppm_cal
        and args.slate_digests is None
        and args.joint_ckpt == ROOT / "inputs/seed.pt"
        and args.spec2fp_ckpt == SPEC
        and args.device == "cuda",
        "different export policy",
    )
    return cli


def check() -> dict:
    """Exercise the isolated input contract under cpujob without loading or scoring a model."""
    from scripts.kaggle import run_v33_serve as runner

    _inputs()
    train._check_hash(DESIGN, SAMPLE)
    design = json.loads(DESIGN.read_text())
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        ids = profile_inputs(ROOT / "inputs", Path(tmp), design["positions"])
        args = runner.build_parser().parse_args(_cli(Path(tmp)))
        runner._require_masked_assets(args)
        expected = runner.catalogue_input_hashes(
            args.test_parquet,
            args.reference_exclusions,
            args.isomers_index_dir,
            args.curated_prior,
            args.curated_missing,
            args.reflib_v2,
        )
        masks, _ = runner._read_catalogue_exclusions(args.catalogue_exclusions, expected)
        count = len(np.load(args.reflib_v2 / "spec_mol.npy", mmap_mode="r"))
        refs = runner._read_exclusions(args.reference_exclusions, ids, count, require_global=True)
        require(len(ids) == N and all(refs[i] is refs[ids[0]] for i in ids), "invalid global mask")
        return dict(
            tree=str(TREE),
            n_queries=len(ids),
            n_references=len(refs[ids[0]]),
            withheld={k: len(v) for k, v in masks.items()},
            usage=process(),
        )


def estimate(begin, written, end):
    """Measure startup once. Approximate completed chunk times via the closed shard files."""
    require(len(written) == N // CHUNK, "wrong number of profile shards")
    elapsed = np.diff(np.array([begin, *written, end], dtype=np.int64)) / 1e9
    require((elapsed > 0).all(), "invalid profile clock or partial writes")
    first, rest, finish = float(elapsed[0]), elapsed[1:-1], float(elapsed[-1])
    steady = float(rest.mean()) / CHUNK
    remaining = (TOTAL - CHUNK) / CHUNK
    return dict(
        cold_first_chunk_s=first,
        subsequent_chunk_s=rest.tolist(),
        finish_s=finish,
        subsequent_wall_s_per_owner=steady,
        projected_wall_s=first + steady * (TOTAL - CHUNK) + finish,
        sensitivity_wall_s=[
            first + float(rest.min()) * remaining + finish,
            first + float(rest.max()) * remaining + finish * (TOTAL / N),
        ],
    )


def _check(dest, ids, plan, report, receipt):
    prov = receipt["provenance"]
    require(
        len(ids) == N
        and receipt["roster"] == ids
        and list(receipt["digests"]) == ids
        and receipt["assembly_only"]
        and receipt["training_cache"] == train._binding()
        and prov["test_sha256"] == train._sha(dest / "test.parquet")
        and prov["exclusions_sha256"] == train._sha(dest / "references.json")
        and prov["catalogue_exclusions_sha256"] == train._sha(dest / "catalogue.json")
        and prov["checkpoint_sha256"] == plan["provenance"]["checkpoint_sha256"]
        and prov["policy"]["spec2fp_ckpt"] == str(SPEC)
        and prov["policy"].get("scan_selection") == report.get("scan_selection") == plan.get("scan_selection")
        and prov["policy"]["max_queries"] is None
        and report["n_queries"] == N
        and report["assembly_only"]
        and report["device"].startswith("cuda")
        and report["checkpoint_meta"]["step"] == 0
        and report["checkpoint_meta"]["used_ema"]
        and report["output_csv"] is None
        and not (dest / "forbidden.csv").exists()
        and not report["timings_s"]["joint_score_wall_s"]
        and not any(report[k] for k in ("errors", "n_fallbacks", "n_fp32_fallbacks", "n_deadline_skips")),
        "unexpected scoring or invalid cost profile",
    )


def _measure(dest, plan, design):
    import torch

    from casmi.molstore import mol_cache
    from scripts.kaggle import run_v33_gate2_replay as gate

    ids = profile_inputs(ROOT / "inputs", dest, design["positions"])
    cli = _cli(dest)
    cache = mol_cache()
    before = len(cache)
    begin = time.time_ns()
    wall = gate._run_replay_runner(
        sys.executable, TREE / "src", TREE / "scripts/kaggle/run_v33_serve.py", cli, dest / "runner"
    )
    end = time.time_ns()
    export = dest / "export"
    report = json.loads((dest / "report.json").read_text())
    receipt = json.loads((export / "receipt.json").read_text())
    _check(dest, ids, plan, report, receipt)
    shards = sorted(export.glob("bags_shard_*.pt"))
    costs = estimate(begin, [p.stat().st_mtime_ns for p in shards], end)
    # Inspect only unlabelled row ordinals for accounting. Emit no IDs or candidates.
    rows = []
    for path in shards:
        bags = torch.load(path, map_location="cpu", weights_only=False)["bags"]
        require(all(b.target == -1 for b in bags), "unexpected target in cost profile")
        rows.extend(b.cand_mc_rows for b in bags)
    require(rows and sum(map(len, rows)) == report["n_cands_total"], "inconsistent profile rows")
    used = np.unique(np.concatenate(rows))
    status = cache.columns()["status"][used]
    return {
        **costs,
        "wall_s": wall,
        "distinct_rows": len(used),
        "rows_below_initial_size": int((used < before).sum()),
        "rows_since_start_including_concurrent": len(cache) - before,
        "heavy_rows": int((status == 1).sum()),
        "export_bytes": sum(p.stat().st_size for p in export.rglob("*") if p.is_file()),
        **{
            k: report[k]
            for k in (
                "n_queries",
                "n_cands_total",
                "n_pass1_instances",
                "max_slate_size",
                "timings_s",
                "total_wall_s",
                "peak_rss_mb",
                "peak_vram_mb",
                "amp_dtype",
            )
        },
    }


def run() -> dict:
    require(not RESULT.exists(), "cost profile already recorded")
    with Scope() as scope:
        plan = _inputs()
        train._check_hash(DESIGN, SAMPLE)
        design = json.loads(DESIGN.read_text())
        with tempfile.TemporaryDirectory(dir=ROOT, prefix=".profile-") as tmp:
            costs = _measure(Path(tmp), plan, design)
    result = dict(
        scope="Training export cost only",
        training_eligible=False,
        allow_promotion=False,
        design_sha256=SAMPLE,
        plan_sha256=PLAN,
        cells=design["cells"],
        costs=costs,
        usage=scope.report(),
    )
    train._write(RESULT, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    stages = {"prepare": prepare, "check": check, "run": run}
    p.add_argument("stage", choices=stages)
    print(json.dumps(stages[p.parse_args().stage](), indent=2, allow_nan=False))
