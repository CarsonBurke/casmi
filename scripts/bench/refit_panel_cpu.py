"""Build, rank and issue a clean W1 held-panel slice around staged model reads."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import incumbent_replay as w1
import polars as pl
from incumbent_compare import compare

IDENTITY = (*w1.KEYS, "smiles")
PHASES = ("prepare", "base-cpu", "inverse-base", "guide", "inverse-guided", "shortlist", "rank-stage2", "issue", "compare")
PARENTS = {
    "prepare": (), "base-cpu": ("prepare",), "inverse-base": ("prepare",), "guide": ("prepare", "base-cpu", "inverse-base"),
    "inverse-guided": ("guide", "prepare"), "shortlist": ("guide", "inverse-guided"), "rank-stage2": ("shortlist",),
    "issue": ("shortlist", "rank-stage2"), "compare": ("shortlist", "rank-stage2", "issue"),
}


def use_ranker(root: Path, stage: str, models: Path, name: str) -> dict:
    folder = root / stage
    manifest = folder / "manifest.json"
    record = json.loads(manifest.read_text())
    for i in range(5):
        file = f"model/fold{i}.txt"
        w1.require_file(folder / file, record["outputs"][file])
    (models / name).symlink_to(folder / "model", target_is_directory=True)
    return w1.digest(manifest)


def attach(args, out: Path) -> dict:
    parent = ("prepare", "pool.parquet") if args.phase == "inverse-base" else ("guide", "new.parquet")
    roster = args.work.joinpath(*parent)
    queries = args.work / "prepare/queries.parquet"
    plan = args.plan / "manifest.json"
    binding = json.loads(plan.read_text())
    for key, file in (("roster", roster), ("donors", queries)):
        w1.require_file(file, binding[key])
    keys = pl.scan_parquet(roster).select(IDENTITY)
    tables, parts, next_row = [], {}, 0
    checkpoint = None
    for i, part in enumerate(binding["parts"]):
        begin, end = part["start"], part["stop"]
        if begin != next_row or begin >= end:
            raise ValueError("clean inverse slices must cover a contiguous candidate stream")
        root = args.inverse_parts / f"{i:04d}"
        manifest = root / "manifest.json"
        metrics = json.loads(manifest.read_text())
        if (metrics["roster"], metrics["donors"], metrics["part"]) != (binding["roster"], binding["donors"], part):
            raise ValueError("an inverse score slice addresses another roster")
        if checkpoint is not None and checkpoint != metrics["checkpoint"]:
            raise ValueError("inverse slices used different checkpoints")
        scored = root / "inverse.parquet"
        w1.require_file(scored, metrics["outputs"][scored.name])
        frame = pl.scan_parquet(scored)
        if not frame.select(IDENTITY).collect().equals(keys.slice(begin, end - begin).collect()):
            raise ValueError("inverse scores changed physical drawing identity or order")
        tables.append(frame.drop("smiles"))
        parts[str(manifest)] = w1.digest(manifest)
        checkpoint, next_row = metrics["checkpoint"], end
    if keys.select(pl.len()).collect().item() != next_row:
        raise ValueError("clean inverse scores do not cover every candidate")
    rows = pl.concat(tables) if tables else keys.select(w1.KEYS)
    rows.sink_parquet(out / "inverse.parquet", maintain_order=True)
    return {"scored_rows": next_row, "checkpoint": checkpoint, "plan": w1.digest(plan), "slices": parts}


def run(args, out: Path) -> dict:
    if args.phase == "prepare":
        reference = args.data / "tmp/bench_20261120/incumbent" / args.arm / f"{args.start:05d}-{args.stop:05d}/prepare"
        archived = reference / "complete.json"
        if archived.is_file():
            binding = json.loads(archived.read_text())
            consuming = reference.parent / "inverse-base/complete.json"
            if binding["query_input"] != args.query_input:
                seen = json.loads(consuming.read_text())
                if (seen["query_input"] != args.query_input or seen["reference"] != args.reference_signature
                        or seen["parents"]["prepare"] != w1.digest(archived)
                        or binding["query_input"] != w1.digest(args.test / "queries.parquet")):
                    raise ValueError("the archived retrieval has no complete blinded-input binding")
            if binding["reference"] != args.reference_signature:
                raise ValueError("archived base retrieval used different observations or reference mask")
            for name in ("pool.parquet", "masses.parquet"):
                original = reference / name
                w1.require_file(original, binding["outputs"][name])
                os.link(original, out / name)
            metrics = binding["metrics"] | {"archived_retrieval": w1.digest(archived)}
        else:
            metrics = w1.prepare(args, out)
        w1.queries(args)[0].write_parquet(out / "queries.parquet")
        return metrics
    if args.phase == "base-cpu":
        return w1.base_cpu(args, out)
    if args.phase.startswith("inverse-"):
        return attach(args, out)
    if args.phase == "issue":
        q, _ = w1.queries(args)
        return w1.issue_answers(pl.read_parquet(args.work / "rank-stage2/stage2.parquet"), q, args.workers, out)
    if args.phase == "compare":
        phase = json.loads((args.work / "rank-stage2/complete.json").read_text())
        return compare(args, out, with_writer=False, with_forward=phase["metrics"]["forward"])
    with tempfile.TemporaryDirectory(dir=out) as root:
        args.w1 = Path(root)
        home = args.w1 / "data/models"
        home.mkdir(parents=True)
        stage, directory = {"guide": ("fit-base", "ranker"), "shortlist": ("fit-guided", "ranker_g"),
                            "rank-stage2": ("fit-stage2" if args.forward else "fit-no-f", "ranker_s2")}[args.phase]
        model = use_ranker(args.rankers, stage, home, directory)
        if args.phase == "guide":
            stats = w1.guide(args, out)
        elif args.phase == "shortlist":
            stats = w1.shortlist(args, out, warm_forward=False)
        else:
            stats = w1.rank_stage2(args, out, with_forward=args.forward)
        return stats | {"ranker": model, "forward": args.forward if args.phase == "rank-stage2" else False}


def main() -> None:
    from casmi import usage

    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        os.setpriority(os.PRIO_PROCESS, 0, 10)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=PHASES)
    for name in ("data", "work", "rankers", "plan", "inverse-parts"):
        p.add_argument(f"--{name}", type=Path, required=name in ("data", "work"))
    p.add_argument("--arm", required=True, choices=("enveda-series", "np-series"))
    p.add_argument("--start", required=True, type=int)
    p.add_argument("--stop", required=True, type=int)
    p.add_argument("--workers", type=int, default=2, choices=range(1, 9))
    p.add_argument("--forward", action="store_true", help="rank with the staged F and peak-readout tables")
    a = p.parse_args()
    if not 0 <= a.start < a.stop <= 2000:
        p.error("query coverage falls outside this held panel")
    if a.phase.startswith("inverse-") and (a.plan is None or a.inverse_parts is None):
        p.error("inverse attachments require a signed plan and its completed output slices")
    if a.phase in ("guide", "shortlist", "rank-stage2") and a.rankers is None:
        p.error("this phase requires the directory of signed clean rankers")
    for name, val in vars(a).items():
        if isinstance(val, Path):
            setattr(a, name, val.resolve())
    old = a.data / "tmp/bench_20261120/incumbent"
    a.reference = old.parent / "incumbent-reference-v1"
    a.hits = old / a.arm / "analog-hits"
    a.test = a.data / "bench" / a.arm / "input-v1/input"
    a.guide_isomers = a.data / "e2s/isomers"
    a.query_input = w1.bound_queries(a.test)
    if a.phase == "compare":
        manifest = json.loads((a.test.parent / "manifest.json").read_text())
        w1.require_file(a.test.parent / "answers.parquet", manifest["outputs"]["answers.parquet"])
    a.reference_signature = w1.digest(a.reference / "manifest.json")
    sources = {"query_input": a.query_input, "reference": a.reference_signature, "query_range": [a.start, a.stop]}
    parents = {}
    for name in PARENTS[a.phase]:
        complete = a.work / name / "complete.json"
        entry = json.loads(complete.read_text())
        if any(entry.get(k) != v for k, v in sources.items()):
            raise ValueError(f"{complete} belongs to another held panel slice")
        for filename, sig in entry["outputs"].items():
            w1.require_file(complete.parent / filename, sig)
        parents[complete.parent.name] = w1.digest(complete)
    if a.phase == "rank-stage2" and a.forward:
        for name, file in (("stage2", "forward.parquet"), ("readout", "forward-readout.parquet")):
            root = a.work / name
            manifest = root / "complete.json"
            entry = json.loads(manifest.read_text())
            if entry["shortlist"] != parents["shortlist"]:
                raise ValueError(f"{file} was scored on different stage-one candidates")
            w1.require_file(root / file, entry["outputs"][file])
            parents[name] = w1.digest(manifest)
    dest = a.work / a.phase
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{a.phase}-", dir=a.work) as tmp:
        stage = Path(tmp) / "output"
        stage.mkdir()
        with usage.Scope(whole=True) as scope:
            metrics = run(a, stage)
        complete = {"phase": a.phase, **sources, "parents": parents, "metrics": metrics, "scope": scope.report(),
                    "outputs": {file.name: w1.digest(file) for file in stage.iterdir() if file.is_file()}}
        (stage / "complete.json").write_text(json.dumps(complete, indent=2) + "\n")
        stage.rename(dest)


if __name__ == "__main__":
    main()
