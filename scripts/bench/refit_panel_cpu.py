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
from incumbent_projection import development_ids

IDENTITY = (*w1.KEYS, "smiles")
WHOLE_SOURCE_MANIFEST = "series-guard/wfsr-tuebingen-v2/manifest.json"
PHASES = ("prepare", "base-cpu", "inverse-base", "guide", "inverse-guided", "shortlist", "rank-stage2", "issue", "compare")
PARENTS = {
    "prepare": (), "base-cpu": ("prepare",), "inverse-base": ("prepare",), "guide": ("prepare", "base-cpu", "inverse-base"),
    "inverse-guided": ("guide", "prepare"), "shortlist": ("guide", "inverse-guided"), "rank-stage2": ("shortlist",),
    "issue": ("shortlist", "rank-stage2"), "compare": ("shortlist", "rank-stage2", "issue"),
}


def ranker_receipt(root: Path, stage: str) -> tuple[Path, dict]:
    folder = root / stage
    manifest = folder / "manifest.json"
    record = json.loads(manifest.read_text())
    freezing = root / "freeze/manifest.json"
    frozen = json.loads(freezing.read_text())
    w1.require_file(root / "freeze/fold-map.parquet", frozen["outputs"]["fold-map.parquet"])
    if (record["donors"] != w1.digest(freezing) or record["folds"] != frozen["outputs"]["fold-map.parquet"]
            or record["recipe"]["phase"] != stage):
        raise ValueError(f"{manifest} does not bind the clean donor set, folds and fit phase")
    for role, filename in (("base_scores", "base-scores"), ("new_scores", "guided-scores"),
                           ("forward_scores", "forward-scores")):
        if role in record["inputs"]:
            w1.require_file(root / filename / "manifest.json", record["inputs"][role])
    return manifest, record


def use_ranker(root: Path, stage: str, models: Path, name: str) -> dict:
    manifest, record = ranker_receipt(root, stage)
    target = models / name
    target.mkdir()
    for i in range(5):
        file = f"model/fold{i}.txt"
        original = manifest.parent / file
        w1.require_file(original, record["outputs"][file])
        (target / original.name).symlink_to(original)
    return w1.digest(manifest)


def inverse_origin(rankers: Path) -> dict:
    ranker_receipt(rankers, "fit-base")
    base = json.loads((rankers / "base-scores/manifest.json").read_text())
    return base["provenance"]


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
    origin = inverse_origin(args.rankers)
    for i, part in enumerate(binding["parts"]):
        begin, end = part["start"], part["stop"]
        if begin != next_row or begin >= end:
            raise ValueError("clean inverse slices must cover a contiguous candidate stream")
        root = args.inverse_parts / f"{i:04d}"
        manifest = root / "manifest.json"
        metrics = json.loads(manifest.read_text())
        if (metrics["roster"], metrics["donors"], metrics["part"]) != (binding["roster"], binding["donors"], part):
            raise ValueError("an inverse score slice addresses another roster")
        if any(origin.get(k) != metrics.get(k) for k in ("checkpoint", "scorer", "runtime")):
            raise ValueError("the held inverse slice used different weights or code from the ranker fit")
        scored = root / "inverse.parquet"
        w1.require_file(scored, metrics["outputs"][scored.name])
        frame = pl.scan_parquet(scored)
        if not frame.select(IDENTITY).collect().equals(keys.slice(begin, end - begin).collect()):
            raise ValueError("inverse scores changed physical drawing identity or order")
        tables.append(frame.drop("smiles"))
        parts[str(manifest)] = w1.digest(manifest)
        next_row = end
    if keys.select(pl.len()).collect().item() != next_row:
        raise ValueError("clean inverse scores do not cover every candidate")
    rows = pl.concat(tables) if tables else keys.select(w1.KEYS)
    rows.sink_parquet(out / "inverse.parquet", maintain_order=True)
    return {"scored_rows": next_row, "checkpoint": origin["checkpoint"], "scorer": origin["scorer"],
            "runtime": origin.get("runtime"),
            "plan": w1.digest(plan), "slices": parts}


def forward_inputs(args, shortlist: dict) -> dict:
    _, fit = ranker_receipt(args.rankers, "fit-stage2")
    scores = args.rankers / "forward-scores/manifest.json"
    w1.require_file(scores, fit["inputs"]["forward_scores"])
    origin = json.loads(scores.read_text())
    required = (("stage2", "forward.parquet", {"checkpoint": origin["provenance"]["checkpoint"]}),
                ("readout", "forward-readout.parquet", {"model": origin["outputs"]["readout-model.pt"],
                                                       "forward": w1.digest(args.work / "stage2/complete.json")}))
    row_key = pl.read_parquet(args.work / "shortlist/shortlist.parquet", columns=list(w1.KEYS))
    signed = {}
    for name, filename, dependencies in required:
        root = args.work / name
        manifest = root / "complete.json"
        entry = json.loads(manifest.read_text())
        if entry["shortlist"] != shortlist or any(entry.get(k) != value for k, value in dependencies.items()):
            raise ValueError(f"{filename} did not use the exact shortlist and trained forward stack")
        w1.require_file(root / filename, entry["outputs"][filename])
        if not pl.read_parquet(root / filename, columns=list(w1.KEYS)).equals(row_key):
            raise ValueError(f"{filename} did not represent every physical shortlist row in order")
        signed[name] = w1.digest(manifest)
    return signed


def parent_chain(work: Path, entry: dict, checked: set[str]) -> None:
    for phase, signal in entry.get("parents", {}).items():
        path = work / phase / "complete.json"
        w1.require_file(path, signal)
        if phase not in checked:
            checked.add(phase)
            parent_chain(work, json.loads(path.read_text()), checked)


def serving_runtime(root: Path) -> dict:
    import casmi

    source = root / "src"
    if Path(casmi.__file__).resolve().parent != (source / "casmi").resolve():
        raise ValueError("run the clean CPU stages in the bound W1 serving runtime")
    manifest = root / "mount.json"
    signed = json.loads(manifest.read_text())["runtime_source"]
    for module in ("submit", "rank", "analogs", "queries", "eval/library", "generate/guided"):
        path = f"casmi/{module}.py"
        w1.require_file(source / path, signed[path])
    return w1.digest(manifest)


def run(args, out: Path) -> dict:
    if args.phase == "prepare":
        reference = args.data / "tmp/bench_20261120/incumbent" / args.arm / f"{args.start:05d}-{args.stop:05d}/prepare"
        archived = reference / "complete.json"
        binding = json.loads(archived.read_text()) if archived.is_file() else None
        if args.query_ids is None and binding is not None and binding["reference"] == args.reference_signature:
            if binding["phase"] != "prepare" or binding["query_range"] != [args.start, args.stop]:
                raise ValueError("archived base retrieval covers a different serving query slice")
            archived_runtime = binding.get("runtime", {}).get("w1")
            if archived_runtime is not None and archived_runtime != args.runtime:
                raise ValueError("archived base retrieval used a different W1 runtime")
            consuming = reference.parent / "inverse-base/complete.json"
            if binding["query_input"] != args.query_input or archived_runtime is None:
                seen = json.loads(consuming.read_text())
                if (seen["query_input"] != args.query_input or seen["reference"] != args.reference_signature
                        or seen["runtime"]["w1"] != args.runtime
                        or seen["parents"]["prepare"] != w1.digest(archived)
                        or binding["query_input"] not in (args.query_input, w1.digest(args.test / "queries.parquet"))):
                    raise ValueError("the archived retrieval has no complete blinded-input binding")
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
        return w1.base_cpu(args, out) | {"analogue_hits": w1.digest(args.hits / "manifest.json")}
    if args.phase.startswith("inverse-"):
        return attach(args, out)
    if args.phase == "issue":
        q, _ = w1.queries(args)
        return w1.issue_answers(pl.read_parquet(args.work / "rank-stage2/stage2.parquet"), q, args.workers, out)
    if args.phase == "compare":
        phase = json.loads((args.work / "rank-stage2/complete.json").read_text())
        return compare(args, out, with_writer=False, with_forward=phase["metrics"]["forward"], standalone=True)
    with tempfile.TemporaryDirectory(dir=out) as root:
        args.w1 = Path(root)
        home = args.w1 / "data/models"
        home.mkdir(parents=True)
        stage, directory = {"guide": ("fit-base", "ranker"), "shortlist": ("fit-guided", "ranker_g"),
                            "rank-stage2": ("fit-stage2" if args.forward else "fit-no-f", "ranker_s2")}[args.phase]
        model = use_ranker(args.rankers, stage, home, directory)
        if args.phase == "guide":
            stats = w1.guide(args, out)
            stats["analogue_hits"] = w1.digest(args.hits / "manifest.json")
            stats["guide_index"] = w1.digest(args.guide_isomers / "meta.json")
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
    for name in ("data", "work", "rankers", "plan", "inverse-parts", "reference", "hits"):
        p.add_argument(f"--{name}", type=Path, required=name in ("data", "work"))
    p.add_argument("--arm", required=True, choices=("enveda-series", "np-series"))
    p.add_argument("--start", required=True, type=int)
    p.add_argument("--stop", required=True, type=int)
    p.add_argument("--workers", type=int, default=2, choices=range(1, 9))
    p.add_argument("--forward", action="store_true", help="rank with the staged F and peak-readout tables")
    p.add_argument("--development", action="store_true", help="read only signed development bags within the native range")
    a = p.parse_args()
    if not 0 <= a.start < a.stop <= 2000:
        p.error("query coverage falls outside this held panel")
    if a.phase.startswith("inverse-") and (a.plan is None or a.inverse_parts is None):
        p.error("inverse attachments require a signed plan and its completed output slices")
    if a.phase in ("inverse-base", "inverse-guided", "guide", "shortlist", "rank-stage2") and a.rankers is None:
        p.error("this phase requires the directory of signed clean rankers")
    for name, val in vars(a).items():
        if isinstance(val, Path):
            setattr(a, name, val.resolve())
    old = a.data / "tmp/bench_20261120/incumbent"
    a.runtime = serving_runtime(old / "runtime-w1")
    clean = old.parent / "refit/whole-source-v2"
    a.reference = a.reference or clean / "serving-reference"
    a.hits = a.hits or clean / a.arm / "analog-hits"
    a.test = a.data / "bench" / a.arm / "input-v1/input"
    a.guide_isomers = a.data / "e2s/isomers"
    a.query_input = w1.bound_queries(a.test)
    if a.phase == "compare":
        manifest = json.loads((a.test.parent / "manifest.json").read_text())
        w1.require_file(a.test.parent / "answers.parquet", manifest["outputs"]["answers.parquet"])
    a.reference_signature = w1.digest(a.reference / "manifest.json")
    binding = json.loads((a.reference / "manifest.json").read_text())
    protected = binding.get("whole_source", {})
    if WHOLE_SOURCE_MANIFEST not in protected:
        raise ValueError("the serving reference must bind the active whole-source guard")
    for name, sig in protected.items():
        w1.require_file(a.data / "bench" / name, sig)
    if a.rankers is not None:
        frozen = json.loads((a.rankers / "freeze/manifest.json").read_text())
        if frozen.get("whole_source") != protected or frozen["inputs"]["embargo"] != binding.get("zenodo"):
            raise ValueError("the serving references and donor fits use different held-source guards")
    sources = {"query_input": a.query_input, "reference": a.reference_signature, "query_range": [a.start, a.stop],
               "runtime": a.runtime}
    a.query_ids = None
    a.development_binding = None
    if a.development:
        a.query_ids, sources["development"] = development_ids(a.data, a.arm, a.test)
        a.development_binding = sources["development"]
    parents, checked = {}, set()
    for name in PARENTS[a.phase]:
        complete = a.work / name / "complete.json"
        entry = json.loads(complete.read_text())
        if any(entry.get(k) != v for k, v in sources.items()):
            raise ValueError(f"{complete} belongs to another held panel slice")
        parent_chain(a.work, entry, checked)
        for filename, sig in entry["outputs"].items():
            w1.require_file(complete.parent / filename, sig)
        parents[complete.parent.name] = w1.digest(complete)
        if name == "base-cpu" and entry["metrics"]["analogue_hits"] != w1.digest(a.hits / "manifest.json"):
            raise ValueError("the analogue hit table changed between base and guided ranking")
        rank_source = {"guide": "fit-base", "shortlist": "fit-guided"}.get(name)
        if rank_source and a.rankers is not None:
            model, _ = ranker_receipt(a.rankers, rank_source)
            if entry["metrics"]["ranker"] != w1.digest(model):
                raise ValueError("the held slice stages use different clean ranker fits")
    if a.phase == "rank-stage2" and a.forward:
        parents.update(forward_inputs(a, parents["shortlist"]))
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
