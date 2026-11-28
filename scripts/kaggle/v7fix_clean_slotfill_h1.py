"""Compare complete H1 C2 slot-fill output with and without clean Writer K16."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

FORMAT = "casmi-v7fix-h1-clean-slotfill-v1"
PREPARED = "tmp/kaggle_v8_20261128/v7fix-append/h1-exact"
PREPARED_SHA = "3185f7896ca561f677e17f07c6f7ee77c2d43304d39315e9f390606307da2179"
BUNDLE = "kaggle/casmi-writer-c2-slotfill-safe"
BUNDLE_SHA = "4bfb76fe4b59ef240aa1a9d831e8508b0c169d0cf4287bcea14ed2aead1c6cd9"
ROWS = "tree/writer/work/rows.parquet"
ROWS_SHA = "73fb336b6a80aaf2e39349799c43c32b53a7de0aaa5f2e4f4ac084258c813639"
TRUTH = "tmp/kaggle_v8_20261128/h1/truths.parquet"
TRUTH_SHA = "a867f71ea11944f9ce392e4f987811f71d19dbec5cc259f55cb8e81d68ff8368"
ARMS = ("base", "append")


def prepare(data: Path, out: Path) -> None:
    from casmi import disk, receipt, usage
    from scripts.frag_physics.roster import Inputs
    from scripts.kaggle.v7fix_clean_append import FORMAT as PREP_FORMAT
    from scripts.kaggle.v7fix_clean_append import H1, H1_QUERIES, H1_SCANS, PANEL, PINNED, POOL
    from scripts.specworld.fit_clean_writer_incumbent import ISSUE
    from scripts.specworld.read_union_incumbent import _artifact, _read

    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    run, bundle, prepared = (data / path for path in (H1, BUNDLE, PREPARED))
    tree = run / "tree"
    spectra = tree / "data/test/spectra_store"
    with usage.Scope() as scope, TemporaryDirectory(prefix=".h1-slotfill-", dir=out.parent) as tmp:
        stage = Path(tmp) / "prepared"
        stage.mkdir()
        upstream = _read(inputs, prepared / "plan.json", PREPARED_SHA)
        if (upstream["format"] != PREP_FORMAT or Path(upstream["run"]).resolve() != run.resolve()
                or upstream["queries"] != H1_QUERIES or upstream["scans"] != H1_SCANS):
            raise ValueError("whole-pool novelty preparation is not from the signed H1 release roster")

        def bind_upstream(path: Path) -> Path:
            return inputs.bind(path, upstream["inputs"][str(path.resolve())])

        ranked = inputs.bind(run / POOL, PINNED[POOL])
        native_rows = inputs.bind(run / ROWS, ROWS_SHA)
        scans = [bind_upstream(path) for path in sorted(spectra.iterdir()) if path.is_file()]
        source_rank = bind_upstream(data / ISSUE / PANEL / "offers.parquet")
        queries = _artifact(inputs, prepared, upstream, "queries.parquet")
        novel = pl.read_parquet(_artifact(inputs, prepared, upstream, "novel.parquet"),
                                columns=["qid", "ik14", "metric_key", "smiles", "formula"])
        keys = ("qid", "metric_key", "smiles", "formula")
        ordering = pl.read_parquet(source_rank, columns=[*keys, "source_rank"]).cast({"qid": novel.schema["qid"]})
        offers = novel.join(ordering, on=keys, how="left", validate="1:1", maintain_order="left")
        if (len(offers) != upstream["new_drawings"] or offers["source_rank"].null_count()
                or offers.select("qid", "metric_key").is_duplicated().any()):
            raise ValueError("signed clean K16 order does not cover exactly the prepared novel drawings")
        offers.sort("qid", "source_rank").write_parquet(stage / "offers.parquet")
        disk.clone(queries, stage / "queries.parquet")

        release = _read(inputs, bundle / "casmi-release.json", BUNDLE_SHA)
        if (run / "input" / Path(BUNDLE).name).resolve() != bundle.resolve():
            raise ValueError("H1 used a different release Writer bundle")
        mirror = stage / "frozen"
        mirror.mkdir()
        disk.clone(bundle / "src", mirror / "src-writer")
        disk.clone(tree / "src", mirror / "src")
        for name in ("rank.py", "submit.py"):
            inputs.bind(mirror / "src/casmi" / name, PINNED[f"tree/src/casmi/{name}"])
        for name, expected in release["files"].items():
            if name.startswith("src/"):
                # Bind the clone as a relative output; the stage is renamed below.
                if receipt.file_digest(mirror / "src-writer" / name.removeprefix("src/")) != expected:
                    raise ValueError(f"frozen Writer source differs from the release file {name}")
            else:
                inputs.bind(bundle / name, expected)
        (mirror / "data").mkdir()
        for name in ("analog_reference", "corpus", "db", "models", "test"):
            (mirror / "data" / name).symlink_to(tree / "data" / name, target_is_directory=True)
        disk.clone(tree / "data/cache", mirror / "data/cache")
        for lock in (mirror / "data/cache").rglob("lock"):
            if lock.is_symlink():
                lock.unlink()
        receipt.write(stage / "plan.json", {
            "format": FORMAT, "run": str(run), "bundle": str(bundle), "ranked": str(ranked),
            "native_rows": str(native_rows), "spectra": str(spectra), "scan_files": [str(path) for path in scans],
            "n_queries": H1_QUERIES, "n_scans": H1_SCANS, "n_novel": len(offers),
            "excluded_native": upstream["excluded_native_keys"], "excluded_tail": upstream["excluded_tail_keys"],
            "source": receipt.file_digest(Path(__file__)),
            "native_source": {f"src/casmi/{name}": PINNED[f"tree/src/casmi/{name}"] for name in ("rank.py", "submit.py")},
            "inputs": {path: sha for path, sha in inputs.digests.items() if not Path(path).is_relative_to(mirror)},
            "outputs": {name: receipt.file_digest(stage / name) for name in ("queries.parquet", "offers.parquet")},
            "usage": scope.report(),
        })
        stage.rename(out)


def score(prepared: Path, workers: int) -> None:
    from casmi import receipt, usage
    from scripts.frag_physics.roster import Inputs
    from scripts.specworld.read_union_incumbent import _artifact, _read

    if not os.environ.get("MLQ_JOB_ID"):
        raise ValueError("H1 Writer scoring requires mlq and gpuscope admission")
    out = prepared / "scores"
    if out.exists():
        raise FileExistsError(out)
    inputs = Inputs()
    plan = _read(inputs, prepared / "plan.json")
    if plan["format"] != FORMAT or plan["source"] != receipt.file_digest(Path(__file__)):
        raise ValueError("prepare and score must use the same H1 slot-fill runner")
    for name in ("ranked", "native_rows"):
        inputs.bind(Path(plan[name]), plan["inputs"][plan[name]])
    for path in plan["scan_files"]:
        inputs.bind(Path(path), plan["inputs"][path])
    bundle, mirror = Path(plan["bundle"]), prepared / "frozen"
    release = _read(inputs, bundle / "casmi-release.json", BUNDLE_SHA)
    for name, expected in release["files"].items():
        path = mirror / "src-writer" / name.removeprefix("src/") if name.startswith("src/") else bundle / name
        inputs.bind(path, expected)
    for name, expected in plan["native_source"].items():
        inputs.bind(mirror / name, expected)
    queries = _artifact(inputs, prepared, plan, "queries.parquet")
    offers = _artifact(inputs, prepared, plan, "offers.parquet")
    historical_python = Path(plan["run"]) / "venv/bin/python"
    script = Path(__file__).resolve()
    slotfill = script.parents[2] / "kaggle/writer/v7fix_clean_slotfill.py"
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    for name in ("CASMI_CACHE_ROOT", "CASMI_FAULT", "CASMI_LEDGER", "CASMI_WRITER_COMPILER_ARCHIVE",
                 "CASMI_WRITER_COMPILER_OUT"):
        env.pop(name, None)
    with usage.Scope() as scope, TemporaryDirectory(prefix=".h1-slotfill-score-", dir=prepared) as tmp:
        stage = Path(tmp) / "ready"
        source = str(mirror / "src-writer")
        env.update(PYTHONPATH=source, CASMI_SRC=source)
        subprocess.run([str(historical_python), str(slotfill), "--ranked", plan["ranked"],
                        "--queries", str(queries), "--spectra", plan["spectra"], "--offers", str(offers),
                        "--offers-sha256", plan["outputs"]["offers.parquet"]["sha256"],
                        "--native-rows", plan["native_rows"], "--native-rows-sha256", ROWS_SHA,
                        "--bundle", str(bundle), "--out", str(stage), "--workers", str(workers)],
                       cwd=mirror, env=env, check=True)
        result = _read(inputs, stage / "manifest.json")
        base = result["base"]
        if (result["queries"] != plan["n_queries"] or result["clean_offers"] != plan["n_novel"]
                or min(base["read_share_of_queries"], base["written"]["decoded_queries"] / plan["n_queries"]) < .5):
            raise ValueError("the original release would have fallen back from this H1 slot-fill run")
        for arm in ARMS:
            _artifact(inputs, stage, result, f"{arm}-answers.parquet")
        source = str(mirror / "src")
        env.update(PYTHONPATH=source, CASMI_SRC=source)
        subprocess.run([str(historical_python), str(script), "_issue", "--out", str(stage),
                        "--workers", str(workers)], cwd=mirror, env=env, check=True)
        names = ["manifest.json", *(f"{arm}-issued.parquet" for arm in ARMS)]
        receipt.write(stage / "scores.json", {
            "format": FORMAT, "plan": receipt.file_digest(prepared / "plan.json"),
            "slotfill_source": receipt.file_digest(slotfill),
            "outputs": {name: receipt.file_digest(stage / name) for name in names}, "usage": scope.report(),
        })
        stage.rename(out)


def issue(out: Path, workers: int) -> None:
    from casmi import submit

    if Path(submit.__file__).resolve() != Path.cwd() / "src/casmi/submit.py":
        raise ValueError("final shortlist must use the frozen overlay answer reader")
    for arm in ARMS:
        answers = pl.read_parquet(out / f"{arm}-answers.parquet", columns=["qid", "ik14", "smiles", "score"])
        submit.top_answers(answers, "score", workers).write_parquet(out / f"{arm}-issued.parquet")


def read(data: Path, prepared: Path, workers: int) -> None:
    from casmi import receipt, usage
    from casmi.chem import metric_keys
    from scripts.frag_physics.roster import Inputs
    from scripts.iso_unified.evaluate import paired
    from scripts.specworld.read_clean_writer_formula_held import SHELVES
    from scripts.specworld.read_union_incumbent import ROOT, _artifact, _read

    out = prepared / "paired"
    if out.exists():
        raise FileExistsError(out)
    inputs = Inputs()
    scores = prepared / "scores"
    with usage.Scope() as scope, TemporaryDirectory(prefix=".h1-slotfill-read-", dir=prepared) as tmp:
        plan_path = inputs.bind(prepared / "plan.json")
        plan = _read(inputs, plan_path)
        scored = _read(inputs, scores / "scores.json")
        if scored["format"] != FORMAT or scored["plan"] != inputs.digests[str(plan_path)]:
            raise ValueError("H1 score receipt did not bind the exact slot-fill plan")
        _artifact(inputs, scores, scored, "manifest.json")
        roster = pl.read_parquet(_artifact(inputs, prepared, plan, "queries.parquet"), columns=["qid", "molecule_id"])
        truth = pl.read_parquet(inputs.bind(data / TRUTH, TRUTH_SHA))
        shelf = data / ROOT / "incumbent-plus/h1-shelf"
        signed = _read(inputs, shelf / "manifest.json", SHELVES["h1"])
        family = pl.read_parquet(_artifact(inputs, shelf, signed, "queries.parquet"), columns=["qid", "family", "truth_key"])
        owners = roster.join(truth, on="molecule_id", validate="1:1").join(
            family, on=("qid", "truth_key"), validate="1:1").sort("qid")
        if len(owners) != plan["n_queries"]:
            raise ValueError("H1 truth and family denominator differs from the signed serving roster")
        predictions = {arm: pl.read_parquet(_artifact(inputs, scores, scored, f"{arm}-issued.parquet")).sort("qid")
                       for arm in ARMS}
        for arm, frame in predictions.items():
            if not frame["qid"].equals(owners["qid"]) or frame["smiles"].null_count():
                raise ValueError(f"{arm} did not issue the complete original H1 roster")
        smiles = sorted({s for frame in predictions.values() for guesses in frame["smiles"] for s in guesses})
        keys = {s: key.decode("ascii") for s, key in zip(smiles, metric_keys(smiles, workers), strict=True)}
        for arm, frame in predictions.items():
            rr = []
            for truth_key, guesses in zip(owners["truth_key"], frame["smiles"], strict=True):
                distinct = list(dict.fromkeys(keys[s] for s in guesses[:25] if keys[s]))
                rr.append(1 / (distinct.index(truth_key) + 1) if truth_key in distinct else 0.)
            owners = owners.with_columns(pl.Series(f"{arm}_rr", rr))
        old, new = (owners[f"{arm}_rr"].to_numpy() for arm in ARMS)
        comparison = paired(new - old, owners["family"].to_numpy(), draws=5000)
        stage = Path(tmp) / "paired"
        stage.mkdir()
        owners.write_parquet(stage / "paired-rr.parquet")
        report = {
            "format": FORMAT, "scope": "H1 complete frozen v7-fix C2 slot-fill, with or without novel clean Writer K16",
            "queries": len(owners), "base": float(old.mean()), "append": float(new.mean()), **comparison,
            "noninferior": bool(comparison["ci95"][0] >= -.01),
            "inputs": inputs.digests, "outputs": {"paired-rr.parquet": receipt.file_digest(stage / "paired-rr.parquet")},
            "usage": scope.report(),
        }
        receipt.write(stage / "manifest.json", report)
        stage.rename(out)
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "score", "read", "_issue"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= min(8, len(os.sched_getaffinity(0))):
        parser.error("--workers must fit the admitted CPU affinity and native cap")
    if args.phase == "_issue":
        issue(args.out, args.workers)
        return
    from casmi.specworld.data import check_unsealed

    out = check_unsealed(args.out)
    if args.phase == "score":
        score(out, args.workers)
    elif args.phase == "prepare":
        prepare(check_unsealed(args.data), out)
    else:
        read(check_unsealed(args.data), out, args.workers)


if __name__ == "__main__":
    main()
