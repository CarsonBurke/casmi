"""S2-ft in one job: the arms in sequence, each read downstream as soon as it finishes, with the registered autocull.

Per arm: train (`casmi.inverse.train`, a subprocess, so each arm starts clean), `arm_check.py`, then score its
step-1,000 weights with the job's one scorer (`arm_read.Scorer`: scope rows, queries and compiled callables loaded
once) and read every finished arm (`arm_read.read`, CPU seconds). The read weights are the EMA at step 1,000 when the
recipe has one (the raw weights are scored beside it on np113), else the raw weights. f844f216 is scored first,
and its np113 scores must reproduce bench's own read of it (BENCH_NP113) to within PARITY. After each read,
`arm_read.cull` says which arms are left. A file OUT/STOP stops the job before the next arm. A finished, checked,
scored arm is skipped on a rerun.
Output: OUT/{f844,ARM,ARM-raw}.parquet (+ .json), OUT/read.json after each arm, OUT/log.jsonl.
usage: run_arms.py CONFIG_DIR STEPS OUT [ARM ...]   (default order: control, f0-f4, r1-f0..r1-f4)"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
import arm_read  # noqa: E402

F844 = Path("/home/marvin/Documents/repositories/casmi/runs/inverse/guarded-w1-whole-source-v2/best.pt")
MATCH = Path("/home/marvin/Documents/repositories/casmi/data/tmp/bench_20261120/refit/whole-source-v2/matched-inverse")
ORDER = ["control", *(f"f{k}" for k in range(5)), *(f"r1-f{k}" for k in range(5))]
# ours against bench's read of f844f216 (bf16 scoring, other batch composition): np113 mean RR, and queries whose RR
# changes (one query from RR 1 to .5 moves the mean .0044, so the mean alone could hide offsetting changes)
PARITY, PARITY_QUERIES = 0.005, 10


def log(out: Path, **event) -> None:
    event = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), **event}
    print(json.dumps(event, default=str), flush=True)
    with (out / "log.jsonl").open("a") as f:
        f.write(json.dumps(event, default=str) + "\n")


def parity(out: Path) -> dict:
    """f844f216's np113 RR under our scorer against bench's read of the same rows (catalogue and truths, own)."""
    lab = arm_read.labels()
    ours = arm_read.per_query(lab, pl.read_parquet(out / "f844.parquet")).filter(pl.col("scope") == "np113")
    roster = pl.read_parquet(MATCH / "np-roster.parquet", columns=["qid", "ik14", "smiles", "cat", "is_true"])
    bench = pl.read_parquet(MATCH / "np/score-0000/inverse.parquet", columns=["qid", "ik14", "smiles", "joint_mean"])
    assert bench.select("qid", "ik14", "smiles").equals(roster.select("qid", "ik14", "smiles"))
    keep = (roster["cat"] | roster["is_true"]).to_numpy()
    rows = lab.filter(pl.col("scope") == "np113")
    b = bench.filter(pl.Series(keep)).sort("qid", maintain_order=True)
    assert b.height == rows.height and (b["qid"] == rows["qid"]).all() and (b["ik14"] == rows["ik14"]).all()
    theirs = arm_read.per_query(rows, b.select("qid", "ik14", pl.col("joint_mean").alias("joint_mean_own")))
    j = ours.join(theirs.select("qid", pl.col("joint_mean_own").alias("bench")), on="qid", validate="1:1")
    ours_s = pl.read_parquet(out / "f844.parquet")["joint_mean_own"][: rows.height].to_numpy()
    return {"ours": round(float(j["joint_mean_own"].mean()), 4), "bench": round(float(j["bench"].mean()), 4),
            "queries_differing": int((j["joint_mean_own"] - j["bench"]).abs().gt(1e-9).sum()),
            "score_max_abs_diff": round(float(np.abs(ours_s - b["joint_mean"].to_numpy()).max()), 4)}


def config(configs: Path, arm: str) -> dict:
    return json.loads((configs / f"{arm}.json").read_text())


def digest(configs: Path, arm: str) -> str:
    return arm_read.sha256(configs / f"{arm}.json")


def train(configs: Path, arm: str, steps: int, out: Path) -> Path:
    cfg = config(configs, arm)
    run = Path(cfg["run_dir"])
    ok = run / "ARM_CHECK_OK"
    if ok.exists():
        # a checked run of exactly this config; a run dir left by another config stops the job
        assert ok.read_text().strip() == digest(configs, arm), f"{run} holds a run of another config"
        log(out, arm=arm, event="trained earlier, checked")
        return run
    assert not (run / "last.pt").exists(), f"{run} holds an unchecked run: resume or clear it by hand"
    t0 = time.time()
    log(out, arm=arm, event="train")
    # S2FT_VRAM_CAP_GIB caps the trainer's CUDA allocator (it frees its cache and retries before failing), so the
    # job can be admitted at what it allocates rather than at what an uncapped cache grows to
    cap = os.environ.get("S2FT_VRAM_CAP_GIB")
    launch = ["-m", "casmi.inverse.train"] if cap is None else ["-c", (
        "import runpy, sys, torch; "
        f"torch.cuda.set_per_process_memory_fraction({float(cap)} * 2**30 / torch.cuda.get_device_properties(0).total_memory); "
        "sys.argv = ['casmi.inverse.train', *sys.argv[1:]]; runpy.run_module('casmi.inverse.train', run_name='__main__')")]
    subprocess.run([sys.executable, *launch, "--config", str(configs / f"{arm}.json")], check=True)
    subprocess.run([sys.executable, str(here / "arm_check.py"), str(run), str(configs / f"{arm}.json"), str(steps)],
                   check=True)
    ema_check(run, cfg, steps)
    ok.write_text(digest(configs, arm) + "\n")
    log(out, arm=arm, event="trained", seconds=round(time.time() - t0))
    return run


def ema_check(run: Path, cfg: dict, steps: int) -> None:
    """An EMA recipe's best.pt, when it is the step-STEPS EMA, must equal last.pt's EMA: an independent check that
    the read applies the trainer's EMA as the trainer does."""
    import torch

    from casmi.inverse.model import InverseConfig, InverseModel

    if not cfg["ema_epochs"]:
        return
    best = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    if best.get("weights") != "ema" or best.get("step") != steps:
        return
    last = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    names = [n for n, _ in InverseModel(InverseConfig(**last["config"]["model"])).named_parameters()]
    avg = last["ema"]["avg"]
    assert len(names) == len(avg)
    bad = [n for n, a in zip(names, avg, strict=True) if not torch.equal(best["model"][n], a.to(best["model"][n].dtype))]
    assert not bad, f"{run}: best.pt (EMA at {steps}) differs from last.pt's EMA in {bad[:5]}"


def summary(report: dict, arm: str) -> dict:
    key = ":".join(arm_read.PRIMARY)
    pick = lambda d: {k: (v["mean"], v.get("ci90")) for k, v in d.items()  # noqa: E731
                      if k in (key, "np113:joint_mean_qtof", "np250:joint_mean_own", "e180:joint_mean_own",
                               "pubc2:joint_mean_own") and v.get("n")}
    s = {"vs_f844": pick(report["vs_f844"].get(arm, {})), "vs_control": pick(report["vs_control"].get(arm, {}))}
    if arm in report["in_sample_vs_control"]:
        s["in_sample_vs_control"] = pick(report["in_sample_vs_control"][arm])
    s["stitched"] = {k: {b: pick(v[b]) for b in ("vs_control", "vs_f844") if b in v} if "arms" in v and k != "r8_minus_r1"
                     else v for k, v in report["stitched"].items()}
    return s


if __name__ == "__main__":
    configs, steps, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    order = sys.argv[4:] or ORDER
    out.mkdir(parents=True, exist_ok=True)
    (out / "order.json").write_text(json.dumps(order))
    # the trainer of the tree this script is in (release, release_per_batch), whatever casmi the venv installs;
    # the train and arm_check subprocesses inherit it
    os.environ.setdefault("CASMI_SRC", str((here / "../../../src").resolve()))
    import casmi
    from casmi.inverse.train import InverseTrainConfig

    assert casmi.__file__.startswith(os.environ["CASMI_SRC"]), casmi.__file__
    assert hasattr(InverseTrainConfig(), "release") and hasattr(InverseTrainConfig(), "release_per_batch")
    log(out, event="start", casmi=casmi.__file__, order=order, vram_cap_gib=os.environ.get("S2FT_VRAM_CAP_GIB"))
    scorer = arm_read.Scorer()
    log(out, arm="f844", event="scored", **scorer.score(F844, False, out / "f844.parquet"))
    p = parity(out)
    log(out, event="parity", **p)
    assert abs(p["ours"] - p["bench"]) <= PARITY and p["queries_differing"] <= PARITY_QUERIES, \
        f"our np113 read of f844f216 is not bench's: {p}"
    left, done = list(order), []
    while left:
        arm = left[0]
        if (out / "STOP").exists():
            log(out, event="stopped by OUT/STOP", left=left)
            break
        run = train(configs, arm, steps, out)
        ema = config(configs, arm)["ema_epochs"] > 0
        log(out, arm=arm, event="scored", **scorer.score(run / "last.pt", ema, out / f"{arm}.parquet"))
        if ema:
            log(out, arm=f"{arm}-raw", event="scored",
                **scorer.score(run / "last.pt", False, out / f"{arm}-raw.parquet", scopes=("np113",)))
        done.append(arm)
        t0 = time.time()
        report = arm_read.read(out, order)
        (out / "read.tmp").write_text(json.dumps(report, indent=1))
        (out / "read.tmp").replace(out / "read.json")
        log(out, arm=arm, event="read", seconds=round(time.time() - t0, 1), **summary(report, arm))
        left, why = arm_read.cull(report, order, done)
        if why:
            log(out, event="autocull", why=why, left=left)
    log(out, event="done", done=done)
