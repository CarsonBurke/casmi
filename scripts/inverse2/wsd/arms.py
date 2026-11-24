"""The WSD loss-curve parity test (docs/experiments/2026-11-23_inverse2_wsd-loss-curve-parity-pre-registration.md):
scoring and reads of its two arms through proxy's implementation, one for the line.

proxy.py is on branch inverse-proxy (not on main); this reads a copy pinned at 0dad6b7b
(data/tmp/inverse2_20261121/wsd/proxy_0dad6b7b.py), with this tree's s2ft/arm_read.py and s1b/gate1.py, which are
the same bytes at that commit. Its scores land where proxy's own do (data/tmp/inverse2_20261121/proxy/), so
`proxy.py read` reads them unchanged.

GPU: `score NAME CKPT RUN_DIR`: np113 (arm_read.Scorer over s1read's scopes) and np500's db pool plus truths, right
    and permuted (proxy.score, e517 off); OUT/NAME.cost.json records the checkpoint and the run dir, so `read` pairs
    the arms' per-spectrum validation ranks (run/val_ranks/ema-step{total}.npz) too.
CPU: `read OUT_JSON A:B`: proxy.read (np500 fusion = gate 1's primary_fusion, np500 and np113 guards, paired
    validation), A minus B.
CPU: `curves OUT_DIR NAME=RUN ...`: the arms' training loss, cross loss and lr scale (TensorBoard, 100-step means)
    and their per-epoch validation means (metrics.jsonl), as a JSON table and one overlaid figure. matplotlib is not
    in the venv: `UV_PYTHON=<the venv's python> uv run --offline --no-project --with matplotlib python arms.py ...`."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path("/home/marvin/Documents/repositories/casmi")
PROXY = ROOT / "data/tmp/inverse2_20261121/wsd/proxy_0dad6b7b.py"
PROXY_SHA256 = "d451b5e6ec0c444c5dde55f7aa720bc969c3c616e6c26eabf9a77127c95f64d7"
VAL_KEYS = ("val_mix_mrr", "val_sum_mrr", "val_cross_mrr", "val_isomer_mrr", "val_cross_ce", "val_isomer_ce",
            "val_mixed_sum_mrr", "val_hard_isomer_mrr")


def proxy():
    import hashlib

    assert hashlib.sha256(PROXY.read_bytes()).hexdigest() == PROXY_SHA256, f"{PROXY} is not proxy.py at 0dad6b7b"
    sys.path[:0] = [str(HERE.parent / "s2ft"), str(HERE.parent / "s1b")]
    spec = importlib.util.spec_from_file_location("proxy", PROXY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score(name: str, ckpt: Path, run_dir: Path) -> None:
    import time

    p = proxy()
    assert ckpt.exists() and (run_dir / "run_state.json").exists(), (ckpt, run_dir)
    assert json.loads((run_dir / "run_state.json").read_text())["status"] == "completed"
    sampler = p.GpuSampler()
    t0 = time.time()
    report = {"name": name, "checkpoint": str(ckpt), "run_dir": str(run_dir)}
    report |= p.score(name, ckpt, sampler, e517=False, np113=True)
    report["gpu"] = {ph: sampler.summary(ph) for ph in ("score_np113", "score_np500")}
    report["wall_s"] = round(time.time() - t0, 1)
    sampler.stop.set()
    (p.OUT / f"{name}.cost.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)
    os._exit(0)  # the scorer's worker processes and compiled graphs: nothing left to flush


def scalars(run: Path, tags: tuple[str, ...]) -> dict[str, list[tuple[int, float]]]:
    """Each tag's (step, value) over all the run's event files; a resumed run's later value wins at a step."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    out = {t: {} for t in tags}
    for f in sorted((run / "tb").glob("events.*"), key=lambda f: f.stat().st_mtime):
        acc = EventAccumulator(str(f), size_guidance={"scalars": 0})
        acc.Reload()
        for t in tags:
            if t in acc.Tags()["scalars"]:
                out[t] |= {e.step: e.value for e in acc.Scalars(t)}
    return {t: sorted(v.items()) for t, v in out.items()}


def curves(out: Path, arms: dict[str, Path]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tags = ("train/loss", "train/cross_loss", "train/lr_scale")
    table = {}
    for name, run in arms.items():
        evals = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines() if x.strip()]
        table[name] = {"train": scalars(run, tags),
                       "eval": [{"step": e["step"]} | {f"{w}{k}": round(e["metrics"][f"{w}{k}"], 4)
                                                       for w in ("", "ema_") for k in VAL_KEYS
                                                       if f"{w}{k}" in e["metrics"]} for e in evals]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "curves.json").write_text(json.dumps(table, indent=1))
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    panels = [("train/loss", "training loss (100-step mean)"), ("train/cross_loss", "training cross loss"),
              ("train/lr_scale", "lr scale")]
    colors = {"cos": "#3b6fb6", "wsd": "#d0713a"}
    for ax, (tag, title) in zip(axes[0], panels, strict=True):
        for name, t in table.items():
            s, v = zip(*t["train"][tag], strict=True)
            ax.plot(s, v, label=name, color=colors.get(name))
        ax.set_title(title)
        ax.set_xlabel("step")
        if tag != "train/lr_scale":
            ax.set_yscale("log")
    for ax, key in zip(axes[1], ("val_mix_mrr", "val_sum_mrr", "val_cross_ce"), strict=True):
        for name, t in table.items():
            for w, style in (("ema_", "-"), ("", ":")):
                pts = [(e["step"], e[f"{w}{key}"]) for e in t["eval"] if f"{w}{key}" in e]
                if pts:
                    s, v = zip(*pts, strict=True)
                    ax.plot(s, v, style, marker="o", ms=3, color=colors.get(name),
                            label=f"{name} {'EMA' if w else 'raw'}")
        ax.set_title(f"validation {key} (per epoch)")
        ax.set_xlabel("step")
    for ax in axes.flat:
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=.3)
    fig.savefig(out / "curves.png", dpi=110)
    for name, t in table.items():
        print(name, json.dumps(t["eval"][-1]))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "score":
        score(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
    elif cmd == "read":
        proxy().read(Path(sys.argv[2]), sys.argv[3:])
    elif cmd == "curves":
        curves(Path(sys.argv[2]), {k: Path(v) for k, v in (a.split("=", 1) for a in sys.argv[3:])})
    else:
        raise SystemExit(__doc__)
