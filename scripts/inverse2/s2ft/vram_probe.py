"""S2-ft's VRAM probe: an arm's config for a few steps under torch.compile's activation-memory budget
(`torch._functorch.config.activation_memory_budget`: AOT autograd's partitioner recomputes activations in the
backward instead of saving them, until the saved set fits the budget's fraction of what it would save). That changes
no op of the model or its loss, only what the backward recomputes. Per budget, in its own process (a fresh compile):
the peak reserved and allocated VRAM, the wall time, and the validation after the steps, so budgets that should
agree can be checked to agree.
usage: vram_probe.py CONFIG STEPS STEPS_PER_EPOCH CAP_GIB OUT_DIR BUDGET ...   (one subprocess per budget)"""
import json
import subprocess
import sys
import time
from pathlib import Path

CHILD = """
import atexit, json, runpy, sys, time, torch, torch._functorch.config as fc
budget, cap, report = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
fc.activation_memory_budget = budget
torch.cuda.set_per_process_memory_fraction(cap * 2**30 / torch.cuda.get_device_properties(0).total_memory)
t0 = time.time()
def done():
    json.dump({"budget": budget, "seconds": round(time.time() - t0, 1),
               "max_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
               "max_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}, open(report, "w"))
atexit.register(done)
sys.argv = ["casmi.inverse.train", "--config", sys.argv[4]]
runpy.run_module("casmi.inverse.train", run_name="__main__")
"""

if __name__ == "__main__":
    config, steps, per_epoch, cap, out = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], Path(sys.argv[5])
    budgets = sys.argv[6:]
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for b in budgets:
        run = out / f"budget-{b}"
        assert not run.exists(), f"{run} exists"
        cfg = json.loads(config.read_text())
        epochs = round(steps / per_epoch, 6)
        cfg |= {"run_dir": str(run), "epochs": epochs, "eval_every_epochs": epochs, "checkpoint_minutes": 1e6}
        run.mkdir(parents=True)
        (run / "probe-config.json").write_text(json.dumps(cfg, indent=1))
        t0 = time.time()
        p = subprocess.run([sys.executable, "-c", CHILD, b, cap, str(run / "probe.json"), str(run / "probe-config.json")])
        r = json.loads((run / "probe.json").read_text()) if (run / "probe.json").exists() else {"budget": float(b)}
        r |= {"exit": p.returncode, "wall": round(time.time() - t0, 1)}
        m = run / "metrics.jsonl"
        if m.exists():
            last = [json.loads(line) for line in m.read_text().splitlines() if line.strip()][-1]
            r["final"] = {k: v for k, v in last.items() if k in ("step", "val_mix_mrr", "val_sum_mrr", "val_isomer_mrr",
                                                                 "val_cross_mrr", "train_loss", "loss")}
        print(json.dumps(r), flush=True)
        results.append(r)
    (out / "probe.json").write_text(json.dumps(results, indent=1))
