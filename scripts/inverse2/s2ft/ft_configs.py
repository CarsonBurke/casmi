"""S2-ft configs: the control and five fold arms (npchem's folds), each f844f216's contrastive recipe continued
from its weights for 1,000 steps at 4x its final rates (npchem's npft recipe), fixed steps, one evaluation at the
end, no EMA. Fold arm fk releases npchem's arms/f<k>/unhold.parquet (the other four folds' 200) at 8 per batch,
arm r1-fk the same unboosted (release_per_batch 0: in the epoch's ordinary order). Every arm takes exactly STEPS
steps: its epochs are STEPS over its batches per epoch, from the arm's training structure count (the leak check's
`train_structures`, LEAK_JSON). Without LEAK_JSON the count is f844f216's (6,727 steps over 7 epochs of 256), for
the leak check to read the configs; with it, only `epochs` and `eval_every_epochs` change, and every other field
must equal what the leak check recorded.
RECIPE (2026-11-22, the recipe fix): "x4" (the first submission: 4x the final rates, no EMA, run dirs
inverse2-s2ft-ARM), or "ema-x1" / "ema-x4" (EMA at f844f216's ema_epochs .5, 1x or 4x its final rates, run dirs
inverse2-s2ft-RECIPE-ARM, so no run of another recipe is ever resumed or read).
usage: ft_configs.py OUT_DIR MANIFEST [LEAK_JSON] [--recipe RECIPE]"""
import json
import sys
from pathlib import Path

import polars as pl

R = Path("/home/marvin/Documents/repositories/casmi")
args = sys.argv[1:]
recipe = "x4"
if "--recipe" in args:
    i = args.index("--recipe")
    recipe = args[i + 1]
    del args[i:i + 2]
RECIPES = {"x4": (4, 0.0), "ema-x1": (1, 0.5), "ema-x4": (4, 0.5)}  # rate multiple of the final rates, ema_epochs
rate, ema_epochs = RECIPES[recipe]
out, manifest = Path(args[0]), Path(args[1])
leak = json.loads(Path(args[2]).read_text()) if len(args) > 2 else None
APPROX = round(6727 / 7 * 256)
STEP_FIELDS = ("epochs", "eval_every_epochs")
STEPS = 1000
base = json.loads((R / "data/tmp/inverse2_20261121/item2/item2-f844.json").read_text())
f844 = json.loads((R / "runs/inverse/guarded-w1-whole-source-v2/config.json").read_text())
folds = pl.read_parquet(R / "data/e2s/npft/v1/folds.parquet")
for arm in ("control", *(f"f{k}" for k in range(5)), *(f"r1-f{k}" for k in range(5))):
    fold = arm.removeprefix("r1-")
    cfg = dict(base)
    for k in ("list_size", "list_groups", "list_hard", "list_generated", "list_cross_weight", "list_inv_weight",
              "refresh_steps", "refresh_keep", "refresh_spectra"):
        cfg.pop(k, None)
    per_batch = 8 if arm.startswith("f") else 0
    if arm != "control":
        release = pl.read_parquet(R / f"data/e2s/npft/v1/arms/{fold}/unhold.parquet", columns=["mol_id"])
        held = set(folds.filter(pl.col("fold") == int(fold[1]))["mol_id"].to_list())
        assert release.height == 200 and not held & set(release["mol_id"].to_list())
        cfg["release"] = str(R / f"data/e2s/npft/v1/arms/{fold}/unhold.parquet")
    # ContrastiveBatches: len = (structures - boosted) // (batch - per_batch); boosted are all 200 when per_batch > 0
    count = leak[arm]["train_structures"] if leak else APPROX
    per_epoch = (count - (200 if per_batch else 0)) // (256 - per_batch)
    epochs = (STEPS + 0.5) / per_epoch  # rounding below cannot lose the last step
    cfg |= {"objective": "contrastive", "splits": f844["splits"], "negative_exclusions": str(manifest),
            "release_per_batch": per_batch, "epochs": round(epochs, 6), "eval_every_epochs": round(epochs, 6),
            "lr": f844["lr"] * f844["min_lr_frac"] * rate, "muon_lr": f844["muon_lr"] * f844["min_lr_frac"] * rate,
            "min_lr_frac": 1.0, "warmup_epochs": 0.03, "ema_epochs": ema_epochs, "select": "val_mrr",
            "fit_structures": 0,
            "run_dir": str(R / ("runs/inverse/inverse2-s2ft-" + ("" if recipe == "x4" else f"{recipe}-") + arm))}
    if leak:
        assert leak[arm]["config"] == {k: v for k, v in cfg.items() if k not in STEP_FIELDS}, f"{arm} changed"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{arm}.json").write_text(json.dumps(cfg, indent=2))
    print(arm, cfg["epochs"], cfg["lr"], cfg["muon_lr"], cfg.get("release", "-"))
