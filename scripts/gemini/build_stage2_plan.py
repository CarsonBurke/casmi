"""Pre-build Stage 2 3-epoch rebalanced UnitStream plan cache on CPU (runs via cpujob after edges_s2.npz)."""

from __future__ import annotations

import time
from pathlib import Path

from casmi.isoformer.data import KMINE2, KSEL, load_kmine2_splits
from casmi.isoformer.train import TrainConfig, _load_or_pack_plan

ROOT = Path(__file__).resolve().parents[2]
STAGE2 = ROOT / "data/tmp/gemini_20261124/stage2"


def main() -> None:
    t0 = time.perf_counter()
    lists_path = STAGE2 / "lists_s2.parquet"
    edges_path = STAGE2 / "edges_s2.npz"
    plan_path = STAGE2 / "plan_s2_e3_u2.pt"
    if not edges_path.exists():
        raise FileNotFoundError(f"Missing {edges_path} (wait for GPU edge counter)")

    cfg = TrainConfig(
        lists_path=str(lists_path),
        edges_path=str(edges_path),
        rebalance=True,
        epochs=3,
        max_units=2,
        rank_pairs=1_500_000,
        n_val_groups=500,
        seed=0,
        plan_cache=str(plan_path),
    )
    splits = load_kmine2_splits(
        KMINE2, KSEL, n_val_groups=cfg.n_val_groups, seed=cfg.seed, lists_path=lists_path, edges_path=edges_path
    )
    val_pack, train_epochs = _load_or_pack_plan(splits, cfg)
    print(f"Val batches: {len(val_pack[0].ends)} ({len(val_pack[0])} units)", flush=True)
    for ep, (us, shapes, bucket) in enumerate(train_epochs):
        b_str = ", ".join(f"b{i}:{int((bucket == i).sum())}(e={s.edges})" for i, s in enumerate(shapes))
        print(f"Epoch {ep}: {len(us)} units -> {len(us.ends)} micro-batches [{b_str}]", flush=True)
    print(f"Done in {time.perf_counter() - t0:.1f}s -> {plan_path}", flush=True)


if __name__ == "__main__":
    main()
