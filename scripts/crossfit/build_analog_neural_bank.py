from __future__ import annotations

import argparse
import importlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.core import device as casmi_device
from casmi.pipeline.crossfit import OUT, ROOT, analog_neural, c1_gate, lb_calibrate, panel, roster

TRAIN_PQ = ROOT / "data/raw/competition/train.parquet"
EXT_LIB = ROOT / "data/library_open_v2"
MASSBANK_2026 = ROOT / "data/raw/massbank_2026/massbank_2026_11_netnew_ms2_hr.parquet"
OPEN_EXT_V4 = OUT / "open_ext_v4_ms2_hr.parquet"
OPEN_EXT_V3 = OUT / "open_ext_netnew_ms2_hr.parquet"
OPEN_EXT_WAVE2 = OUT / "open_ext_wave2_ms2_hr.parquet"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--use-open-ext-v3", action="store_true")
    ap.add_argument("--use-open-ext-v4", action="store_true")
    ap.add_argument("--use-open-ext-wave2", action="store_true")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    t0 = time.time()
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    amp_dt = casmi_device.amp_dtype(dev) if dev.type == "cuda" else torch.float32
    bag_serve = importlib.import_module("casmi.models.inverse.bag.serve")
    bm, rec, adds, _pr = bag_serve.load_bag_checkpoint(args.bag_ckpt, dev)
    raw_ckpt = torch.load(args.bag_ckpt, map_location="cpu", weights_only=False)
    ckpt_cfg = raw_ckpt.get("config", {}) if isinstance(raw_ckpt, dict) else {}
    ckpt_info = raw_ckpt.get("info", {}) if isinstance(raw_ckpt, dict) else {}
    ckpt_meta = rec if isinstance(rec, dict) else {}
    held_fold = ckpt_cfg.get("held", ckpt_cfg.get("held_fold", ckpt_info.get("held_fold", ckpt_meta.get("held_fold"))))
    fold_gen = str(
        ckpt_info.get("fold_generation", ckpt_cfg.get("fold_generation", ckpt_meta.get("fold_generation", ""))) or ""
    )
    del raw_ckpt

    extras: list[Path] = []
    if MASSBANK_2026.is_file():
        extras.append(MASSBANK_2026)
    if args.use_open_ext_v4 and OPEN_EXT_V4.is_file():
        extras.append(OPEN_EXT_V4)
    elif args.use_open_ext_v3 and OPEN_EXT_V3.is_file():
        extras.append(OPEN_EXT_V3)
    if args.use_open_ext_wave2 and OPEN_EXT_WAVE2.is_file():
        extras.append(OPEN_EXT_WAVE2)

    own_map = c1_gate._load_structures_canon_map(ROOT / "data/corpus/structures.parquet")
    c1_lib = c1_gate.LibraryIndex(
        TRAIN_PQ,
        ext_lib_dir=EXT_LIB,
        extra_ms2_parquets=extras or None,
        own_map=own_map,
    )
    tr_inst = pl.read_parquet(TRAIN_PQ, columns=["instrument_type"])["instrument_type"].fill_null("").to_list()
    is_tims = np.array([s == "timsTOF" for s in tr_inst], dtype=np.bool_)

    bank = analog_neural.build_bank_from_c1_lib(
        bm,
        adds,
        c1_lib,
        dev,
        dim=args.dim,
        batch_size=args.batch_size,
        amp_dtype=amp_dt,
        train_inst_is_tims=is_tims,
        held_fold=int(held_fold) if held_fold is not None else None,
        fold_generation=fold_gen,
    )
    bank.save(
        args.out_dir,
        extra_meta={
            "bag_ckpt": str(args.bag_ckpt.resolve()),
            "n_lib_rows": int(c1_lib.n),
            "extra_ms2": [str(p) for p in extras],
            "elapsed_s": round(time.time() - t0, 2),
        },
    )
    print(f"Saved BagAnalogBank to {args.out_dir} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
