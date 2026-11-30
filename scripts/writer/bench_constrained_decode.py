"""Phase 1 GPU benchmark: heavy-only vs SmilesGrammar vs FormulaConstrainedGrammar on analog_v5_24k.

Decodes `z_np` (204q) and `np500` (500q) at 512 draws under the exact serving analog_v5_24k setup
(`wpack2_p128_guarded` + `analog_store_v4_clean`, `analog_mode=mixed`, `w=0.0`), comparing:
  1. `none`        — heavy-atom budget only (serving baseline, `strict_smiles=False`)
  2. `grammar`     — existing `SmilesGrammar` (EOS-only H check, `strict_smiles="grammar"`)
  3. `constrained` — `FormulaConstrainedGrammar` (incremental H-budget + sealing + charge + length lookahead)

All three modes run in one process with identical seeds and shared encoder outputs, writing
compact `.npz` archives for CPU canonicalization and exact yield/recall evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import usage  # noqa: E402
from casmi.aligned.analog_store import AnalogStore  # noqa: E402
from casmi.aligned.pack import PEAKS, PEAKS_LOSSLESS, WriterPack  # noqa: E402
from casmi.aligned.score import _cuda  # noqa: E402
from scripts.aligned.stage1_guided_decode import (  # noqa: E402
    _load_analog_list,
    _load_clean_z,
    _load_np500,
    decode_panel,
)

DEFAULT_RUN = ROOT / "data/tmp/writer_analog_20261124/runs/analog_v5_24k"
DEFAULT_PACK = ROOT / "data/tmp/writer_analog_20261124/wpack2_p128_guarded"
DEFAULT_ANALOG_STORE = ROOT / "data/tmp/writer_analog_20261124/analog_store_v4_clean"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, default=DEFAULT_RUN)
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--analog-store", type=Path, default=DEFAULT_ANALOG_STORE)
    ap.add_argument("--analog-mode", default="mixed")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--panels", default="z_np,np500")
    ap.add_argument("--modes", default="none,grammar,constrained")
    ap.add_argument("--draws", type=int, default=512)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--q-batch", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    model, state, _ = _cuda(args.run)
    pack = WriterPack(args.pack)
    an_store = AnalogStore(args.analog_store) if args.analog_mode != "none" else None

    panels = [p.strip() for p in args.panels.split(",") if p.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    # Load panel data once.
    panel_data = {}
    if "z_np" in panels or "clean_z" in panels:
        qids, formula, spectra, meta = _load_clean_z(pack, model.config.spectra)
        if "z_np" in panels:
            keep = (meta["pool"] == "z_np").to_numpy()
            idx = np.flatnonzero(keep)
            z_qids = qids[idx]
            z_formula = formula[idx]
            z_spectra = [spectra[int(i)] for i in idx]
            z_meta = meta.filter(meta["pool"] == "z_np")
            z_meta.write_parquet(args.out / "z_np_meta.parquet")
            z_an = _load_analog_list(args.analog_store, "clean_z", args.analog_mode, z_qids) if an_store else None
            panel_data["z_np"] = (pack, z_qids, z_formula, z_spectra, z_an)
        if "clean_z" in panels:
            meta.write_parquet(args.out / "clean_z_meta.parquet")
            cz_an = _load_analog_list(args.analog_store, "clean_z", args.analog_mode, qids) if an_store else None
            panel_data["clean_z"] = (pack, qids, formula, spectra, cz_an)
    if "np500" in panels:
        cap = PEAKS_LOSSLESS if model.config.lossless else PEAKS
        acq, qids, formula, spectra, meta = _load_np500(pack.vocab, cap, model.config.spectra)
        meta.write_parquet(args.out / "np500_meta.parquet")
        np_an = _load_analog_list(args.analog_store, "np500", args.analog_mode, qids) if an_store else None
        panel_data["np500"] = (acq, qids, formula, spectra, np_an)

    report: dict = {
        "run": str(args.run),
        "step": int(state["step"]),
        "analog_mode": args.analog_mode,
        "draws": args.draws,
        "width": args.width,
        "q_batch": args.q_batch,
        "temperature": args.temperature,
        "modes": {},
    }

    with usage.Scope() as scope, torch.inference_mode():
        ws_cache: dict = {}
        for mode in modes:
            strict_arg: bool | str = False if mode == "none" else mode
            mode_dir = args.out / mode
            mode_dir.mkdir(parents=True, exist_ok=True)
            report["modes"][mode] = {}
            for pname in panels:
                src_pack, qids, formula, spectra, an_list = panel_data[pname]
                st = decode_panel(
                    model, pack.vocab, src_pack, pack, qids, formula, spectra,
                    [0.0], args.draws, args.width, args.q_batch, mode_dir, pname, ws_cache,
                    an_store=an_store, an_list=an_list, prior_on_w0=False, seed=args.seed,
                    grouped_cross=True, strict_smiles=strict_arg, temperature=args.temperature,
                    group_formula_size=True,
                )
                arm_st = st["arms"].get(f"{pname}_w0p00", {})
                if "seconds" in arm_st:
                    arm_st["ms_per_query"] = 1000.0 * arm_st["seconds"] / max(len(qids), 1)
                report["modes"][mode][pname] = st
                print(
                    f"[mode={mode} panel={pname}] {len(qids)}q: "
                    f"{arm_st.get('seconds', 0):.1f}s ({arm_st.get('ms_per_query', 0):.1f} ms/q), "
                    f"complete={arm_st.get('complete_share', 0):.4f}",
                    flush=True,
                )
        for k in list(ws_cache):
            if isinstance(k, tuple) and k[0] == "gws":
                ws_cache.pop(k).close()

    report["seconds"] = time.monotonic() - t0
    report["gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
    report["scope"] = scope.report()
    (args.out / "bench_summary.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
