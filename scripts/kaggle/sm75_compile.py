"""Compile, for the T4 (sm_75), every Triton kernel Inductor generated on this host.

    sm75_compile.py INDUCTOR_CACHE [--cc 75] [--out report.json]

Each kernel module in the cache (the ones a run's `TORCHINDUCTOR_CACHE_DIR` holds, `@triton.jit` under a
`triton_heuristics` decorator) is imported, and each of its autotuner's configs is compiled through Inductor's own
ahead-of-time path (`CachingAutotuner._precompile_config(cfg, cc_override=CC)`): the same `ASTSource`, signature,
constants and options the run compiled for this card, with the target's compute capability swapped. Nothing is
launched, so no T4 is needed, only the CUDA driver Triton loads.

What it shows: whether the code Inductor wrote for omni lowers to sm_75 PTX and SASS at all (bf16 arithmetic, an
instruction or layout sm_75 lacks, an option the target refuses). What it cannot show: what Inductor would write on the
T4 itself. Its choices read the device (`DeviceProperties`: 40 SMs, not 170, so which reductions and scans are split;
the autotuner's configs; bf16 support), and torch 2.10's split-scan failure was in that codegen, not in Triton. So the
report also lists every scan kernel with its sizes, and whether this card split it: those are the shapes the T4 probe
(`casmi-torch-probe`) must compile there.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path


def kernels(cache: Path) -> list[Path]:
    """The cache's kernel modules: a `triton_heuristics` decorator over a `@triton.jit` function. Output-code
    modules (the graph's `call`) carry kernels as source strings instead, and are compiled from their own modules."""
    return sorted(p for p in cache.rglob("*.py")
                  if "@triton_heuristics." in (text := p.read_text(errors="replace")) and "@triton.jit" in text
                  and "AsyncCompile()" not in text)


def compile_module(path: Path, cc: int) -> list[dict]:
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    spec = importlib.util.spec_from_file_location(f"k_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = []
    for tuner in (v for v in vars(module).values() if isinstance(v, CachingAutotuner)):
        meta = tuner.inductor_meta
        source = tuner.fn.src
        row = {"file": str(path), "kernel": meta.get("kernel_name"), "size_hints": dict(tuner.size_hints or {}),
               "no_x_dim": meta.get("no_x_dim"), "scan": "associative_scan" in source or "cumsum" in str(meta.get("kernel_name")),
               "split_scan": "split_scan" in str(tuner.heuristic_type).lower() or "exclusive_scan_decoupled_lookback" in source,
               "bf16": "bf16" in json.dumps(tuner.triton_meta.get("signature", {})) or "tl.bfloat16" in source,
               "configs": len(tuner.configs), "failed": []}
        for cfg in tuner.configs:
            start = time.monotonic()
            try:
                tuner._precompile_config(cfg, cc_override=cc)
            except Exception as error:  # noqa: BLE001  (every failure is the finding; the report carries it)
                row["failed"].append({"config": str(cfg), "error": f"{type(error).__name__}: {str(error)[-800:]}"})
            row.setdefault("seconds", 0.0)
            row["seconds"] = round(row["seconds"] + time.monotonic() - start, 2)
        out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cache", type=Path)
    ap.add_argument("--cc", type=int, default=75)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    rows, errors = [], {}
    for path in kernels(args.cache):
        try:
            rows += compile_module(path, args.cc)
        except Exception as error:  # noqa: BLE001  (a module that does not import is a finding too)
            errors[str(path)] = f"{type(error).__name__}: {str(error)[-800:]}"
    failed = [r for r in rows if r["failed"]]
    report = {"cc": args.cc, "modules": len(kernels(args.cache)), "kernels": len(rows),
              "configs": sum(r["configs"] for r in rows), "failed": failed, "import_errors": errors,
              "bf16": sorted({r["kernel"] for r in rows if r["bf16"]}),
              "scans": [{k: r[k] for k in ("kernel", "size_hints", "no_x_dim", "split_scan")}
                        for r in rows if r["scan"]]}
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"sm_{args.cc}: {report['kernels']} kernels, {report['configs']} configs from {report['modules']} modules; "
          f"{len(failed)} kernels fail, {len(errors)} modules do not import; {len(report['scans'])} scans, "
          f"{len(report['bf16'])} with bf16", flush=True)
    for r in failed:
        print(f"FAIL {r['kernel']}: {r['failed'][0]['error'][:300]}", flush=True)
    for path, error in errors.items():
        print(f"IMPORT {path}: {error[:300]}", flush=True)
    for s in report["scans"]:
        print(f"scan {s['kernel']} {s['size_hints']} no_x_dim={s['no_x_dim']} split={s['split_scan']}", flush=True)
    sys.exit(1 if failed or errors else 0)


if __name__ == "__main__":
    main()
