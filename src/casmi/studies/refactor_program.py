"""Run one predeclared full-shortlist PoE arm and compare its OOF ranks to its matched baseline.

Launch each invocation through mlq with at most two concurrent memory-heavy jobs.
The feature producer must have completed successfully before launching an arm.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from casmi.studies.refactor_eval import BASE, ROOT, ROUTE_DROP, paired, query_table, validate_extra

OUT = ROOT / "data/tmp/refactor_20261106"
ARMS = {
    "gate_add": (["fwd_gate_profile.parquet"], []),
    "gate_swap": (["fwd_gate_profile.parquet"], ["fwd_ll", "fwd_explained"]),
    "gate_free": (["fwd_gate_free.parquet"], ["fwd_ll", "fwd_explained", "fwd_readout"]),
    "csls_add": (["csls_extra.parquet"], []),
    "csls_scaled": (["csls_scaled_extra.parquet"], []),
    "v3_swap": (["v3_set_only.parquet"], ["fwd_ll", "fwd_explained"]),
    "v3_swap_all": (["v3_set_only.parquet"], ["fwd_ll", "fwd_explained", "fwd_readout"]),
    "v3_add": (["v3_set_extra.parquet"], []),
    "v3_gate": (["v3_set_extra.parquet", "fwd_gate_profile.parquet"], []),
    "analog_add": (["analog_forward_extra.parquet"], []),
    "all_features": (["fwd_gate_profile.parquet", "csls_extra.parquet", "v3_set_extra.parquet",
                      "analog_forward_extra.parquet"], []),
}


def main() -> None:
    import numpy as np

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--protocol", choices=["full", "route_free"], required=True)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    paths, drop = ARMS[args.arm]
    paths = [args.out / p for p in paths]
    bindings = [validate_extra(p) for p in paths]
    if args.protocol == "route_free":
        drop = [*drop, *ROUTE_DROP]
    tag = f"{args.arm}_{args.protocol}"
    command = [sys.executable, "-m", "casmi.studies.poe", "--resume", "--smooth", "0.03", "--out", str(args.out),
               "--tag", tag, "--extra", *map(str, paths)]
    if drop:
        command += ["--drop", *drop]
    started = time.perf_counter()
    with (args.out / f"{tag}.log").open("a") as log:
        log.write(json.dumps({"attempt_started_unix": time.time(), "command": command,
                              "extra": bindings}) + "\n")
        log.flush()
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    ref = BASE / ("poe_v2_oof_0.03.npy" if args.protocol == "full" else "abl_gen_oof_0.03.npy")
    result = paired(query_table(), np.load(args.out / f"{tag}_oof_0.03.npy"), np.load(ref))
    result.update(command=command, protocol=args.protocol, arm=args.arm, extra=bindings,
                  reference=str(ref), elapsed_s=time.perf_counter() - started)
    sources = [Path(__file__), Path(__file__).with_name("refactor_eval.py"),
               Path(__file__).with_name("poe.py"), ref]
    result["bindings"] = {}
    for path in sources:
        with path.open("rb") as stream:
            result["bindings"][str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    (args.out / f"{tag}_paired.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("arm", "protocol", "headline", "delta", "delta_ci90", "lb_mix", "elapsed_s")}))


if __name__ == "__main__":
    main()
