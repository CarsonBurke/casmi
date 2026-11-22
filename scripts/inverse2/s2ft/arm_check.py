"""After an S2-ft arm trains, before anything reads it: its checkpoint holds what the leak check checked of its config.
- the np-examples library is unseen in the weights' own `lib_seen` buffer, so its spectra trained and read as the
  unknown library (casmi.inverse.train.trained_libraries);
- the binding records exactly the corpus keys of the arm's release (npchem's unhold), none for the control;
- the negatives are f844f216's (262119f6, inherited), from the manifest the checkpoint names (negatives_manifest),
  and its own config's manifest is the S2-ft one;
- it took exactly the registered steps.
usage: arm_check.py CHECKPOINT CONFIG_JSON STEPS"""
import json
import sys
from pathlib import Path

import polars as pl
import torch

from casmi.receipt import file_digest
from casmi.spectra import LIB_INDEX

ROOT = Path("/home/marvin/Documents/repositories/casmi")
F844_MANIFEST = "data/tmp/bench_20261120/refit/whole-source-v2/inverse-prepared/negative-identity.json"

if __name__ == "__main__":
    ckpt, config, steps = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), int(sys.argv[3])
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    problems = []
    if bool(state["model"]["spec.lib_seen"][LIB_INDEX["enveda-np-examples"]]):
        problems.append("the np-examples library is seen")
    released = sorted(pl.read_parquet(config["release"])["key"].unique().to_list()) if config.get("release") else []
    if state["split_binding"].get("released", []) != released:
        problems.append(f"binding releases {len(state['split_binding'].get('released', []))} keys, not {len(released)}")
    negatives = state["split_binding"]["negatives"]
    named = state.get("negatives_manifest")
    if not named or (ROOT / named).resolve() != (ROOT / F844_MANIFEST).resolve():
        problems.append(f"negatives manifest {named} is not f844f216's")
    elif not negatives.startswith("262119f6") or file_digest(ROOT / named)["sha256"] != negatives:
        problems.append(f"negatives {negatives[:8]} are not its manifest's")
    if state["config"]["negative_exclusions"] != config["negative_exclusions"]:
        problems.append("trained under another manifest than its config's")
    if state["step"] != steps:
        problems.append(f"step {state['step']}, not {steps}")
    print(ckpt, "OK" if not problems else "FAILED: " + "; ".join(problems), flush=True)
    sys.exit(1 if problems else 0)
