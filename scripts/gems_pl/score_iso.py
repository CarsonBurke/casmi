"""Count kinetic geometry and score both frozen open and closed IsoFormer contexts in one lease."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from casmi import receipt
from casmi.cuda_graph import use_expandable_segments
from casmi.e2s.ktrain import keys_of
from casmi.isoformer.eval import score_table
from casmi.omni.evaluate import count, load_table, network


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pack", type=Path)
    ap.add_argument("roster", type=Path)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("backbone", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    roster_manifest = args.roster / "manifest.json"
    build = json.loads((args.pack / "build.json").read_text())
    if build["inputs"]["roster"] != receipt.file_digest(roster_manifest):
        raise ValueError("the scoring pack addresses a different calibration roster")
    frozen = json.loads(roster_manifest.read_text())["public_exposure_audit"]["sources"]
    for key, path in (("iso_checkpoint", args.checkpoint), ("omni_checkpoint", args.backbone)):
        if receipt.file_digest(path) != frozen[key]:
            raise ValueError(f"{key} differs from the audited teacher checkpoint")
    use_expandable_segments()
    if not torch.cuda.is_available():
        raise RuntimeError("the calibration score requires a GPU lease")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    linked_backbone = Path(saved.pop("backbone_ckpt"))
    del saved
    if receipt.file_digest(linked_backbone) != frozen["omni_checkpoint"]:
        raise ValueError("IsoFormer addresses a different kinetic backbone")
    _, cells, _, _, _, _, base = load_table(args.pack)
    if not (np.diff(cells.spec_off)[cells.query] == 1).all():
        raise ValueError("the calibration pack requires one acquisition per context")
    cfg, backbone, _ = network(args.backbone, None)
    adducts = backbone.cfg.adducts
    del backbone
    keys = np.unique(keys_of(cells.row, cells.spec[cells.spec_off[cells.query]]))
    count(args.pack, cfg, adducts, keys, lambda s: print(s, flush=True), base)
    score_table(args.checkpoint, args.pack, args.out, mode="full", max_units=16)


if __name__ == "__main__":
    main()
