"""Remove audited held-product actions from a frozen training pack."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from casmi import receipt
from scripts.editproposer.pack import require_role


def without_actions(valid: np.ndarray, positive: np.ndarray, hits: list[dict]) -> tuple[np.ndarray, int]:
    remove = sorted({(row["case"], row["slot"]) for row in hits})
    if not remove:
        raise ValueError("there are no audited actions to remove")
    case, slot = np.asarray(remove, dtype=np.int64).T
    if (case.min() < 0 or case.max() >= len(valid) or slot.min() < 0 or slot.max() >= valid.shape[1]
            or not valid[case, slot].all() or positive[case, slot].any()):
        raise ValueError("the audit must identify only live non-witness actions")
    out = valid.copy()
    out[case, slot] = False
    return out, len(remove)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    manifest = args.train / "pack.json"
    inputs = {"audit": args.audit, "source_pack": manifest, "source_actions": args.train / "train.npz",
              "pairs": args.train / "pairs.parquet"}
    source, audit = (json.loads(path.read_text()) for path in (manifest, args.audit))
    for role in ("source_actions", "pairs"):
        require_role(inputs[role], source)
    previous = audit["binding"]["inputs"]
    if any(previous[k] != receipt.file_digest(inputs[role]) for k, role in (
        ("train_manifest", "source_pack"), ("train_pack", "source_actions"), ("pair_sidecar", "pairs"),
    )):
        raise ValueError("the embargo audit binds another training pack")
    with np.load(inputs["source_actions"], allow_pickle=False) as arrays:
        fields = dict(arrays)
    if audit["fit_cases"] != len(fields["action_valid"]):
        raise ValueError("audit did not inspect every fit case")
    fields["action_valid"], size = without_actions(fields["action_valid"], fields["positive"], audit["matches"])
    args.out.mkdir(parents=True, exist_ok=False)
    a, b = (args.out / name for name in ("train.npz", "pairs.parquet"))
    np.savez(a, **fields)
    os.link(inputs["pairs"], b)
    report = {"binding": receipt.receipt(inputs, {"eliminated_actions": size}),
              "outputs": {path.name: receipt.file_digest(path) for path in (a, b)},
              "stats": source["stats"] | {"embargoed_actions": size}}
    receipt.write(args.out / "pack.json", report)
    print(json.dumps(report["stats"]), flush=True)


if __name__ == "__main__":
    main()
