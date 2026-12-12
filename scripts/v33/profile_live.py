"""Compare two live scorers on identical, prepacked questions, without weight updates.

Pass --device cpu for bounded real-input correctness checks, --device cuda for
the registered BF16 timing profile. No optimization, label grading or file
outputs. The original scorer comes from the pinned local git blob. Both use
the same current dependencies, input stores and randomly initialized judge.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
import types
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[2]
for source_root in (ROOT, ROOT / "src"):
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))

from casmi.molstore import Heavy3CutMolStore, mol_cache  # noqa: E402
from casmi.v33 import joint_forward_pairformer as live  # noqa: E402
from casmi.v33.async_pack import prepack_joint_batch_host  # noqa: E402
from scripts.v33.train_joint_v33 import (  # noqa: E402
    load_forward_checkpoint,
    load_joint_bags,
    load_packed_spectra,
)

BASE = "304594bcaa410f7116894577c8fb202d6ce5b48a"
MODULE = "src/casmi/models/v33/joint_forward_pairformer.py"


def _shared_root(tree: Path) -> Path:
    if not (tree / ".git").is_file():
        return tree
    common = subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=tree, text=True,
    )
    return Path(common.strip()).parent


SHARED = _shared_root(ROOT)
DATA = SHARED / "data/tmp/v33_joint_bags_20261211"
FWD = SHARED / "runs/forward_v10_oof2fold/full/foldA/stage1/ema_best.pt"
WATCH = (
    "cand_valid", "peak_valid", "peak_is_absent", "is_in_k_grad", "ll_fwd", "ll_phys", "ll_total",
    "p_pred", "peak_ll", "frag_post", "attrib", "aux_nll_truth", "occ_bce_loss",
)


def _emit(event: str, **fields) -> None:
    print(json.dumps(dict(event=event, **fields), allow_nan=False), flush=True)


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _original():
    source = subprocess.check_output(["git", "show", f"{BASE}:{MODULE}"], cwd=ROOT)
    mod = types.ModuleType("original_v33")
    sys.modules[mod.__name__] = mod
    exec(compile(source, f"{BASE}:{MODULE}", "exec"), mod.__dict__)
    return mod


def _shard(training: bool) -> Path:
    return DATA / ("pretrain_25k_fold1_only/train" if training else "eval_1012_v13cond") / "bags_shard_0000.pt"


def _hashes() -> dict[str, str]:
    expected = {
        FWD: "be0e1c8a9b0a58de0ed3f034be82b719be4074365afb7b87b069c2c030103bee",
        _shard(True): "2fd4528a5e63691895f5f9a9a0f03da2942d3059ed5187892a24f68ab734d02d",
        _shard(False): "a98561123eaf2a95e84e9563084df6257ea8a1d19234b1c480f058ec28145268",
    }
    modules = (
        ROOT / MODULE, ROOT / "src/casmi/models/v33/ion_index.py",
        ROOT / "src/casmi/models/v33/instance_packing.py", Path(__file__).resolve(),
    )
    hashes = {p: _sha256(p) for p in (*modules, *expected)}
    for path, digest in expected.items():
        if hashes[path] != digest:
            raise ValueError(f"Registered profile input changed: {path}")
    return {str(p.relative_to(SHARED if p in expected else ROOT)): h for p, h in hashes.items()}


def _cases(pc, jc, ms, *, training: bool, small: bool):
    """The CPU correctness sample is deliberately smaller than the hardware roster."""
    spectra = load_packed_spectra((DATA / "pretrain_25k" if training else _shard(False).parent) / "spectra")
    rows = load_joint_bags(_shard(training))
    required = 2 if small else (8 if training else 3)
    count = 0
    for index, bag in enumerate(rows):
        if small:
            if len(bag.cand_mc_rows) < 4 or (not training and len(bag.scan_ids) < 2):
                continue
            bag = live.take_bag_candidates(bag, np.arange(4))
            if training and bag.target < 0:
                continue
        elif not training and index not in (2, 3, 4):
            continue
        packed = prepack_joint_batch_host([bag], ms, spectra, jc, pc, training=training, batch_seed=110)
        host = packed.host_all
        if small and int(host.nf.max()) > 512:
            continue
        shape = host.shape
        if training and (shape.pairs > 240_000 or shape.chunks * shape.chunk_len > 140_000):
            continue
        if not training and (len(bag.scan_ids) < 2 or len(packed.bag_cands[0]) != len(bag.cand_mc_rows)):
            raise ValueError("Expected every candidate on a multi-scan dev question")
        yield index, spectra, [bag], packed
        count += 1
        if count == required:
            return
    raise ValueError(f"Only {count}/{required} registered profile questions were available")


def _cosine(products: np.ndarray) -> float | None:
    xx, yy, xy = products
    if xx == 0 or yy == 0:
        return None
    return float(np.clip(xy / math.sqrt(xx * yy), -1, 1))


def _products(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    x, y = a.flatten().double(), b.flatten().double()
    return np.array([torch.dot(x, x).item(), torch.dot(y, y).item(), torch.dot(x, y).item()])


def _rank_delta(a: torch.Tensor, b: torch.Tensor) -> dict:
    """Raw candidate slots in stable order. This checks parity, not task accuracy."""
    if a.ndim != 1 or not a.numel() or a.shape != b.shape:
        raise ValueError("Expected matching nonempty score vectors")
    first = torch.argsort(a, descending=True, stable=True)
    second = torch.argsort(b, descending=True, stable=True)
    top = min(25, a.numel())
    overlap = len(set(first[:top].tolist()) & set(second[:top].tolist()))
    return {
        "cosine": _cosine(_products(a, b)),
        "top1_changed": bool(first[0] != second[0]),
        "top25_overlap": overlap / top,
        "changed_slots": int((first != second).sum()),
        "max_rank_shift": int((first.argsort() - second.argsort()).abs().max()),
    }


def _compare(a: dict, b: dict) -> dict:
    if a.keys() != b.keys():
        raise ValueError("Changed output or gradient coverage")
    gradient_products = np.zeros(3)
    max_grad = 0.0
    errors = {}
    for name, first in a.items():
        second = b[name]
        if first.shape != second.shape or first.dtype != second.dtype:
            raise ValueError(f"{name}: changed shape or dtype")
        if not first.is_floating_point():
            if not torch.equal(first, second):
                raise ValueError(f"{name}: discrete mask mismatch")
            continue
        delta = (first - second).abs().max().item()
        if not math.isfinite(delta):
            raise ValueError(f"{name}: nonfinite difference")
        if name.startswith("gradient."):
            gradient_products += _products(first, second)
            max_grad = max(max_grad, delta)
        else:
            errors[name] = delta
    valid = a["cand_valid"]
    return {
        "max_abs_delta": errors,
        "max_grad_abs_delta": max_grad if "loss" in a else None,
        "gradient_cosine": _cosine(gradient_products),
        "ranks": {k: _rank_delta(a[k][valid], b[k][valid]) for k in ("ll_fwd", "ll_phys", "ll_total")},
    }


def _score(model, bags, spectra, ms, packed, training, device):
    model.train(training)
    model.zero_grad(set_to_none=True)
    torch.manual_seed(3407)
    generator = torch.Generator().manual_seed(999)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.set_grad_enabled(training), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
        out = model(bags, ms, spectra, generator=generator, return_debug=True, prepacked_all=packed)
        if training:
            loss, _ = live.joint_v33_loss(out)
    if training:
        # The old CPU cascade checkpoint otherwise changes SDPA graph on replay.
        with nullcontext() if cuda else sdpa_kernel(SDPBackend.MATH):
            loss.backward()
    if cuda:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0
    fields = {k: out[k].detach().cpu() for k in WATCH}
    if training:
        fields["loss"] = loss.detach().cpu()
        fields.update({f"gradient.{k}": p.grad.detach().cpu() for k, p in model.named_parameters() if p.grad is not None})
        model.zero_grad(set_to_none=True)
    return seconds, peak, fields


def _describe(index, packed):
    host = packed.host_all
    jc = packed.joint_cfg
    chunks = live._fragment_chunks_from_sizes(
        host.inst_to_mol, host.nf, max_slots=jc.eval_max_frag_slots, max_pairs=jc.eval_max_pairs,
    )
    ids = hashlib.sha256(host.mols.tobytes())
    ids.update(packed.inst_mc_rows.tobytes())
    ids.update(packed.inst_scan_ids.tobytes())
    return {
        "shard_position": index,
        "rows_sha256": ids.hexdigest(),
        "n_candidates": len(packed.bag_cands[0]),
        "n_scans": len(packed.bag_scans[0]),
        "padded_slots": host.shape.chunks * host.shape.chunk_len,
        "padded_pairs": host.shape.pairs,
        "chunks": 1 if packed.training else len(chunks),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--check-inputs", action="store_true", help="Validate the full CUDA roster on the host only")
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.check_inputs and device.type != "cpu":
        parser.error("--check-inputs requires --device cpu")
    small = device.type == "cpu" and not args.check_inputs
    torch.set_num_threads(1)
    torch.manual_seed(3407)
    pc = live.BilateralPairformerConfig(frag_post_dim=32, prior_clear_col_indices=tuple(range(1, 12)))
    jc = live.JointForwardPairformerConfig(k_total=4 if small else 128, k_grad=2 if small else 32)
    _emit(
        "setup", baseline=BASE, device=args.device, inputs_only=args.check_inputs,
        sha256=_hashes(),
        joint=asdict(jc), pairformer=asdict(pc),
    )
    if not args.check_inputs:
        forward = load_forward_checkpoint(FWD, device)
        old = _original()
        models = {
            "A": old.JointForwardPairformerV33(forward, pc, jc).to(device),
            "B": live.JointForwardPairformerV33(forward, pc, jc).to(device),
        }
        models["B"].load_state_dict(models["A"].state_dict())
    ms = Heavy3CutMolStore(mol_cache(SHARED / "data/cache"), persistent=True)
    for training in (True, False):
        cfg = jc if training or small else replace(jc, k_total=1024)
        wall = dict(A=0.0, B=0.0)
        peaks = dict(A=0.0, B=0.0)
        for j, (index, spectra, bags, packed) in enumerate(_cases(pc, cfg, ms, training=training, small=small)):
            _emit("case", training=training, **_describe(index, packed))
            if args.check_inputs:
                continue
            for model in models.values():
                model.joint_cfg = cfg
                if not j and device.type == "cuda":
                    _score(model, bags, spectra, ms, packed, training, device)
            baseline = None
            for arm in "ABBA":
                dt, peak, fields = _score(models[arm], bags, spectra, ms, packed, training, device)
                wall[arm] += dt
                peaks[arm] = max(peaks[arm], peak)
                comparison = None if baseline is None else _compare(baseline, fields)
                if baseline is None:
                    baseline = fields
                _emit(
                    "measurement", training=training, index=index, arm=arm,
                    seconds=dt, peak_gib=peak, difference_from_first_a=comparison,
                )
                del fields
            del baseline
        if not args.check_inputs:
            _emit("aggregate", training=training, wall=wall, speedup=wall["A"] / wall["B"], peak_gib=peaks)


if __name__ == "__main__":
    main()
