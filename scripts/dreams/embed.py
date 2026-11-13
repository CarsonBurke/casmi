"""DreaMS embeddings of SpectrumStore rows, in resumable shards (one mlq GPU job each), or a parity check.

    embed.py --ckpt CKPT --rows ROWS.npy --shard K --nshards N --out DIR    # DIR/emb_K.npy (len, 1024) fp16, unit norm
    embed.py --parity --ckpt embedding_model.ckpt --torchscript TS.pt --rows ROWS.npy
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import safe_ckpt  # noqa: E402
from model import DreaMS, cast_weights, tokens  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from casmi.spectra import SpectrumStore  # noqa: E402

BATCH = 2048


def load_tokens(store: SpectrumStore, rows: np.ndarray) -> np.ndarray:
    out = np.zeros((len(rows), 101, 2), np.float32)
    tokens(store.mz, store.intensity, store.peak_off, store.precursor_mz, rows.astype(np.int64), out)
    return out


def model_from(ckpt: Path, dtype: torch.dtype) -> DreaMS:
    m = DreaMS(safe_ckpt.load(ckpt)["state_dict"]).cuda().eval()
    return cast_weights(m, dtype) if dtype != torch.float32 else m


@torch.inference_mode()
def run(fn, tok: np.ndarray, batch: int = BATCH) -> np.ndarray:
    out = np.empty((len(tok), 1024), np.float16)
    pinned = torch.empty((batch, 101, 2), dtype=torch.float32).pin_memory()
    for a in range(0, len(tok), batch):
        b = min(a + batch, len(tok))
        pinned[: b - a].copy_(torch.from_numpy(tok[a:b]))
        if b - a < batch:
            pinned[b - a:].zero_()
            pinned[b - a:, 0, 0] = 100.0  # a valid dummy precursor so the fixed-shape batch stays finite
            pinned[b - a:, 0, 1] = 1.1
        x = pinned.cuda(non_blocking=True)
        e = fn(x)
        e = torch.nn.functional.normalize(e.float(), dim=-1)
        out[a:b] = e[: b - a].half().cpu().numpy()
    return out


def parity(args) -> None:
    rows = np.load(args.rows)
    rng = np.random.default_rng(0)
    sample = np.sort(rng.choice(rows, 1024, replace=False))
    store = SpectrumStore()
    tok = load_tokens(store, sample)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # The export bakes its device as CPU (`_normalize_spec`); it serves only as the FP32 reference here.
    ts = torch.jit.load(str(args.torchscript), map_location="cpu").eval()
    with torch.inference_mode():
        ref = torch.nn.functional.normalize(torch.cat([ts(torch.from_numpy(tok[a:a + 128]))
                                                       for a in range(0, len(tok), 128)]), dim=-1).numpy()
    mine32 = model_from(args.ckpt, torch.float32)
    a32 = run(lambda x: mine32(x, torch.float32), tok, 256).astype(np.float32)
    mine16 = model_from(args.ckpt, torch.bfloat16)
    comp = torch.compile(lambda x: mine16(x, torch.bfloat16))
    a16 = run(comp, tok, BATCH).astype(np.float32)
    for name, a in (("fp32 vs torchscript", a32), ("bf16 vs torchscript", a16)):
        c = (a * ref).sum(1)
        print(f"{name}: cos min {c.min():.5f} p01 {np.quantile(c, 0.01):.5f} median {np.median(c):.6f}", flush=True)
    # Does BF16 preserve the neighbour structure? Rank correlation of pairwise similarities.
    s_ref, s16 = ref[:256] @ ref.T, a16[:256] @ a16.T
    from scipy.stats import spearmanr
    print("pairwise sim spearman bf16 vs ref:", np.mean([spearmanr(s_ref[i], s16[i])[0] for i in range(256)]), flush=True)
    print("abs diff pairwise sim p99:", np.quantile(np.abs(s_ref - s16), 0.99), flush=True)
    c32, c16 = (a32 * ref).sum(1), (a16 * ref).sum(1)
    assert c32.min() > 0.9999, "the FP32 re-implementation does not reproduce the TorchScript export"
    assert np.median(c16) > 0.999 and np.quantile(c16, 0.01) > 0.99, "BF16 drifts from the reference"
    print("parity passed", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--parity", action="store_true")
    ap.add_argument("--torchscript", type=Path)
    args = ap.parse_args()
    if args.parity:
        return parity(args)
    out = args.out / f"emb_{args.shard}.npy"
    if out.exists():
        print(f"{out} exists", flush=True)
        return
    rows = np.array_split(np.load(args.rows), args.nshards)[args.shard]
    t0 = time.time()
    store = SpectrumStore()
    tok = load_tokens(store, rows)
    print(f"shard {args.shard}: {len(rows)} spectra tokenised in {time.time() - t0:.0f}s", flush=True)
    model = model_from(args.ckpt, torch.bfloat16)
    comp = torch.compile(lambda x: model(x, torch.bfloat16))
    t1 = time.time()
    emb = run(comp, tok)
    dt = time.time() - t1
    print(f"shard {args.shard}: embedded in {dt:.0f}s ({len(rows) / dt:.0f}/s); peak GPU "
          f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    tmp = out.with_suffix(".tmp.npy")
    np.save(tmp, emb)
    tmp.rename(out)


if __name__ == "__main__":
    main()
