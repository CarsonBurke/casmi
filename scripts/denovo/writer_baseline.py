"""Generate a frozen-panel benchmark arm from blind spectrum/formula requests."""

import argparse
import json
from hashlib import blake2b
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl

from casmi.usage import Scope, process
from scripts.denovo.td_decode import A_HASH, CHUNK, DRAWS, HOLDOUT_HASH, digest, draw

REQUEST = ["qid", "spectra", "w1_formula"]
ENCODE_WIDTH = 32


def prepare(frozen, out):
    receipt = json.loads((frozen / "release512.json").read_text())
    for file in ("panel.parquet", "bags.parquet", "stock.parquet"):
        if digest(frozen / file) != receipt["outputs"][file]:
            raise ValueError(f"Frozen benchmark changed: {file}")
    cohort = pl.scan_parquet(frozen / "panel.parquet").filter("headline").select("qid")
    requests = pl.scan_parquet(frozen / "bags.parquet").select(REQUEST).join(
        cohort, on="qid", how="semi",
    ).sort("qid").collect()
    if len(requests) != 524 or requests["qid"].n_unique() != 524:
        raise ValueError("Unexpected primary cell")
    requests.write_parquet(out / "requests.parquet")
    return {"queries": len(requests), "physical_views": requests["spectra"].list.len().sum(),
            "request_sha256": digest(out / "requests.parquet")}


def decode(request, checkpoint, out):
    import torch

    from casmi.aligned.pack import Acquired
    from casmi.aligned.score import load
    from casmi.aligned.serve import query_rows
    from casmi.aligned.wdata import hypothesis_rows
    from casmi.denovo.fast_decode import DecodeWorkspace
    from casmi.denovo.tokens import Vocab
    from casmi.device import amp_dtype
    from casmi.inverse.annotate import formula_counts
    from casmi.spectra import SpectrumStore

    if digest(checkpoint / "best.pt") != A_HASH:
        raise ValueError("Wrong writer A checkpoint")
    rows = pl.read_parquet(request)
    if rows.columns != REQUEST or rows["qid"].n_unique() != len(rows):
        raise ValueError("Only unique qids, physical scans and proposed formulas may enter generation")
    tick = perf_counter()
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    model, state = load(checkpoint, device)
    if int(state["step"]) != 15000 or state["holdout"] != HOLDOUT_HASH:
        raise ValueError("Wrong writer A state")
    vocab = Vocab(tuple(state["vocab"]))
    del state
    spectra = SpectrumStore()
    physical, own = query_rows(rows, spectra)
    acquired = Acquired.of(spectra, physical, vocab)
    formulas = formula_counts(rows["w1_formula"].to_list())
    qids = rows["qid"].to_list()
    todo = np.flatnonzero((formulas.sum(1) > 0) & np.array([bool(len(own[q])) for q in qids]))
    tokens = np.full((len(rows), DRAWS, model.config.max_len), vocab.pad, dtype=np.uint8)
    logp = np.full((len(rows), DRAWS), -np.inf, dtype=np.float32)
    load_s = perf_counter() - tick
    elapsed = {"annotation_s": 0., "encode_s": 0., "capture_s": 0., "draw_s": 0.}
    positions = 0
    workspace = None
    dtype = amp_dtype(device)
    encode = torch.compile(model.encode, fullgraph=True)
    with torch.inference_mode():
        heavy = model.heavy(torch.as_tensor(formulas, device=device))
        for lo in range(0, len(todo), ENCODE_WIDTH):
            part = todo[lo:lo + ENCODE_WIDTH]
            n = len(part)
            # Keep the final encode the same compiled shape. Padded lanes never sample.
            block = np.pad(part, (0, ENCODE_WIDTH - n), mode="edge")
            tick = perf_counter()
            views = hypothesis_rows(acquired, model.config, [own[qids[i]] for i in block], formulas[block])
            elapsed["annotation_s"] += perf_counter() - tick
            tick = perf_counter()
            with torch.autocast("cuda", dtype=dtype):
                memory, mask = encode(torch.as_tensor(formulas[block], device=device), **{
                    k: torch.as_tensor(v, device=device) for k, v in views.items()
                })
            memory, mask = memory.clone(), mask.clone()
            torch.cuda.synchronize()
            elapsed["encode_s"] += perf_counter() - tick
            for j, i in enumerate(part):
                remains = heavy[i:i + 1]
                tick = perf_counter()
                if workspace is None:
                    workspace = DecodeWorkspace(model, vocab, memory[j:j + 1], mask[j:j + 1], model.token_atoms,
                                                DRAWS, model.config.max_len, "sample", graph_chunk=CHUNK)
                    workspace.capture(remains)
                    elapsed["capture_s"] += perf_counter() - tick
                else:
                    workspace.update_memory(memory[j:j + 1], mask[j:j + 1])
                tick = perf_counter()
                seed = int.from_bytes(blake2b(f"writer-benchmark:{qids[i]}".encode(), digest_size=8).digest(), "little")
                tokens[i], logp[i], steps, _ = draw(workspace, None, remains, None, seed)
                elapsed["draw_s"] += perf_counter() - tick
                positions += steps * DRAWS
            print(json.dumps({"decoded": lo + n, "positions": positions, **elapsed}), flush=True)
    np.save(out / "tokens.npy", tokens)
    np.save(out / "logp.npy", logp)
    attempted = np.zeros(len(rows), dtype=np.uint16)
    attempted[todo] = DRAWS
    rows.select("qid").with_columns(draws=pl.Series(attempted)).write_parquet(out / "draws.parquet")
    return {"request_sha256": digest(request), "checkpoint_sha256": A_HASH, "step": 15000,
            "files": {n: digest(out / n) for n in ("tokens.npy", "logp.npy", "draws.parquet")},
            "vocab": list(vocab.tokens), "queries": len(rows), "supported": len(todo), "positions": positions,
            "autocast_dtype": str(dtype), "matmul_precision": torch.get_float32_matmul_precision(),
            "path_reduction_dtype": str(logp.dtype), "load_s": load_s,
            "device_peak_gib": torch.cuda.max_memory_allocated() / 2**30, **elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "decode"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--request", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with Scope() as scope:
        if args.stage == "prepare":
            result = prepare(args.frozen, args.out)
        else:
            result = decode(args.request, args.checkpoint, args.out)
    result.update(scope=scope.report(), main=process())
    (args.out / f"{args.stage}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
