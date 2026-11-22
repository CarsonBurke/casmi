"""Exercise a real guarded forward update, checkpoint selection and resume on CPU."""

from __future__ import annotations

import argparse
import json
import warnings
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader

from casmi import optim, receipt, usage
from casmi.cuda_graph import GraphedStep
from casmi.forward import refit, train
from casmi.molstore import MolStore


class CpuBatch:
    def __init__(self, shape, device):
        self.buf = torch.zeros(shape.layout()[1], dtype=torch.uint8, device=device)
        self.views = shape.views(self.buf)

    def load(self, buf):
        self.buf.copy_(buf)


class CpuTorch:
    cuda = SimpleNamespace(is_bf16_supported=lambda **_: True, is_initialized=lambda: False,
                           get_rng_state=torch.get_rng_state, set_rng_state=torch.set_rng_state)
    device = staticmethod(lambda _: torch.device("cpu"))

    def __getattr__(self, name):
        return getattr(torch, name)


def eager_init(self, batch, *args, **kwargs):
    self.batch, self.graph = batch, None


def eager_call(self, buf):
    self.batch.load(buf)
    self._prepare()
    self._body()


def cpu_loader(*args, **kwargs):
    kwargs["pin_memory"] = False
    return DataLoader(*args, **kwargs)


def small_rows(prepared: refit.PreparedFit) -> tuple[np.ndarray, pl.DataFrame]:
    path = prepared.data / "corpus/spectra_store/meta.parquet"
    meta = pl.read_parquet(path, columns=["spec_id", "mol_id", "n_peaks"])
    owners = meta["mol_id"].to_numpy()
    store = MolStore(prepared.data / "molstore/corpus")
    atoms = np.diff(store.atom_off)[owners]
    frag = np.diff(store.frag_off)[owners]
    usable = (atoms >= 4) & (atoms <= 12) & (frag >= 4) & (frag <= 64) & (meta["n_peaks"].to_numpy() >= 8)
    train_rows = prepared.train[usable[prepared.train]]
    val_rows = prepared.selection[usable[prepared.selection]]
    a = train_rows[np.argmax(frag[train_rows])]
    b = val_rows[np.argmin(frag[val_rows])]
    rows = np.array([a, b], dtype=np.int64)
    return rows, meta[rows].with_columns(pl.Series("spectrum_row", rows))


def run(prepared: Path, out: Path) -> dict:
    original = refit.PreparedFit.open(prepared)
    rows, meta = small_rows(original)
    recipe = original.manifest["recipe"] | {
        "model": original.manifest["recipe"]["model"] | {
            "d_model": 32, "n_layers": 1, "n_heads": 4, "attn_pool_heads": 2, "d_pair": 16,
        },
        "epochs": 2.0, "pair_budget": 25000, "row_len": 64, "chunk_len": 64,
        "spectra_per_mol": 1, "max_peaks": 12, "workers": 0,
    }
    fit = replace(original, train=rows[:1], selection=rows[1:],
                  binding={"cpu_fixture": original.binding["guarded_forward"], "rows": rows.tolist()},
                  manifest=original.manifest | {"recipe": recipe})

    @contextmanager
    def one_update():
        yield lambda: True

    with ExitStack() as stack:
        for owner, name, fn in (
            (refit.PreparedFit, "open", lambda _: fit),
            (train, "torch", CpuTorch()),
            (train, "StaticBatch", CpuBatch),
            (train, "compile_static", lambda model, _: model),
            (train, "DataLoader", cpu_loader),
            (GraphedStep, "__init__", eager_init),
            (GraphedStep, "__call__", eager_call),
            (optim, "_normuon_step", optim._normuon_update),
        ):
            stack.enter_context(patch.object(owner, name, fn))
        stack.enter_context(warnings.catch_warnings())
        warnings.filterwarnings("ignore", message="User provided device_type of 'cuda'")
        with patch.object(refit, "yield_signal", one_update):
            if refit.run_slice(prepared, out, 1) != refit.YIELD_EXIT:
                raise ValueError("the first fixture lease did not yield at a durable checkpoint")
        last = out / "last.pt"
        first = torch.load(last, map_location="cpu", weights_only=False)
        fit.require_resume(first)
        if first["status"] != "paused" or first["step"] != 1 or len(first["evaluations"]) != 1:
            raise ValueError("the first fixture lease did not record the real update and validation")
        if refit.run_slice(prepared, out, 2) != 0:
            raise ValueError("the fixture resume did not reach a terminal selection")

    final = torch.load(last, map_location="cpu", weights_only=False)
    fit.require_resume(final)
    best = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    if (torch.cuda.is_initialized() or final["status"] != "completed"
            or final["step"] != 2 or len(final["evaluations"]) != 2
            or not np.isfinite(best["selection_value"]) or best["split_binding"] != fit.binding
            or not any(not torch.equal(final["model"][name], value) for name, value in first["model"].items())
            or not all(state["state"] for state in final["opt"])):
        raise ValueError("resumed forward fixture did not make a finite, durable model update and selection")
    return {
        "spectra": meta.to_dicts(), "prepared": original.binding["guarded_forward"],
        "paused_step": first["step"], "completed_step": final["step"], "evaluations": final["evaluations"],
        "best_step": best["step"], "best_selection_value": best["selection_value"],
        "outputs": {name: receipt.file_digest(out / name)
                    for name in ("last.pt", "best.pt", "run_state.json", "leases/001.json", "leases/002.json")},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    with usage.Scope(whole=True) as scope:
        report = run(args.prepared.resolve(), args.out.resolve())
    receipt.write(args.out / "proof.json", report | {"scope": scope.report(), "source": receipt.source_digests()})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
