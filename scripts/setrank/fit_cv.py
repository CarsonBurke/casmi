"""Fit matched row and attention rankers with five grouped outer folds on CUDA.

The CPU pack owns reader qualification and family closure. Fold f tests
groups f and calibrates on (f + 1) % 5. The three remaining groups fit the
model. Calibration and external reads always retain their original slates.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from casmi.cuda_graph import capture, compiled, eager
from casmi.receipt import file_digest, receipt, write
from casmi.setrank import SetRank
from casmi.setrank_features import MAX_CANDIDATES

FEATURES = ("readers", "candidates", "spectrum", "formula", "similarity", "relations")
NAME_FIELDS = ("reader_names", "candidate_names", "spectrum_names")
N_FOLDS = 5


@dataclass(frozen=True)
class Panel:
    arrays: tuple[np.ndarray, ...]
    names: tuple[tuple[str, ...], ...] | None

    @property
    def formulas(self) -> np.ndarray:
        return self.arrays[3]

    @property
    def shape(self) -> tuple[int, int]:
        return self.formulas.shape

    @property
    def widths(self) -> tuple[int, int, int]:
        return tuple(x.shape[-1] for x in self.arrays[:3])

    @classmethod
    def from_npz(cls, pack) -> Panel:
        arrays = tuple(pack[name] for name in FEATURES)
        readers, candidates, spectrum, formula, similarity, relations = arrays
        if formula.ndim != 2 or not np.issubdtype(formula.dtype, np.signedinteger):
            raise ValueError("formula must contain two-dimensional signed integer slot codes")
        n, k = formula.shape
        if n == 0 or not 1 <= k <= MAX_CANDIDATES or (formula < -1).any():
            raise ValueError("formula must contain queries with valid slot codes and a supported list width")
        for name, array, prefix in zip(FEATURES[:3], arrays[:3], ((n, k), (n, k), (n,)), strict=True):
            if array.dtype != np.float32 or array.shape[:-1] != prefix:
                raise ValueError(f"{name} must be float32 with leading shape {prefix}")
        for name, array in zip(FEATURES[4:], (similarity, relations), strict=True):
            if array.dtype != np.uint8 or array.shape != (n, k, k):
                raise ValueError(f"{name} must be uint8 with shape {(n, k, k)}")
        if readers.shape[-1] == 0:
            raise ValueError("a pack must supply at least one reader channel")
        panel = cls(arrays, None)
        fields = [name for name in NAME_FIELDS if name in pack]
        if fields:
            if len(fields) != len(NAME_FIELDS):
                raise ValueError("a named feature schema must specify all three name arrays")
            names = []
            for field, width in zip(NAME_FIELDS, panel.widths, strict=True):
                array = pack[field]
                if array.shape != (width,) or array.dtype.kind != "U":
                    raise ValueError(f"{field} must be a Unicode array with {width} entries")
                labels = tuple(array.tolist())
                if len(set(labels)) != width or any(not name for name in labels):
                    raise ValueError(f"{field} needs unique, nonempty channel names")
                names.append(labels)
            panel = cls(arrays, tuple(names))
        return panel

    def to_device(self, device: torch.device) -> tuple[Tensor, ...]:
        return tuple(torch.from_numpy(array).to(device) for array in self.arrays)


@dataclass(frozen=True)
class Training:
    panel: Panel
    target: np.ndarray
    folds: np.ndarray
    fit_valid: np.ndarray

    @classmethod
    def load(cls, path: Path) -> Training:
        with np.load(path, allow_pickle=False) as src:
            panel = Panel.from_npz(src)
            target, folds, fit_valid = (src[name] for name in ("target", "folds", "fit_valid"))
        n, k = panel.shape
        for name, array in (("target", target), ("folds", folds)):
            if array.shape != (n,) or not np.issubdtype(array.dtype, np.signedinteger):
                raise ValueError(f"{name} must be a signed integer query vector")
        if np.unique(folds).tolist() != list(range(N_FOLDS)):
            raise ValueError("fold assignments must represent all five groups")
        if fit_valid.shape != (N_FOLDS, n, k) or fit_valid.dtype != np.bool_:
            raise ValueError("fit_valid must be one boolean candidate mask per outer fold")
        if ((target < -1) | (target >= k)).any():
            raise ValueError("target must identify an actual slot or use -1 for omitted")
        present = np.flatnonzero(target >= 0)
        if (panel.formulas[present, target[present]] < 0).any():
            raise ValueError("a truth target points into padding")
        fit = cls(panel, target, folds, fit_valid)
        for outer in range(N_FOLDS):
            ids = fit.fit_rows(outer)
            positives = ids[target[ids] >= 0]
            if not fit_valid[outer, positives, target[positives]].all():
                raise ValueError(f"fold {outer} masks a fit truth instead of a rival")
            if not (fit_valid[outer, ids] & (panel.formulas[ids] >= 0)).any():
                raise ValueError(f"fold {outer} has no nonempty fit slate")
        return fit

    def fit_rows(self, outer: int) -> np.ndarray:
        return np.flatnonzero((self.folds != outer) & (self.folds != (outer + 1) % N_FOLDS))

    def informative_fit_rows(self, outer: int) -> np.ndarray:
        ids = self.fit_rows(outer)
        # Empty fit slates have only the omitted outcome, so their loss and
        # gradient are zero even when a nominal truth lies outside the slate.
        return ids[(self.fit_valid[outer, ids] & (self.panel.formulas[ids] >= 0)).any(axis=1)]


def load_transfer(path: Path, training: Panel) -> Panel:
    with np.load(path, allow_pickle=False) as src:
        panel = Panel.from_npz(src)
    if training.names is None or panel.names != training.names:
        raise ValueError("external and fit packs need identical ordered feature names")
    return panel


def batches(order: np.ndarray, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Pad the last batch with one known valid query, setting its added weights to zero."""
    unpadded = order.size
    if unpadded == 0:
        raise ValueError("no rows to batch")
    needed = (-unpadded) % batch_size
    if needed:
        order = np.pad(order, (0, needed), mode="edge")
    live = np.arange(order.size) < unpadded
    return order.reshape(-1, batch_size), live.reshape(-1, batch_size)


def training_plans(fit: Training, epochs: int, batch_size: int) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(0)
    return [
        tuple(np.concatenate(parts) for parts in zip(
            *(batches(rng.permutation(indices), batch_size) for _ in range(epochs)), strict=True,
        ))
        for indices in (fit.informative_fit_rows(outer) for outer in range(N_FOLDS))
    ]


def standardization(x: Tensor, visible: Tensor) -> tuple[Tensor, Tensor]:
    finite = torch.isfinite(x) & visible[..., None]
    axes = tuple(range(x.ndim - 1))
    count = finite.sum(dim=axes).clamp_min(1)
    center = torch.where(finite, x, 0).sum(dim=axes) / count
    centered = torch.where(finite, x - center, 0)
    variance = centered.square().sum(dim=axes) / count
    scale = torch.where(variance > 1e-12, variance.rsqrt(), 1)
    return center, scale


def fold_standardization(features: tuple[Tensor, ...], indices: Tensor, valid: Tensor) -> tuple[Tensor, ...]:
    formula = features[3][indices]
    slots = (formula >= 0) & valid[indices]
    return tuple(stat for x, visible in zip(features[:3], (slots, slots, slots.any(1)), strict=True)
                 for stat in standardization(x[indices], visible))


def forward(model: SetRank, features: tuple[Tensor, ...], stats: tuple[Tensor, ...]) -> Tensor:
    readers, candidates, spectrum = ((x - mean) * scale for x, mean, scale in
                                    zip(features[:3], stats[::2], stats[1::2], strict=True))
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        return model(readers, candidates, spectrum, *features[3:])


class Fitter:
    """One fixed-shape, compiled training graph per architecture."""

    def __init__(self, model: SetRank, data: tuple[Tensor, ...], labels: Tensor, batch_size: int, lr: float,
                 *, compile_steps: bool):
        self.model, self.data, self.labels = model, data, labels
        device = labels.device
        self.indices = torch.empty(batch_size, dtype=torch.long, device=device)
        self.live = torch.empty(batch_size, dtype=torch.bool, device=device)
        self.visible = torch.empty_like(data[3], dtype=torch.bool)
        widths = (x.shape[-1] for x in data[:3])
        self.stats = tuple(torch.empty(width, device=device) for width in widths for _ in range(2))
        self.initial = [parameter.detach().clone() for parameter in model.parameters()]
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05,
                                          fused=True, capturable=True)
        self.loss = compiled(self._loss, variants=1, fullgraph=True) if compile_steps else self._loss
        self.read = compiled(self._read, variants=2, fullgraph=True) if compile_steps else self._read
        self.graph = None

    def _loss(self, indices: Tensor, live: Tensor, visible: Tensor, stats: tuple[Tensor, ...]) -> Tensor:
        readers, candidates, spectrum, formula, similarity, relations = (x[indices] for x in self.data)
        formula = torch.where(visible[indices], formula, -1)
        inputs = (readers, candidates, spectrum, formula, similarity, relations)
        logits = forward(self.model, inputs, stats)
        losses = F.cross_entropy(logits, self.labels[indices], reduction="none")
        return (losses * live).sum() / live.sum()

    def _read(self, features: tuple[Tensor, ...], stats: tuple[Tensor, ...]) -> Tensor:
        return forward(self.model, features, stats)

    def _step(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.loss(self.indices, self.live, self.visible, self.stats)
        loss.backward()
        self.optimizer.step()

    @torch.no_grad()
    def set_fold(self, indices: Tensor, visible: Tensor) -> None:
        self.visible.copy_(visible)
        for storage, fitted in zip(self.stats, fold_standardization(self.data, indices, visible), strict=True):
            storage.copy_(fitted)
        if self.graph is not None:
            for parameter, initial in zip(self.model.parameters(), self.initial, strict=True):
                parameter.copy_(initial)
            for state in self.optimizer.state.values():
                for buffer in state.values():
                    buffer.zero_()

    def _load_batch(self, indices: Tensor, live: Tensor) -> None:
        self.indices.copy_(indices)
        self.live.copy_(live)

    def train(self, indices: Tensor, live: Tensor) -> None:
        start = 0
        if self.graph is None:
            # Lazy compilation and Adam allocation consume the first two real
            # steps. Use the same schedule in every outer fold.
            stream = torch.cuda.Stream(device=self.labels.device)
            start = min(2, len(indices))
            for ids, keep in zip(indices[:start], live[:start], strict=True):
                self._load_batch(ids, keep)
                eager(self._step, stream)
            self.graph = capture(self._step)
        for ids, keep in zip(indices[start:], live[start:], strict=True):
            self._load_batch(ids, keep)
            self.graph.replay()

    @torch.no_grad()
    def score(self, features: tuple[Tensor, ...], rows: np.ndarray, present: np.ndarray) -> Tensor:
        device = self.labels.device
        k = features[3].shape[1]
        logits = torch.full((len(rows), k + 1), -torch.inf, device=device)
        logits[:, -1] = 0
        keep = np.flatnonzero(present[rows])
        if keep.size:
            selected, _ = batches(rows[keep], len(self.indices))
            resident = torch.as_tensor(selected, device=device)
            decoded = [self.read(tuple(x[ids] for x in features), self.stats) for ids in resident]
            logits[torch.as_tensor(keep, device=device)] = torch.cat(decoded)[:len(keep)]
        return logits


def fit_cv(fit: Training, transfer: Panel | None, *, epochs: int, batch_size: int, width: int,
           heads: int, lr: float, compile_steps: bool) -> tuple[dict[str, np.ndarray], dict]:
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    data = fit.panel.to_device(device)
    external = transfer.to_device(device) if transfer is not None else None
    fit_visible = torch.from_numpy(fit.fit_valid).to(device)
    plans = [(torch.as_tensor(indices, device=device), torch.as_tensor(live, device=device))
             for indices, live in training_plans(fit, epochs, batch_size)]
    positive = np.where(fit.target < 0, fit.panel.shape[1], fit.target)
    targets = torch.as_tensor(positive, dtype=torch.long, device=device)
    present = (fit.panel.formulas >= 0).any(axis=1)
    if transfer is not None:
        external_rows = np.arange(transfer.shape[0])
        external_present = (transfer.formulas >= 0).any(1)
    output, metrics = {}, {}
    shared_initial = None
    for arm, layers in (("row", 0), ("set", 2)):
        torch.manual_seed(0)
        model = SetRank(*fit.panel.widths, width=width, heads=heads, layers=layers)
        if shared_initial is None:
            shared_initial = {name: value.clone() for name, value in model.state_dict().items()}
        else:
            model.load_state_dict(shared_initial, strict=False)
        torch.cuda.reset_peak_memory_stats(device)
        fitter = Fitter(model.to(device), data, targets, batch_size, lr, compile_steps=compile_steps)
        n, k = fit.panel.shape
        calibration = torch.empty((n, k + 1), device=device)
        test = torch.empty_like(calibration)
        transfer_predictions = []
        train_events = []
        start = time.perf_counter()
        for outer, (plan, live) in enumerate(plans):
            train_ids = torch.as_tensor(fit.informative_fit_rows(outer), device=device)
            fitter.set_fold(train_ids, fit_visible[outer])
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
            fitter.train(plan, live)
            end.record()
            train_events.append((begin, end))
            for sink, fold in ((test, outer), (calibration, (outer + 1) % N_FOLDS)):
                rows = np.flatnonzero(fit.folds == fold)
                sink[torch.as_tensor(rows, device=device)] = fitter.score(data, rows, present)
            if external is not None:
                transfer_predictions.append(fitter.score(external, external_rows, external_present))
        output[f"{arm}_test"] = test.cpu().numpy()
        output[f"{arm}_calibration"] = calibration.cpu().numpy()
        if transfer_predictions:
            output[f"{arm}_external"] = torch.stack(transfer_predictions).cpu().numpy()
        metrics[arm] = {
            "elapsed_seconds": time.perf_counter() - start,
            "training_stream_seconds_by_fold": [a.elapsed_time(b) / 1000 for a, b in train_events],
            "allocated_peak_bytes": torch.cuda.max_memory_allocated(device),
        }
        print(json.dumps({arm: metrics[arm]}), flush=True)
        del fitter
    return output, metrics


def save_outputs(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            np.savez(tmp, **arrays)
            tmp.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--external", type=Path)
    p.add_argument("--external-guard", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", default=16, type=int)
    p.add_argument("--batch-size", default=64, type=int)
    p.add_argument("--width", default=32, type=int)
    p.add_argument("--heads", default=4, type=int)
    p.add_argument("--lr", default=2e-3, type=float)
    p.add_argument("--compile-steps", default=True, action=argparse.BooleanOptionalAction)
    args = p.parse_args()
    if min(args.epochs, args.batch_size, args.width, args.heads) <= 0 or not 0 < args.lr < 1:
        p.error("epochs, batch size, width, heads and learning rate must be positive")
    if args.width % args.heads:
        p.error("width must be a multiple of heads")
    if not torch.cuda.is_available():
        p.error("SetRank CV requires CUDA")
    if args.out.suffix != ".npz":
        p.error("--out must name an .npz score archive")
    if bool(args.external) != bool(args.external_guard):
        p.error("an external pack requires a matched acquisition-guard receipt")
    fit = Training.load(args.pack)
    transfer = load_transfer(args.external, fit.panel) if args.external else None
    config = dict(epochs=args.epochs, batch_size=args.batch_size, width=args.width, heads=args.heads, lr=args.lr,
                  compile_steps=args.compile_steps)
    inputs = {"fit": args.pack}
    if args.external:
        guard = json.loads(args.external_guard.read_text())
        for role, pack in (("np500_queries", args.pack), ("h1_queries", args.external)):
            if guard["binding"]["inputs"][role] != file_digest(pack.with_suffix(".queries.parquet")):
                p.error(f"external acquisition-guard receipt does not bind {role}")
        for role, pack in (("np500_pack", args.pack), ("h1_pack", args.external)):
            if guard["binding"]["inputs"][role] != file_digest(pack):
                p.error(f"external acquisition-guard receipt does not bind {role}")
        if guard["exact_copies"] or guard["equal_count_copy_scans"] or guard["processed_copies"]:
            p.error("external acquisition guard found fit copies")
        inputs.update(external=args.external, external_guard=args.external_guard)
    binding = receipt(inputs, config)
    arrays, metrics = fit_cv(fit, transfer, **config)
    save_outputs(args.out, arrays)
    write(args.out.with_suffix(".json"), {
        "binding": binding, "metrics": metrics, "reader_names": fit.panel.names,
        "fit_queries": [len(fit.informative_fit_rows(outer)) for outer in range(N_FOLDS)],
        "logit_order": "original pack rows, omission last; external axis 0 is outer fold",
    })


if __name__ == "__main__":
    main()
