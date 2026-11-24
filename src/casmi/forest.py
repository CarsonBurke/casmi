"""LightGBM tree-ensemble prediction on the GPU, bit for bit equal to `lightgbm.Booster.predict`'s raw score.

`casmi.rank.predict` scores each pool row by five fold boosters of 600 trees: about 20,000 node visits a row, 1.1e11
for the 5.6M-row test pool. LightGBM walks them on the CPU (Kaggle's 4 vCPUs: 725 s, and 817 s for the guided pool,
of the T4 run's 3.3 h). Here one Triton program walks a block of rows through every tree, with the trees' node arrays
read from cache and the rows' features gathered as each node needs them; the work is gathers and compares, seconds on
a T4.

Equality with LightGBM (`Tree::Predict` and `GBDT::PredictRaw`, v4):
  - features reach the trees as doubles, a value with |v| <= kZeroThreshold (1e-35) as 0 (the C API keeps a row's
    nonzero entries only, as (index, value) pairs over a zero-filled row; kZeroThreshold is the float 1e-35f,
    1.0000000180025095e-35 as a double, and it is a split threshold too);
  - a numerical node sends NaN to 0 unless its missing type is NaN; a missing value (NaN for missing type NaN, zero
    for missing type Zero) goes to the default child, any other value left when value <= threshold (thresholds parsed
    from the model file's text, which LightGBM reads to the nearest double, as Python does);
  - a categorical node sends NaN and negative values right, and an integer category (truncated) left when its bit is
    set in the node's bitset;
  - the raw score is 0.0 plus each tree's leaf value in tree order, in double.
That is `Booster.predict`'s output itself for an objective whose output transform is the identity (`raw_output`:
lambdarank, the rankers' objective, and the regressions); for the others (binary's sigmoid, poisson's exp, ...) it is
the `raw_score=True` output. Linear trees and multiclass models are refused rather than approximated.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

K_ZERO_THRESHOLD = float(np.float32(1e-35))  # LightGBM's kZeroThreshold (meta.h): `1e-35f`, a float widened to double
# Objectives LightGBM's ConvertOutput leaves alone: their predict() is the raw score.
RAW_OUTPUT = {"lambdarank", "rank_xendcg", "regression", "regression_l1", "huber", "fair", "quantile", "mape"}
CATEGORICAL, DEFAULT_LEFT = 1, 2  # decision_type bits; missing type in bits 2-3
MISSING_NONE, MISSING_ZERO, MISSING_NAN = 0, 1, 2


@dataclass
class Forest:
    """A booster's trees as padded arrays (trees, nodes): split feature, threshold, decision type, children (a leaf as
    ~leaf, LightGBM's encoding), leaf values (trees, leaves), each tree's depth, and the categorical bitsets (one
    concatenated uint32 array, a node's words at `cat_lo[threshold]` .. `cat_lo[threshold + 1]`, offsets absolute)."""

    feature: np.ndarray
    threshold: np.ndarray
    decision: np.ndarray
    left: np.ndarray
    right: np.ndarray
    leaf: np.ndarray
    depth: np.ndarray
    cat_bounds: np.ndarray
    cat_bits: np.ndarray
    names: list[str]
    objective: str

    @property
    def trees(self) -> int:
        return len(self.depth)

    @property
    def raw_output(self) -> bool:
        """Whether `Booster.predict` returns the raw score (the objective has no output transform)."""
        return self.objective.split()[0] in RAW_OUTPUT if self.objective else False


def _array(block: dict[str, str], key: str, dtype) -> np.ndarray:
    return np.array(block[key].split(), dtype=dtype) if key in block and block[key] else np.zeros(0, dtype)


def load(path: Path | str) -> Forest:
    """The trees of a LightGBM text model file."""
    return parse(Path(path).read_text(), str(path))


def from_booster(booster) -> Forest:
    """The trees of an in-memory `lightgbm.Booster` (its model text: thresholds and leaf values at full precision, so
    a saved and reloaded model scores the same)."""
    return parse(booster.model_to_string(), "booster")


def parse(text: str, path: str = "model") -> Forest:
    """The trees of a LightGBM model's text."""
    head, _, body = text.partition("\nTree=")
    header = dict(line.split("=", 1) for line in head.splitlines() if "=" in line)
    if header.get("num_class", "1") != "1" or header.get("num_tree_per_iteration", "1") != "1":
        raise ValueError(f"{path}: only single-output models")
    if "average_output" in head.splitlines():  # boosting=rf: LightGBM divides the sum by the iteration count
        raise ValueError(f"{path}: an averaged (random forest) model")
    blocks = []
    for chunk in re.split(r"\nTree=", "Tree=" + body.split("\nend of trees")[0]):
        block = dict(line.split("=", 1) for line in chunk.splitlines() if "=" in line)
        if block.get("is_linear", "0") != "0":
            raise ValueError(f"{path}: linear trees are not supported")
        blocks.append(block)
    nodes = max(max(int(b["num_leaves"]) - 1, 1) for b in blocks)
    leaves = max(int(b["num_leaves"]) for b in blocks)
    n = len(blocks)
    feature = np.zeros((n, nodes), np.int32)
    threshold = np.zeros((n, nodes), np.float64)
    decision = np.zeros((n, nodes), np.int32)
    left = np.full((n, nodes), -1, np.int32)
    right = np.full((n, nodes), -1, np.int32)
    leaf = np.zeros((n, leaves), np.float64)
    depth = np.zeros(n, np.int32)
    bounds, bits = [0], []
    for t, b in enumerate(blocks):
        k = int(b["num_leaves"])
        leaf[t, :k] = [float(v) for v in b["leaf_value"].split()]
        if k == 1:
            continue  # a single leaf: depth 0, the walk never moves
        m = k - 1
        feature[t, :m] = _array(b, "split_feature", np.int32)
        threshold[t, :m] = [float(v) for v in b["threshold"].split()]
        decision[t, :m] = _array(b, "decision_type", np.int32)
        left[t, :m] = _array(b, "left_child", np.int32)
        right[t, :m] = _array(b, "right_child", np.int32)
        if int(b.get("num_cat", "0")):
            base = len(bounds) - 1  # this tree's categorical nodes index its own boundaries
            tb = _array(b, "cat_boundaries", np.int64)
            words = _array(b, "cat_threshold", np.uint32)
            cat = (decision[t, :m] & CATEGORICAL) != 0
            threshold[t, :m][cat] += base  # a categorical node's threshold is its bitset's index
            bounds.extend((len(bits) + tb[1:]).tolist())
            bits.extend(words.tolist())
        # Depth by walking from the root.
        stack, deepest = [(0, 1)], 1
        while stack:
            node, d = stack.pop()
            deepest = max(deepest, d)
            for child in (left[t, node], right[t, node]):
                if child >= 0:
                    stack.append((int(child), d + 1))
        depth[t] = deepest
    names = header["feature_names"].split()
    return Forest(feature, threshold, decision, left, right, leaf, depth, np.array(bounds, np.int64),
                  np.array(bits if bits else [0], np.uint32), names, header.get("objective", ""))


def rungs(forest: Forest, ladder=None) -> np.ndarray:
    """A ladder of tree counts (increasing, positive, at most the forest's trees; None: all of them) as int32."""
    ends = np.array([forest.trees] if ladder is None else list(ladder), np.int64)
    if not len(ends) or ends[0] < 1 or (np.diff(ends) <= 0).any() or ends[-1] > forest.trees:
        raise ValueError(f"ladder: increasing tree counts in 1..{forest.trees}, got {ends.tolist()}")
    return ends.astype(np.int32)


def predict_numpy(forest: Forest, x: np.ndarray, ladder=None) -> np.ndarray:
    """The reference walk in numpy (rows vectorised, trees in order): LightGBM's raw score, for tests. With `ladder`,
    (len(ladder), rows): the score at each tree count, summed as `casmi.rank.predict_ladder` sums it (each rung's trees
    from 0.0, then added to the running total)."""
    ends = rungs(forest, ladder)
    x = np.asarray(x, np.float64)
    x = np.where(np.abs(x) <= K_ZERO_THRESHOLD, 0.0, x)
    out = np.zeros((len(ends), len(x)))
    total, seg, j = np.zeros(len(x)), np.zeros(len(x)), 0
    rows = np.arange(len(x))
    for t in range(ends[-1]):
        node = np.zeros(len(x), np.int64)
        for _ in range(forest.depth[t]):
            live = node >= 0
            nd = np.where(live, node, 0)
            v = x[rows, forest.feature[t, nd]]
            dt = forest.decision[t, nd]
            missing = (dt >> 2) & 3
            isnan = np.isnan(v)
            cat = (dt & CATEGORICAL) != 0
            # numerical
            vn = np.where(isnan & (missing != MISSING_NAN), 0.0, v)
            is_missing = ((missing == MISSING_ZERO) & (np.abs(vn) <= K_ZERO_THRESHOLD)) | ((missing == MISSING_NAN) & np.isnan(vn))
            with np.errstate(invalid="ignore"):
                go_left = np.where(is_missing, (dt & DEFAULT_LEFT) != 0, vn <= forest.threshold[t, nd])
            # categorical
            iv = np.where(isnan, -1, np.trunc(np.nan_to_num(v, nan=-1.0))).astype(np.int64)
            ci = np.where(cat, forest.threshold[t, nd], 0).astype(np.int64)  # a numerical node's threshold is no index
            lo = forest.cat_bounds[np.minimum(ci, len(forest.cat_bounds) - 1)]
            hi = forest.cat_bounds[np.minimum(ci + 1, len(forest.cat_bounds) - 1)]
            w = np.where(iv >= 0, iv // 32, 0)
            inb = cat & (iv >= 0) & (w < hi - lo)
            word = forest.cat_bits[np.where(inb, lo + w, 0)]
            cat_left = inb & (((word >> (np.where(iv >= 0, iv, 0) % 32).astype(np.uint32)) & 1) == 1)
            go_left = np.where(cat, cat_left, go_left)
            nxt = np.where(go_left, forest.left[t, nd], forest.right[t, nd])
            node = np.where(live, nxt, node)
        seg += forest.leaf[t, np.where(node < 0, ~node, 0)]
        if t + 1 == ends[j]:
            total += seg
            out[j], seg, j = total, np.zeros(len(x)), j + 1
    return out if ladder is not None else out[0]


_KERNEL = None


def _kernel():
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def walk(x_ptr, idx_ptr, n_rows, n_feat, feat_ptr, thr_ptr, dec_ptr, left_ptr, right_ptr, leaf_ptr, depth_ptr,
             cb_ptr, bits_ptr, ends_ptr, n_rungs, out_ptr, n_nodes, n_leaves, ZERO: tl.constexpr,
             INDEXED: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid * BLOCK + tl.arange(0, BLOCK)
        live_row = rows < n_rows
        if INDEXED:
            base = tl.load(idx_ptr + rows, mask=live_row, other=0).to(tl.int64) * n_feat
        else:
            base = rows.to(tl.int64) * n_feat
        total = tl.zeros([BLOCK], dtype=tl.float64)
        start = 0
        for j in range(n_rungs):
            end = tl.load(ends_ptr + j)
            seg = tl.zeros([BLOCK], dtype=tl.float64)  # a rung's trees from 0.0, as one Booster.predict sums them
            for t in range(start, end):
                node = tl.zeros([BLOCK], dtype=tl.int32)
                d = tl.load(depth_ptr + t)
                for _ in range(d):
                    live = node >= 0
                    nd = tl.where(live, node, 0)
                    at = t * n_nodes + nd
                    f = tl.load(feat_ptr + at)
                    v = tl.load(x_ptr + base + f, mask=live_row, other=0.0).to(tl.float64)
                    dt = tl.load(dec_ptr + at)
                    thr = tl.load(thr_ptr + at)
                    missing = (dt >> 2) & 3
                    isnan = v != v
                    v = tl.where(tl.abs(v) <= ZERO, 0.0, v)  # the C API's zero entries (NaN compares false)
                    vn = tl.where(isnan & (missing != 2), 0.0, v)
                    is_missing = ((missing == 1) & (tl.abs(vn) <= ZERO)) | ((missing == 2) & isnan)
                    go_left = tl.where(is_missing, (dt & 2) != 0, vn <= thr)
                    cat = (dt & 1) != 0
                    iv = tl.where(isnan, -1.0, v).to(tl.int64)  # truncation toward zero, as static_cast<int>
                    ci = thr.to(tl.int64)
                    lo = tl.load(cb_ptr + ci, mask=cat & live, other=0)
                    hi = tl.load(cb_ptr + ci + 1, mask=cat & live, other=0)
                    ivp = tl.where(iv >= 0, iv, 0)
                    w = ivp // 32
                    inb = cat & live & (iv >= 0) & (w < hi - lo)
                    word = tl.load(bits_ptr + lo + w, mask=inb, other=0)
                    cat_left = inb & (((word >> (ivp % 32).to(tl.uint32)) & 1) == 1)
                    go_left = tl.where(cat, cat_left, go_left)
                    lc = tl.load(left_ptr + at)
                    rc = tl.load(right_ptr + at)
                    node = tl.where(live, tl.where(go_left, lc, rc), node)
                leaf_index = tl.where(node < 0, -node - 1, 0)
                seg += tl.load(leaf_ptr + t * n_leaves + leaf_index)
            total += seg
            tl.store(out_ptr + j.to(tl.int64) * n_rows + rows, total, mask=live_row)
            start = end

    _KERNEL = walk
    return walk


class DeviceForest:
    """A `Forest` on the GPU."""

    def __init__(self, forest: Forest, device):
        import torch

        self.forest = forest
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)  # noqa: E731
        self.feature, self.threshold, self.decision = t(forest.feature), t(forest.threshold), t(forest.decision)
        self.left, self.right, self.leaf, self.depth = t(forest.left), t(forest.right), t(forest.leaf), t(forest.depth)
        self.cat_bounds = t(forest.cat_bounds)
        self.cat_bits = t(forest.cat_bits.view(np.int32))  # bit tests read the word as raw bits
        self.device = device
        self._ends = {}  # ladder -> its tree counts on the device

    def predict(self, x, block: int = 128):
        """Raw scores (float64 tensor) of `x`, a (rows, features) float32 or float64 tensor on the device."""
        return self.predict_ladder(x, None, block=block)[0]

    def predict_ladder(self, x, ladder=None, index=None, block: int = 128):
        """(len(ladder), rows) raw scores (float64 tensor) of the rows of `x` (a (rows, features) float32 or float64
        tensor on the device; with `index`, an int32 or int64 tensor, the rows x[index]) at each tree count of
        `ladder` (None: all trees), bit for bit `casmi.rank.predict_ladder`'s increments (`predict_numpy`)."""
        import torch
        import triton

        assert x.ndim == 2 and x.shape[1] == len(self.forest.names) and x.is_contiguous()
        ends = self._ends.get(None if ladder is None else tuple(ladder))
        if ends is None:
            ends = torch.from_numpy(rungs(self.forest, ladder)).to(self.device)
            self._ends[None if ladder is None else tuple(ladder)] = ends
        n = x.shape[0] if index is None else index.shape[0]
        out = torch.empty((len(ends), n), dtype=torch.float64, device=self.device)
        if n:
            f = self.forest
            _kernel()[(triton.cdiv(n, block),)](
                x, x if index is None else index.contiguous(), n, x.shape[1], self.feature, self.threshold,
                self.decision, self.left, self.right, self.leaf, self.depth, self.cat_bounds, self.cat_bits, ends,
                len(ends), out, f.feature.shape[1], f.leaf.shape[1], ZERO=K_ZERO_THRESHOLD,
                INDEXED=index is not None, BLOCK=block)
        return out


def predict_folds(models: list, x: np.ndarray, device=None,
                  chunk: int = 1 << 20) -> np.ndarray:
    """(models, rows) raw scores of each model (a `DeviceForest`, a `Forest`, or a model file's path) on the rows of
    `x` (rows, features), equal to `np.stack([lgb.Booster(model_file=p).predict(x, raw_score=True) for p in paths])`.
    The rows go to the device `chunk` at a time. Pass `DeviceForest`s to score many matrices with one upload."""
    import torch

    forests = device_forests(models, device)
    device = forests[0].device
    out = np.empty((len(forests), len(x)), np.float64)
    for a in range(0, len(x), chunk):
        part = torch.from_numpy(np.ascontiguousarray(x[a : a + chunk])).to(device)
        for k, forest in enumerate(forests):
            out[k, a : a + len(part)] = forest.predict(part).cpu().numpy()
    return out


def device_forests(models: list[DeviceForest | Forest | Path], device=None) -> list[DeviceForest]:
    """Each model (a `DeviceForest`, a `Forest`, a model file's path or a `lightgbm.Booster`) on the device."""
    import torch

    device = device or torch.device("cuda")

    def one(m):
        if isinstance(m, DeviceForest):
            return m
        if isinstance(m, Forest):
            return DeviceForest(m, device)
        if isinstance(m, (str, Path)):
            return DeviceForest(load(m), device)
        return DeviceForest(from_booster(m), device)

    return [one(m) for m in models]


def predict_held_out(models: list, x: np.ndarray, fold: np.ndarray, ladder=None, device=None,
                     chunk: int = 1 << 20) -> np.ndarray:
    """Each row of `x` (rows, features) scored by the model of its fold (`fold`, per row, in 0..len(models)-1):
    (len(ladder), rows) float64 at each tree count of `ladder`, or (rows,) with all trees when it is None. Equal, bit
    for bit, to `casmi.rank.predict_ladder(models[f], x[fold == f], ladder)` (and to `Booster.predict(raw_score=True)`
    without a ladder). The rows go to the device `chunk` at a time; each fold reads its rows in place."""
    import torch

    forests = device_forests(models, device)
    device = forests[0].device
    fold = np.asarray(fold)
    if len(fold) != len(x) or (len(fold) and (fold.min() < 0 or fold.max() >= len(forests))):
        raise ValueError(f"fold: one per row, in 0..{len(forests) - 1}")
    n_rungs = 1 if ladder is None else len(ladder)
    out = np.empty((n_rungs, len(x)), np.float64)
    for a in range(0, len(x), chunk):
        part = torch.from_numpy(np.ascontiguousarray(x[a : a + chunk])).to(device)
        fc = fold[a : a + chunk]
        for k, forest in enumerate(forests):
            rows = np.flatnonzero(fc == k)
            if len(rows):
                idx = torch.from_numpy(rows.astype(np.int32)).to(device)
                out[:, a + rows] = forest.predict_ladder(part, ladder, index=idx).cpu().numpy()
    return out if ladder is not None else out[0]
