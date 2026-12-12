"""Source-tree relation inference on supplied V34 evidence and authenticated weights.

Use score() on a projected grid, or LiveRelation on a complete raw or packed
roster. The latter supplies the three V34 controls and relation_* slot means
from one Forward call per nonempty block. No asset or historical grid lookup.
The registered issuer's Python dependencies are required at runtime. This
issues scores only. The staged reader and CSV contract exclude relation arms.
"""

from __future__ import annotations

import hashlib
import io
from pickle import UnpicklingError

import numpy as np
import torch

from casmi.v34 import serving
from casmi.v35 import grid, ranking, relational
from scripts.v35 import live_reader, relation_fit, relation_issue

SCORES = tuple("relation_" + name for name in relational.ARMS)


def load(weights_bytes: bytes, sha256: str, device: str | torch.device) -> dict[str, relational.Relation]:
    """Load all three fitted arms from bytes pinned by the caller before decoding."""
    if type(weights_bytes) is not bytes or hashlib.sha256(weights_bytes).hexdigest() != sha256:
        raise ValueError("Wrong relation weights digest")
    try:
        weights = torch.load(io.BytesIO(weights_bytes), map_location="cpu", weights_only=True)
    except (EOFError, UnpicklingError, RuntimeError, IndexError) as exc:
        raise ValueError("Invalid relation weights archive") from exc
    if not isinstance(weights, dict) or tuple(weights) != relational.ARMS:
        raise ValueError("Wrong relation model roster")
    models = {}
    with torch.random.fork_rng(devices=[]):
        for arm, state in weights.items():
            model = relational.Relation(arm)
            relation_fit._state(model, state)
            if any(
                t.dtype != torch.float32 or not t.is_contiguous() or t.requires_grad for t in state.values()
            ):
                raise ValueError(f"Invalid fitted tensors for {arm}")
            model.load_state_dict(state, strict=True)
            models[arm] = model.to(device=device, dtype=torch.float64).eval().requires_grad_(False)
    return models


def score(models, data, device: str | torch.device) -> dict[str, np.ndarray]:
    """Restore local, paired and recycled logits to the projected scan-major rows."""
    if tuple(models) != relational.ARMS or any(
        not isinstance(m, relational.Relation)
        or m.arm != arm
        or m.training
        or any(p.dtype != torch.float64 or p.requires_grad for p in m.parameters())
        for arm, m in models.items()
    ):
        raise ValueError("Expected frozen double relation models")
    scores, _ = relation_issue.predict(models, data, device)
    return scores


class LiveRelation(live_reader.LiveReader):
    """Use the live reader's raw observation packing and owner binding unchanged."""

    def __init__(self, raw, weights_bytes: bytes, sha256: str):
        self.raw = raw
        self.models = load(weights_bytes, sha256, raw.device)

    def _score_block(self, out, block, store, spectra):
        raw = self.raw
        evidence = live_reader._host(
            raw._score_unique(
                raw.model,
                store,
                spectra,
                block.ids,
                block.rows,
                raw.device,
                graph_first=True,
                fragments=131071,
                instances=511,
            )
        )
        stride = len(spectra.kept)
        block.write(out, evidence, stride, raw.issuer, raw._projection)
        data, order = grid.project(block, evidence, stride)
        del evidence
        for arm, values in score(self.models, data, raw.device).items():
            # The V34 aggregate also preserves repeated drawings and zero-scan NaNs.
            out["relation_" + arm][block.slots] = raw._projection.aggregate(values, block.off, order)

    def score_packed(
        self,
        store,
        spectra,
        scan_groups,
        slot_owner,
        slot_rows,
        *,
        keys=None,
        direct=None,
        challenger="relation_recycled",
        limit=25,
    ) -> live_reader.Result:
        """Score all arms. Supply aligned Direct scores and canonical keys to exchange ranks.

        Use ranking.order for comparisons. Tied challengers inherit incumbent order.
        Owners without scans retain that order. Repeats are allowed for score-only calls.
        """
        groups = tuple(scan_groups)
        out, blocks = serving.plan(store, spectra, groups, slot_owner, slot_rows)
        owners = np.asarray(slot_owner, dtype=np.int64)
        rows = np.asarray(slot_rows, dtype=np.int64)
        start, slots = live_reader._layout(groups, owners, rows)
        if (keys is None) != (direct is None):
            raise ValueError("Supply canonical keys and Direct scores together")
        if challenger not in SCORES + serving.SCORES:
            raise ValueError("Unknown challenger arm")
        incumbent = None
        if keys is not None:
            keys = np.asarray(keys, dtype=object)
            direct = np.asarray(direct)
            if keys.shape != slots.shape or direct.shape != slots.shape:
                raise ValueError("Expected one key and Direct score per slot")
            incumbent = ranking.validate(start, keys[slots], direct[slots], limit)
            order = np.argsort(rows, kind="stable")
            if ((np.diff(rows[order]) == 0) & (keys[order[:-1]] != keys[order[1:]])).any():
                raise ValueError("Conflicting canonical keys for one drawing row")
        out.update({arm: np.full(len(slots), np.nan) for arm in SCORES})
        for block in blocks:
            if len(block.ids):
                self._score_block(out, block, store, spectra)
        ranked = None
        if incumbent is not None:
            ranked = live_reader._rank(incumbent, slots, out[challenger], out["n_scans"] > 0)
        return live_reader.Result(out, ranked)
