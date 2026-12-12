"""Leave both structures fixed and change the measured scan.

The auxiliary forward pass has two candidates for both queries, with no
catalogue or template side channel. Only the training sampler and loss know
the assignment. Full-slate training continues on the unmodified bags.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from casmi.e2s.kpack import PackedSpectra
from casmi.molstore import MolStore
from casmi.v33.joint_forward_pairformer import JointBagSpec, JointForwardPairformerV33


@dataclass(frozen=True, slots=True)
class Measurement:
    owner: str
    aliases: frozenset[str]
    row: int
    sid: int
    instrument: int


@dataclass(frozen=True, slots=True)
class ExchangePair:
    x: Measurement
    y: Measurement
    # Position of x's structure in the common, randomly ordered slate.
    x_col: int


def _key(key: Any) -> str:
    return str(key or "").strip().upper()[:14]


class ExchangePool:
    """Compact train-only metadata collected during the existing split audit.

    Match individual scans, never pool incompatible energies or carriers just
    because they belong to a multi-scan owner. Unrecorded collision energy
    cannot establish a match. Serving packs every library as zero, so use
    post-export source provenance for acquisition training when supplied.
    """

    def __init__(self, spectra: PackedSpectra):
        self.spectra = spectra
        self.cells: dict[tuple, list[Measurement]] = defaultdict(list)
        self.n_bags = self.n_positives = self.n_known_ce = 0

    def add(self, bag: JointBagSpec, meta: Mapping[str, Any]) -> None:
        self.n_bags += 1
        t = int(bag.target)
        if t == -1:
            return
        n = len(bag.cand_mc_rows)
        if not 0 <= t < n or not bag.owner_id or bag.cand_ik14 is None or bag.cand_mc_rows[t] < 0:
            raise ValueError("Invalid owner, identity or target for measured exchange")
        # The serving export's bag_formula can be the mode of the slate.
        # Formula ids are local to each query. Neither identifies the molecule.
        fields = [bag.cand_ik14, meta.get("formulas"), meta.get("metric_keys"), meta.get("is_true")]
        if "issued_keys" in meta:
            fields.append(meta["issued_keys"])
        if any(f is None or len(f) != n for f in fields):
            raise ValueError("Exchange requires candidate-aligned formulas, metric_keys and is_true")
        if str(meta.get("owner_id", bag.owner_id)) != str(bag.owner_id):
            raise ValueError("Exchange owner mismatch between bag and metadata")
        if "cand_ik14" in meta and tuple(meta["cand_ik14"]) != tuple(bag.cand_ik14):
            raise ValueError("Exchange candidate identities disagree with metadata")
        truth = np.asarray(meta["is_true"])
        if truth.shape != (n,) or truth[t] != 1:
            raise ValueError("Exchange target disagrees with is_true")
        self.n_positives += 1
        formula = str(meta["formulas"][t] or "").strip()
        issued = meta.get("issued_keys", meta["metric_keys"])
        if not formula or not _key(issued[t]) or not _key(bag.cand_ik14[t]):
            return
        aliases = {_key(meta.get("truth_ik14")), _key(meta.get("truth_key"))}
        aliases.update(_key(k) for k in meta.get("truth_aliases", ()))
        for i in np.flatnonzero(truth == 1):
            aliases.update((_key(issued[i]), _key(meta["metric_keys"][i]), _key(bag.cand_ik14[i])))
        aliases.discard("")
        keys = frozenset(aliases)
        sp = self.spectra
        libs = meta.get("scan_libraries")
        if libs is not None and (len(libs) != len(bag.scan_ids) or not all(libs)):
            raise ValueError("Exchange requires aligned scan libraries")
        for i, s in enumerate(bag.scan_ids):
            sid = int(s)
            if not 0 <= sid < len(sp.kept) or not sp.kept[sid]:
                raise ValueError("Exchange scan missing from PackedSpectra")
            ce = tuple(float(v) for v in np.ravel(sp.ce[sid]) if v > 0 and math.isfinite(v))
            if not ce:
                continue
            domain = int(sp.domain_id[sid])
            inst = domain if bag.scan_instrument_ids is None else int(bag.scan_instrument_ids[i])
            lib, aid, z = int(sp.lib_id[sid]), int(sp.adduct_id[sid]), int(sp.charge[sid])
            if min(domain, inst, lib, aid) < 0 or not z:
                continue
            source = libs[i] if libs is not None else lib
            cell = (formula, source, domain, inst, aid, z, ce)
            self.cells[cell].append(Measurement(bag.owner_id, keys, int(bag.cand_mc_rows[t]), sid, inst))
            self.n_known_ce += 1

    def roster(self, seed: int) -> list[ExchangePair]:
        """Resample measured peers each epoch with at most one pair per owner.

        Visit smaller cells first to avoid consuming a scarce match in a large
        cell. Never enumerate all pairs in a populous formula.
        """
        rng = random.Random(seed)
        cells = [c for c in self.cells.values() if len(c) > 1]
        rng.shuffle(cells)
        cells.sort(key=len)
        owners: set[str] = set()
        aliases: set[str] = set()
        rows: set[int] = set()
        scans: set[int] = set()
        pairs = []
        for cell in cells:
            pending = None
            for y in rng.sample(cell, len(cell)):
                if y.owner in owners or y.row in rows or y.sid in scans or not aliases.isdisjoint(y.aliases):
                    continue
                if pending is None:
                    pending = y
                    continue
                x = pending
                if (
                    x.owner == y.owner
                    or x.row == y.row
                    or x.sid == y.sid
                    or not x.aliases.isdisjoint(y.aliases)
                ):
                    continue
                pairs.append(ExchangePair(x, y, rng.randrange(2)))
                for side in (x, y):
                    owners.add(side.owner)
                    rows.add(side.row)
                    scans.add(side.sid)
                    aliases.update(side.aliases)
                pending = None
        if not pairs:
            raise ValueError(
                f"No acquisition-matched exchange pairs in {self.n_bags} train bags "
                f"({self.n_positives} positives, {self.n_known_ce} eligible scans)"
            )
        rng.shuffle(pairs)
        return pairs


def exchange_inputs(pairs: Sequence[ExchangePair]) -> list[JointBagSpec]:
    """Only measured scans and a common set of graph rows enter the model."""
    bags = []
    for pair in pairs:
        rows = (pair.x.row, pair.y.row)
        if pair.x_col:
            rows = rows[::-1]
        for obs in (pair.x, pair.y):
            bags.append(
                JointBagSpec(
                    cand_mc_rows=np.asarray(rows, dtype=np.int64),
                    formula_ids=np.zeros(2, dtype=np.int64),
                    scan_ids=np.array([obs.sid], dtype=np.int64),
                    scan_instrument_ids=np.array([obs.instrument], dtype=np.int64),
                )
            )
    return bags


def _balance_loss(response: torch.Tensor, intercept: torch.Tensor) -> torch.Tensor:
    """Excess NLL of distinct winners, with the assignment response held fixed.

    At response u and shared preference v the probability of different
    independent choices is cosh(u)/(cosh(u)+cosh(v)). Divide by its maximum
    over v. The loss is log1p((sinh(v/2)/cosh(u/2))**2). Work in log space
    to avoid overflow at large margins and cancellation near balance.

    Detaching u is essential. Otherwise a *wrong* confident assignment can
    lower this loss by becoming even more confident.
    """
    u = response.detach().abs()
    v = intercept.abs()
    log_tail = (-torch.expm1(-v)).clamp_min(torch.finfo(v.dtype).tiny).log()
    return F.softplus(v - u + 2 * (log_tail - F.softplus(-u))).mean()


def exchange_terms(
    ll_phys: torch.Tensor,
    x_cols: Sequence[int],
    *,
    temperature: float = 1.0,
    include_balance: bool = False,
) -> dict[str, torch.Tensor]:
    """Two proper binary log losses and a separate assignment contrast.

    For single-query margins a,b the assignment margin is a+b. Any additive
    graph preference and any additive query difficulty cancel in that sum.
    Both individual decisions require min(a,b)>0. Keep one-sided wins visible.
    """
    if not x_cols or ll_phys.shape != (2 * len(x_cols), 2) or any(c not in (0, 1) for c in x_cols):
        raise ValueError("Expected one binary orientation per pair and two logits per scan")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Exchange temperature must be finite and positive")
    logits = ll_phys.float().reshape(-1, 2, 2)
    sign = logits.new_tensor([1 - 2 * c for c in x_cols]) / temperature
    a = sign * (logits[:, 0, 0] - logits[:, 0, 1])
    b = sign * (logits[:, 1, 1] - logits[:, 1, 0])
    margin = a + b
    both = (a > 0) & (b > 0)
    terms = {
        "single_ce": (F.softplus(-a) + F.softplus(-b)).mean() * 0.5,
        "exchange_ce": F.softplus(-margin).mean(),
        "margin": margin.mean(),
        "wrong_or_tied": (margin <= 0).float().mean(),
        "one_sided": ((margin > 0) & ~both).float().mean(),
        "both_correct": both.float().mean(),
    }
    if include_balance:
        intercept = (a - b) * 0.5
        terms["balance"] = _balance_loss(margin * 0.5, intercept)
        terms["abs_intercept"] = intercept.detach().abs().mean()
    return terms


class ExchangeEpoch:
    """Spread a shuffled roster over an epoch by ordinary training bag count.

    Apply a mean over the pairs due at an optimizer update, after ordinary
    gradient accumulation and its tail rescaling. Sparse rosters can leave
    some updates unchanged. Chunking only bounds memory, it does not change
    the loss denominator or oversample owners with many scans.
    """

    def __init__(self, pool: ExchangePool, seed: int):
        self.seed = seed
        self.n_bags = pool.n_bags
        self.n_positives = pool.n_positives
        self.pairs = pool.roster(seed)
        self.used = self.updates = 0
        self.sums: dict[str, torch.Tensor] = {}

    def backward(
        self,
        model: JointForwardPairformerV33,
        ms: MolStore,
        spectra: PackedSpectra,
        *,
        processed_bags: int,
        w_single: float,
        w_exchange: float,
        w_balance: float = 0.0,
        batch_pairs: int,
        temperature: float,
        use_bf16: bool,
    ) -> None:
        stop = (processed_bags * len(self.pairs) + self.n_bags - 1) // self.n_bags
        if not self.used <= stop <= len(self.pairs) or batch_pairs < 1:
            raise ValueError("Invalid exchange progress or chunk size")
        if self.used == stop:
            return
        dev = next(model.parameters()).device
        # Preserve the ordinary trajectory's candidate sampling and dropout
        # streams for the no-auxiliary and paired-only ablations.
        devices = [dev.index] if dev.type == "cuda" else []
        seed = self.seed + self.used
        generator = torch.Generator().manual_seed(seed)
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.default_generators[dev.index].manual_seed(seed)
            for start in range(self.used, stop, batch_pairs):
                chunk = self.pairs[start : min(start + batch_pairs, stop)]
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    scores = model(
                        exchange_inputs(chunk),
                        ms,
                        spectra,
                        generator=generator,
                        k_grad_override=2,
                        clear_priors=True,
                    )["ll_phys"]
                terms = exchange_terms(
                    scores, [p.x_col for p in chunk], temperature=temperature, include_balance=bool(w_balance)
                )
                loss = w_single * terms["single_ce"] + w_exchange * terms["exchange_ce"]
                if w_balance:
                    loss = loss + w_balance * terms["balance"]
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite exchange loss")
                (loss * (len(chunk) / (stop - self.used))).backward()
                for k, val in terms.items():
                    self.sums[k] = self.sums.get(k, 0.0) + val.detach() * len(chunk)
        self.used = stop
        self.updates += 1

    def report(self) -> dict[str, int | float]:
        return {
            "train_bags": self.n_bags,
            "positives": self.n_positives,
            "eligible_pairs": len(self.pairs),
            "pairs": self.used,
            "updates": self.updates,
            **{k: float(v / self.used) for k, v in self.sums.items()},
        }
