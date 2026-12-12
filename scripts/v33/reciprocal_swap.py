"""Development-only reciprocal audit for the 35964 derangements.

Run by path under cpujob with CASMI_SRC=$P/src and PYTHONPATH=$P:$P/src:$PWD
where P is the absolute 15e36b13b tree. The CLI reads only the registered
development shards and runs fixed metadata controls. A future reader can
pass audit() an in-memory callback that returns four aligned logit rows per
head, with priors cleared. No answers go into its bags.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from casmi.v33 import bilateral_pairformer as pair
from casmi.v33 import joint_forward_pairformer as joint
from scripts.v33.swap_decomposition import LIVE_CTX, SEED, _Recorder

Bag = joint.JointBagSpec
Reader = Callable[[tuple[Bag, ...]], Mapping[str, np.ndarray]]


@dataclass(frozen=True)
class Offers:
    bag: Bag
    keys: tuple[str, ...]
    formulas: tuple[str, ...]

    @classmethod
    def blind(cls, b: Bag, keys: Sequence[str], formulas: Sequence[str]) -> Offers:
        n = len(b.cand_mc_rows)
        if len(keys) != n or len(set(keys)) != n or not all(keys) or len(formulas) != n:
            raise ValueError("Missing, duplicated or misaligned candidate keys")
        if (
            b.ctx_feat is None
            or b.ctx_feat.shape != (n, 24)
            or b.cand_phys_extra is None
            or b.cand_phys_extra.shape != (n, 12)
        ):
            raise ValueError("Expected candidate-aligned Arm A observations")
        hidden = replace(b, target=-1, owner_id="", fold_id=-1, weight=1.0, bag_formula="", cand_ik14=None)
        return cls(hidden, tuple(keys), tuple(formulas))


def common(x: Offers, y: Offers) -> tuple[tuple[str, ...], tuple[Bag, ...]]:
    """Align exact common graphs before identifying either answer. Never insert a candidate."""
    if set(x.bag.scan_ids) & set(y.bag.scan_ids):
        raise ValueError("Reused scan")
    li = {k: i for i, k in enumerate(x.keys)}
    ri = {k: i for i, k in enumerate(y.keys)}
    keys = tuple(
        k
        for k in sorted(li.keys() & ri.keys())
        if x.formulas[li[k]]
        and x.formulas[li[k]] == y.formulas[ri[k]]
        and x.bag.cand_mc_rows[li[k]] == y.bag.cand_mc_rows[ri[k]] >= 0
    )
    if len(keys) < 2:
        return keys, ()
    # The old formula integers are local to each bag. Restore grouping
    # from actual candidate formulas, never from the owner's bag_formula.
    _, ids = np.unique([x.formulas[li[k]] for k in keys], return_inverse=True)

    def align(a, lookup):
        selected = joint.take_bag_candidates(a.bag, np.array([lookup[k] for k in keys]))
        return replace(selected, formula_ids=ids.copy())

    def crossed(acquisition, origin):
        ctx = acquisition.ctx_feat.copy()
        ctx[:, LIVE_CTX] = origin.ctx_feat[:, LIVE_CTX]
        return replace(acquisition, ctx_feat=ctx, is_gen=origin.is_gen)

    a, b = align(x, li), align(y, ri)
    # B's scans, templates and extras with A's route, then vice versa.
    return keys, (a, b, crossed(b, a), crossed(a, b))


def contrast(scores: np.ndarray, ids: np.ndarray, a: int, b: int) -> dict[str, float]:
    """Separate the A-minus-B score intercept, acquisition effect and source effect."""
    s = np.asarray(scores, dtype=np.float64)
    n = len(ids)
    if s.shape != (4, n) or not np.isfinite(s).all():
        raise ValueError("Expected four complete finite logit rows")
    if not (0 <= a < n and 0 <= b < n and a != b and ids[a] == ids[b]):
        raise ValueError("Need distinct same-formula answers in the common slate")
    peers = ids == ids[a]

    def auc(i, j):
        rivals = s[i, peers & (np.arange(n) != j)]
        return float(
            (np.count_nonzero(rivals < s[i, j]) + 0.5 * np.count_nonzero(rivals == s[i, j])) / len(rivals)
        )

    x, y, y_at_x, x_at_y = s[:, a] - s[:, b]
    return {
        "original_auc": 0.5 * (auc(0, a) + auc(1, b)),
        "swapped_auc": 0.5 * (auc(1, a) + auc(0, b)),
        "swapped_fixed_route_auc": 0.5 * (auc(2, a) + auc(3, b)),
        "correct_reversal": float(x > 0 > y),
        "wrong_reversal": float(x < 0 < y),
        "pair_tied": float(x == 0 or y == 0),
        "positive_assignment": float(x > y),
        "absolute_intercept": abs(x + y) / 2,
        "exchange": (x - y) / 2,
        "acquisition": (x - y_at_x + x_at_y - y) / 4,
        "route": (x - x_at_y + y_at_x - y) / 4,
    }


def controls(views: tuple[Bag, ...]) -> dict[str, np.ndarray]:
    ctx = np.stack([b.ctx_feat for b in views])
    literature = ctx[:2, :, 7].mean(0)
    return {
        "fixed_literature": np.broadcast_to(literature, (4, len(literature))),
        "catalogue": 1.0 - ctx[:, :, 0],
        "seed_similarity": ctx[:, :, 22],
    }


class _Edges(_Recorder):
    def __init__(self, bags, keys):
        super().__init__(bags, keys)
        self.edges = Counter()

    def _record(self, b):
        src = self.by_scans[tuple(b.scan_ids)]
        self.edges[tuple(sorted((b.owner_id, src.owner_id)))] += 1
        return super()._record(b)


def _alignment(left: Offers, right: Offers, a: str, b: str, m: dict, n: dict) -> dict[str, int]:
    """Overlapping diagnostics on a pair already known to contain both answer keys."""
    d = {(left.keys.index(k), right.keys.index(k)) for k in (a, b)}
    values = {
        "answer_row_differs": any(left.bag.cand_mc_rows[i] != right.bag.cand_mc_rows[j] for i, j in d),
        "answer_formula_differs": any(left.formulas[i] != right.formulas[j] for i, j in d),
        "answer_formula_missing": any(not left.formulas[i] or not right.formulas[j] for i, j in d),
        "different_answer_formulas": left.formulas[left.keys.index(a)] != right.formulas[right.keys.index(b)],
    }
    if "smiles" in m and "smiles" in n:
        values["answer_drawing_differs"] = any(m["smiles"][i] != n["smiles"][j] for i, j in d)
    return {k: int(v) for k, v in values.items()}


def audit(bags: Sequence[Bag], meta: Sequence[dict], reader: Reader = controls) -> dict:
    """Collapse repeats, then use disjoint owners in lexical order. Never select on scores."""
    offers = {
        b.owner_id: Offers.blind(b, m["metric_keys"], m["formulas"]) for b, m in zip(bags, meta, strict=True)
    }
    graph = _Edges(bags, [m["metric_keys"] for m in meta])
    metadata = {b.owner_id: m for b, m in zip(bags, meta, strict=True)}
    joint.audit_joint_same_formula_swap(graph, bags, None, None, n_perms=3, batch_size=2, seed=SEED)
    counts = Counter(directed=sum(graph.edges.values()), distinct=len(graph.edges))
    used = set()
    formulas = set()
    widths = []
    results = []
    for x, y in sorted(graph.edges):
        left, right = offers[x], offers[y]
        keys, views = common(left, right)
        # Grading support only. No knowledge of the targets above this line
        # beyond the historical gate's original grouping and eligibility.
        a = left.keys[graph.by_owner[x].target]
        b = right.keys[graph.by_owner[y].target]
        if a == b or a not in right.keys or b not in left.keys:
            continue
        counts["both_directed"] += graph.edges[x, y]
        counts["both_distinct"] += 1
        counts["shared_keys"] += len(set(left.keys).intersection(right.keys))
        counts["shared_aligned"] += len(keys)
        counts.update(_alignment(left, right, a, b, metadata[x], metadata[y]))
        if a not in keys or b not in keys:
            continue
        i, j = keys.index(a), keys.index(b)
        ids = views[0].formula_ids
        if ids[i] != ids[j]:
            continue
        counts["aligned_distinct"] += 1
        if x in used or y in used:
            continue
        used.update((x, y))
        counts["owner_disjoint"] += 1
        counts["both_have_templates"] += int(all(bool(v.templates) for v in views[:2]))
        counts["route_changed"] += int(
            not np.array_equal(views[0].ctx_feat[:, LIVE_CTX], views[1].ctx_feat[:, LIVE_CTX])
        )
        origin = np.stack([w.ctx_feat[[i, j], 0] for w in views[:2]])
        counts["answer_source_changed"] += int(np.any(origin[0] != origin[1]))
        counts["both_answers_always_catalogue"] += int(np.all(origin == 0))
        formulas.add(left.formulas[left.keys.index(a)])
        widths.append(len(keys))
        predictions = reader(views)
        if not predictions or (results and predictions.keys() != results[0].keys()):
            raise ValueError("Missing or inconsistent score heads")
        results.append({name: contrast(scores, ids, i, j) for name, scores in predictions.items()})
    if not results:
        raise ValueError("No comparable same-formula answers on common slates")
    return {
        "counts": dict(counts),
        "formulas": len(formulas),
        "median_width": float(np.median(widths)),
        "allow_promotion": False,
        "means": {
            head: {k: float(np.mean([r[head][k] for r in results])) for k in fields}
            for head, fields in results[0].items()
        },
    }


def development() -> dict:
    from scripts.v33.verify_blind_split import ARM_A_SHA256, _check_hash, _check_shards

    _check_hash(Path(joint.__file__), "b2fa504511ecdb0b7b457c413f582502d8629de014ed3b79bbb1fcb5c0a71991")
    _check_hash(Path(pair.__file__), "9f27863324c0868995b16f2e6b88cc100aa99b430a2099bed61742fd856f2023")
    from scripts.v33.eval_joint_v33_panel import load_bags_and_meta, validate_panel_bags

    root = Path("data/tmp/v33_blind_20261211")
    manifest = root / "manifest.json"
    _check_hash(manifest, ARM_A_SHA256)
    shards = sorted((root / "dev").glob("*.pt"))
    _check_shards(shards, json.loads(manifest.read_bytes())["dev_sha256"], "development")
    bags, meta = load_bags_and_meta(shards)
    validate_panel_bags(bags, meta, k_cap=128)
    report = audit(bags, meta)
    if report["counts"]["directed"] != 3696 or report["counts"]["both_directed"] != 248:
        raise ValueError("Different development derangements or support")
    return report


if __name__ == "__main__":
    from casmi.usage import process

    print(json.dumps(dict(development(), usage=process()), indent=2, allow_nan=False))
