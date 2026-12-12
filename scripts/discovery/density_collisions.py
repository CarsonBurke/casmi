"""Exact V5 spelling classes on the occupied development shortlist, with no answer tape.

Run with python -m scripts.discovery.density_collisions while the grouped preparation
is present. For later replays, audit(**load(projection)) also accepts the signed
in-memory Inputs produced by density_inputs.inputs(vocab, 162).
No class or slot identity is exported. All reported rank effects are counterfactual.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.metric import MAX_RANK, expected_rr
from scripts.discovery import system_policy

ROOT = Path("data/tmp/discovery_density_inputs_20261211")
PREP = "f32c8ef004988237938c3f1ad2a04d02defe3768c66f0e81d4bd4891620fa5b4"
# C-order array bytes from jobs 37707 and 37334. A new archive must reproduce
# every binding below. No score or private eligibility array is loaded here.
PINS = {
    "slot_owner": "aaf333de8a7e468e9189a6551124a330510cdf846685f8d168da760385a34192",
    "tokens": "12602d6f1241203ea5f0e5c04ff5e6df6ca0ca7f31f2722492cd837be8f56d76",
    "formula": "8725e635aba2aea66d8c01a215a5d29beb16cce2b5d30268022e1e9d3d30b27b",
    "length": "301e7a5c5157b1760f2d65e9ea78e039ddbfa332cf4ff78aaff752e4943bbeea",
    "keys": "52f1019ce9b62746f1db3dd6a7f6681106e5246999039d0ef44294c173df1045",
    "channel": "7f7e199a64129098af93aec7e8e83d8e0e628d468955204bb3aff528ab6585b4",
}


def code(x):
    """Group exact fixed-width rows, including every byte of the padded spelling."""
    x = np.ascontiguousarray(x)
    require(x.ndim == 2 and x.shape[1] > 0 and x.dtype.kind in "iu", "invalid row type")
    packed = x.view(np.dtype((np.void, x.dtype.itemsize * x.shape[1]))).ravel()
    return np.unique(packed, return_inverse=True)[1].ravel()


def restore(slot_owner, length, owner, formula, index):
    """Expand only represented slots. Never gather a missing index at -1."""
    n, m = len(slot_owner), len(owner)
    require(
        slot_owner.shape == length.shape == index.shape == (n,)
        and owner.shape == (m,)
        and formula.shape == (m, 16)
        and slot_owner.dtype == length.dtype == index.dtype == owner.dtype == np.int64
        and formula.dtype == np.int16,
        "unexpected projection axes",
    )
    live = length > 0
    take = index[live]
    require(
        np.all(length >= 0)
        and np.all(index[~live] == -1)
        and np.array_equal(np.unique(take), np.arange(m))
        and np.array_equal(owner[take], slot_owner[live])
        and len(np.unique(code(np.column_stack((owner, formula))))) == m,
        "bad formula grouping",
    )
    f = np.zeros((n, 16), np.int16)
    f[live] = formula[take]
    return f


def prepared():
    from casmi.receipt import file_digest

    meta = json.loads(system_policy.authenticated(ROOT / "prep.json", PREP))

    def read(name):
        path = ROOT / (name + ".npy")
        require(not path.is_symlink() and file_digest(path) == meta["files"][path.name], "changed tape")
        return np.load(path, mmap_mode="r", allow_pickle=False)

    owner, tokens, length = map(read, ("slot_owner", "tokens", "length"))
    formula = restore(owner, length, read("owner"), read("formula"), read("index"))
    return owner, tokens, length, formula


def load(projection=None):
    from scripts.discovery import choice_inputs
    from scripts.discovery.choice_observations import slot_hash

    if projection is None:
        owner, tokens, length, formula = prepared()
    else:
        require(
            projection.slot_sha == system_policy.SLOTS and projection.uid_hash == system_policy.ORDER,
            "wrong in-memory projection",
        )
        owner, tokens, length = projection.owner, projection.tokens, projection.length
        formula = projection.formula
    ids, d, all_keys, tab, _ = choice_inputs.inputs()
    keys = tab["mk"].to_numpy().astype(str)
    channel = np.where(tab["writer_rank"].is_null(), 0, np.where(tab["score"].is_null(), 2, 1)).astype(
        np.uint8
    )
    opaque = sorted(hashlib.sha256(f"v33.raw.1/{u}".encode()).hexdigest()[:20] for u in ids)
    require(
        tokens.dtype == np.uint8
        and tokens.shape == (34615, 162)
        and owner.dtype == length.dtype == np.int64
        and owner.shape == length.shape == (34615,)
        and formula.dtype == np.int16
        and formula.shape == (34615, 16)
        and len(opaque) == 845
        and system_policy.sha("\n".join(opaque).encode()) == system_policy.ORDER
        and slot_hash(tab["uid"], keys) == system_policy.SLOTS
        and np.array_equal(system_policy.align(ids, opaque)[d.owner[d.retain]], owner)
        and ids.gather(d.owner[d.retain]).equals(tab["uid"])
        and np.array_equal(keys, all_keys[d.retain]),
        "changed query or key order",
    )
    arrays = dict(slot_owner=owner, tokens=tokens, length=length, formula=formula, keys=keys, channel=channel)
    for name, value in arrays.items():
        require(system_policy.sha(np.ascontiguousarray(value)) == PINS[name], f"changed {name} projection")
    return arrays


def widths(owner, label):
    group = code(np.column_stack((owner, label)))
    return np.bincount(group)[group]


def histogram(values):
    bins, counts = np.unique(values, return_counts=True)
    return {int(k): int(n) for k, n in zip(bins, counts, strict=True)}


def classes(owner, width):
    """Count unresolved rival pairs and the class histogram without pair matrices."""
    mult = histogram(width)
    require(all(m > 0 and count % m == 0 for m, count in mult.items()), "partial class")
    hist = {m: count // m for m, count in mult.items()}
    return dict(
        owners_tied=len(np.unique(owner[width > 1])),
        slots_tied=int((width > 1).sum()),
        pairs=int((width - 1).sum() // 2),
        class_count=sum(hist.values()),
        sizes=hist,
    )


def rewards(better, width):
    """Tie block directly after 'better' slots. Width includes the nominated key."""
    require(
        np.issubdtype(width.dtype, np.integer)
        and np.issubdtype(better.dtype, np.integer)
        and width.shape == better.shape
        and (width > 0).all()
        and (better >= 0).all(),
        "invalid tie block",
    )
    first, last = better + 1, better + width
    return {
        "first": (better == 0) / width,
        "hit25": np.clip(MAX_RANK - better, 0, width) / width,
        "rr25": expected_rr(better, width - 1),
        "rr25_pessimistic": (last <= MAX_RANK) / last,
        "rr25_optimistic": (first <= MAX_RANK) / first,
    }


def losses(owner, width, live, policy):
    """Deficits against perfect retained identification, weighted equally over owners.

    The class oracle knows the class and nothing about ordering inside it. Bounds
    vary the unknown target key independently per owner. Missing keys either get
    zero (abstain), their own class first (indicator), or share the tail (append).
    """
    require(policy in ("abstain", "indicator", "append"), "unknown missing policy")
    n = np.bincount(owner)
    require(np.all(n > 0), "sparse owner labels")
    above = np.zeros(len(width), np.int64)
    if policy == "append":
        above[~live] = np.bincount(owner[live], minlength=len(n))[owner[~live]]
    result = {}
    for metric, values in rewards(above, width).items():
        if policy == "abstain":
            values[~live] = 0
        loss = 1 - values
        lo, hi = np.ones(len(n)), np.zeros(len(n))
        np.minimum.at(lo, owner, loss)
        np.maximum.at(hi, owner, loss)
        result[metric] = dict(
            low=float(lo.mean()),
            uniform=float((np.bincount(owner, weights=loss) / n).mean()),
            high=float(hi.mean()),
        )
    return result


def alternatives(a, b):
    """Count labels in a that have multiple distinct b values, ignoring repeated pairs."""
    distinct = np.unique(np.column_stack((a, b)), axis=0)
    count = np.bincount(distinct[:, 0])
    return dict(
        distinct=int((count > 0).sum()),
        multiple=int((count > 1).sum()),
        maximum=int(count.max(initial=0)),
    )


def audit(*, slot_owner, length, formula, tokens, keys, channel):
    owner = slot_owner
    live = length > 0
    n = len(owner)
    starts = np.flatnonzero(np.r_[True, np.diff(owner) != 0])
    require(
        n > 0
        and tokens.ndim == formula.ndim == 2
        and keys.shape == owner.shape == length.shape == channel.shape == (n,)
        and keys.dtype.kind == "U"
        and all(system_policy.KEY.fullmatch(k) for k in keys)
        and tokens.shape[0] == formula.shape[0] == n
        and np.all((channel >= 0) & (channel <= 2))
        and np.array_equal(np.sort(owner[starts]), np.arange(len(starts)))
        and np.all((length == 0) | ((length >= 3) & (length <= tokens.shape[1])))
        and np.array_equal(tokens != 0, np.arange(tokens.shape[1]) < length[:, None])
        and (tokens[live, 0] == 1).all()
        and (tokens[live, length[live] - 1] == 2).all()
        and np.array_equal(formula.any(axis=1), live),
        "invalid slot projection",
    )
    key_id = np.unique(keys, return_inverse=True)[1].ravel()
    require(np.all(widths(owner, key_id) == 1), "duplicate metric key within owner")
    size = np.bincount(owner)
    available = np.bincount(owner[live], minlength=len(size))
    ordinals = np.arange(1, n + 1) - np.repeat(starts, np.diff(np.r_[starts, n]))
    missing = ~live
    result = dict(
        owners=len(size),
        slots=n,
        supported=int(live.sum()),
        pairs=int((size * (size - 1) // 2).sum()),
        supported_pairs=int((available * (available - 1) // 2).sum()),
        missing=dict(
            count=int(missing.sum()),
            per_owner=histogram(size - available),
            by_channel=np.bincount(channel[missing], minlength=3).tolist(),
            by_ordinal=histogram(ordinals[missing]),
            supported_below_limit=int((available < MAX_RANK).sum()),
            min_supported=int(available.min()),
            tail_top25_positions=int(np.minimum(size - available, np.maximum(0, MAX_RANK - available)).sum()),
            represented_elsewhere=int(np.isin(key_id[missing], key_id[live]).sum()),
        ),
    )
    f = code(formula)
    t = code(tokens)
    full = code(np.column_stack((f, t)))
    result["across_owners"] = {
        "key_to_token": alternatives(key_id[live], t[live]),
        "key_to_formula": alternatives(key_id[live], f[live]),
        "token_to_key": alternatives(t[live], key_id[live]),
        "joint_to_key": alternatives(full[live], key_id[live]),
    }
    complete = widths(owner, full)
    result["supported_classes"] = {
        "formula": classes(owner[live], widths(owner, f)[live]),
        "tokens": classes(owner[live], widths(owner, t)[live]),
        "joint": classes(owner[live], complete[live]),
    }
    result["missing"]["classes"] = classes(owner[missing], complete[missing])
    result["all_indicator_classes"] = classes(owner, complete)
    result["loss"] = {p: losses(owner, complete, live, p) for p in ("abstain", "indicator", "append")}
    prefix = {}
    for k in (16, 32, 64, 96, 128):
        if k >= tokens.shape[1]:
            continue
        label = code(np.column_stack((f, code(tokens[:, :k]))))
        w = widths(owner, label)
        prefix[k] = classes(owner[live], w[live])
        prefix[k]["rr25_loss"] = losses(owner, w, live, "abstain")["rr25"]
    result["prefix"] = prefix
    return result


if __name__ == "__main__":
    from casmi.usage import Scope, process

    with Scope() as scope:
        report = audit(**load())
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    print(process(), scope.report())
