"""Issue the registered Direct and open-support policies without the answer tape."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import tempfile
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import numpy as np


def align(uid, offered):
    """Return offsets into a possibly permuted, complete set of opaque owner IDs."""
    lookup = {token: i for i, token in enumerate(offered)}
    wanted = [hashlib.sha256(f"v33.raw.1/{u}".encode()).hexdigest()[:20] for u in uid]
    if not (len(lookup) == len(offered) == len(wanted) and lookup.keys() == set(wanted)):
        raise ValueError("Different owner axes or duplicate owner")
    return np.fromiter((lookup[token] for token in wanted), dtype=np.int64, count=len(wanted))


DEPTH = 25
RESERVE = 0.05
ORDER = "a3e26f59e7a3cf978eaf7d5e9309be54b4f668dc3b240e8fa14d3f60a30af051"
SLOTS = "1cf1dad892570a00198bd3e2438dae51bab089320c4846d6294d7433569f224c"
INCUMBENT = "6c7711bf34deef1c9b35de0ecdbcdb638370b3e79eb89549af399cf72969b79c"
QUERY = "527e90bf7f1462c9aab735eee377608f2a2b5bff9b8db4fa5d405f1666d14a8e"
DONORS = "63d2ead3ec12c34a8ccab1a0f992de1dfd257d17b689feb4d0439a460d1ffe77"
OUTPUT = Path("data/tmp/discovery_system_policy_20261211")
ASSEMBLY = Path("data/tmp/discovery_system_assembly_20261211")
KEY = re.compile("[A-Z]{14}")
ARMS = (
    "direct",
    "direct_library",
    "assembly",
    "mixture",
    "mixture_library",
    "confirm",
    "new_only",
    "tail",
    "interleave",
)


def validate_key(k):
    if not isinstance(k, str) or not KEY.fullmatch(k):
        raise ValueError("Invalid canonical metric key")


def logits(keys, scores):
    values = np.asarray(scores, dtype=np.float64)
    if values.shape != (len(keys),) or not np.isfinite(values).all():
        raise ValueError("Missing, invalid or non-finite logits")
    return dict(zip(keys, values.tolist(), strict=True))


def ordered(values):
    return sorted(values, key=lambda k: (-values[k], k))


def log_share(values, mass):
    """Keep the full support, including tails too small to exponentiate."""
    if not values:
        return {}
    peak = max(values.values())
    total = math.fsum(math.exp(value - peak) for value in values.values())
    offset = math.log(mass) - math.log(total)
    return {key: (value - peak) + offset for key, value in values.items()}


def _precision_order(direct, offered, active):
    """Recompute competing near ties from source logits, before the first normalization."""

    def exp_shift(values):
        shift = Decimal(max(values.values()))
        return {k: Fraction((Decimal(x) - shift).exp()) for k, x in values.items()}

    with localcontext() as ctx:
        ctx.prec = 80
        d, a = exp_shift(direct), exp_shift(offered)
        reserve = Fraction(str(RESERVE))
        # Multiply by the two common denominators. Equal rational ballot
        # weights (e.g. .95 / 190 and .05 / 10) then compare exactly.
        left, right = (1 - reserve) * sum(a.values()), reserve * sum(d.values())
        scores = {
            k: left * d.get(k, 0) + right * (a[k] if k in active else 0) for k in d.keys() | active.keys()
        }
        return ordered(scores)[:DEPTH]


def merge(d, a, *, shared=True, novel=True, sources=None):
    combined = d.copy()
    for key, value in a.items():
        if key in d:
            if shared:
                combined[key] = np.logaddexp(d[key], value)
        elif novel:
            combined[key] = value
    rank = ordered(combined)
    if sources is not None:
        direct, offered = sources
        active = {k: x for k, x in offered.items() if (shared if k in direct else novel)}
        for x, y in zip(rank, rank[1:], strict=False):
            if combined[x] - combined[y] <= 1e-12 and (direct.get(x), active.get(x)) != (
                direct.get(y),
                active.get(y),
            ):
                return _precision_order(direct, offered, active)
    return rank[:DEPTH]


def interleave(incumbent, novel):
    """Consume in blocks of four incumbent positions and one distinct offer."""
    result = []
    for i in range(max((len(incumbent) + 3) // 4, len(novel))):
        result.extend(incumbent[4 * i : 4 * i + 4])
        result.extend(novel[i : i + 1])
        if len(result) >= DEPTH:
            break
    return result[:DEPTH]


def row(keys, direct, library, assembly_keys, joint):
    """Produce unique, unpadded system lists. Drawing aliases have already spent a source slot."""
    if len(keys) == 0 or len(set(keys)) != len(keys):
        raise ValueError("Empty or duplicated Direct support")
    if len(assembly_keys) != DEPTH or len(joint) != DEPTH:
        raise ValueError("Expected exactly 25 assembly positions")
    for key in keys:
        validate_key(key)
    d, lib = logits(keys, direct), logits(keys, library)
    first = {}
    for key, value in zip(assembly_keys, joint, strict=True):
        if key is not None and key != "":
            validate_key(key)
            first.setdefault(key, value)
    offered = logits(first, list(first.values()))
    base, control = ordered(d), ordered(lib)
    new = [key for key in offered if key not in d]
    left, right = log_share(d, 1 - RESERVE), log_share(offered, RESERVE)
    alt = log_share(lib, 1 - RESERVE)
    return dict(
        direct=base[:DEPTH],
        direct_library=control[:DEPTH],
        assembly=list(offered),
        mixture=merge(left, right, sources=(d, offered)) if offered else base[:DEPTH],
        mixture_library=merge(alt, right, sources=(lib, offered)) if offered else control[:DEPTH],
        confirm=merge(left, right, novel=False, sources=(d, offered))
        if d.keys() & offered.keys()
        else base[:DEPTH],
        new_only=merge(left, right, shared=False, sources=(d, offered)) if new else base[:DEPTH],
        tail=base[: DEPTH - 1] + new[:1] if new else base[:DEPTH],
        interleave=interleave(base, new),
    )


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def unique(pairs):
    if len(pairs) != len(dict(pairs)):
        raise ValueError("Duplicate claim in release")
    return dict(pairs)


def authenticated(source, digest):
    raw = source.read_bytes()
    if sha(raw) != digest:
        raise ValueError(f"Unexpected digest for {source}")
    return raw


def read_assembly(root, digest):
    import polars as pl

    receipt = json.loads(authenticated(root / "release.json", digest), object_pairs_hook=unique)
    if (
        receipt["allow_promotion"] is not False
        or receipt["query"] != QUERY
        or receipt["order_sha256"] != ORDER
        or receipt["masks"] != DONORS
    ):
        raise ValueError("Different development inputs")
    binding = receipt["outputs"]["top25.parquet"]
    body = authenticated(root / "top25.parquet", binding["sha256"])
    if len(body) != binding["bytes"]:
        raise ValueError("Wrong top25 byte count")
    columns = ["molecule_id", "rank", "mk", "joint"]
    frame = pl.read_parquet(io.BytesIO(body), columns=columns)
    return frame, binding


def project(data, tape):
    """Align source positions, merge by identity, then materialize the complete policy menu."""
    uid, start, keys = data["uid"], data["start"], data["mk"]
    n = len(uid)
    if (
        uid.shape != (n,)
        or uid.dtype.kind != "U"
        or uid.tolist() != sorted(set(uid))
        or start.shape != (n,)
        or start.dtype.kind != "i"
        or not n
        or start[0] != 0
        or start[-1] >= len(keys)
        or np.any(start[1:] <= start[:-1])
        or keys.ndim != 1
        or data["direct"].shape != data["direct_library"].shape
        or keys.shape != data["direct"].shape
    ):
        raise ValueError("Broken incumbent axes")
    ends = np.r_[start[1:], len(keys)]
    owners = tape["molecule_id"].to_list()
    ids = owners[::DEPTH]
    ranks = tape["rank"]
    if (
        len(owners) != n * DEPTH
        or ids != sorted(ids)
        or owners != [k for k in ids for _ in range(DEPTH)]
        or not ranks.dtype.is_integer()
        or ranks.to_list() != list(range(1, DEPTH + 1)) * n
    ):
        raise ValueError("Broken assembly roster or rank")
    ix = align(uid, ids)
    ballots, score = tape["mk"].to_list(), tape["joint"].to_list()
    result = {arm: np.full((n, DEPTH), "", dtype="U14") for arm in ARMS}
    for i, (begin, end) in enumerate(zip(start, ends, strict=True)):
        src = slice(DEPTH * ix[i], DEPTH * (ix[i] + 1))
        joint = score[src]
        filtered = [s for key, s in zip(ballots[src], joint, strict=True) if key is not None]
        if any(s is None or not math.isfinite(s) for s in filtered):
            raise ValueError("Non-finite assembly logit")
        if any(a < b for a, b in zip(filtered, filtered[1:], strict=False)):
            raise ValueError("Assembly rankings disagree with joint score")
        menu = row(
            keys[begin:end].tolist(),
            data["direct"][begin:end],
            data["direct_library"][begin:end],
            ballots[src],
            joint,
        )
        for arm, ranking in menu.items():
            result[arm][i, : len(ranking)] = ranking
    return result


def publish(root, uid, menu, meta):
    if tuple(menu) != ARMS or root.exists():
        raise ValueError("Wrong arm order or existing policy release")
    with tempfile.TemporaryDirectory(dir=root.parent) as folder:
        stage = Path(folder)
        np.savez_compressed(stage / "predictions.npz", uid=uid, **menu)
        manifest = dict(
            meta,
            schema="casmi.discovery.system.v1",
            arms=ARMS,
            allow_promotion=False,
            predictions=sha((stage / "predictions.npz").read_bytes()),
        )
        payload = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
        (stage / "receipt.json").write_bytes(payload)
        stage.rename(root)
    return sha(payload)


def issue(digest):
    from scripts.discovery import system_incumbent as incumbent
    from scripts.discovery.choice_observations import slot_hash

    authenticated(Path(incumbent.__file__), INCUMBENT)
    tape, binding = read_assembly(ASSEMBLY, digest)
    data = incumbent.load()
    uid, keys = data["uid"], data["mk"]
    lengths = np.diff(np.r_[data["start"], len(keys)])
    ids = tape["molecule_id"].to_list()[::DEPTH]
    if (
        len(uid) != 845
        or len(keys) != 34615
        or slot_hash(np.repeat(uid, lengths), keys) != SLOTS
        or sha("\n".join(ids).encode()) != ORDER
    ):
        raise ValueError("Unexpected incumbent or assembly order")
    menu = project(data, tape)
    meta = dict(
        slots=SLOTS,
        incumbent=INCUMBENT,
        prior=incumbent.PRIOR,
        assembly=digest,
        assembly_file="top25",
        binding=binding,
        order_sha256=ORDER,
        query=QUERY,
        masks=DONORS,
        policy=sha(Path(__file__).read_bytes()),
        reserve=RESERVE,
        primary=["mixture", "direct"],
        numpy=np.__version__,
    )
    return publish(OUTPUT, uid, menu, meta)


def main():
    from casmi.usage import Scope, process

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assembly-sha", required=True)
    args = parser.parse_args()
    with Scope() as scope:
        digest = issue(args.assembly_sha)
    print(json.dumps(dict(receipt=digest, process=process(), usage=scope.report())))


if __name__ == "__main__":
    main()
