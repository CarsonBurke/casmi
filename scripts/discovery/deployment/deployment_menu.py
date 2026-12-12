"""Issue actual 128-way competition on permitted deployment-only measurements."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass

import numpy as np

from scripts.discovery import deployment_menu_input as source
from scripts.discovery import deployment_menu_score as score
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = source.ROOT / "ordered"


@dataclass(frozen=True, slots=True, eq=False)
class Menu:
    owners: np.ndarray
    sid: np.ndarray
    scores: np.ndarray
    sha256: str
    role = source.ROLE

    @property
    def valid(self):
        return self.sid >= 0


def validate(sid, prices, owners, depth=source.DEPTH):
    require(
        owners.dtype == np.uint32
        and (owners[1:] > owners[:-1]).all()
        and sid.dtype == np.int32
        and prices.dtype == np.float32
        and sid.shape == prices.shape == (len(owners), depth),
        "changed deployment axes",
    )
    for i in range(0, len(owners), 2048):
        ids, z = sid[i : i + 2048], prices[i : i + 2048]
        valid = ids >= 0
        order = (z[:, :-1] > z[:, 1:]) | ((z[:, :-1] == z[:, 1:]) & (ids[:, :-1] < ids[:, 1:]))
        by_id = np.sort(ids, axis=1)
        require(
            np.isfinite(z).all()
            and (ids >= -1).all()
            and not (valid[:, 1:] & ~valid[:, :-1]).any()
            and (z[~valid] == 0).all()
            and (order | ~valid[:, 1:]).all()
            and not ((by_id[:, 1:] == by_id[:, :-1]) & (by_id[:, 1:] >= 0)).any(),
            "nonfinite, duplicate, misordered or improperly padded deployment proposal",
        )


def select(bank, layout, values, skeleton, *, depth=source.DEPTH, resolve=rank.witnesses):
    """Break exact ties by physical ID. Refill every repeated canonical key before sealing."""
    n = len(bank.ids)
    require(
        depth > 0 and values.shape == (layout.offsets[-1],) and values.dtype == np.float32,
        "wrong score tape",
    )
    sid = np.full((n, depth), -1, np.int32)
    scores = np.zeros((n, depth), np.float32)
    blocked = {}
    pending = np.arange(len(layout.roster))
    # The supplied composition selects the candidate axis only. Neither a truth key
    # nor a query characteristic decides which negative structures are present.
    while len(pending):
        for j in pending:
            owner = int(layout.roster[j])
            a, b = layout.scores[j : j + 2]
            z = values[a:b]
            require(np.isfinite(z).all(), "incomplete score tape")
            p = rank.prefix(z, depth, blocked.get(owner, ()))
            sid[owner, : len(p)] = bank.sid[layout.starts[j] + p]
            scores[owner, : len(p)] = z[p]
            sid[owner, len(p) :] = -1
            scores[owner, len(p) :] = 0
        pending = set()
        ambiguous = 0
        for i in range(0, n, 4096):
            again, count = rank.repeats(sid[i : i + 4096], skeleton, resolve)
            ambiguous += count
            for local, k in again:
                owner = i + local
                j = int(np.searchsorted(layout.roster, owner))
                physical = int(sid[owner, k])
                slot = int(np.searchsorted(bank.sid, physical) - layout.starts[j])
                removed = blocked.setdefault(owner, set())
                require(
                    0 <= slot < layout.ends[j] - layout.starts[j]
                    and bank.sid[layout.starts[j] + slot] == physical
                    and slot not in removed,
                    "invalid repeated representative",
                )
                removed.add(slot)
                pending.add(j)
    widths = np.diff(layout.offsets)
    for owner, removed in blocked.items():
        widths[owner] -= len(removed)
    validate(sid, scores, bank.ids, depth)
    require(
        np.array_equal((sid >= 0).sum(1), np.minimum(widths, depth)),
        "incomplete deployment order",
    )
    stats = dict(
        owners=n,
        issued=len(layout.roster),
        comparisons=int(layout.offsets[-1]),
        retained=int((sid >= 0).sum()),
        ambiguous=ambiguous,
        removed=sum(map(len, blocked.values())),
    )
    return dict(sid=sid, scores=scores), stats


def binding(observations, tape, owners):
    return dict(
        **source.POLICY,
        schema="casmi.deployment.menus.v1",
        observations=observations,
        tape=tape,
        fit=score.rel_issue.STRUCTURE,
        owners=data.sha(owners),
        depth=source.DEPTH,
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (source, score, rank, rank.rel_issue, rank.rel_bank_keys, rank.catalogue)
        },
        issuer=data.digest(__file__),
    )


def publish(x, tape, scope):
    proof = binding(x.sha256, tape, x.owners)
    bank, layout, values = score.tape(x, tape)
    for name, pin in rank.KEY_TABLES.items():
        require(
            rank.catalogue.sha(rank.catalogue.ISO / f"{name}.npy") == pin, "changed candidate identity table"
        )
    arrays, stats = select(bank, layout, values, rank.catalogue._read("skel"))
    require(proof == binding(x.sha256, tape, x.owners), "menu provenance changed")
    return rank.publish(ROOT, proof, arrays, stats, scope), stats


def open_ordered(pin, x):
    doc = json.loads(rank.rel_issue._read(ROOT / "receipt.json", pin, 65536))
    proof = doc["binding"]
    require(proof == binding(x.sha256, proof["tape"], x.owners), "wrong ordered release")
    size = 8 * len(x.owners) * source.DEPTH + 65536
    blob = rank.rel_issue._read(ROOT / "menu.npz", doc["sha256"], size)
    with np.load(io.BytesIO(blob), allow_pickle=False) as f:
        require(set(f.files) == {"sid", "scores"}, "unknown deployment fields")
        sid, scores = f["sid"], f["scores"]
    validate(sid, scores, x.owners)
    sid.flags.writeable = scores.flags.writeable = False
    return Menu(x.owners, sid, scores, pin)


def load(pin):
    from scripts.discovery import deployment_menu_projection as projection

    doc = json.loads(rank.rel_issue._read(ROOT / "receipt.json", pin, 65536))
    x = projection.load(doc["binding"]["observations"], scores=False)
    return open_ordered(pin, x), x.ions
