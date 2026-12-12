"""Seal actual writer prefixes, all alias checks and both indexed mixtures before grading."""

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion_raw_export as export
from casmi.inverse import completion_raw_prefix as law
from casmi.inverse import local_rank
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_parent_rank as policy
from scripts.discovery import observed_issue_rank as index
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = policy.ROOT
RANKED = "b0a4e3e5cf7f09eac270bae5890588636e4a40014075dcad97a061689312e31f"
base = policy.density.base


def binding():
    return dict(
        ranked=RANKED,
        catalogue=index.catalogue.PINS["skel"],
        keys=index.KEY_TABLES,
        policy=policy.binding(),
        metric=io.digest(law.__file__),
        drawings=io.digest(export.__file__),
        operator=io.digest(__file__),
        allow_promotion=False,
        oracle_inventory=False,
    )


@dataclass
class Registry:
    """One text and one identity per requested physical drawing, even on refills."""

    raw: np.ndarray
    ptr: np.ndarray
    texts: dict = field(default_factory=dict)
    old: dict = field(default_factory=dict)
    new: dict = field(default_factory=dict)

    def extend(self, spell, old, new):
        needed, known, fresh = (
            sorted(ids - cache.keys())
            for ids, cache in ((spell, self.texts), (old, self.old), (new, self.new))
        )
        print(
            "Additional spellings and catalogue / generated keys",
            len(needed),
            len(known),
            len(fresh),
            flush=True,
        )
        workers = grant() if len(needed) >= 4096 else 1
        names = export.literals(self.raw, self.ptr, needed, workers)
        self.texts.update(zip(needed, names, strict=True))
        if known:
            self.old.update(zip(known, index.witnesses(np.array(known, np.int64)), strict=True))
        if fresh:
            names = [self.texts[p] or None for p in fresh]
            words = chem.metric_keys(names, workers=grant() if len(fresh) >= 512 else 1)
            self.new.update(zip(fresh, words, strict=True))


def ragged(parts):
    return np.r_[0, np.cumsum(list(map(len, parts)))], np.concatenate(parts).astype(np.int32)


def issue_prefixes(scores, sid, joint, links, reg):
    n, k = len(sid), len(scores)
    ptr, slots, skel = (links[x] for x in ("ptr", "slots", "skeleton"))
    catalogue = index.catalogue._read("skel")
    for key, pin in index.KEY_TABLES.items():
        require(index.catalogue.sha(index.catalogue.ISO / f"{key}.npy") == pin, "changed key table")
    active = dict.fromkeys(range(n), tuple(range(k)))
    retained, denied = [None] * (n * k), []
    steps = 0
    while active:
        steps += 1
        old, new, spell = set(), set(), set()
        checks = {}
        for i, branches in active.items():
            sl = slice(*ptr[i : i + 2])
            possible = []
            for b in branches:
                pos = local_rank.potential(joint[i], scores[b, sl])
                retained[i * k + b] = pos
                possible.append(pos)
            physical = slots[np.unique(np.concatenate(possible)) + sl.start]
            kept = sid[i, sid[i] >= 0]
            checks[i], pending = law.ambiguous(kept, catalogue[kept], physical, skel[physical])
            spell.update(physical)
            old.update(checks[i])
            new.update(pending)
        reg.extend(spell, old, new)
        again = {}
        for i, branches in active.items():
            known = [reg.old[p] for p in checks[i]]
            for b in branches:
                pos = retained[i * k + b] + ptr[i]
                physical = slots[pos]
                drop = law.rejected(physical, known, reg.new, reg.texts)
                if drop:
                    remove = pos[np.isin(physical, drop)]
                    require(len(remove) == len(drop), "ambiguous private placement")
                    scores[b, remove] = -np.inf
                    denied.extend((b, v) for v in remove)
                    again.setdefault(i, []).append(b)
        active = again
    off, position = ragged(retained)
    shift = np.empty((n, k, len(local_rank.PRIORS)))
    mixed = []
    for i in range(n):
        sl = slice(*ptr[i : i + 2])
        for b in range(k):
            prefix = retained[i * k + b]
            for p, (pos, delta) in enumerate(local_rank.mixed(joint[i], scores[b, sl], prefix)):
                mixed.append(pos)
                shift[i, b, p] = delta
    moff, mpos = ragged(mixed)
    live = np.array(sorted(p for p, name in reg.texts.items() if name), np.int32)
    result = dict(
        off=off,
        position=position,
        mixed_off=moff,
        mixed_position=mpos,
        shift=shift,
        denied=np.array(denied, np.int64).reshape(-1, 2),
        physical=live,
        smiles=np.array([reg.texts[p] for p in live], dtype="S"),
    )
    return result, dict(
        owners=n,
        branches=k,
        passes=steps,
        spelled=len(reg.texts),
        invalid=len(reg.texts) - len(live),
        indexed=len(reg.old),
        resolved=len(reg.new),
        denied=len(denied),
        expanded_writer=int((np.diff(off) > 25).sum()),
        expanded_mixed=int((np.diff(moff) > 25).sum()),
        max_writer=int(max(np.diff(off))),
        max_mixed=int(max(np.diff(moff))),
    )


def issue():
    start = perf_counter()
    scores = policy.load(RANKED)
    sid, joint = policy.controls()
    _, links, _ = base.model.load(base.PIN)
    _, _, raw, ptr = base.graph.load(base.model.encoding.PIN)
    ready = perf_counter()
    emitted, report = issue_prefixes(scores, sid, joint, links, Registry(raw, ptr))
    path = ROOT / "emitted.npz"
    with path.open("xb") as f:
        np.savez(f, **emitted)
    return dict(
        binding=binding(),
        report=report,
        sha=io.digest(path),
        load_s=ready - start,
        issue_s=perf_counter() - ready,
    )


def load(pin):
    doc = read_receipt(ROOT / "emitted.json", pin)
    require(doc["binding"] == binding(), "changed emission contract")
    with np.load(checked(ROOT / "emitted.npz", doc["sha"]), allow_pickle=False) as f:
        issued = dict(f)
    scores = policy.load(RANKED)
    n, k, p = doc["report"]["owners"], len(policy.ARMS), len(local_rank.PRIORS)
    require(
        len(scores) == k
        and issued["shift"].shape == (n, k, p)
        and issued["off"].shape == (1 + n * k,)
        and issued["mixed_off"].shape == (1 + n * k * p,)
        and issued["off"][-1] == len(issued["position"])
        and issued["mixed_off"][-1] == len(issued["mixed_position"]),
        "changed prefix axes",
    )
    b, j = issued["denied"].T
    scores[b, j] = -np.inf
    return scores, issued


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = issue()
    result.update(scope=scope.report(), process=usage.process())
    print({key: value for key, value in result.items() if key != "binding"})
    io.stamp(ROOT / "emitted.json", result)
