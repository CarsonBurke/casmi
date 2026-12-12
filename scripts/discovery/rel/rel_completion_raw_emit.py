"""Publish pre-answer mixed prefixes and actual generated spellings for both roles."""

from time import perf_counter

import numpy as np

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion_raw_export as emit
from casmi.inverse import completion_raw_prefix as law
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import rel_completion_raw_identity as ids
from scripts.discovery import rel_completion_raw_rank as order
from scripts.discovery.frontier_real import require

RANKED = "197c8294cad263b8c4c8b5a73d01cb37f2a1b9a1f70cf940187e0cf0c831d2c3"
SKELETON = "5f48f61b8466105927104d428939de393cbc8d2d4c78507f4df64c66395c3ff8"
ROOT = order.ROOT


def binding():
    return dict(
        ranked=RANKED,
        skeleton=SKELETON,
        branches=list(order.selection.BRANCHES),
        issue=grammar.digest(__file__),
        operator=grammar.digest(law.__file__),
        oracle_inventory=False,
        allow_promotion=False,
    )


def prefixes(menu, ptr, doc, rows, skel):
    """Only ever convert a possible winner or collision. Refill rejected prefixes."""
    raw, offset = ids.drawings(menu, doc)
    catalogue = rank.catalogue._read("skel")
    for key, pin in rank.KEY_TABLES.items():
        require(rank.catalogue.sha(rank.catalogue.ISO / f"{key}.npy") == pin, "changed key table")
    width = rows["sid"].shape[1]
    n = len(ptr) - 1
    size = rows["scores"].shape[0]
    participants = {i: list(range(size)) for i in range(n)}
    outputs = [[None] * size for _ in range(n)]
    texts, old_keys, new_keys = {}, {}, {}
    passes = 0
    denied = []
    while participants:
        passes += 1
        old, new, spell = set(), set(), set()
        checks = {}
        for i, branches in participants.items():
            sl = slice(*ptr[i : i + 2])
            chosen = []
            for b in branches:
                local = law.prefix(rows["joint"][i], rows["scores"][b, sl])
                outputs[i][b] = local
                chosen.extend(local[local >= width] - width)
            physical = menu["slots"][np.unique(np.asarray(chosen, np.int64)) + sl.start]
            spell.update(physical)
            kept = rows["sid"][i]
            kept = kept[kept >= 0]
            checks[i], proposed = law.ambiguous(kept, catalogue[kept], physical, skel[physical])
            old.update(checks[i])
            new.update(proposed)
        needed = sorted(spell - texts.keys())
        print(
            "round",
            passes,
            "owners",
            len(participants),
            "spelling",
            len(needed),
            "metric keys",
            len(new - new_keys.keys()),
            "db",
            len(old - old_keys.keys()),
            flush=True,
        )
        texts.update(zip(needed, emit.literals(raw, offset, needed, grant()), strict=True))
        pending = np.array(sorted(old - old_keys.keys()), np.int64)
        if len(pending):
            old_keys.update(zip(pending, rank.witnesses(pending), strict=True))
        pending = sorted(new - new_keys.keys())
        if pending:
            keys = chem.metric_keys([texts[v] or None for v in pending], workers=grant())
            new_keys.update(zip(pending, keys, strict=True))
        repeat = {}
        for i, branches in participants.items():
            kept = [old_keys[k] for k in checks[i]]
            for b in branches:
                result = outputs[i][b]
                proposal = result[result >= width] - width + ptr[i]
                physical = menu["slots"][proposal]
                drop = law.rejected(physical, kept, new_keys, texts)
                if drop:
                    remove = proposal[np.isin(physical, drop)]
                    require(len(remove) == len(drop), "ambiguous physical addresses")
                    denied.extend((b, p) for p in remove)
                    rows["scores"][b, remove] = -np.inf
                    repeat.setdefault(i, []).append(b)
        participants = repeat
    positions = [x for per_owner in outputs for x in per_owner]
    live = np.array(sorted(k for k, v in texts.items() if v), np.int32)
    names = [texts[x] for x in live]
    starts = np.r_[0, np.cumsum(list(map(len, positions)))]
    result = dict(
        off=starts,
        position=np.concatenate(positions).astype(np.int32),
        physical=live,
        smiles=np.array(names, dtype="S"),
        rejected=np.array(denied, np.int64).reshape(-1, 2),
    )
    return result, dict(
        spells=len(texts),
        invalid=len(texts) - len(live),
        resolved=len(new_keys),
        indexed=len(old_keys),
        rejected=len(denied),
        passes=passes,
        ties=int((np.diff(starts) > 25).sum()),
        max_tied=int(max(np.diff(starts))),
        branches=size,
        n=n,
    )


def issue():
    start = perf_counter()
    rows = order.load(RANKED)
    menu, _, doc, ptr = order.prices.load(order.COSTS)
    skel = ids.load(SKELETON)
    ready = perf_counter()
    values, report = prefixes(menu, ptr, doc, rows, skel)
    with (ROOT / "emitted.npz").open("xb") as f:
        np.savez(f, **values)
    return dict(
        binding=binding(),
        sha=grammar.digest(ROOT / "emitted.npz"),
        report=report,
        load_s=ready - start,
        issue_s=perf_counter() - ready,
    )


def load(pin):
    doc = source.read_receipt(ROOT / "emitted.json", pin)
    require(doc["binding"] == binding(), "foreign output release")
    with np.load(checked(ROOT / "emitted.npz", doc["sha"]), allow_pickle=False) as f:
        emitted = dict(f)
    rows = order.load(RANKED)
    bad = emitted["rejected"]
    rows["scores"][bad[:, 0], bad[:, 1]] = -np.inf
    n, branches = doc["report"]["n"], doc["report"]["branches"]
    require(
        n == len(rows["sid"])
        and branches == len(rows["scores"])
        and emitted["off"].shape == (1 + n * branches,)
        and emitted["off"][-1] == len(emitted["position"]),
        "bad prefix mapping",
    )
    return rows, emitted


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = issue()
    doc.update(usage=usage.process(), scope=scope.report())
    print(doc)
    grammar.stamp(ROOT / "emitted.json", doc)
