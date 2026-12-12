"""Resolve only blinded shortlisted actions and protect all native starts in a finite issue."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict

import numpy as np
from rdkit import Chem, rdBase

from casmi.chem import MetricKeys
from casmi.compile_cache import grant
from casmi.e2s.graphs import MolTensors, to_mol
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.usage import process
from scripts.discovery.choice_observations import ENC
from scripts.discovery.frontier_attach import expand_graph
from scripts.discovery.frontier_repair import census, graph_arrays
from scripts.discovery.site_choice import Action, edit_queue, expand, pool
from scripts.discovery.site_choice_eval import ENCODER, coverage


def resolve(action: Action, graph):
    """The action → sanitised SMILES step used once per distinct shortlisted product."""
    atoms, _, feats = graph
    ends, hs = action.apply(graph)
    bonds = np.zeros((len(atoms), len(atoms)), dtype=np.uint8)
    bonds[ends[:, 0], ends[:, 1]] = feats[:, 0]
    tensors = MolTensors(atoms[:, 0], atoms[:, 3], hs, bonds + bonds.T)
    try:
        mol = to_mol(tensors)
    except (ValueError, RuntimeError):
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def nominate(starts, graphs, logits, inspect=None):
    """First fix action IDs in each policy, then pass frozen choices to an optional drawing inspector."""
    cache, queues, finalists = {}, {}, {}
    usage = Counter(s.smiles for query in starts.values() for s in query)
    for uid, parents in starts.items():
        for parent in parents:
            if parent.smiles not in cache:
                cache[parent.smiles] = expand(parent.smiles, graphs[parent.smiles])
        menu = pool(parents, cache, graphs)
        offered = edit_queue(parents, menu, cache, logits[uid])
        queues[uid] = {}
        for policy in offered.scores:
            selected = offered.shortlist(policy, 9)
            queues[uid][policy] = [key for key, _ in selected]
            for key, action in selected:
                finalists.setdefault(key, action)
        if inspect is not None:
            inspect(uid, menu, offered)
        for parent in parents:
            usage[parent.smiles] -= 1
            if not usage[parent.smiles]:
                del cache[parent.smiles]
    return queues, finalists


def named(queues, finalists, graphs):
    """Resolve the finite union only. Failed chemistry consumes a nomination."""
    digest = hashlib.sha256()
    for uid, arms in sorted(queues.items()):
        for policy, keys in sorted(arms.items()):
            digest.update(f"{uid}/{policy}/".encode())
            for key in keys:
                digest.update(len(key).to_bytes(4, "little") + key)
    print(
        "frozen nominations", digest.hexdigest(), "distinct finalists", len(finalists), process(), flush=True
    )
    with rdBase.BlockLogs():
        drawings = [resolve(action, graphs[action.smiles]) for action in finalists.values()]
    counts = {}
    keys = MetricKeys().values(drawings, workers=grant(), counts=counts)
    print("cache", counts, "invalid smiles", drawings.count(None), "invalid keys", int((keys == b"").sum()))
    products = {sig: (s, k.decode()) for sig, s, k in zip(finalists, drawings, keys, strict=True)}
    return {
        uid: {name: [products[x] for x in keys if products[x][1]] for name, keys in arms.items()}
        for uid, arms in queues.items()
    }


def place(writer, primary, edits, *, fill=True):
    """Immutable V5 then v32 starts. Add nominated edits before the remaining search options."""
    rows = writer + primary[:4] + edits + (primary[4:] if fill else [])
    seen, out = set(), []
    for smi, key in rows:
        if key and key not in seen:
            seen.add(key)
            out.append((smi, key))
            if len(out) == 25:
                break
    return out


def issue(slates, offers):
    """Create canonical, nonempty lists. No labels are needed to issue the competition."""
    lists = defaultdict(dict)
    for uid, arms in offers.items():
        writer = [(s.smiles, s.key) for s in slates["v5"][1][uid]]
        primary = [(s.smiles, s.key) for s in slates["v32"][1][uid]]
        known = slates["v32"][0][uid] | slates["v5"][0][uid]
        lists["protected"][uid] = place(writer, primary, [], fill=False)
        lists["search"][uid] = place(writer, primary, [])
        for policy, edits in arms.items():
            lists[policy][uid] = place(writer, primary, edits)
            lists["novel_" + policy][uid] = place(
                writer, primary, [row for row in edits if row[1] not in known]
            )
    return lists


def grade(panel, lists, missing):
    """Every method is read on the same queries with missing answers zero."""
    groups = np.unique(panel["family"].to_numpy(), return_inverse=True)[1]
    n = int(groups.max()) + 1
    rng = np.random.default_rng(20261211)
    weight = rng.multinomial(n, np.full(n, 1 / n), size=8192)[:, groups]
    results = {}
    for policy, rows in lists.items():
        starts, keys, truth, scores = [], [], [], []
        for uid, target in panel.select("uid", "truth_key").iter_rows():
            starts.append(len(keys))
            require(rows[uid] and len(rows[uid]) <= 25, "invalid slate")
            for i, (_, key) in enumerate(rows[uid]):
                keys.append(key)
                scores.append(-i)
                truth.append(target == key)
        results[policy] = np.nan_to_num(
            grouped_rr(np.array(starts), np.array(truth), np.array(scores, float), keys=keys)
        )
    for policy, rr in results.items():
        diff = rr - results["search"]
        ci = np.quantile((weight @ diff) / weight.sum(axis=1), [0.025, 0.975])
        print(
            policy,
            "hits",
            np.count_nonzero(rr),
            "new",
            np.count_nonzero(rr[missing]),
            "rr",
            round(rr.mean(), 7),
            "wins/losses",
            int((diff > 0).sum()),
            int((diff < 0).sum()),
            "vs search",
            round(diff.mean(), 7),
            ci.round(7).tolist(),
        )


def main():
    panel, slates, _ = census()
    starts = {uid: [s for _, rows in slates.values() for s in rows[uid][:4]] for uid in panel["uid"]}
    graphs = graph_arrays([s.smiles for rows in starts.values() for s in rows] + panel["smiles"].to_list())
    with np.load(checked(ENCODER, ENC), allow_pickle=False) as raw:
        rows = dict(zip(raw["mol_ids"].tolist(), raw["z_rank"], strict=True))
    require(len(rows) == 954, "encoder owner mismatch")
    logits = {uid: rows[int(uid.split(":")[1])] for uid in starts}
    target = {uid: (key, s) for uid, key, s in panel.select("uid", "truth_key", "smiles").iter_rows()}
    unseen = {
        uid: all(key not in keys[uid] for keys, _ in slates.values()) for uid, (key, _) in target.items()
    }
    drawn = defaultdict(list)

    def inspect(uid, menu, offered):
        key, smiles = target[uid]
        if not any(s.key == key for s in starts[uid]):
            truth = expand_graph(graphs[smiles], expand=False).original
            drawn[unseen[uid]].append(
                coverage(offered, menu.ids.get(truth, -1), len(set(menu.parents.values())))
            )

    inputs = {s.smiles: graphs[s.smiles] for rows in starts.values() for s in rows}
    queues, finalists = nominate(starts, inputs, logits, inspect)
    for absent, values in drawn.items():
        report = {k: np.sum([v[k] for v in values], axis=0).round(4).tolist() for k in values[0]}
        require((report["n"], report["reach"]) == ((13, 5) if absent else (22, 17)), "support mismatch")
        print("drawings absent", absent, json.dumps(report), flush=True)
    offers = named(queues, finalists, graphs)
    lists = issue(slates, offers)
    grade(panel, lists, np.array([unseen[u] for u in panel["uid"]]))
    print(process())


if __name__ == "__main__":
    main()
