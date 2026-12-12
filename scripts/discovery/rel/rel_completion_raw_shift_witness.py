"""Post-closure certificate census and source-pricing counterfactual for H edits."""

import json

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import completion, completion_shift
from casmi.structure import certify
from casmi.structure.digests import DigestStore
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_raw_shift_grade as grade
from scripts.discovery.frontier_real import require

GRADE = "69575d266f7ded5c9df03d9f6d250b53935a39e3b3bf403cbae7347f9b3908ff"
ORDER = "9125f4bb7e217918ad26e2e773569a9d32dbb20c9961cac0b24b012e9c5aa01e"
ROOT = grade.ROOT
order = grade.order


def openings():
    d = json.loads(checked(ROOT / "grade.json", GRADE).read_bytes())
    require(d["pin"] == ORDER and d["grade"] == grammar.digest(grade.__file__), "foreign H grade")
    with np.load(checked(ROOT / "grade.npz", d["sha"]), allow_pickle=False) as f:
        return dict(f), d


def reconstruct(graph, info):
    labels, ends, orders = grade.pack.edits.inputs(graph)
    j, side, dest = completion_shift.decode(info)
    old = ends[j, side]
    labels[old] += completion.H
    labels[dest] -= completion.H
    ends[j, side] = dest
    code = certify.certificate(labels & (completion.RING - 1), *certify.csr_of(len(labels), ends, orders))
    return code.astype("<i4").tobytes() + b"!" if len(code) else None


def proof(graph, idx, columns, parents, target_skeleton, sk):
    """Six-hop address is a necessary prefilter only. Count independently certified donors."""
    target = grade.certificates.key(graph)
    if target is None or not 1 <= len(graph[0]) <= 128:
        return None
    tag = completion_shift.expand(*graph, np.zeros((1, 2048), np.float32), np.zeros(1, np.int64))[0][0]
    supporters = set()
    tiny = same = same_skeleton = 0
    best = 0
    volume = 0.0
    for position, j in enumerate(parents):
        if j < 0:
            continue
        a, b = idx["offset"][j : j + 2]
        if idx["keys"][a] == tag:
            continue
        hits = np.flatnonzero(idx["keys"][a + 1 : b] == tag) + a + 1
        if not len(hits):
            continue
        donor = idx["physical"][j]
        old = grammar.graph_arrays(columns, donor)
        for k in hits:
            op = int(idx["info"][k])
            if reconstruct(old, op) != target:
                continue
            root = idx["keys"][a]
            if root in supporters:
                continue
            supporters.add(root)
            if not best:
                best = position + 1
            degree = len(np.unique(idx["keys"][a:b])) - 1
            volume += 1 / degree
            same += (op >> 17) & 1
            tiny += int((op >> 18) <= 2)
            same_skeleton += int(sk[donor] == target_skeleton)
            break
    return len(supporters), same, tiny, same_skeleton, best, volume


def census(idx, columns, parents, sk, texts, skeleton, subset):
    x = np.full((len(texts), 6), -1.0)
    cache = grade.proj.k1
    row = cache.graph.addresses(cache.graph_cache(), pl.Series("smiles", texts))
    for i in np.flatnonzero(subset):
        r = row[i]
        if r < 0 or columns["status"][r]:
            continue
        values = proof(grammar.graph_arrays(columns, r), idx, columns, parents[i], skeleton[i], sk)
        if values is not None:
            x[i] = values
    return x


def diagnostics(role, x, facts, old):
    active = old["cell_c3"] if role == "history" else old["cell_unindexed"]
    strict = old["cell_outside" if role == "history" else "cell_train_and_v13_clear"]
    masks = dict(full=active, clear=active & strict, known=active & ~strict)
    if role == "history":
        masks.update(np=old["cell_np"], np_clear=old["cell_np"] & strict, e180=old["cell_enveda"])
    else:
        masks.update(natural_enveda=old["cell_natural_enveda"])
    counts = dict(
        resolved=x[:, 0] >= 0,
        legal=x[:, 0] >= 1,
        two=x[:, 0] >= 2,
        five=x[:, 0] >= 5,
        small=x[:, 2] >= 1,
        kind=x[:, 1] >= 1,
        same_skeleton=x[:, 3] >= 1,
        top1=x[:, 4] == 1,
        top8=(x[:, 4] > 0) & (x[:, 4] <= 8),
        actual=facts["distinct"].any(1),
        screen=facts["screen"][:, 0],
        literal=facts["literal"],
    )
    report = grade.audit(counts, masks)
    for k, v in report.items():
        live = masks[k] & (x[:, 0] > 0)
        if live.any():
            v.update(median=float(np.median(x[live, 0])), volume=float(np.median(x[live, 5])))
    return report


def run():
    grades, archive = openings()
    sealed = order.load(ORDER)
    refs = order.base.references()
    fixed, _ = grade.frozen.openings()
    priced, _ = order.pricing.load(order.PRICES)
    idx = grade.pack.screen.index.load(grade.pack.screen.PIN)
    parents, _ = grade.pack.screen.density.lookup(idx)
    columns = grammar.model.store_columns()
    dig = DigestStore()
    dig.check()
    sk = dig.skeleton
    start = 0
    result = {}
    output = {}
    for role in order.ROLES:

        def role_values(d, prefix=role + "_"):
            return {k.removeprefix(prefix): v for k, v in d.items() if k.startswith(prefix)}

        rows = role_values(sealed)
        facts = role_values(grades)
        old = role_values(fixed)
        family, _, known, texts, skeleton = grade.receivers(role)
        m, _, owner = refs[role]
        stop = start + len(m.sid)
        require(
            np.array_equal(idx["sid"][start:stop], m.sid)
            and np.array_equal(known, old["known"])
            and np.array_equal(family, old["family"])
            and grammar.sha(facts["owners"]) == owner,
            "changed grade",
        )
        subset = old["cell_c3" if role == "history" else "cell_unindexed"]
        x = census(idx, columns, parents[start:stop], sk, texts, skeleton, subset)
        start = stop
        counts = diagnostics(role, x, facts, old)
        evidence, outcomes = grade.frozen.attribution(
            rows["db"],
            m.scores,
            rows["logits"][order.ARMS.index("contact"), :, 128:],
            rows["logits"][order.ARMS.index("p15"), :, 128:],
            priced[role][0],
            facts["correct"],
            old["target"],
            np.column_stack([m.groups, rows["groups"][:, 128:]]),
            known,
        )
        factual = facts["results"][:, 1 + order.ARMS.index("contact")]
        require(np.array_equal(outcomes["actual"], factual), "wrong H factual scores")
        result[role] = dict(
            contacts=counts, sources=evidence, reference=archive["results"][role]["points"]["contact"]
        )
        output[role] = x
        print(role, counts, evidence["suppressed"], flush=True)
    path = ROOT / "witness.npz"
    with path.open("xb") as f:
        np.savez(f, **output)
    return dict(
        grade=GRADE,
        code=grammar.digest(__file__),
        sha=grammar.digest(path),
        results=result,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(scope=scope.report(), usage=usage.process())
    print(doc["usage"], doc["scope"])
    grammar.stamp(ROOT / "witness.json", doc)
