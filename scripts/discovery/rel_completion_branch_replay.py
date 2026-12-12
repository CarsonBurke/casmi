"""Explain normalized drift between two legal-list issuances with independent drawing representatives."""

import numpy as np

from casmi import usage
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_branch_grade as grade
from scripts.discovery import rel_completion_branch_raw as raw
from scripts.discovery.refit_model_data import require

PIN = "700e695eb5de882cf59af561a0444bc0748580f62337c67e133fdc50954c3aef"
prior = grade.earlier
mix = grade.mix
inputs = raw.inputs
single = raw.single


def controls(keys, counts, true):
    """Every legal price and every raw physical channel in the old fixed-parent control."""
    index = {tuple(k): i for i, k in enumerate(keys)}
    require(len(keys) == len(index), "duplicate key")
    ptr = np.r_[0, counts.cumsum()]
    absolute = np.full((ptr[-1], 56), np.nan, np.float32)
    logp = np.empty((ptr[-1], len(grade.ARMS)), float)
    cols = [prior.ARMS.index(k) for k in grade.ARMS]
    tape = prior.receipts()
    for i, doc in enumerate(tape):
        d = prior.issue.raw.load(prior.issue.DATA, i, "x")
        y = prior.issue.raw.load(prior.issue.DATA, i, "y")
        scores = prior.issue.output(doc, i)["scores"]
        found = []
        for j in np.flatnonzero(y["broad"] & (d["rule"] >= 0)):
            key = d["owner"][j], d["parent"][j], d["rule"][j]
            if key in index:
                found.append((j, index[key]))
        if not found:
            continue
        x, z = np.array(found).T
        require(
            np.array_equal(counts[z], d["counts"][x]) and np.array_equal(y["target"][x], true[z]),
            "physical order changed",
        )
        previous = np.r_[0, d["counts"].cumsum()]
        _, src = grade.expand(previous[x], counts[z])
        _, dst = grade.expand(ptr[z], counts[z])
        require(np.isnan(absolute[dst, 0]).all(), "duplicate price evidence")
        absolute[dst] = d["features"][src]
        logp[dst] = scores[src][:, cols]
    require(np.isfinite(absolute).all(), "unrecovered price")
    logp -= np.repeat(np.logaddexp.reduceat(logp, ptr[:-1], axis=0), counts, axis=0)
    return logp, absolute


def descriptor_changes(graph, compatible, ids):
    """Inspect exact retained descriptors for the suspect graphs; never rederive them."""
    _, data = inputs.identity.load(inputs.schedule.IDENTITY)
    rows = data["previous"][graph]
    del data
    require((rows >= 0).all(), "unmatched prior controls")
    mask = ~compatible
    key, first, back = np.unique(graph[mask], return_index=True, return_inverse=True)
    where = np.searchsorted(ids, key)
    require(np.array_equal(ids[where], key), "unlocated alternative projections")
    left = np.zeros((len(key), 1152), np.uint8)
    right = np.zeros_like(left)
    if len(key):
        inputs.saved.attach(left, rows[mask][first])
        single.active_descriptors(where, right, np.arange(len(key)))
    require(left.any(1).all() and right.any(1).all(), "unavailable exact bits")
    parts = np.column_stack(
        [
            (left[:, lo:hi] != right[:, lo:hi]).any(1)
            for lo, hi in ((0, 256), (256, 768), (768, 1024), (1024, 1152))
        ]
    )
    result = np.zeros((len(graph), 4), bool)
    result[mask] = parts[back]
    return result, len(key), parts.sum(0).tolist()


def run():
    _, q = mix.physical.load(mix.PHYSICAL)
    _, h = mix.physical.supply.load(mix.physical.PARENTS)
    _, ptr, conditional = mix.placement.load(mix.SITE)
    z = grade.scale.partition(grade.SCALE)
    _, y = mix.fit.labels.load(mix.fit.TARGETS)
    active = np.flatnonzero((y["hit"] >= 0) & (q["width"] > 1))
    counts = q["width"][active]
    true = y["hit"][active]
    query = q["physical"][active]
    local, positions = grade.expand(ptr[query], counts)
    _, where = grade.expand(q["offsets"][active], counts)
    owner = q["owner"][active]
    sid = h["sid"][q["row"][active]]
    keys = np.column_stack((h["who"][owner], sid, q["rule"][active]))
    ui = q["code"][where]
    graph = q["global_id"][ui]
    actual = conditional[positions].astype(float)
    native = actual[:, 0] + np.repeat(z[query, 0], counts)
    del h, q, conditional, z
    old, x = controls(keys, counts, true)
    _, features = raw.load(PIN)
    delta = np.abs(features[ui] - x[:, 6:])
    del features
    _, schedule = inputs.schedule.load(inputs.saved.PLAN)
    compatible = ~np.isin(graph, schedule["triangles"])
    ids = schedule["active"]
    del schedule
    different, n, block = descriptor_changes(graph, compatible, ids)
    price = np.abs(native - x[:, 0])
    mask = different.any(1)
    lists = np.logical_or.reduceat(mask, local[:-1])
    eligible = np.repeat(lists, counts)
    empirical = np.abs(actual - old)
    left = grade.conditional(old, counts, true)[0]
    right = grade.conditional(actual, counts, true)[0]
    effect = {}
    for name, indexed in dict(natural=False, omitted=True).items():
        choose = y["indexed"][owner] == indexed
        _, ix, w = np.unique(owner[choose], return_inverse=True, return_counts=True)
        d = (right - left)[choose]
        changes = np.abs(d[:, :, :2]) > 1e-8
        effect[name] = dict(
            controls=int(choose.sum()),
            changed=int(lists[choose].sum()),
            first=changes[:, :, 0].sum(0).tolist(),
            rr=changes[:, :, 1].sum(0).tolist(),
            mean_shift=(np.sum(d[:, :, 1] / w[ix, None], axis=0) / len(w)).tolist(),
        )
    return dict(
        producer=grammar.digest(__file__),
        physical=PIN,
        prices=mix.SITE,
        grade=grade.SCALE,
        total=len(graph),
        lists=len(counts),
        candidates=n,
        changed_blocks=block,
        refused=int((~compatible).sum()),
        modified=int(mask.sum()),
        propagated=int(lists.sum()),
        candidates_shifted=int((price > 1e-4).sum()),
        unexplained=int(((price > 1e-4) & ~mask).sum()),
        max_unexplained=float(price[~mask].max()),
        max_outside_changed_questions=empirical[~eligible].max(0).tolist(),
        raw_max=[float(delta[:, :24].max()), float(delta[:, 24:26].max()), float(delta[:, 26:].max())],
        raw_nonzero=[
            int((delta[:, sl].max(1) > 1e-6).sum()) for sl in (slice(24), slice(24, 26), slice(26, None))
        ],
        effect=effect,
    )


if __name__ == "__main__":
    dest = grade.scale.ROOT.parent / "replay.json"
    require(not dest.exists(), "previous replay")
    with usage.Scope() as scope:
        result = run()
    print(result, usage.process(), scope.report())
    grammar.stamp(dest, dict(**result, scope=scope.report(), usage=usage.process()))
