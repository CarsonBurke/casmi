"""Explain direct K1 transfer on matched retained owners, without issuing scores."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import chem, usage
from casmi.compile_cache import grant
from scripts.discovery import reaction_memory_grade as grade
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

issue = grade.issue
contest = grade.contest
archive = issue.events.archive
report_pin = "797206b0b7adfe8a3aee2024188d7020ed07a2866195b7f8722e99226af97ce3"


def summarize_candidates(rows, raw, geometry, tape, tables):
    address, graph, _ = geometry
    shape = address.shape
    off, _, atom, _ = graph
    idx = address.ravel()
    length = off[idx + 1] - off[idx]
    loc = length.cumsum() - length
    pos = np.repeat(off[idx] - loc, length) + np.arange(length.sum())
    elements = atom[pos] & 15

    def count(symbol):
        return np.bincount(
            np.repeat(np.arange(len(idx)), length),
            elements == chem.ELEMENTS.index(symbol),
            minlength=len(idx),
        ).reshape(shape)

    z = issue.observations(rows, raw, geometry)

    def total(v=None):
        return np.bincount(z.slot, v, minlength=len(idx)).reshape(shape)

    fields = dict(
        sites=total(),
        active=total(z.outcome != 0),
        strong=total(z.strong != 0),
        both=total(z.outcome == 3),
        negative=total((z.mode & 1) != 0),
        nitrogen=count("N"),
        oxygen=count("O"),
    )
    for r in range(1, 4):
        key = issue.key(z.mode, z.hashes[:, r - 1])
        keys = tables[f"key{r}"]
        j = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
        donors = np.where(keys[j] == key, tables[f"count{r}"][j, 0].sum(1), 0)
        fields[f"r{r - 1}"] = total(donors > 0)
        fields[f"dense{r - 1}"] = total(donors >= 8)
    base, p0, p1, p2 = issue.estimates(tables, z.hashes, z.mode)
    for tag, p in (("base", base), ("end", p0), ("local", p1), ("final", p2)):
        fields[tag] = total(-np.log(p[np.arange(len(z.slot)), 0, z.outcome]))
    independent = tape[issue.ARMS.index("independent")]
    require(
        np.allclose(fields["base"] - fields["final"], independent, atol=1e-10, rtol=0),
        "different event price",
    )
    fields["score"] = independent
    fields["uniform"] = tape[issue.ARMS.index("uniform")]
    lo, hi = raw.owner_offsets[rows], raw.owner_offsets[rows + 1]
    for name, v in (("scans", hi - lo), ("peaks", raw.peak_off[hi] - raw.peak_off[lo])):
        fields[name] = np.broadcast_to(v[:, None], shape)
    return fields


def panel_labels(name, p, menus):
    if name == "validation":
        m, y, rows, pos, anchor = issue.validation()
        t = y.target[rows]
        t = np.where((t >= 0) & (t < pos.shape[1]), t, -1)
        family = y.family[rows]
    elif name in menus:
        m = menus[name]
        pos, _ = contest.layout.data.axes(m)
        ref = (
            grade.judge.contest.grade.historical(m) if name == "w1" else grade.judge.contest.grade.product(m)
        )
        hit = ref.hit.ravel()[pos] & (pos >= 0)
        require((hit.sum(1) <= 1).all(), "alternate answers")
        t = np.where(hit.any(1), hit.argmax(1), -1)
        family = ref.family
        anchor = np.where(pos >= 0, ref.scores.ravel()[pos], 0)
        if name == "w1":
            p.generated = ~ref.member.ravel()[pos] & (pos >= 0)
    else:
        raw = contest.literal.incumbent(name)
        pos = raw.positions
        t, _, family, _, anchor, _ = grade.judge.contest.native(name, raw)
    require(p.identity == contest.panel_identity(pos, anchor), "different signed shortlist")
    p.target = t
    p.family = family
    p.valid = pos >= 0
    p.truth = np.arange(pos.shape[1]) == t[:, None]
    p.wrong = p.valid & ~p.truth
    p.rr = np.zeros(len(pos))
    keep = t >= 0
    p.rr[keep] = grade.fair(p.x["score"][keep], p.valid[keep], t[keep])


def describe(x, mask):
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    d = {k: float(v[mask].mean()) for k, v in x.items()}
    k = d["sites"]
    for key in (
        "active",
        "strong",
        "both",
        "negative",
        "r0",
        "r1",
        "r2",
        "dense0",
        "dense1",
        "dense2",
        "base",
        "end",
        "local",
        "final",
    ):
        d[key] = d[key] / k if k else None
    d.update(n=n, any_site=float((x["sites"][mask] > 0).mean()))
    return d


def comparisons(p, subset, wrong=None):
    scores = p.x["score"]
    useful = (p.target >= 0) & subset
    opposed = p.wrong if wrong is None else p.wrong & wrong
    valid = opposed & useful[:, None]
    right = p.truth & useful[:, None]
    q = valid.any(1)
    n = int(q.sum())
    out = dict(owners=int(useful.sum()), contenders=n, truth=describe(p.x, right), rival=describe(p.x, valid))
    if not n:
        return out

    def compare(k):
        z = p.x[k]
        gap = z[np.arange(len(z)), p.target, None] - z
        tied = np.abs(gap) <= 1e-9
        win = 0.5 + 0.5 * np.sign(np.where(tied, 0, gap))

        def mean(v):
            return float(((v * valid).sum(1)[q] / valid.sum(1)[q]).mean())

        return dict(win=mean(win), tie=mean(tied), gap=mean(gap))

    out.update(
        independent=compare("score"),
        uniform=compare("uniform"),
        rr=issue.prior.summary(p.rr[useful], p.family[useful]),
        filtered_rr=float(grade.fair(scores[q], (valid | right)[q], p.target[q]).mean()),
        chance=float(grade.fair(np.zeros_like(scores[q]), (valid | right)[q], p.target[q]).mean()),
    )
    return out


def paired(h, w):
    require(np.array_equal(h.owners, w.owners), "misaligned owners")
    same = (w.target >= 0) & (h.target >= 0)

    def truth(p, key):
        return p.x[key][np.arange(len(same)), p.target]

    exact = np.isclose(truth(w, "score"), truth(h, "score"), atol=1e-9, rtol=0)
    generated = w.generated[w.truth]
    g = (w.generated & w.truth).any(1)
    d = dict(same=int(same.sum()), equal=int((same & exact).sum()), generated=int(generated.sum()))
    for tag, select in (
        ("both", same),
        ("equal_price", same & exact),
        ("w1_more", h.target < 0),
        ("history_more", w.target < 0),
        ("both_member", same & ~g),
        ("both_generated", same & g),
    ):
        report = dict(
            history=comparisons(h, select),
            w1=comparisons(w, select),
            w1_member=comparisons(w, select, ~w.generated),
            w1_generated=comparisons(w, select, w.generated),
        )
        matched = select & same
        if matched.any():
            report["delta"] = issue.prior.summary((w.rr - h.rr)[matched], w.family[matched])
            report["changed_outcome"] = int((matched & ~exact).sum())
        d[tag] = report
    return d


def run(pool):
    spec = read_receipt(issue.ROOT / "challenge.json", grade.PIN)
    ref = read_receipt(issue.ROOT / "challenge_grade.json", report_pin)
    require(
        spec["binding"] == issue.contract()
        and ref["pin"] == grade.PIN
        and not spec["allow_evaluation"]
        and not spec["allow_promotion"],
        "different experiment",
    )
    tapes = vars(archive.load(issue.ROOT / "challenge.npz", spec["payload"]))
    tables = vars(archive.load(issue.ROOT / "library.npz", spec["table"]))
    data = {}
    for name, rows, pos, anchor, raw, geometry in issue.axes(pool):
        identity = contest.panel_identity(pos, anchor)
        require(identity == spec["panels"][name]["identity"], "different axis")
        x = summarize_candidates(rows, raw, geometry, tapes[name], tables)
        data[name] = SimpleNamespace(x=x, identity=identity, owners=raw.owners[rows])
        del raw, geometry
    menus = contest.axes()
    reports = {}
    for name, p in data.items():
        panel_labels(name, p, menus)
        n = p.x["nitrogen"]
        o = p.x["oxygen"]
        masks = dict(
            all=p.target >= 0,
            with_N=(p.truth & (n > 0)).any(1),
            O4_no_N=(p.truth & (n == 0) & (o >= 4)).any(1),
            dense=(p.truth & (p.x["dense1"] > 0)).any(1),
        )
        if name == "w1":
            masks.update(generated=(p.truth & p.generated).any(1), member=(p.truth & ~p.generated).any(1))
        reports[name] = {k: comparisons(p, v) for k, v in masks.items()}
        prior = ref["reports"][name]["direct"]["independent"]
        require(abs(prior - reports[name]["all"]["rr"]["mean"]) < 1e-10, "direct grade mismatch")
        print(name, prior, reports[name]["all"]["independent"], flush=True)
    reports["matched"] = paired(data["history"], data["w1"])
    print(reports["matched"]["both"]["delta"], flush=True)
    return reports


if __name__ == "__main__":
    code = digest(__file__)
    with (
        usage.Scope() as scope,
        ThreadPoolExecutor(max_workers=min(grant(), 3)) as pool,
        threadpool_limits(limits=1),
    ):
        reports = run(pool)
    require(code == digest(__file__), "program drift")
    archive.publish(
        issue.ROOT / "shift.json",
        scope,
        code=code,
        grade=report_pin,
        reports=reports,
        allow_promotion=False,
        allow_evaluation=False,
    )
