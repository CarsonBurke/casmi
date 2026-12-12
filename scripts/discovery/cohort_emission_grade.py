"""Leave-one-scan predictive scoring and out-of-group prior transfer."""


import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_contest_grade as contest
from scripts.discovery import cohort_emission as issue
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = issue.ROOT
PIN = "bc7eba6208fe25295b0d815da04439e12b6e48c39cbc84f4e0275027c0a0bb34"
DOMAIN = "7c126864732393bc1a493083167f7c214fa7cd1c7a570ab34476594e39009c55"
STEPS = (-1.0, -0.5, 0.5, 1.0)


def normalize(x, valid):
    n = valid.sum(1, keepdims=True).clip(min=1)
    diff = (x - (x * valid).sum(1, keepdims=True) / n) * valid
    scale = np.sqrt(((diff**2).sum(1) / n[:, 0])[n[:, 0] > 1].mean())
    require(scale > 0, "constant contrast")
    return np.clip(diff / scale, -3, 3)


def random_axis(index):
    h = index.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    h = (h ^ (h >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    h = (h ^ (h >> 27)) * np.uint64(0x94D049BB133111EB)
    return ((h ^ (h >> 31)) >> 63).astype(float) * 2 - 1


def data(role):
    spec = read_receipt(ROOT / "issue.json", PIN)
    require(spec["binding"] == issue.binding(), "changed emission law")
    record = spec["panels"][role]
    x = issue.io.load(ROOT / (role + ".npz"), record["pin"])
    menu, rows, pos, anchor = issue.axes(role)
    require(
        menu.identity() == record["menu"]
        and sha(rows) == record["rows"]
        and np.array_equal(rows, x.rows)
        and np.array_equal(pos, x.pos),
        "shifted menu",
    )
    valid = pos >= 0
    features = dict(graph=x.graph)
    if role == "fit":
        _, labels = issue.base.menus.fit()
        selected = rows * menu.valid.shape[1] + labels.target[rows]
        hit = pos == selected[:, None]
        require((hit.sum(1) == 1).all(), "bad block")
        x.target = hit.argmax(1)
        x.family = menu.groups.ravel()[selected]
        x.cells = {}
        x.before = None
        features["random"] = random_axis(pos)
    else:
        source = ROOT.parent / "discovery_v13_domain_axis_20261212"
        doc = read_receipt(source / "issue.json", DOMAIN)
        axis = issue.io.load(source / "axis.npz", doc["sha256"])
        x.target, x.before, x.family, x.cells, base, _ = contest.products(role, menu, pos)
        require(
            issue.challenge.panel_identity(pos, anchor) == record["scheduled"] == doc["panel_identity"]
            and np.array_equal(axis.valid, valid)
            and np.array_equal(anchor, base),
            "wrong axis",
        )
        owners, cols, index, loc, shape = issue.base.menus.literal(("member", "written"))
        require(np.array_equal(owners, menu.owners) and np.array_equal(menu.sid[loc], index), "wrong source")
        for key in ("member", "written"):
            flags = np.zeros(shape, bool)
            flags[loc] = cols[key].to_numpy()
            features[key] = flags.ravel()[pos] & valid
        features["member"] &= ~features["written"]
        features["chemistry"] = axis.axis
        features["incumbent"] = anchor
    x.anchor = anchor
    x.valid = valid
    x.features = {k: normalize(v.astype(float), valid) for k, v in features.items()}
    x.role = role
    return x


def leave_one(owner, log_ion, n):
    count = np.bincount(owner, minlength=n)
    per_scan = log_ion.mean(2, dtype=float)
    total = np.zeros((n, per_scan.shape[1]))
    np.add.at(total, owner, per_scan)
    other = (total[owner] - per_scan) / (count[owner, None] - 1).clip(min=1)
    return count, 8 * total / count[:, None].clip(min=1), 8 * other


def predictions(logits, offsets, log_ion, direction, permute):
    """Return change in held log density and exact first derivatives at zero tilt."""
    q = softmax(logits[:, None, :] + offsets, axis=-1)
    transposed = log_ion.transpose(0, 2, 1)
    likelihood = np.exp(transposed.astype(float) - transposed.max(-1, keepdims=True))
    if permute is not None:
        likelihood = np.take_along_axis(likelihood, permute[:, None, :], axis=2)
    mixture = likelihood @ q.transpose(0, 2, 1)
    gains = np.log(mixture[:, :, 1:] / mixture[:, :, :1]).mean(1)
    posterior = (q[:, 0, None, :] * likelihood / mixture[:, :, :1]).mean(1)
    gradient = ((posterior - q[:, 0])[:, None] * direction).sum(2)
    return gains, gradient, q[:, 0]


def compare(x, bias, axes, control):
    names = list(axes)
    features = np.stack(list(axes.values()), 1)
    tilt = np.array([0.0, *list(STEPS) * len(names)])
    delta = (
        np.concatenate((np.zeros_like(bias[:, None]), features.repeat(len(STEPS), axis=1)), 1)
        * tilt[None, :, None]
    )
    n, k = x.valid.shape
    usable = np.flatnonzero((x.count[x.owner] > 1) & (x.valid[x.owner].sum(1) > 1))
    multi = (x.count > 1) & (x.valid.sum(1) > 1)
    gains = np.zeros((n, len(tilt)))
    gradient = np.zeros((n, len(names)))
    truth = np.zeros_like(gradient)
    for lo in range(0, len(usable), 256):
        rows = usable[lo : lo + 256]
        i = x.owner[rows]
        prior = bias[i]
        if control != "no_a":
            prior = prior + x.other[rows]
        prior = np.where(x.valid[i], prior, -np.inf)
        rotation = None
        if control == "rotate":
            rotation = (np.arange(k) + 1) % x.valid[i].sum(1, keepdims=True)
        inc, grad, q = predictions(prior, delta[i], x.density[rows], features[i], rotation)
        np.add.at(gains[:, 1:], i, inc / x.count[i, None])
        np.add.at(gradient, i, grad / x.count[i, None])
        label = np.take_along_axis(features[i], x.target[i, None, None].clip(min=0), axis=2).squeeze(2)
        np.add.at(truth, i, (label - (q[:, None] * features[i]).sum(-1)) / x.count[i, None])
    hit = multi & (x.target >= 0)
    slopes = {}
    for j, key in enumerate(names):

        def estimate(v, mask, j=j):
            avg = v[mask, j].mean()
            f = np.unique(x.family[mask], return_inverse=True)[1]
            se = np.linalg.norm(np.bincount(f, weights=v[mask, j] - avg)) / len(f)
            return [float(avg), float(se)]

        slopes[key] = dict(
            gradient=estimate(gradient, multi),
            retained=estimate(gradient, hit),
            identity=estimate(truth, hit),
        )
    fold = np.unique(x.family, return_inverse=True)[1] % 5
    chosen = np.empty(n, np.int64)
    options = ["zero"] + [f"{a}{s:+.1f}" for a in names for s in STEPS]
    choices = []
    for f in range(5):
        index = (fold != f) & multi
        best = int(np.argmax(gains[index].mean(0) - 0.0005 * tilt**2))
        chosen[fold == f] = best
        choices.append(options[best])
    result = dict(
        multi=int(multi.sum()),
        retained_multi=int(hit.sum()),
        slopes=slopes,
        choices=choices,
        grid=dict(zip(options, gains[multi].mean(0).tolist(), strict=True)),
        transfer=float(gains[np.arange(n), chosen][multi].mean()),
    )
    return result, delta[np.arange(n), chosen]


def credit(x, score, before=None):
    live = x.target >= 0
    z = np.where(x.valid[live], score[live], -np.inf)
    y = x.target[live, None]
    c = np.take_along_axis(z, y, axis=1)
    rank = (z > c).sum(1) + ((z == c) & (np.arange(z.shape[1]) < y)).sum(1)
    out = np.zeros(len(live)) if before is None else before.copy()
    change = (rank != y[:, 0]) if before is not None else np.ones_like(rank, dtype=bool)
    out[np.flatnonzero(live)[change]] = 1 / (1 + rank[change])
    return out


def run(role):
    x = data(role)
    require(
        (x.valid == (np.arange(x.valid.shape[1])[None, :] < x.valid.sum(1, keepdims=True))).all(), "nonprefix"
    )
    x.count, x.full, x.other = leave_one(x.owner, x.density, len(x.rows))
    require(((x.count > 0) | ~x.valid.any(1)).all(), "unmeasured")
    axes = {k: v for k, v in x.features.items() if k != "incumbent"}
    zero = np.zeros_like(x.graph)
    reports = {}
    rr = dict(emission=credit(x, x.full))
    if role == "w1":
        rr["v13"] = x.before
    pairs = []
    for control in ("native", "rotate", "no_a"):
        r, delta = compare(x, zero, axes, control)
        reports[control] = r
        rr[control] = credit(x, x.full + delta)
        pairs.append((control, "emission"))
        if role == "w1":
            rr["v13_" + control] = credit(x, x.anchor + delta, x.before)
            pairs.append(("v13_" + control, "v13"))
    if role == "fit":
        for key, v in axes.items():
            for sign in (-1, 1):
                name = f"{key}{sign:+d}"
                bias = sign * v
                r, d = compare(x, bias, {key: v}, "native")
                reports[name] = r
                rr[name] = credit(x, x.full + bias)
                rr[name + "_adjust"] = credit(x, x.full + bias + d)
                pairs.append((name + "_adjust", name))
    else:
        reports["incumbent"] = compare(x, zero, dict(incumbent=x.features["incumbent"]), "native")[0]
    pts, bands = contest.common.intervals(
        "history" if role == "w1" else "prospective", x.family, x.cells, rr, pairs
    )
    print(role, pts, flush=True)
    return dict(
        owners=len(x.rows), empty=int((~x.valid.any(1)).sum()), points=pts, bands=bands, details=reports
    )


if __name__ == "__main__":
    code = digest(__file__)
    with usage.Scope() as scope, threadpool_limits(limits=1):
        panels = {role: run(role) for role in ("fit", "w1")}
    require(code == digest(__file__), "grade drift")
    issue.io.publish(ROOT / "grade.json", scope, issue=PIN, axis=DOMAIN, code=code, panels=panels)
