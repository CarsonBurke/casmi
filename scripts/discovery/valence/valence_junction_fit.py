"""Independent partner-fold fits of posterior odds against the catalogue."""

from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse.novel_graph import update
from scripts.discovery import fit_routes_target
from scripts.discovery import valence_assembly_resolve as resolver
from scripts.discovery import valence_junction as evidence
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

io = evidence.io
ROOT = evidence.ROOT
FEATURES = "c5ea1fc65ae39646971e5ce7a29af0b19bc0f0658ab16aec95802be6548c686f"
RESOLVED = "c623a0e5ba512be008874d38d4c668f6e481a47f56617655aeb42ac6a2af0c2b"
ARMS = ("native", "chemistry", "product", "all")
K = evidence.issue.K


def binding():
    return dict(
        evidence=FEATURES,
        targets=RESOLVED,
        role="fit",
        source=io.digest(__file__),
        folds=evidence.audit.FOLDS,
        arms=list(ARMS),
        allow_evaluation=False,
        allow_promotion=False,
    )


def masks():
    x = np.ones((len(ARMS), len(evidence.NAMES) + 1), bool)
    j = len(evidence.NATIVE)
    k = j + len(evidence.CHEMISTRY)
    x[0, j:-1] = False
    x[1, k:-1] = False
    x[2, j:k] = False
    return x


def partner(folds, n):
    return folds == ((n - 1) ^ 1) + 1


def labels(ids, indexed, valid, fixed):
    # Identity and availability only as training responses. Never alter held features.
    target = (ids[:, fixed : fixed + valid.shape[1]] == ids[:, :1]) & ~indexed[:, None]
    require(not (target & ~valid).any(), "unlisted answer collided with native catalogue")
    weights = target / np.maximum(1, target.sum(1, keepdims=True))
    return weights.astype(np.float32), indexed | target.any(1)


def objective(x, theta, base, y, penalty):
    """Dense 256-way continuation plus an implicit null logit at zero."""
    z = (theta.float() @ x.T).view(-1, *base.shape) + base
    norm = torch.logaddexp(torch.logsumexp(z, dim=-1), z.new_zeros(()))
    loglike = norm - (z.masked_fill(~torch.isfinite(base), 0.0) * y).sum(-1)
    loss = loglike.double().sum(-1) + 0.5 * (penalty * theta.square()).sum(-1)
    p = (z - norm[:, :, None]).exp()
    grad = ((p - y).flatten(1) @ x).double() + theta * penalty
    return loss, grad


def train(x, base, y, verify=False):
    keep = torch.as_tensor(masks(), device=x.device)
    n = len(x)
    x = x.flatten(0, 1)
    mask = torch.isfinite(base).flatten()
    data = x[mask]
    std, avg = torch.std_mean(data, dim=0, correction=0)
    sd = torch.where(std > 1e-7, std, 1.0)
    x = torch.nn.functional.pad((x - avg) / sd, (0, 1), value=1.0)
    d = x.shape[1]
    theta = torch.zeros_like(keep, dtype=torch.float64)
    reg = theta.new_full((d,), 8.0)
    reg[-1] = 0.01
    raw = x[mask]
    cov = (raw.T @ raw).double() * (n / len(raw))
    h = torch.linalg.inv_ex(cov * keep[:, None, :] * keep[:, :, None] + torch.diag(reg)).inverse
    delta = 0.0
    previous = step = None
    rates = theta.new_tensor([1.0, 0.5, 0.25, 0.125, 0.03125, 0.00390625, 0.0])
    arms = torch.arange(len(ARMS), device=x.device)
    for i in range(81):
        loss, grad = objective(x, theta, base, y, reg)
        if i == 0:
            first = loss
            if verify:
                with torch.enable_grad():
                    t = theta.detach().requires_grad_()
                    z = (t.float() @ x.T).reshape(-1, *base.shape) + base
                    logits = torch.nn.functional.pad(z, (0, 1))
                    goal = torch.cat([y, 1.0 - y.sum(1, keepdim=True)], dim=1)
                    logs = logits.log_softmax(-1)
                    ce = -(logs.masked_fill(goal == 0, 0.0) * goal).double().sum((1, 2))
                    g = torch.autograd.grad(ce.sum(), t)[0]
                    delta = max(float((loss - ce).abs().max()), float((grad - g).abs().max())) / n
                    require(delta < 1e-5, "different loss or gradient")
        grad = grad * keep
        if i:
            h = update(h, step, grad - previous)
        direction = torch.bmm(h, grad[:, :, None]).squeeze(-1) * keep
        decrement = (direction * grad).sum(-1) / n
        if i == 80 or (i % 4 == 0 and bool((decrement < 1e-6).all())):
            break
        # Candidate scores reused along the whole line search.
        trial = theta[None] - rates[:, None, None] * direction[None]
        z = (theta.float() @ x.T).view(-1, *base.shape) + base
        dz = (direction.float() @ x.T).view_as(z)
        scores = z[None] - rates.float()[:, None, None, None] * dz[None]
        normal = torch.logaddexp(scores.logsumexp(-1), scores.new_zeros(()))
        value = (normal - (scores.masked_fill(~torch.isfinite(base), 0.0) * y).sum(-1)).double().sum(-1)
        value += 0.5 * (reg * trial.square()).sum(-1)
        choice = trial[value.argmin(0), arms]
        previous, step = grad, choice - theta
        theta = choice
    require(
        bool((loss <= first + 1e-5).all() & torch.isfinite(theta).all() & (theta[~keep] == 0).all()),
        "nonfinite or worse likelihood",
    )
    beta = theta[:, :-1] / sd
    intercept = theta[:, -1] - beta @ avg.double()
    trace = torch.stack((first / n, loss / n, decrement)).tolist()
    return beta.float(), intercept.float(), dict(steps=i, trace=trace, verification=delta)


def run():
    start = perf_counter()
    x = evidence.load(FEATURES)
    y, meta = resolver.load(RESOLVED)
    labels_all = fit_routes_target.load(evidence.audit.FOLDS)
    who = x["who"]
    folds = labels_all.folds[who]
    fixed = meta["fixed"]
    require(
        np.array_equal(who, y["who"])
        and np.array_equal(y["family"], labels_all.family[who])
        and np.array_equal(x["native"], y["prices"][:, fixed : fixed + K])
        and np.array_equal(y["indexed"], labels_all.indexed[who]),
        "crossed rosters",
    )
    active = np.zeros(x["native"].size, bool)
    active[x["rows"]] = ~x["duplicate"]
    active = active.reshape(len(who), K)
    target, used = labels(y["ids"], y["indexed"], active, fixed)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("highest")
    width = len(evidence.NAMES)
    feat = torch.zeros((len(who) * K, width), device=device)
    feat[torch.as_tensor(x["rows"], device=device)] = torch.as_tensor(x["x"], device=device)
    feat = feat.view(len(who), K, width)
    valid = torch.as_tensor(active, device=device)
    base = feat[:, :, evidence.NAMES.index("mass")].masked_fill(~valid, -torch.inf)
    logits = torch.empty((len(ARMS), len(who), K), device=device)
    trace = []
    indexed = y["indexed"]
    covered = np.zeros(len(who), bool)
    ready = perf_counter()
    for k in range(1, 5):
        ref = partner(folds, k)
        source = ref & used
        hold = folds == k
        require(
            not np.intersect1d(y["family"][source], y["family"][hold]).size
            and not covered[hold].any()
            and (folds[source] >= 3).all() == (k >= 3),
            "family or producer violation",
        )
        a = torch.as_tensor(np.flatnonzero(source), device=device)
        b = torch.as_tensor(np.flatnonzero(hold), device=device)
        beta, intercept, log = train(
            feat[a], base[a], torch.as_tensor(target[source], device=device), verify=k == 1
        )
        n1, n0 = int((indexed & ref).sum()), int((~indexed & ref).sum())
        z = (beta @ feat[b].flatten(0, 1).T).reshape(len(ARMS), -1, K)
        logits[:, b] = z + base[b] + intercept[:, None, None] + np.log(n1 / n0)
        covered[hold] = True
        print(k, log, flush=True)
        trace.append(
            dict(
                fold=k,
                indexed=n1,
                unlisted=n0,
                held=int(hold.sum()),
                training=int(source.sum()),
                beta=beta.tolist(),
                intercept=intercept.tolist(),
                **log,
            )
        )
    z = logits.cpu().numpy()
    require(
        covered.all() and np.isfinite(z[:, active]).all() and np.isneginf(z[:, ~active]).all(),
        "invalid held scores",
    )
    path = ROOT / "held.npz"
    with path.open("xb") as f:
        np.savez(f, who=who, odds=z, folds=folds)
    return dict(
        binding=binding(),
        sha=io.digest(path),
        trace=trace,
        setup=ready - start,
        elapsed=perf_counter() - start,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


def load(pin):
    doc = read_receipt(ROOT / "held.json", pin)
    require(doc["binding"] == binding(), "different score policy")
    with np.load(checked(ROOT / "held.npz", doc["sha"]), allow_pickle=False) as f:
        return dict(f)


if __name__ == "__main__":
    with usage.Scope() as scope:
        stats = run()
    stats.update(process=usage.process(), scope=scope.report())
    print({k: v for k, v in stats.items() if k not in ("trace", "binding")})
    io.stamp(ROOT / "held.json", stats)
