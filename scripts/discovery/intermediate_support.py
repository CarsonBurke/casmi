"""Four-fold independent parent counts for observed intermediate comparisons."""

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import head_contest_grade as grade
from scripts.discovery import intermediate_build as build
from scripts.discovery.refit_model_data import digest, require

ROOT = build.ROOT
PINS = dict(
    fit="07283bca86b8f5fad8f6163ead99cb7c2f25c87fb3232a84a6de38acc560cb4f",
    w1="950891bb342345ec0fc6a0a8377f060b8d8d1c9de6f87292f0ba6123a8210fe7",
    h1="19b8187319e42be405544501365c4b65c5bcd0af013277c949a4e5b2a9af56a2",
    np500="9732c3bbe32151a6243f902fea4798c775a4a5b28e180c3859c9593d51bd86e4",
)


def read(name):
    meta = grade.read_receipt(ROOT / (name + ".json"), PINS[name])
    require(meta["role"] == name, "wrong activation")
    return build.archive.load(ROOT / (name + ".npz"), meta["payload"])


def signature(x):
    return x.signature ^ (x.polarity.astype(np.int64) << 62)


def isolated(x):
    same = (x.slot[1:] == x.slot[:-1]) & (x.peak[1:] == x.peak[:-1])
    return ~np.r_[same, False] & ~np.r_[False, same]


def inventory(x):
    require(
        sum(len(np.unique(x.family[x.fold == i])) for i in range(1, 5)) == len(np.unique(x.family)),
        "fold leak",
    )
    signed = signature(x)
    vocab, code = np.unique(signed, return_inverse=True)
    family, inv = np.unique(x.family, return_inverse=True)
    f = np.zeros(len(family), np.uint8)
    f[inv] = x.fold

    def count(mask):
        packed = np.unique(code[mask] * len(family) + inv[x.owner[mask]])
        base = packed // len(family)
        donor = f[packed % len(family)]
        counts = np.bincount(base * 5 + donor, minlength=5 * len(vocab)).reshape(-1, 5).astype(np.int32)
        return counts.sum(axis=1, keepdims=True, dtype=np.int32) - counts

    pos = x.slot == 0
    return vocab, code, count(pos), count(pos & isolated(x))


@njit(cache=True)
def compare(offset, peak, code, n, strict):
    """Compare every candidate to slot zero within the same acquisition at the same peak."""
    out = np.zeros((len(offset), offset.shape[1] - 1, 6), np.int32)
    for i in range(len(offset)):
        for j in range(1, offset.shape[1] - 1):
            a, ae = offset[i, 0], offset[i, 1]
            b, be = offset[i, j], offset[i, j + 1]
            result = out[i, j]
            while a < ae or b < be:
                p = peak[a] if b == be or (a < ae and peak[a] < peak[b]) else peak[b]
                u, v = a, b
                while a < ae and peak[a] == p:
                    a += 1
                while b < be and peak[b] == p:
                    b += 1
                left = right = -1
                for r in range(u, a):
                    if not np.any(code[v:b] == code[r]):
                        left = max(left, n[r])
                for r in range(v, b):
                    if not np.any(code[u:a] == code[r]):
                        right = max(right, n[r])
                result[0] = max(result[0], left, right)
                result[1] = max(result[1], int(min(left, right) >= 0))
                result[2] = max(result[2], min(left, right))
                result[3] = max(result[3], left)
                result[4] = max(result[4], right)
                if a == u + 1 and b == v + 1 and left >= 0:
                    result[5] = max(result[5], min(strict[u], strict[v]))
    return out


def panel(x, code, counts, strict, fold, width):
    offset = np.r_[0, np.bincount(x.owner * width + x.slot, minlength=len(fold) * width).cumsum()]
    idx = np.lib.stride_tricks.sliding_window_view(offset, width + 1)[::width]
    q = fold[x.owner]
    return compare(idx, x.peak, code, counts[code, q], strict[code, q])


def masks(arr):
    any_, changed, both, first, second, strict = np.moveaxis(arr, -1, 0)
    return dict(
        changed=changed > 0,
        either=any_ > 0,
        head=first > 0,
        challenger=second > 0,
        both=both > 0,
        two=both >= 2,
        strict=strict > 0,
        strict_two=strict >= 2,
        strict_five=strict >= 5,
    )


def main(scope):
    fit = read("fit")
    vocab, code, n, s = inventory(fit)
    result = panel(fit, code, n, s, fit.fold, 2)
    report = dict(fit={k: int(v[:, 1].sum()) for k, v in masks(result).items()})
    print(report, flush=True)
    tape = dict(fit=result)
    rest = list(PINS)[1:]
    ext = {key: read(key) for key in rest}
    joined, alias = np.unique(
        np.concatenate([vocab] + [signature(ext[k]) for k in rest]), return_inverse=True
    )

    def project(arr):
        b = np.zeros((len(joined), 5), np.int32)
        b[alias[: len(vocab)]] = arr
        return b

    n, s = project(n), project(s)
    start = len(vocab)
    for name, x in ext.items():
        code = alias[start : start + len(x.peak)]
        start += len(code)
        tape[name] = panel(x, code, n, s, np.zeros(len(x.rows), np.uint8), 15)
        p = grade.Panel(grade.load(name))
        win = p.win & p.d["same"]

        def summary(m, win=win, p=p):
            return dict(
                n=int((win & m).sum()),
                rr=float(p.w @ ((win & m) * (1 - 1 / grade.RANK)).sum(1)),
                same_route_rr=float(p.w @ ((win & m & p.route) * (1 - 1 / grade.RANK)).sum(1)),
            )

        report[name] = {k: summary(v) for k, v in masks(tape[name]).items()}
        print(name, report[name], flush=True)
    payload = build.archive.save(ROOT / "support.npz", **tape)
    build.archive.publish(
        ROOT / "support.json", scope, parents=PINS, payload=payload, program=digest(__file__), report=report
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        main(scope)
