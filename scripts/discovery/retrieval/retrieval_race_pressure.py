"""Evaluate the proposal on its FIT-only teacher, before any held target association."""

import json

import numpy as np

from casmi import usage
from scripts.discovery import fit_structure_issue, rel_bank
from scripts.discovery import retrieval_race as fit
from scripts.discovery.refit_model_data import digest, require


def information(z):
    top = z.max(-1)
    q = np.exp(z - top[:, :, None])
    total = q.sum(-1)
    q /= total[:, :, None]
    logz = top + np.log(total)
    entropy = logz - (q * np.where(np.isfinite(z), z, 0)).sum(-1)
    return dict(nll=logz - z[:, :, 0], effective=np.exp(entropy), trace=1 - (q * q).sum(-1))


def run():
    table = fit.bank.load(fit.BANK)
    catalog, layout = rel_bank.open_bank()
    target = rel_bank.answers(catalog)
    rows = catalog.off[catalog.group]
    tape, _ = fit_structure_issue.tape()
    selected = np.r_[table["slots"], -1]
    size = np.diff(layout.scores)
    ids = np.flatnonzero((target >= 0) & (size > 1))
    top = np.empty(len(ids), float)
    pressure = np.empty(len(ids), float)
    for j, i in enumerate(ids):
        x = tape[layout.scores[i] : layout.scores[i + 1]].astype(float)
        x[target[i] - rows[i]] = -np.inf
        top[j] = x.max()
        pressure[j] = np.exp(x - top[j]).sum()
    result = {}
    for arm, name in enumerate(("rank", "adaptive")):
        values = {}
        for a in range(0, len(ids), 2048):
            sl = slice(a, a + 2048)
            idx = ids[sl]
            slots = selected[table["index"][arm, idx]]
            local = slots - rows[idx, None, None]
            valid = slots >= 0
            require(
                np.all(slots[:, :, 0] == target[idx, None])
                and np.all(~valid | ((local >= 0) & (local < size[idx, None, None]))),
                "changed physical target or candidate axis",
            )
            price = tape[layout.scores[idx, None, None] + np.where(valid, local, 0)].astype(float)
            price[~valid] = -np.inf
            adjusted = price + table["offset"][arm, idx]
            block = dict(
                fraction=np.exp(price[:, :, 1:] - top[sl, None, None]).sum(-1) / pressure[sl, None],
                leader=(price[:, :, 1:].max(-1) == top[sl, None]),
            )
            for tag, z in (("native", price), ("corrected", adjusted)):
                block.update({tag + "_" + k: v for k, v in information(z).items()})
            for key, v in block.items():
                values.setdefault(key, []).append(v.mean(1))
        result[name] = {}
        for label, mask in (("all", size[ids] > 1), ("broad", size[ids] >= 10000)):
            result[name][label] = dict(
                n=int(mask.sum()), **{k: float(np.concatenate(v)[mask].mean()) for k, v in values.items()}
            )
    return dict(bank=fit.BANK, code=digest(__file__), stats=result, allow_promotion=False)


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = run()
    report.update(process=usage.process(), scope=scope.report())
    path = fit.ROOT / "pressure.json"
    with path.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(path, digest(path), report)
