"""Reconstruct frozen supervised offsets from the original honest FIT memory partitions."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import conditional_residual as model
from scripts.discovery import (
    cleavage_base as base,
)
from scripts.discovery import (
    panel_nested,
    refit_model,
    rel_issue,
    rel_issue_oof,
    rel_issue_release,
    rel_oof,
    rel_reader_data,
    transfer_fit,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


def routes(menu, folds):
    """Verify that neither an example nor its donor was used by its search model."""
    plan = rel_oof._plan()
    owners, route = rel_oof._axes(plan)
    axis = plan._a
    family = axis.family[axis.assignment[axis.family] != 0]
    score = rel_oof.read_receipt(rel_issue_oof.ROOT / "scores.json", rel_issue_release.TAPE)
    doc = rel_oof.read_receipt(rel_oof.ROOT / "fit.json", rel_issue_release.OOF)
    require(
        doc["contract"] == rel_oof._contract(plan)
        and np.array_equal(menu.owners, owners)
        and score["binding"]["routes"] == data.sha(route) == doc["contract"]["routes"]
        and score["binding"]["fit"] == rel_issue_release.OOF
        and np.array_equal(folds, transfer_fit.folds(panel_nested.Plan())),
        "unverified search route",
    )
    reports = []
    for i, donor in enumerate(transfer_fit.PAIR[1:], 1):
        q, d = folds == i, folds == donor
        index = int(route[q][0])
        r = doc["fits"][index]["binding"]
        train = route != index
        require(
            np.array_equal(q | d, ~train)
            and not np.any(q & d)
            and r["owners"] == data.sha(owners[train])
            and not np.intersect1d(family[q], family[d]).size
            and not np.intersect1d(family[~train], family[train]).size,
            "shared receiving, donor or search family",
        )
        reports.append(
            dict(
                fold=i,
                donor=donor,
                route=index,
                rows=int(q.sum()),
                support=int(d.sum()),
                fitting=r["n"],
                query=data.sha(owners[q]),
                memory=data.sha(owners[d]),
            )
        )
    return reports


def reconstruct(x, live, ions, coeff, outside):
    """Independent FP64 dot and normalized entropy calculation on one bounded block."""
    raw = x.double()
    z = torch.einsum("bkd,d->bk", raw, coeff.double()).masked_fill(~live, -torch.inf)
    n = live.sum(1).double()
    logsum = z.logsumexp(1)
    p = (z - logsum[:, None]).exp()
    entropy = logsum - (z.masked_fill(~live, 0.0) * p).sum(1)
    best, second = z.topk(2, 1).values.unbind(1)
    gap = torch.where(n > 1, best - second, 0.0)
    native = raw[..., 0]
    mean = native.masked_fill(~live, 0.0).sum(1) / n
    sd = (((native - mean[:, None]) ** 2).masked_fill(~live, 0.0).sum(1) / n).sqrt()
    aux = torch.stack(
        (
            torch.ones_like(n),
            n.log(),
            gap.log1p(),
            entropy,
            p.max(1).values,
            native.masked_fill(~live, -torch.inf).max(1).values,
            mean,
            sd,
            ions[..., 2].max(1).values.double().log1p(),
            ions[..., 9].max(1).values.double().log1p(),
            (ions[..., 0] > 0).sum(1).double().log1p(),
        ),
        1,
    )
    return z, logsum + aux @ outside.double(), aux


def verify(x, live, ions, targets, weights, z, miss, training, *, block=2048):
    """Replay NLL and the regularized objective including per-channel RMS scaling.

    The conditional optimizer normalizes within-menu contrasts over all
    positions of rows containing a hit. The binary optimizer has two
    positions on every row. Only the second has nonzero covariates.
    """
    coeff, outside = weights["coeff"], weights["outside"]
    order_ss = torch.zeros_like(coeff, dtype=torch.double)
    null_ss = torch.zeros_like(outside, dtype=torch.double)
    stats = []
    for a in range(0, len(x), block):
        r = slice(a, a + block)
        target = targets[r]
        hit = target < live.shape[1]
        pred, other, aux = reconstruct(x[r], live[r], ions[r], **weights)
        dz = (pred - z[r]).masked_fill(~live[r], 0.0).abs().max()
        dn = (other - miss[r]).abs().max()
        dx = x[r].double() - x[r, :1].double()
        dx.masked_fill_(~(live[r] & hit[:, None])[..., None], 0.0)
        order_ss += dx.square_().sum((0, 1))
        null_ss += aux.square().sum(0)
        actual = z[r].double()
        outside_logit = miss[r].double()
        partition = actual.logsumexp(1)
        null_odds = outside_logit - partition
        # The missing outcome has no molecule index, even for one-item menus.
        value = actual.gather(1, target.masked_fill(~hit, 0)[:, None]).squeeze(1)
        order = (partition - value).masked_fill(~hit, 0.0)
        null = torch.nn.functional.softplus(torch.where(hit, null_odds, -null_odds))
        nll = torch.logaddexp(partition, outside_logit) - torch.where(hit, value, outside_logit)
        stats.append(
            torch.stack(
                (dz, dn, hit.sum(), order.sum(), null.sum(), nll.sum(), (order + null - nll).abs().max())
            )
        )
    results = torch.stack(stats)
    n = live.shape[0]
    hit = results[:, 2].sum()

    def penalty(ss, count, w):
        scale2 = torch.where(ss > 0, ss / count, 1.0)
        return 0.5 * (scale2 * w.double().square()).sum()

    cond = (results[:, 3].sum() + penalty(order_ss, hit * live.shape[1], coeff)) / hit
    binary = (results[:, 4].sum() + penalty(null_ss, n * 2, outside)) / n
    values = torch.stack(
        (
            hit,
            results[:, 0].max(),
            results[:, 1].max(),
            results[:, 6].max(),
            results[:, 3].sum() / hit,
            results[:, 4].sum() / n,
            results[:, 5].sum() / n,
            cond,
            binary,
        )
    ).tolist()
    keys = (
        "hits",
        "max_logit_error",
        "max_outside_error",
        "factor_error",
        "order_nll",
        "miss_nll",
        "posterior_nll",
        "penalized_order",
        "penalized_null",
    )
    report = dict(zip(keys, values, strict=True))
    require(
        0 < values[0] <= n and np.isfinite(values).all() and max(values[1:3]) < 0.001 and values[3] < 1e-8,
        "raw posterior energy mismatch",
    )
    for key in ("order", "null"):
        diff = report[f"penalized_{key}"] - training[key][-1]
        require(abs(diff) < 1e-5, "regularized fit likelihood mismatch")
        report[f"{key}_difference"] = diff
    return report


@torch.inference_mode()
def issue(scope):
    require(not base.ROOT.exists() and not base.ROOT.is_symlink(), "already issued")
    refit_model.configure()
    start = perf_counter()
    proof = base.binding()
    fit = rel_oof.read_receipt(transfer_fit.ROOT / "fit" / "fit.json", base.FIT)
    saved, active, weights = transfer_fit.load(base.FIT)
    menu = rel_issue.load_fit()
    folds = np.frombuffer(transfer_fit.FOLD.read_bytes(), np.uint8)
    assignment = routes(menu, folds)
    expected = np.frombuffer(transfer_fit.TARGET.read_bytes(), np.uint8)
    require(
        data.sha(expected) == transfer_fit.TARGET_SHA
        and (expected <= menu.sid.shape[1]).all()
        and len(expected) == len(folds) == len(menu.owners) == 70902
        and int((expected == menu.sid.shape[1]).sum()) == 6577,
        "wrong FIT target projection",
    )
    hit = expected < menu.sid.shape[1]
    require(menu.valid[hit, expected[hit]].all(), "target outside issued support")
    table = transfer_fit.prepare_table(rel_reader_data.Table("fit"), "fit")
    require(
        table.proof == fit["inputs"]
        and np.array_equal(table.scores.cpu().numpy(), menu.scores)
        and np.array_equal(table.live.cpu().numpy(), menu.valid),
        "changed inputs",
    )
    f = rel_reader_data.upload(folds)
    targets = rel_reader_data.upload(expected.astype(np.int64))
    torch.cuda.synchronize()
    prep = perf_counter() - start
    # Reconstruct fold-specific memories only. The saved full memory never
    # contributes to an energy here. Equality checks detect changed statistics.
    all_rows, used, features, blocks = transfer_fit.build(table, targets, f, profile=False)
    require(
        torch.equal(active, used)
        and torch.equal(saved.graph, all_rows.graph)
        and torch.equal(saved.interaction, all_rows.interaction),
        "different aggregate memory",
    )
    require(
        all(
            row[k] == fitrow[k] == assignment[i][k]
            for i, (row, fitrow) in enumerate(zip(blocks, fit["blocks"], strict=True))
            for k in ("fold", "donor", "rows", "support")
        ),
        "changed fold counts",
    )
    del saved, all_rows, table.codes, table.index
    projected = perf_counter() - start - prep
    costs = {}
    candidates, misses = [], []
    for name in base.ARMS:
        arm = fit["reports"][name]
        t = perf_counter()
        params = weights[name]
        require(
            params["coeff"].tolist() == arm["coefficients"]
            and params["outside"].tolist() == arm["null_coefficients"],
            "changed global coefficients",
        )
        x = model.design(name, table.scores, features, table.public)
        z, miss = model.posterior(x, table.live, table.ions, **params)
        candidates.append(z.cpu().numpy())
        misses.append(miss.cpu().numpy())
        forward = perf_counter() - t
        check = verify(x, table.live, table.ions, targets, params, z, miss, arm)
        del x
        costs[name] = dict(**check, forward_s=forward, verify_s=perf_counter() - t - forward)
    z, null = np.stack(candidates), np.stack(misses)
    base.validate(z, null, menu.valid)
    require(proof == base.binding(), "source drift")
    with TemporaryDirectory(dir=base.ROOT.parent) as tmp:
        stage = Path(tmp) / "fit"
        stage.mkdir()
        z.tofile(stage / "logits")
        null.tofile(stage / "miss")
        report = dict(
            binding=proof,
            positions=data.sha(menu.sid),
            energy=data.sha(menu.scores),
            logits=data.sha(z),
            miss=data.sha(null),
            checks=costs,
            assignment=assignment,
            aggregate_memory_equal=True,
            active=len(active),
            blocks=blocks,
            setup_s=prep,
            projection_s=projected,
            elapsed_s=perf_counter() - start,
            allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            process=usage.process(),
            scope=scope.report(),
        )
        (stage / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        stage.rename(base.ROOT)
    print("Issued", data.digest(base.ROOT / "scores.json"), json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
