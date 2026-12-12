"""Fit-only latent-operator learning and calibration under held family halves."""

from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import novel_likelihood as law
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_descriptors as inputs
from scripts.discovery import novel_operator_contact as labels
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = inputs.ROOT
FACTORS = "367a681d0e37f1ea7221100ec2f38fc8f17dd15d59c959d2f34c214ace848cbf"
TARGETS = "12e042fcc0419463e21f3091e95ffaac33f7ec88962a47966727cc58ab54ea69"


def binding():
    return dict(
        factors=FACTORS,
        feature=inputs.binding(),
        targets=TARGETS,
        label=labels.binding(),
        arms=list(law.ARMS),
        reach=list(law.calibration.LAWS),
        steps=law.STEPS,
        penalty=law.PENALTY,
        objective=io.digest(law.__file__),
        reach_law=io.digest(law.calibration.__file__),
        issuer=io.digest(__file__),
        role="fit",
        allow_evaluation=False,
        allow_promotion=False,
    )


def splits(x, y):
    require(
        len(np.unique(y["family"]))
        == len(np.unique(np.column_stack((y["family"], x["fold"], x["side"])), axis=0)),
        "incoherent owner assignments",
    )
    for fold in range(1, 5):
        use = x["fold"] == fold
        for half in range(2):
            fit = np.flatnonzero(use & (x["side"] != half))
            test = np.flatnonzero(use & (x["side"] == half))
            require(
                len(fit) > 0
                and len(test) > 0
                and not np.intersect1d(y["family"][fit], y["family"][test]).size,
                "family overlap",
            )
            yield fold, half, fit, test


def upload(a):
    return torch.as_tensor(a, device="cuda")


def segment(ptr, q):
    n = np.diff(ptr)[q]
    ordinals = np.arange(n.sum()) + np.repeat(ptr[q + 1] - n.cumsum(), n)
    return ordinals


def prepare(x, y):
    t = perf_counter()
    q = x["features"].shape[0]
    n = len(y["family"])
    site = -upload(x["width"]).float().log()
    x0 = upload(x.pop("features")).contiguous()
    scores = x0.new_full((len(law.ARMS), q), torch.nan)
    hit = upload(y["hit"]) >= 0
    binary = upload(x["summary"])
    prior = x0.new_full((3, n), torch.nan)
    out = x0.new_full((3, n), torch.nan)
    coeff = []
    fits = []
    torch.cuda.synchronize()
    for fold, half, fit, test in splits(x, y):
        begin = perf_counter()
        reach = y["assigned"][fit] >= 0
        active = fit[reach]
        ptr = x["ptr"]
        lengths = np.diff(ptr)[active]
        live = np.arange(int(lengths.max())) < lengths[:, None]
        positions = upload(ptr[active, None] + np.where(live, np.arange(live.shape[1]), 0))
        use = upload(live)
        theta, report = law.train(
            x0[positions], use, hit[positions] & use, site[positions], upload(y["indexed"][active])
        )
        wb = law.calibration.mixture(upload(y["indexed"][fit]))
        truth = upload(reach).float()
        c, desc = law.calibration.train(binary[upload(fit)], truth, wb)
        rows = upload(segment(ptr, test))
        scores[:, rows] = (x0.index_select(0, rows) @ theta.float().T).T
        ids = upload(test)
        out[:, ids] = law.calibration.predict(c, binary[ids])
        rate = (wb @ truth) / wb.sum(-1)
        prior[:, ids] = torch.logit(rate)[:, None]
        coeff.append(theta)
        torch.cuda.synchronize()
        fits.append(
            dict(
                fold=fold,
                half=half,
                n=len(fit),
                held=len(test),
                positive=len(active),
                cells=int(lengths.sum()),
                padded=int(live.size),
                selection=report,
                reach=desc,
                fit_s=perf_counter() - begin,
            )
        )
        print(
            "trained",
            fold,
            half,
            len(active),
            report["steps"],
            max(report["trace"][2]),
            fits[-1]["fit_s"],
            flush=True,
        )
    require(
        bool(torch.isfinite(scores).all() & torch.isfinite(out).all() & torch.isfinite(prior).all()),
        "incomplete held predictions",
    )
    return (
        dict(
            score=scores.cpu().numpy(),
            reach=out.cpu().numpy(),
            base=prior.cpu().numpy(),
            theta=torch.stack(coeff).cpu().numpy(),
        ),
        fits,
        perf_counter() - t,
    )


@torch.inference_mode()
def run():
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    start = perf_counter()
    _, x = inputs.load(FACTORS)
    _, y = labels.load(TARGETS)
    values, report, t = prepare(x, y)
    path = ROOT / "oof.npz"
    with path.open("xb") as f:
        np.savez(f, **values)
    return dict(
        binding=binding(), sha=io.digest(path), fits=report, projection_s=t, total_s=perf_counter() - start
    )


def load(pin):
    doc = read_receipt(ROOT / "oof.json", pin)
    require(doc["binding"] == binding(), "different operator law")
    with np.load(checked(ROOT / "oof.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    result.update(
        scope=scope.report(),
        process=usage.process(),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        gpu=torch.cuda.max_memory_allocated() / 2**30,
    )
    print({k: v for k, v in result.items() if k not in ("binding", "fits")})
    io.stamp(ROOT / "oof.json", result)
