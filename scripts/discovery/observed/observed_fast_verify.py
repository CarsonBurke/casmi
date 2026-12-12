"""Run via python -I. Open the independent comparison tapes only after CSV closure."""

from __future__ import annotations

import hashlib
import io
import json
import os
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

SOURCE = Path(__file__).resolve().parent.parent
ROOT = Path("data/tmp/discovery_observed_bundle_20261212").resolve()
TEST = Path("data/raw/competition").resolve()
OFFLINE = Path("data/tmp/discovery_observed_transfer_20261212/scores").resolve()
TAPES = Path("data/tmp/discovery_observed_issue_20261212/test").resolve()
PIN = "a3cb0b6978fe1f0d41323aaed539a3156ce8b0749395fd4df87c5a85d79c7f42"
GUARD = 0.04


def execute(root, work, pins_addon):
    os.chdir(work)
    start = perf_counter()
    loader = runpy.run_path(str(root / "run.py"))
    pins = loader["install"](root, PIN, work)
    for name, expected in zip(("observed_fast.py", "observed_fast_order.py"), pins_addon, strict=True):
        raw = loader["verified"](SOURCE / name, expected)
        with (work / "scripts" / "discovery" / name).open("xb") as f:
            f.write(raw)
    import torch

    from scripts.discovery import observed_bank_io, observed_fast_order, runtime
    from scripts.discovery import observed_bundle_runtime as serving

    torch.cuda.init()
    timing = dict(cold=perf_counter() - start)

    def measure(name, func, *args, **kwargs):
        now = perf_counter()
        value = func(*args, **kwargs)
        torch.cuda.synchronize()
        timing[name] = perf_counter() - now
        print(name, timing[name], flush=True)
        return value

    capture = {}
    test = TEST / "test.parquet"
    table = measure("bank", serving.bank, root, test, pins)
    cert = serving.Certificates(root / "identity", pins["identity"])
    with torch.inference_mode():
        model = measure("restore", runtime.restore, root / "structure.pt", pins["structure"])
        m, audit = measure(
            "structure",
            observed_fast_order.serve,
            runtime,
            table,
            model,
            observed_bank_io.Stream,
            cert,
            bound=GUARD,
            capture=capture,
        )
        del model
        print(audit, flush=True)
        score = measure("transfer", serving.transfer, root, pins, table, m, "evidence", "joint", "cross")
    chosen = serving.select(m, score)
    missing = serving.fill_short(root, test, table, cert, chosen)
    names = measure("read_smiles", serving.read_smiles, root / "identity", chosen, pins["identity"])
    output = work / "submission.csv"
    serving.submit(output, table.ids, names, TEST / "sample_submission.csv")
    stats = dict(
        timing=timing,
        audit=audit,
        fallback=missing,
        seconds=perf_counter() - start,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        device=torch.cuda.get_device_name(),
        csv=hashlib.sha256(output.read_bytes()).hexdigest(),
    )
    for name, module in sys.modules.items():
        if (
            name.split(".")[0] in {"casmi", "scripts", "polars", "rdkit"}
            and getattr(module, "__file__", None)
            and not Path(module.__file__).resolve().is_relative_to(work)
        ):
            raise ValueError("external module " + name)
    return stats, capture, score, m


def prices(x, frozen, menu):
    """Check every active offer, both membership boundaries, and the conditional proof."""
    import numpy as np

    from scripts.discovery import runtime as rt
    from scripts.discovery.observed_bundle import require

    approx, exact, slot = x["approx"], x["exact"], x["slot"]
    layout, discarded = x["layout"], x["discarded"]
    valid = slot >= 0
    residual = np.abs(frozen[:, slot[valid]].T - exact[valid])
    max_err, misses, near, gap, raw_gap, top1, escaped = [], [], [], [], [], [], []
    n = len(layout.offsets) - 1
    depth = menu["sid"].shape[1]
    for i in range(n):
        a, b = layout.offsets[i : i + 2]
        lo, hi = layout.route_off[i : i + 2]
        correction = np.repeat(x["correction"][lo:hi], np.diff(layout.slot[lo : hi + 1]))
        truth, pred = frozen[0, a:b] + correction, approx[a:b] + correction
        require(np.isfinite(pred).all(), "nonfinite approximate tape")
        max_err.append(float(np.abs(pred - truth).max(initial=0.0)))
        before = rt.prefix(truth, depth + 1)
        after = rt.prefix(pred, depth)
        lost = np.setdiff1d(before[:depth], after, assume_unique=True)
        misses.append(len(lost))
        top1.append(bool(len(after) and before[0] != after[0]))
        if len(before) > depth:
            raw_gap.append(float(truth[before[depth - 1]] - truth[before[depth]]))
            near.append((raw_gap[-1], len(lost)))
        held = slot[i, valid[i]]
        saved = menu["positions"][i]
        escaped.append(len(np.setdiff1d(saved[saved >= 0], held, assume_unique=True)))
        truth[held - a] = pred[held - a] = -np.inf
        require(pred.max(initial=-np.inf) == discarded[i], "missed largest discard")
        if np.isfinite(discarded[i]):
            require(menu["positions"][i, -1] >= 0, "too few distinct candidates")
            gap.append(float(menu["scores"][i, -1] - truth.max()))
    by_gap = {}
    for threshold in (0.0001, 0.001, 0.01, 0.04):
        cell = [lost for margin, lost in near if margin <= threshold]
        by_gap[str(threshold)] = dict(n=len(cell), missing=sum(cell), worst=max(cell, default=0))
    return dict(
        total=len(approx),
        max_error=max(max_err),
        owner_max_p50_p95=np.percentile(max_err, [50, 95]).tolist(),
        guard_covers=sum(err <= GUARD for err in max_err),
        changed_first=sum(top1),
        omitted=sum(misses),
        worst_omitted=max(misses),
        affected=sum(bool(x) for x in misses),
        by_gap=by_gap,
        closest_gap=min(raw_gap),
        nearest=sorted(near)[:10],
        true_discard_gap=min(gap),
        escaped=sum(escaped),
        rescue_max_omitted=max(escaped),
        rescue_score_max=residual.max(0).tolist(),
        rescue_changed=(residual != 0).sum(0).tolist(),
    )


def compare(stats, capture, energy, m):
    import numpy as np

    from scripts.discovery import observed_bundle_runtime as serving
    from scripts.discovery.observed_bundle import require, verified

    t = perf_counter()
    doc = json.loads(
        verified(
            TAPES / "issue/scores.json", "840e59ad775c48feae9bcc90e9c4348e22a328d6fd6dd36671aa743ae9556484"
        )
    )
    path = TAPES / "issue/scores.f32"
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == doc["sha256"], "wrong signed prices")
    frozen = np.memmap(path, dtype=np.float32, mode="r", shape=tuple(doc["binding"]["shape"]))
    doc = json.loads(
        verified(
            TAPES / "menu/receipt.json", "0021ec7a5b86df45ce6cb1f282e6da120e7d54b6d245cb3f22e0dc6d3d4acb1c"
        )
    )
    with np.load(io.BytesIO(verified(TAPES / "menu/menu.npz", doc["sha256"])), allow_pickle=False) as x:
        menu = {k: x[k][1] for k in vars(m)}
    stats["tape"] = prices(capture, frozen, menu)
    stats["menu_changes"] = {k: int((value != menu[k]).sum()) for k, value in vars(m).items()}
    doc = json.loads(
        verified(OFFLINE / "receipt.json", "834d4d63f0b76ab0f2da8f3ef2705b71235da2032e0a43c87a45de34962f8891")
    )
    with np.load(
        io.BytesIO(verified(OFFLINE / "test.npz", doc["reports"]["test"]["sha256"])), allow_pickle=False
    ) as x:
        original = x["cross"][1, -1]
    delta = np.abs(energy - original)
    same = serving.select(m, energy) == serving.select(m, original)
    stats.update(
        max_abs=float(delta.max()),
        changed=int((delta != 0).sum()),
        same_first=int(same[:, 0].sum()),
        same_pos=int(same.sum()),
        csv_equal=stats["csv"] == "a2663b9a16849a64c1a20027a08d98cedff058d5d3593f089a315527e034c133",
        compare_s=perf_counter() - t,
    )
    return stats


if __name__ == "__main__":
    usage = runpy.run_path("src/casmi/core/usage.py")
    dest = Path("data/tmp/discovery_observed_fast_20261212").resolve()
    dest.mkdir(exist_ok=True)
    source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with usage["Scope"]() as scope, TemporaryDirectory(dir=dest) as tmp:
        stats = compare(*execute(ROOT / "bundle", Path(tmp), sys.argv[1:]))
    stats.update(scope=scope.report(), usage=usage["process"](), pin=PIN, addon=sys.argv[1:], driver=source)
    print(json.dumps(stats, allow_nan=False), flush=True)
    with (dest / (source[:12] + "-" + sys.argv[2][:12] + ".json")).open("x") as f:
        json.dump(stats, f, allow_nan=False, indent=2)
    if (
        sum(stats["menu_changes"].values())
        or stats["changed"]
        or not stats["csv_equal"]
        or stats["tape"]["max_error"] > GUARD
        or sum(stats["tape"]["rescue_changed"])
    ):
        raise ValueError("precision, reprice or membership mismatch")
