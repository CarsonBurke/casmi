"""Four acquisition draws, paired frozen detector comparison, FIT validation only."""

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import cluster_extend as ext
from scripts.discovery import cluster_issue as issue
from scripts.discovery import detector_issue as old
from scripts.discovery.refit_model_data import require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

recipe = issue.recipe
table = recipe.cluster_table
base = recipe.base
PIN = "55541193d156534188c24c3ba6978841424ce174a4c7c69e79d74e25b943a8c6"
FIT = "43e3258d8835670b95a843663746bd6767d31e878bc9cb8dbcf5ebe3d84a8e46"


class Held(table.Table):
    def __init__(self, graph):
        root = table.ROOT
        doc = read_receipt(root / "held.json", PIN)
        ref = read_receipt(root / "release.json", table.PIN)
        require(
            doc["binding"]
            == dict(parent=table.PIN, held=ext.held.PIN, builder=ext.build.digest(ext.__file__))
            and ref["binding"] == ext.release.binding(),
            "wrong release",
        )
        role, row = np.load(checked(root / "held_index.npy", doc["index"])).T
        held = ext.held.load()
        self.pos = torch.tensor(held.position, device="cuda", dtype=torch.long)
        self.graph = graph
        ranges = np.full((len(row), 2), -1, np.int64)
        stats = np.zeros((len(row), 5), np.int64)
        pieces = []
        length = 0
        for r, name in enumerate((*ext.build.order.ROLES, "held")):
            meta = doc if name == "held" else ref["records"][name]
            for j, b in enumerate(meta["blocks"]):
                begin = j * ext.build.BLOCK
                use = np.flatnonzero((role == r) & (row >= begin) & (row < begin + b["count"]))
                if not len(use):
                    continue
                idx, inv = np.unique(row[use] - begin, return_inverse=True)
                with np.load(checked(root / f"{name}_{begin}.npz", b["pin"])) as z:
                    off = z["offsets"]
                    stats[use] = z["stats"][row[use] - begin]
                    mask = np.zeros(b["count"], bool)
                    mask[idx] = True
                    words = z["code"].view(np.int64)[np.repeat(mask, np.diff(off))]
                    end = length + np.cumsum(np.diff(off)[idx])
                    ranges[use] = np.stack((np.r_[length, end[:-1]], end), 1)[inv]
                    pieces.append(torch.from_numpy(words).cuda())
                    length += len(words)
        self.code = torch.cat(pieces)
        assert length < 2**31
        self.ranges = torch.tensor(ranges, device="cuda", dtype=torch.int32)
        cap = np.zeros(len(row), np.int32)
        for w, (slots, saved) in reversed(table.LIMITS.items()):
            cap[(stats[:, 0] <= w) & (stats[:, 3] <= slots) & (stats[:, 4] <= saved)] = w
        require(
            cap.all()
            and np.array_equal(stats[:, 0], np.diff(held.atom_off))
            and np.array_equal(stats[:, 2], np.diff(ranges).ravel())
            and torch.equal(graph.lengths(self.pos), torch.tensor(stats[:, 0], device="cuda")),
            "geometry mismatch",
        )
        self.width = torch.tensor(cap, device="cuda")


@torch.inference_mode()
def run():
    base.refit_model.configure()
    net = issue.models(FIT)[0]
    menu, y = base.menus.fit()
    ids = np.flatnonzero(y.validation)
    pos = old.rivals.positions(menu, y)[y.validation[y.train | y.validation]]
    ref = old.prior.inputs()["held"]
    require(sha(pos) == ref["pos"] and sha(ids) == ref["owner"], "wrong owners")
    raw = base.scans.load("fit")
    require(np.array_equal(raw.owners, menu.owners), "wrong spectra")
    scans = recipe.poly.Scans(raw)
    del raw
    tape = Held(base.graphs.load("fit", base.graphs.PINS["fit"], menu))
    key = torch.tensor(pos.flatten(), device="cuda")
    require(torch.equal(key.sort().values, tape.pos), "wrong slate")
    owner = torch.tensor(ids, device="cuda")[torch.arange(len(key), device="cuda") // 15]
    widths = recipe.Fit.widths
    bucket = torch.bucketize(tape.lengths(key), torch.tensor(widths, device="cuda"))
    groups = bucket.argsort().split(bucket.bincount(minlength=len(widths)).tolist())
    out = torch.empty(len(key), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for width, group in zip(widths, groups, strict=True):
            for ix in group.split(8192 // width):
                if not len(ix):
                    continue
                p = key[ix]
                edges = tape.gather(p, width)
                g = net.encode(edges)
                schedule = tape.schedule(p, width)
                f = scans.offset[owner[ix]]
                n = scans.offset[owner[ix] + 1] - f
                total = 0.0
                for i in range(4):
                    obs = scans.observation(f + ((2 * i + 1) * n) // 8)
                    law = net.spectrum(g, obs, schedule, net.parameters_for(g, obs, edges))
                    total = total + law.gather(2, recipe.poly.emitter.bins(obs.mz)).log().mean((1, 2))
                out[ix] = 2 * total
    result = out.cpu().numpy().reshape(pos.shape)
    require(np.isfinite(result).all(), "invalid values")
    print(torch.cuda.max_memory_reserved() / 2**30)
    return result


if __name__ == "__main__":
    with usage.Scope() as scope:
        x = run()
    issue.io.publish(
        issue.ROOT / "held.json",
        scope,
        fit=FIT,
        programs=PIN,
        code=ext.build.digest(__file__),
        payload=issue.io.save(issue.ROOT / "held.npz", scores=x),
        allow_evaluation=False,
    )
