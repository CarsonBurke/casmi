"""Independent physical address and direction checks. No target or training policy reads."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import path_archive
from scripts.discovery import path_context_deploy as deploy
from scripts.discovery import path_context_deploy_issue as issue
from scripts.discovery.refit_model_data import require


def anchors(batch, b, kept, stored):
    active = total = 0
    for first in range(0, len(kept), 512):
        ids = np.arange(first, min(first + 512, len(kept)))
        rows = kept[ids]
        peaks = b.values[ids]
        features = stored[ids]
        live = rows >= 0
        q, k = np.nonzero(live)
        address = rows[q, k]
        scan = np.searchsorted(batch.peak_off, address, side="right") - 1
        owner = np.searchsorted(batch.owner_offsets, scan, side="right") - 1
        require(
            np.array_equal(live, peaks[:, :, 0] > 0)
            and (rows[~live] == -1).all()
            and not features[~live].any()
            and np.array_equal(owner, ids[q])
            and np.array_equal(batch.mz[address].astype(np.float32), peaks[q, k, 0])
            and np.array_equal(scan - batch.owner_offsets[owner], peaks[q, k, 5]),
            "misplaced retained observation",
        )
        total += len(address)
        active += int(np.count_nonzero(features[:, :, 16] & 0x7FFF))
    return total, active


def direct(b, owner):
    # No hashing, grouping, zero-pruning, or aliasing. Expand this query's
    # original physical cuts in candidate order, retaining duplicates.
    take = b.index[owner]
    sizes = b.cut_off[take + 1] - b.cut_off[take]
    first = b.cut_off[take] - (sizes.cumsum() - sizes)
    raw = np.repeat(first, sizes) + np.arange(sizes.sum())
    key = np.zeros((len(raw), 56), np.uint8)
    key[:, 4] = b.cuts[raw, 4]
    key[:, 8:24] = b.cuts[raw, 8:24]
    key[:, 32:48] = np.repeat(b.whole[take, 8:24], sizes, axis=0)
    return issue.trajectory_ladder_marks.moments(key, b.values[owner])[0]


def check():
    root = issue.ROOT / "issue"
    doc = path_archive._receipt(root, deploy.PIN, issue.binding())
    columns = path_archive._columns("B4", root, issue.layout(doc), doc["files"])
    batch, b, axes = issue._open(doc["binding"])
    require(axes == doc["axes"], "changed input")
    with ThreadPoolExecutor(grant()) as pool:
        pending = {col.path.name: pool.submit(col.read) for col in columns}
        fields = {k: task.result()[0] for k, task in pending.items()}
    seen, unobserved = anchors(batch, b, fields["retained"], fields["features"])
    require(seen == doc["audit"][1], "wrong active count")
    del batch
    offsets = deploy._intervals(b)
    aliases, table = fields["alias"], fields["moments"]
    base = doc["prefix"]
    require(
        len(aliases) == offsets[-1]
        and np.min(aliases) == base
        and np.max(aliases) == base + len(table) - 1
        and not table[0].any(),
        "invalid global level range",
    )
    n = len(b.index)
    indices = np.unique(
        np.r_[
            np.linspace(0, n - 1, 192, dtype=int),
            issue.PREFIX - 1,
            issue.PREFIX,
            np.diff(offsets).argmax(),
            np.diff(offsets).argmin(),
        ]
    )
    count = anchors_with_path = 0
    for owner in indices:
        actual = table[aliases[offsets[owner] : offsets[owner + 1]] - base]
        expected = direct(b, owner)
        require(np.array_equal(actual, expected), "changed cut orientation or moment data")
        count += len(actual)
        anchors_with_path += int(np.count_nonzero(expected.any((1, 2))))
    return dict(
        kept=seen, omitted_support=unobserved, sample=len(indices), cuts=count, nonzero=anchors_with_path
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        print(check())
    print(usage.process(), scope.report())
