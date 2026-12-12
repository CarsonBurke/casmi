"""Authenticated physical FIT menu slice, plus separate post-omission labels for supervised learning."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import fit_routes_menu, fit_routes_tail, fit_routes_target
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_fit_rank as ranks
from scripts.discovery.refit_model_data import require

source = ranks.source
CONTACTS = "8b18988ad0470f2e4eecdc7f09262bb2bfae486a2c5fb72792da4da6886d8f9d"
RANK = "b6de59cbd91bed53431795c5fdfb1e301f90f280fdebfe4683a0164fc8fa61ea"
ROOT = source.ROOT / "supervision"
FIELDS = ("joint", "transfer", "native", "mass", "products", "flags", "channels", "valid")


def binding():
    return dict(
        source=source.binding(),
        ranks=RANK,
        contacts=CONTACTS,
        rank_code=grammar.digest(ranks.__file__),
        tail=ranks.TAIL,
        targets=ranks.TARGET,
        fields=list(FIELDS),
        producer=grammar.digest(__file__),
        score_folds=[1, 2, 3, 4],
        fit_only=True,
        allow_promotion=False,
    )


def split(family):
    """Stable halves independent of labels, owner count and menu contents."""
    a = np.asarray(family, np.uint64)
    a = (a ^ (a >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    a = (a ^ (a >> 27)) * np.uint64(0x94D049BB133111EB)
    return ((a ^ (a >> 31)) & 1).astype(np.uint8)


def packed(menu, tail, rows):
    def cat(a, b):
        return np.concatenate((a[rows], b[rows, :1]), axis=1)

    live = cat(menu.valid, tail.valid)
    require(np.all(live[:, 0]) and np.all(live[:, 1]), "deletion leaves an empty inventory")
    x = np.empty((*live.shape, len(FIELDS)), np.float32)
    columns = (
        (menu.scores, tail.scores),
        (menu.offsets.transfer, tail.transfer),
        (menu.native, tail.native),
        (menu.log_mass, tail.log_mass),
        (menu.adjustment, tail.adjustment),
        (menu.flags, tail.flags),
        (menu.channels, tail.channels),
    )
    for k, (a, b) in enumerate(columns):
        z = cat(a, b)
        # The model centers on the first surviving slot after physical deletion.
        if k in (0, 1, 3):
            z -= z[:, :1].copy()
        x[:, :, k] = np.where(live, z, 0)
    x[:, :, -1] = live
    require(np.isfinite(x).all(), "invalid menu prices")
    return x


def read_edges():
    contacts = source.load(CONTACTS)
    doc = json.loads(checked(ranks.ROOT / "receipt.json", RANK).read_bytes())
    require(
        doc["contacts"] == CONTACTS
        and doc["binding"] == source.binding()
        and doc["code"] == grammar.digest(ranks.__file__)
        and doc["labels"] == ranks.TARGET
        and doc["tail"] == ranks.TAIL,
        "foreign contact ranks",
    )
    with np.load(checked(ranks.ROOT / "ranks.npz", doc["sha"]), allow_pickle=False) as f:
        measured = f["measured"]
    pairs = contacts["pairs"][measured > 0]
    positions = measured[measured > 0] - 1
    return pairs[:, 0], positions, pairs[:, 1]


def prepare(root):
    menu = fit_routes_menu.load(source.RAW)
    tail = fit_routes_tail.load(ranks.TAIL)
    y = fit_routes_target.load(ranks.TARGET)
    require(
        menu.sha256 == y.menu == tail.menu and np.array_equal(menu.owners, tail.owners),
        "changed owner or nomination",
    )
    ix, k, expected = read_edges()
    after = np.where(y.target[ix] <= k, k + 1, k)
    donor = np.where(after == ranks.K, tail.sid[ix, 0], menu.sid[ix, np.minimum(after, ranks.K - 1)])
    require(np.array_equal(expected, donor), "different donor ordering")
    valid = np.zeros_like(menu.valid)
    valid[ix, k] = True
    require(int(valid.sum()) == len(expected) == 52213 and valid.any(1).sum() == 25664, "wrong coverage")
    side = split(y.family)
    require(
        len(np.unique(y.family.astype(np.int64) * 8 + (y.folds - 1) * 2 + side)) == len(np.unique(y.family)),
        "family split across sides",
    )
    output = []
    for fold in range(1, 5):
        rows = np.flatnonzero(y.folds == fold)
        path = root / f"fold-{fold}.npz"
        # A contiguous NPZ per fold isolates independent training roles on disk.
        np.savez(
            path,
            values=packed(menu, tail, rows),
            target=y.target[rows],
            contact=valid[rows],
            indexed=y.indexed[rows],
            side=side[rows],
            family=y.family[rows],
        )
        output.append(dict(fold=fold, owners=len(rows), sha=grammar.digest(path), bytes=path.stat().st_size))
    return output


def load(pin, fold):
    require(fold in (1, 2, 3, 4), "unknown role")
    doc = json.loads(checked(ROOT / "receipt.json", pin).read_bytes())
    require(doc["binding"] == binding() and doc["files"][fold - 1]["fold"] == fold, "changed prepared data")
    with np.load(checked(ROOT / f"fold-{fold}.npz", doc["files"][fold - 1]["sha"]), allow_pickle=False) as f:
        return dict(f)


if __name__ == "__main__":
    require(not ROOT.exists(), "already packed")
    with TemporaryDirectory(dir=source.ROOT) as folder:
        dst = Path(folder) / "release"
        dst.mkdir()
        with usage.Scope() as scope:
            files = prepare(dst)
        grammar.stamp(
            dst / "receipt.json",
            dict(binding=binding(), files=files, scope=scope.report(), usage=usage.process()),
        )
        dst.rename(ROOT)
    print(files, usage.process(), scope.report())
