"""Index prior connectivity programs once, then compile new TRAIN topologies."""

import json

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import cluster_extend as ext
from scripts.discovery import cluster_train_order as train
from scripts.discovery.refit_model_data import require

build = ext.build
ROOT = build.ROOT
HELD = "55541193d156534188c24c3ba6978841424ce174a4c7c69e79d74e25b943a8c6"


def binding():
    return dict(
        parent=ext.PIN,
        held=HELD,
        train=train.PIN,
        compiler=ext.release.binding(),
        builder=build.digest(__file__),
    )


def resolve(x):
    release = json.loads(checked(ROOT / "release.json", ext.PIN).read_bytes())
    require(release["binding"] == ext.release.binding(), "compiler changed")
    old = json.loads(checked(ROOT / "held.json", HELD).read_bytes())
    idx = np.load(checked(ROOT / "held_index.npy", old["index"]))
    db = {}
    for r, role in enumerate(build.order.ROLES):
        part = build.order.load(role)
        for j, key in enumerate(ext.keys(part)):
            if part.width[j] <= 3:
                db.setdefault(key, (r, j))
    for j, key in enumerate(ext.keys(ext.held.load())):
        db.setdefault(key, tuple(idx[j]))
    fresh = []
    loc = np.empty((len(x.position), 2), np.int32)
    for j, key in enumerate(ext.keys(x)):
        found = db.get(key)
        if found is None:
            found = (len(build.order.ROLES) + 1, len(fresh))
            db[key] = found
            fresh.append(j)
        loc[j] = found
    return loc, np.array(fresh)


def main():
    proof = binding()
    with usage.Scope() as scope:
        x = train.load()
        require(max(x.width) <= 3 and len(x.position) == 61952 * 15, "wrong train")
        loc, fresh = resolve(x)
        print(np.bincount(loc[:, 0]), len(fresh), usage.process(), flush=True)
        sub = ext.subset(x, fresh)
        file = ROOT / "train_index.npy"
        if file.exists():
            require(np.array_equal(np.load(file), loc), "changed mapping")
        else:
            np.save(file, loc)
        blocks = []
        for start in range(0, len(fresh), build.BLOCK):
            block = build.batch("train", sub, start, proof)
            blocks.append(block)
            if len(blocks) % 32 == 1:
                print(len(blocks), np.max([b["quantiles"][-1] for b in blocks], 0), flush=True)
        print(np.max([b["quantiles"][-1] for b in blocks], 0))
    target = ROOT / "train.json"
    require(proof == binding(), "drift")
    with target.open("x") as f:
        json.dump(
            dict(
                binding=proof,
                index=build.digest(file),
                blocks=blocks,
                scope=scope.report(),
                process=usage.process(),
            ),
            f,
        )
    print(build.digest(target), scope.report(), usage.process())


if __name__ == "__main__":
    main()
