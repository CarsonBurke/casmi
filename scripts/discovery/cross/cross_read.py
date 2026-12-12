"""Paired frozen reader analysis on the two already exposed populations."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import cross_grounded, cross_sid
from scripts.discovery import cross_menu as cm
from scripts.discovery import cross_scalar_tautomer as tail
from scripts.discovery import observed_issue_grade as labels
from scripts.discovery import writer_balanced_grade as prior
from scripts.discovery.refit_model_data import digest, require

ROOT = cm.ROOT
V13 = ROOT.parent / "discovery_cross_v13_20261212"
PINS = dict(
    history="ba4e234186a6cb1395fceeefc06f6535fc4667b02066e23d36f4e7a52b85a79c",
    prospective="03b7c1d9ebc673b0d14ef35b5f9e0fc85387cdeda5876b3f0cb63be20407471e",
    w1="0bc0cee88c1b2cd0472a75d8e781a317ace9c586a430b3204324c6c21567a6a7",
)
ATOM = "2c11ba65d61db77aacf03bdb4ad02e4685184c068ae7005436fce36a464e928e"
SCALAR = "7424c5b10b3773b86c2b18d8fe4dd1c3530efe39ec29fcb8ece7df0c1b5bd2ac"
ALT = "b11c86e697a0b7b246342d241f2c8dc1caf4d03b2e3c787e4a1ad8c0540a1acb"
TIES = "64cc0041dc2ac3e52c515035e5b97d1c615df474e8445eddfd691cd00fbb2ae2"


def original(role):
    with np.load(checked(ROOT / (role + ".npz"), PINS[role])) as f:
        d = dict(f)
    row = {k: d[k] for k in ("owners", "family", "cell")}
    for k, v in d.items():
        if "_" in k:
            arm, key = k.split("_", 1)
            row.setdefault(arm, {})[key] = v
    return row


def component(ref, groups, s, atom, mask, cell):
    result = {}
    for name, price in dict(
        native=s.native, base=s.base, physical=s.absolute, scalar=s.scalar, atom=atom, incumbent=ref.scores
    ).items():
        x = cm.summarize(ref, groups, price, mask)
        result[name] = cm.report(x, cell)
    return result


def fourth(role, atom, scalar):
    g = cross_grounded.load(atom, role)
    if role == "prospective":
        s = cm.replay.load(role, scalar)
    else:
        from scripts.discovery import cross_scalar_exclusion

        s = cross_scalar_exclusion.load(scalar)
    root = V13 if role == "prospective" else V13 / "masked"
    src = json.loads(checked(cross_sid.ROOT / (role + ".json"), cross_sid.PINS[role]).read_bytes())
    seal = json.loads(checked(root / "seal.json", src["source"]).read_bytes())
    table = pl.read_parquet(
        checked(root / "slots.parquet", seal["slots"]), columns=["molecule_id", "qid", "slot", "score"]
    )
    require(
        np.array_equal(g.owners[g.owner], table["molecule_id"].to_numpy())
        and np.array_equal(g.slot, table["slot"].to_numpy()),
        "crossed owners",
    )

    def dense(a):
        out = np.zeros(s.eligible.shape, a.dtype)
        out[g.owner, g.slot] = a
        return out

    ref = original("prospective")
    require(
        np.array_equal(ref["owners"], g.owners)
        and np.array_equal(s.owners, g.owners)
        and np.array_equal(dense(g.valid), s.eligible)
        and np.array_equal(s.sid[s.eligible], dense(g.sid)[s.eligible]),
        "mixed release",
    )
    family, cells, names, texts, _ = labels.prospective(SimpleNamespace(ids=g.owners))
    require(
        np.array_equal(family, ref["family"]) and np.array_equal(cells["enveda-180"], ref["cell"]),
        "stale labels",
    )
    keys = labels.masked_policy.as_keys(names)
    sk = labels.skeletons(texts, workers=labels.grant(), extend=False)
    require(sk.all(), "missing certificate")
    for k, pin in prior.rank.KEY_TABLES.items():
        checked(prior.rank.catalogue.ISO / (k + ".npy"), pin)
    shared = np.zeros_like(s.sid, dtype=np.uint64)
    shared[s.eligible] = prior.rank.catalogue._read("skel")[s.sid[s.eligible]]
    hit, audit = prior.identify(s.sid, s.eligible, shared, sk, keys, prior.rank.witnesses)
    require(not audit["empty"] and (hit.sum(1) <= 1).all(), "ambiguous")
    target = cm.grade.Reference(dense(table["score"].to_numpy()), hit, family, cells, 0)
    cell = ref["cell"]
    ties = json.loads(checked(V13 / "library-ties.json", TIES).read_bytes())
    avoid = table.filter(pl.col("qid").is_in(ties["cuts"]))["molecule_id"].unique().to_numpy()
    out = dict(cell=cell, family=family, owners=g.owners, clear=~np.isin(g.owners, avoid))
    joint = dense(g.joint)
    for name, score in dict(atom=joint, scalar=s.scalar, incumbent=target.scores).items():
        out[name] = cm.summarize(target, s.groups, score, s.eligible)
        print(role, name, cm.report(out[name], cell), flush=True)
    return out, component(target, s.groups, s, joint, s.eligible, cell)


def bootstrap(x, family, rng):
    _, k = np.unique(family, return_inverse=True)
    n = k.max() + 1
    total = np.zeros((n, x.shape[1]))
    np.add.at(total, k, x)
    count = np.bincount(k)
    blocks = []
    for _ in range(32):
        draws = rng.integers(n, size=(128, n))
        blocks.append(total[draws].sum(1) / count[draws].sum(1)[:, None])
    return np.vstack([x.mean(0), *blocks])


def compare(d):
    rng = np.random.default_rng(42400)
    result = {}
    for name in ("atom", "scalar"):
        rows = {}
        boot = []
        for a, b in ((original("history"), original("w1")), (original("prospective"), d)):
            ids, mat = cm.paired(a[name], b[name], a["cell"])
            boot.append(bootstrap(mat, a["family"][ids], rng))
            print(name, len(ids), mat.mean(0), flush=True)
            rows[str(len(boot))] = [len(ids), *mat.mean(0).tolist()]
        clear = d["clear"][ids]
        rows["clear"] = [int(clear.sum()), *mat[clear].mean(0).tolist()]
        h, e = boot

        def effects(x):
            return x[:, :3] - x[:, 3:]

        for label, z in dict(
            query=(e[:, :3] + e[:, 3:] - h[:, :3] - h[:, 3:]) / 2,
            menu=(effects(h) + effects(e)) / 2,
            interaction=effects(h) - effects(e),
        ).items():
            rows[label] = np.vstack((z[0], np.quantile(z[1:], [0.025, 0.975], axis=0))).tolist()
            print(name, label, np.array(rows[label])[:, 0], flush=True)
        result[name] = rows
    return result


def w1():
    menu, z, valid = cm.grade.issue.load("grounded", cm.GROUND)["w1"]
    ref = cm.grade.historical(menu)
    s = cm.replay.load("w1", cm.SCALAR)
    t = tail.load(ALT)
    require(
        np.array_equal(s.member, ref.member)
        and np.array_equal(valid & ref.member, ref.member)
        and np.array_equal(t.owners, menu.owners),
        "masked W1",
    )
    scores = dict(
        native=s.native, base=s.base, absolute=s.absolute, scalar=s.scalar, atom=z["joint"], v13=ref.scores
    )
    data = {}
    for name, score in scores.items():
        x = cm.summarize(ref, menu.groups, score, s.eligible)
        live = x["live"]
        data[name] = {
            k: cm.report(x, ref.cells[k])
            for k in ("v13_C1C2", "C1", "C2_np", "C2_e180", "members_family_clear_aprime_selected")
            if (live & ref.cells[k]).any()
        }
        print(name, data[name]["v13_C1C2"], flush=True)
    for name, price in dict(canonical=t.canonical, literal=t.literal, v13_alt=ref.scores).items():
        data[name] = cm.report(cm.summarize(ref, menu.groups, price, t.eligible), ref.cells["v13_C1C2"])
        print(name, data[name], flush=True)
    return data


if __name__ == "__main__":
    role = sys.argv[1]
    with usage.Scope() as scope, threadpool_limits(limits=1):
        if role == "w1":
            result = w1()
        else:
            atom, scalar = (ATOM, SCALAR) if role == "prospective" else sys.argv[2:]
            d, components = fourth(role, atom, scalar)
            result = dict(components=components, paired=compare(d), atom=atom, scalar=scalar)
    with (ROOT / (role + "_read.json")).open("x") as f:
        json.dump(
            dict(result=result, scope=scope.report(), process=usage.process(), code=digest(__file__)),
            f,
            indent=2,
        )
    print(scope.report(), usage.process())
