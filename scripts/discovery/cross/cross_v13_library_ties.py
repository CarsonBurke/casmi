"""Pre-outcome sensitivity roster for ties at rank-1 and rank-5 analog feature cuts."""

import json

import numpy as np
import polars as pl

from casmi import usage

from ..v13.v13_domain_data import check, publish
from .cross_v13_library_survival import MASK_PIN
from .cross_v13_masked_search import ASSETS, MASKED, PROFILE_PIN, REMAINING, ROOT, SOURCE, STARTS


def signals(x):
    sim = x["sim"].to_numpy().reshape(-1, 25)
    ids = x["qid"].to_numpy().reshape(-1, 25)
    assert np.array_equal(ids[:, 0], np.arange(730)) and (ids == ids[:, :1]).all()
    assert np.all(sim[:, 1:] <= sim[:, :-1])
    ties = sim[:, :-1] == sim[:, 1:]
    return dict(first=ties[:, 0], fifth=ties[:, 4], cuts=ties[:, 0] | ties[:, 4], any=ties.any(1))


def order(x, mol, role):
    def join(h):
        if role == "native":
            a = h.join(mol, on="mol_id").sort(["qid", "sim"], descending=[False, True])
        elif role == "literal":
            a = h.join(mol.drop("key"), on="mol_id", validate="m:1").sort(
                ["qid", "sim"], descending=[False, True]
            )
        else:
            a = h.join(mol, on="mol_id", validate="m:1", maintain_order="left")
        return a.select("qid", "sim", "mol_id")

    if role == "literal":
        split = []
        for start, end in zip(STARTS, [*STARTS[1:], 730], strict=True):
            h = x.head(300) if not start else x.slice(300)
            qs = pl.DataFrame({"qid": np.arange(start, end, dtype=np.uint32)})
            split.append(join(h.join(qs, on="qid", how="semi")))
        result = pl.concat(split)
    else:
        result = join(x)
    assert x.select("qid", "sim").equals(result.select("qid", "sim"))
    return result["mol_id"].to_numpy().reshape(-1, 25)


def compare(a, b, t):
    first = a[:, 0] != b[:, 0]
    top = (np.sort(a[:, :5], axis=1) != np.sort(b[:, :5], axis=1)).any(1)
    change = (a != b).any(1)
    assert not (first & ~t["first"] | top & ~t["fifth"] | change & ~t["any"]).any()
    return dict(first=int(first.sum()), top5=int(top.sum()), any=int(change.sum()))


def policies():
    raw = []
    for name, pin in [("profile", PROFILE_PIN), ("remaining", REMAINING)]:
        src = json.loads(check(ROOT / f"{name}.json", pin).read_text())
        assert src["parent"] == SOURCE
        raw.append(pl.read_parquet(check(ROOT / f"{name}.parquet", src["hits"])))
    masked = json.loads(check(MASKED / "masked-references.json", MASK_PIN).read_text())
    yield "literal", pl.concat(raw)
    yield "masked", pl.read_parquet(check(MASKED / "hits.parquet", masked["hits"]))


def run():
    mol = pl.read_parquet(ASSETS / "corpus/structures.parquet", columns=["mol_id", "smiles", "key"]).cast(
        {"mol_id": pl.Int64}
    )
    out = {}
    for name, table in policies():
        t = signals(table)
        native = order(table, mol, "native")
        issued = order(table, mol, name)
        out[name] = dict(
            qids={k: np.flatnonzero(v).tolist() for k, v in t.items()},
            native_repeat=compare(native, order(table, mol, "native"), t),
            recipe_repeat=compare(issued, order(table, mol, name), t),
            between=compare(native, issued, t),
        )
    for k in ("any", "cuts"):
        out[k] = sorted(set(out["literal"]["qids"][k] + out["masked"]["qids"][k]))
    return out


if __name__ == "__main__":
    from ..v13.v13_domain_data import sha

    with usage.Scope() as scope:
        result = run()
    print(result)
    publish(
        ROOT / "library-ties.json",
        scope,
        source=SOURCE,
        masked_pin=MASK_PIN,
        profile=PROFILE_PIN,
        remaining=REMAINING,
        code=sha(__file__),
        **result,
    )
