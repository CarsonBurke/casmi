"""Grade signed candidate-relative evidence on corrected incumbent axes separately."""

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import atom_literal_grade as prior
from scripts.discovery import retrieval_free_grade as ref
from scripts.discovery import series_site as site

ROOT, io = site.ROOT, site.io


def run(name, pin, scope):
    doc = json.loads(checked(ROOT / "site_scores.json", pin).read_bytes())
    io.require(doc["program"] == io.digest(site.__file__) and doc["index"] == site.PIN, "foreign projection")
    pack = io.load(ROOT / "site_scores.npz", doc["payload"])
    x = getattr(pack, name)
    depth = getattr(pack, name + "_depth")
    slots, z, outcome, family, masks, member = ref.panel(name, {"free": x[:, 0], "depth": depth})
    if name == "w1":
        _, names, _, _, _ = site.archive.menu.literal(("smiles",))
    else:
        names = slots
    io.require(io.sha(names["smiles"].to_numpy().astype("S")) == doc["stats"][name]["names"], "wrong order")
    source = ref.source_positions(slots, z, member)
    formula = ref.old.Positions(slots, z)
    common, total, donors, nonh = np.log1p(x.astype(float)).T
    arms = {
        "v13": z,
        "mixed": z + 0.75 * common,
        "light": z + 0.25 * common,
        "strong": z + 1.5 * common,
        "all_sites": z + 0.75 * total,
        "parents": z + 0.75 * donors,
        "nonh": z + 0.75 * nonh,
        "fixed": source.adjust(common, 0.75),
        "same_formula": formula.adjust(common, 0.75),
        "standalone": common,
    }
    values = {k: outcome(v) for k, v in arms.items()}
    values.update(
        {"listed_" + k: outcome(v, True) for k, v in arms.items() if k not in ("fixed", "same_formula")}
    )
    pairs = [(k, "listed_v13" if k.startswith("listed_") else "v13") for k in values if not k.endswith("v13")]
    if name == "w1":
        masks = {
            k: v
            for k, v in masks.items()
            if k
            in (
                "all",
                "c3",
                "v13_C1C2",
                "C3_np",
                "C3_e180",
                "C2_np",
                "C2_e180",
                "C1",
                "listed_hit",
                "sparse",
                "dense",
            )
        }
        result = ref.system_grade.intervals(family, masks, values, pairs)
        print(name, result["contrasts"]["mixed - v13"]["exact"], flush=True)
    else:
        result = prior.summarize(family, masks, values, pairs)
        print(name, result["all"]["contrasts"]["mixed - v13"], flush=True)
    io.publish(
        ROOT / f"site_grade_{name}.json",
        scope,
        name=name,
        projection=pin,
        program=io.digest(__file__),
        result=result,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=("w1", "h1", "np500"))
    ap.add_argument("pin")
    args = ap.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        run(args.name, args.pin, scope)
