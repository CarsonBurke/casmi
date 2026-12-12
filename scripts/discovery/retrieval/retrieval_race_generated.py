"""Fresh C and W on the signed 3-way slate, using the unchanged joint competition."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import observed_search
from scripts.discovery import retrieval_race_physical as physics
from scripts.discovery import retrieval_race_prices as catalogue
from scripts.discovery import writer_balanced as io
from scripts.discovery import writer_balanced_inputs as inputs
from scripts.discovery import writer_balanced_prices as prior
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = catalogue.ROOT
joint = inputs.joint


CATALOGUE = "402cc420d49a9d107367eee50f9ee0bff2d6c18c3612db81c6b8199b9662c2e8"


def opened(role, pin):
    require(pin == CATALOGUE, "changed incumbent")
    db, _ = catalogue.load(role, "three", pin)
    control, settings = inputs.catalogue(role)
    require(np.array_equal(control.owners, db.owners), "owner mismatch")
    db.values = control.values
    doc = catalogue.release(pin)
    require(settings == doc["settings"], "different calibration")
    return db, doc


def proposals(role, owners, c_pin, w_pin):
    from scripts.discovery import race_completion as completion
    from scripts.discovery import race_donors as donor
    from scripts.discovery import retrieval_race_writer as scorer

    lock = c_pin
    for step in ("rank", "score", "build", "prepare"):
        ref = completion.read(role, step, lock)
        require(ref["fit"] == scorer.FIT and ref["issue"] == scorer.ISSUE, "different C authority")
        lock = ref["upstream"]
        if step == "rank":
            require(ref["owners"] == owners, "C owners")
            c = io.load(completion.ROOT / role / "proposals.npz", ref["proposals"])
        elif step == "build":
            completion.read("diagnostic", "caps", ref["caps"])
    require(lock == scorer.GATES[role], "wrong seeds")
    root = donor.ROOT / "diagnostic"
    ref = donor.io.prior(root / "acquire.json", w_pin)
    require(
        ref["binding"] == donor.signature()
        and ref["issue"] == scorer.ISSUE
        and ref["fit"] == scorer.FIT
        and tuple(ref["roles"]) == io.ROLES
        and ref["owners"][io.ROLES.index(role)] == owners,
        "W authority",
    )
    w = io.load(root / (role + ".npz"), ref["reports"][role]["sha256"])
    return c, w


def render(role, pin, c_pin, w_pin):
    root = ROOT / role
    db, doc = opened(role, pin)
    c, w = proposals(role, sha(db.owners), c_pin, w_pin)
    require(c.index.shape == w.index.shape == db.sid.shape, "wrong slate")
    t = perf_counter()
    drawn = joint.drawings.render(*joint.merge(c, w), workers=grant())
    ready = perf_counter()
    print(role, "rendered", len(drawn.selected), ready - t, flush=True)
    sk = np.r_[np.uint64(0), joint.skeleton(drawn.columns)]
    alias, audit = joint.aliases(db.sid, db.shared, drawn, inputs.rank.witnesses, grant(), novel=sk)
    off, raw = inputs.words(drawn)
    payload = io.save(
        root / "support.npz",
        index=drawn.index,
        alias=alias,
        sk=sk,
        off=off,
        raw=raw,
        **{
            k + "_" + name: getattr(source, name)
            for k, source in zip(inputs.STAGES, (c, w), strict=True)
            for name in ("formula", "before", "native", "gain")
        },
    )
    graph = io.save(root / "columns.npz", **drawn.columns)
    return dict(
        c=c_pin,
        w=w_pin,
        catalogue=pin,
        role=role,
        support=payload,
        graph=graph,
        aliases=audit,
        drawings=len(drawn.selected),
        render_s=ready - t,
        total_s=perf_counter() - t,
        joint=digest(joint.__file__),
    )


def read(role, stage, pin):
    d = json.loads(checked(ROOT / role / (stage + ".json"), pin).read_bytes())
    require(
        d["role"] == role and d["joint"] == digest(joint.__file__) and not d["promotion"],
        "different writer policy",
    )
    return d


def geometry(role, pin):
    root = ROOT / role
    d = read(role, "render", pin)
    db, _ = opened(role, d["catalogue"])
    cols = io.load(root / "columns.npz", d["graph"])
    with np.load(checked(root / "support.npz", d["support"]), allow_pickle=False) as f:
        index = f["index"]
    drawings = joint.drawings.Result(vars(cols), index, index, np.arange(d["drawings"]))
    tiles = {}
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        for i, key in enumerate(inputs.STAGES):
            block = joint.drawings.subset(drawings, slice(i * 128, (i + 1) * 128))
            prepared = inputs.novel.prepare(block.columns, block.index, db.values)
            tiles[key] = inputs.pack(root, key, prepared, pool)
            require(tiles[key]["active"] == np.count_nonzero(block.index) > 0, "incomplete slate")
            print(role, key, tiles[key], flush=True)
            del block, prepared
    return dict(render=pin, catalogue=d["catalogue"], role=role, joint=d["joint"], tiles=tiles)


def effects(pins):
    records = {r: read(r, "writer_geometry", pin) for r, pin in pins.items()}
    tasks = {(r, key): records[r]["tiles"][key] for r in io.ROLES for key in inputs.STAGES}
    e, record = physics.infer(tasks)
    return dict(**record, pins=pins, payload=io.save(ROOT / "writer_effects.npz", **e))


def prices(pin):
    doc = json.loads(checked(ROOT / "writer_effects.json", pin).read_bytes())
    require(
        doc["fit"] == physics.reader.FIT and doc["program"] == digest(physics.__file__), "different scalar"
    )
    effects = io.load(ROOT / "writer_effects.npz", doc["payload"])
    grid = observed_search.catalogue()
    reports = {}
    for role in io.ROLES:
        root = ROOT / role
        layout = read(role, "writer_geometry", doc["pins"][role])
        source = read(role, "render", layout["render"])
        x = io.load(root / "support.npz", source["support"])
        db, release = opened(role, source["catalogue"])
        require(
            release["settings"] == doc["settings"] and layout["catalogue"] == source["catalogue"],
            "unmatched catalogue",
        )
        values = np.column_stack([getattr(effects, role + "_" + key) for key in inputs.STAGES])
        result = prior.price(db, x, values, grid, doc["settings"])
        reports[role] = dict(
            payload=io.save(root / "refreshed.npz", **result),
            owners=sha(db.owners),
            render=layout["render"],
            catalogue=source["catalogue"],
        )
        print(role, reports[role], flush=True)
    require(len({ref["catalogue"] for ref in reports.values()}) == 1, "inconsistent releases")
    return dict(
        reports=reports,
        issue=pin,
        joint=digest(joint.__file__),
        price=digest(prior.__file__),
        arms=prior.ARMS,
        pairs=prior.PAIRS,
    )


def sealed(role, pin):
    d = json.loads(checked(ROOT / "refreshed.json", pin).read_bytes())
    require(
        d["price"] == digest(prior.__file__)
        and d["joint"] == digest(joint.__file__)
        and set(d["reports"]) == set(io.ROLES)
        and not d["promotion"],
        "wrong price issue",
    )
    for name in io.ROLES:
        checked(ROOT / name / "refreshed.npz", d["reports"][name]["payload"])
    ref = d["reports"][role]
    doc = read(role, "render", ref["render"])
    db, _ = opened(role, ref["catalogue"])
    require(sha(db.owners) == ref["owners"] and doc["catalogue"] == ref["catalogue"], "wrong owners")
    return (
        db,
        io.load(ROOT / role / "support.npz", doc["support"]),
        io.load(ROOT / role / "refreshed.npz", ref["payload"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("render", "writer_geometry", "writer_effects", "prices"))
    parser.add_argument("pins", nargs="+")
    parser.add_argument("--role", choices=io.ROLES)
    args = parser.parse_args()
    with usage.Scope() as scope:
        root = ROOT
        if args.stage == "writer_effects":
            report = effects(dict(zip(io.ROLES, args.pins, strict=True)))
        elif args.stage == "prices":
            report = prices(*args.pins)
        else:
            root = ROOT / args.role
            fn = render if args.stage == "render" else geometry
            report = fn(args.role, *args.pins)
        io.publish(
            root / (("refreshed" if args.stage == "prices" else args.stage) + ".json"),
            scope,
            producer=digest(__file__),
            **report,
        )
