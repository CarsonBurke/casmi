"""Exact route-family score of stylised candidates under the served full PoE (fold-mean of the five fits, as
served), relative to a plain non-generated, non-guided database candidate. Pure weight reading."""
import json

import numpy as np

from scripts.weight_space.poe_read import CLIP, KNOTS, PoERanker
from scripts.weight_space.poe_read import ARTIFACTS, OUT

r = PoERanker.load(ARTIFACTS["full"])
F = len(r.continuous)


def f(name, x):
    j = r.continuous.index(name)
    vals = []
    for stats, theta in r.models:
        m, s = stats[name]
        if x is None:  # null -> training mean
            x_ = m
        else:
            x_ = x
        u = (np.clip((x_ - m) / s, -CLIP, CLIP) + CLIP) / (2 * CLIP) * (KNOTS - 1)
        lo = min(int(np.floor(u)), KNOTS - 2)
        fr = u - lo
        vals.append(theta[j * KNOTS + lo] * (1 - fr) + theta[j * KNOTS + lo + 1] * fr)
    return float(np.mean(vals))


def flag(name):
    b = r.flags.index(name)
    return float(np.mean([theta[F * KNOTS + b] for _, theta in r.models]))


def route_score(generated=False, guided=False, n_routes=0, guided_routes=0, guided_sim=None, edit_kind=None,
                guided_kind=None, seed_org=None, seed_lit=None, seed_npl=None, gseed_lit=None):
    s = f("n_routes.log", np.log1p(n_routes)) + f("guided_routes.log", np.log1p(guided_routes))
    s += f("guided_sim", guided_sim) + f("seed_organisms.log", None if seed_org is None else np.log1p(seed_org))
    s += f("seed_literature.log", None if seed_lit is None else np.log1p(seed_lit))
    s += f("seed_np_likeness", seed_npl) + f("guided_seed_literature.log", None if gseed_lit is None else np.log1p(gseed_lit))
    s += flag("generated") * generated + flag("guided") * guided
    if edit_kind:
        s += flag(f"edit_kind={edit_kind}")
    if guided_kind:
        s += flag(f"guided_kind={guided_kind}")
    return s


base = route_score()
rows = []
for kind in ("attach", "move", "redox"):
    for gr in (1, 2, 4, 8, 16):
        for sim in (0.4, 0.7, 1.0):
            rows.append({"guided_kind": kind, "guided_routes": gr, "guided_sim": sim,
                         "vs_plain_db_candidate": route_score(guided=True, guided_routes=gr, guided_sim=sim,
                                                              guided_kind=kind) - base})
gen = []
for kind in ("attach", "detach", "move", "redox"):
    for nr in (1, 2, 4, 8, 16, 32):
        gen.append({"edit_kind": kind, "n_routes": nr,
                    "vs_plain_db_candidate": route_score(generated=True, n_routes=nr, edit_kind=kind) - base})
out = {"plain_db_candidate_route_score": base, "guided_only": rows, "generated_edit": gen,
       "flags": {n: flag(n) for n in r.flags if not n.endswith(".missing")}}
(OUT / "route_table.json").write_text(json.dumps(out, indent=1))
for row in rows:
    if row["guided_sim"] in (0.7, 1.0):
        print(row)
for g in gen:
    print(g)
