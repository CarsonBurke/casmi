"""A paired negative swap and an expanded generated fit. No evaluation responses."""

import hashlib
import json
from collections import Counter
from itertools import chain
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import chem, receipt, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import assembly_rank_fit as likelihood
from scripts.discovery import generated_competition as model
from scripts.discovery import generated_competition_bank as bank
from scripts.discovery.assembly_rank_evidence import measurements
from scripts.discovery.far_proposer_grammar import require, sha

BANK = "15aa7e1472ee78a0acfde56221684dad349ceeb2ab97705b93f6fd97c38854cf"
ROOT = bank.split.ROOT
PARAMS = ROOT / "beta.npy"
PROOF = ROOT / "fit.json"


def scripts():
    paths = [
        Path(__file__),
        Path(bank.__file__),
        Path(chem.__file__),
        Path(__file__).parents[1].joinpath("assembly/assembly_rank_reader.py"),
        Path(__file__).parents[1].joinpath("assembly/assembly_union.py"),
    ]
    return {**likelihood.sources(), **{p.name: sha(p) for p in paths}}


def _tie(data):
    return hashlib.blake2b(data, digest_size=8).digest(), data


def training_menu(rows, graphs):
    """Group graph votes without revealing any source rank to the fit."""
    names = {s for stream in rows for s in stream if s}
    best = {}
    for name in sorted(names, key=lambda s: _tie(s.encode())):
        best.setdefault(graphs[name][0], name)
    return [best[code] for code in sorted(best, key=_tie)]


def canonical(menus, targets, target_keys):
    """Resolve every possible within-question canonical collision, including the target.

    Equal metric keys imply identical heavy skeletons (casmi.structure.skeleton).
    No held-key availability or preexisting spelling status affects selection.
    Return None only for a structure with no other matching skeleton.
    """
    rows = [[t, *menu] for menu, t in zip(menus, targets, strict=True)]
    require(
        len(rows) == len(target_keys) and all(isinstance(t, str) and len(t) == 14 for t in target_keys),
        "unbound canonical identity",
    )
    sizes = list(map(len, rows))
    names = pl.Series("smiles", list(chain.from_iterable(rows)), dtype=pl.String)
    skel = chem.skeletons(names, workers=grant())
    require(len(skel) == len(names) and (skel != 0).all(), "unresolved skeleton")
    lookup = pl.DataFrame(
        {"row": np.arange(len(names)), "q": np.repeat(np.arange(len(rows)), sizes), "s": skel}
    )
    collide = lookup.filter(pl.len().over("q", "s") > 1)["row"].to_numpy()
    labels = np.full(len(names), None, dtype=object)
    if len(collide):
        print("Possible collision rows", len(collide), flush=True)
        actual = chem.metric_keys(names.gather(collide), workers=grant()).astype("U")
        require((np.char.str_len(actual) == 14).all(), "unresolved metric key")
        labels[collide] = actual
    tagged = []
    i = 0
    for n, t in zip(sizes, target_keys, strict=True):
        require(labels[i] in (None, t), "target canonical mismatch")
        tagged.append(labels[i + 1 : i + n].tolist())
        i += n
    return tagged


def fit(competitions, geometry=False):
    x = np.vstack(competitions)
    if geometry:
        x[:, :-4] = 0.0
    return likelihood.optimize(x, np.array(list(map(len, competitions))))


def matched(measured, generated):
    """Only questions offering at least one real rival in each comparison."""
    keys = [k for k in measured if len(measured[k]) > 1 and len(generated[k]) > 1]
    return keys, [k for k in generated if len(generated[k]) > 1]


def train():
    offers, masks, roles, table = bank.load(BANK)
    peers, smiles, truth = bank.authorized_endpoints(masks, roles)
    fit_rows = offers.filter(pl.Series(masks["fit"][masks["ordinals"]]))
    ids = np.flatnonzero(masks["fit"])
    require(np.array_equal(fit_rows["owner_idx"].to_numpy(), ids), "wrong training roster")
    active = bank.drawings(fit_rows, smiles.values())
    graphs = bank.lookup(table.filter(pl.col("smiles").is_in(active.implode())))
    require(len(graphs) == len(active), "nonlocal graph inputs")
    del table
    menus = [training_menu(rows, graphs) for rows in fit_rows.select(*model.ROLES).iter_rows()]
    tags = canonical(menus, [smiles[q] for q in ids], [truth[q] for q in ids])
    observations = bank.scans(roles.owner[ids]).partition_by("molecule_id", maintain_order=True)
    sampled, generated = {}, {}
    audit = Counter()
    for q, names, keys, query in zip(ids, menus, tags, observations, strict=True):
        measured = [smiles[j] for j in peers[q]]
        t = truth[q]
        target = smiles[q]
        require(
            all(key == t or graphs[s][0] != graphs[target][0] for s, key in zip(names, keys, strict=True)),
            "missed identical target",
        )
        x = model.design([target, *names, *measured], graphs, measurements(query))
        generated[q] = model.training_choices(x[0], t, x[1 : len(names) + 1], keys)
        sampled[q] = model.training_choices(x[0], t, x[len(names) + 1 :], [truth[j] for j in peers[q]])
        hits = keys.count(t)
        audit["drawings"] += len(names)
        audit["natural_targets"] += int(hits > 0)
        audit["generated_truth_aliases"] += hits
        audit["generated_negative_duplicates"] += len(names) + 1 - hits - len(generated[q])
        audit["measured_removed"] += len(measured) + 1 - len(sampled[q])
    match, expanded = matched(sampled, generated)
    domains = [match, match, expanded, expanded]
    require(len(match) > 0 and len(expanded) >= len(match), "no matched experiments")
    params, stats = [], {}
    for name, group in zip(model.MODELS, domains, strict=True):
        records = sampled if name == "measured" else generated
        w, report = fit([records[q] for q in group], geometry=name == "geometry")
        params.append(w)
        report["families"] = len(np.unique(roles.family[group]))
        report["questions"] = hashlib.sha256(np.asarray(group, "<i8").tobytes()).hexdigest()
        stats[name] = report
    require(not np.any(params[-1][:-4]), "invalid chemistry control")
    return np.stack(params), stats, dict(audit)


def load(digest):
    doc = json.loads(checked(PROOF, digest).read_bytes())
    require(
        doc["bank"] == BANK and doc["source"] == scripts() and doc["methods"] == list(model.MODELS),
        "training code drift",
    )
    for a, b in (("measured", "generated"), ("expanded", "geometry")):
        require(doc["stats"][a]["questions"] == doc["stats"][b]["questions"], "unmatched training")
    beta = np.load(checked(PARAMS, doc["params"]), allow_pickle=False)
    require(
        beta.shape == (len(model.MODELS), model.N_FEATURES)
        and np.isfinite(beta).all()
        and not beta[-1, :-4].any(),
        "invalid frozen coefficients",
    )
    return beta


def main():
    scope = usage.Scope()
    require(not PARAMS.exists() and not PROOF.exists(), "existing fit")
    with threadpool_limits(1):
        beta, stats, audit = train()
    np.save(PARAMS, beta)
    doc = {
        "params": sha(PARAMS),
        "methods": list(model.MODELS),
        "bank": BANK,
        "source": scripts(),
        "stats": stats,
        "audit": audit,
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(PROOF, doc)
    print(sha(PROOF), stats, audit, doc["process"], doc["usage"])


if __name__ == "__main__":
    main()
