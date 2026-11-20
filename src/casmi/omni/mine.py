"""Self-mined same-formula negatives for omni's group units: one offline round under a trained omni network
(`docs/history/omni-model-2026-11-15.md` C4; agent omni-scale, ABLATIONS 2026-11-20 "omni-scale: mined").

    python -m casmi.omni.mine draw --out DIR                  # CPU: per training list group a sample of its pool
    python -m casmi.omni.mine build --out DIR                 # CPU: the sample's records and spectra packed
    python -m casmi.omni.evaluate score --out DIR --ckpt <omni ema_*.pt> --name miner     # GPU: the network's scores
    python -m casmi.omni.mine select --out DIR --name miner --store data/e2s/kgroups_mined  # CPU: the new lists
    python -m casmi.omni.train prepare ... --groups data/e2s/kgroups_mined --mined data/e2s/kgroups_mined/mined.parquet \
        --edges-base data/e2s/omni/edges_kinetics.npz --edges data/e2s/omni/edges_kinetics_mined.npz   # GPU

Why. kgroups' lists are a group's truths, their nearest database rows, natural products, a generated share and a
uniform third (`kgroups.QUOTA`). A uniform row is its formula pool's typical member, and the trained network ranks
the truth above nearly all of them (train top1 .87-.90 at a CE that barely moves). So a third of each list carries
almost no gradient. Here the network trained on those lists ranks a sample of each group's whole formula pool
against its members' own spectra. The rows it puts above, or nearest above, a member's truth replace the group's
uniform rows. List lengths, every other kind, the units and the spectra are unchanged, so a run on the new lists
differs from its reference only in which database rows fill the uniform third.

Draw (`draw`). Per training list group (kgroups' lists less S2's; two or more training members after the series
guard; not of an embargoed formula, the Enveda-180 external panel's), its formula's database identities
(`IsomerStore`'s representative rows, under the split's masks: no held-out structure or competitor). Excluded is
every row whose metric key is a key of the group's list (stored, or its structure's own: `ktrain.list_keys`), a
held structure's (`casmi.data.held_panels`), an S2 truth's, or a key of S1's lists, the evaluation shortlists
(`kgroups.a3_keys`, W1's) or the external panel. Of what is left, `near` rows are drawn from the members'
nearest isomers (`Anchors.knn`: exact by Tanimoto over the whole group, highest of any member first) and `uniform`
more uniformly from the rest of the pool. The proposal so has support everywhere (Tanimoto alone held half of C4's
beaters). Queries: up to `members` training members (a fixed draw), each read through up to `spectra` of its
readable training spectra (the guard's scans are not among them), against its truth (its list form) and every
drawn row of its group.

Select (`select`). Per query, each drawn row's margin over the query's truth under the scores; per row, its
largest margin over the group's queries. Per group, the rows by that margin, highest first, replace the group's
uniform list rows one for one (as many as it has: a group with fewer scored rows keeps the rest of its uniform
rows). Rows above a truth come first by construction; the rest are the hardest the sample holds. The new store
(`--store`) is kgroups' records in their rows, then the selected records appended (`kpack.pack_store`). kgroups'
rows keep their ids, so every edge count, member row and plan input stays valid. Alongside are kgroups' members,
lists and S2 copy unchanged, its spectra linked, smiles.parquet over every record (the guard's re-keying), and
`mined.parquet`, the lists a run trains on (`train --mined`, `data.Lists.mined`): every non-truth row of kgroups'
lists that is not a replaced uniform row, in list order and with its kind, then the group's mined rows (kind
`data.MINED`), all at log-weight 0. A list's first NEAREST row of each owner is marked `near` it, which is what
kgroups' lists delete at `delete_near` 1. The mined rows' edges are counted by `train prepare` (`--edges-base`
kgroups' count), which adds what the base lacks.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.e2s.ktrain import GROUPS, ROOT, SEL
from casmi.omni.data import MINED, NEAREST, TRUTH

EXTERNAL = ROOT / "data/splits/panel_enveda_ext_frozen.parquet"  # the Enveda-180 external panel: keys and formulas
NEAR, UNIFORM_ROWS, MEMBERS, SPECTRA = 32, 64, 3, 2


def banned_keys(groups: Path, held: np.ndarray, exclude) -> tuple[np.ndarray, set[str]]:
    """The metric keys no mined row may hold (module docstring: held structures, S2's truths, S1's lists, the
    evaluation shortlists, the external panel), sorted S14; and the embargoed formulas."""
    from casmi.e2s import evaluate as e2s_eval
    from casmi.e2s.kgroups import a3_keys

    c = pl.read_parquet(groups / "cands.parquet", columns=["group", "kind", "key"])
    s2 = c.filter(pl.col("group").is_in(pl.Series(held).implode()) & (pl.col("kind") == TRUTH))["key"]
    s1 = pl.read_parquet(SEL / "lists.parquet", columns=["ik14"])["ik14"]
    w1 = pl.read_parquet(e2s_eval.W1_SHORT, columns=["ik14"])["ik14"]
    ext = pl.read_parquet(EXTERNAL, columns=["key", "formula"])
    named = pl.concat([s.cast(pl.String) for s in (s2, s1, w1, exclude.keys, ext["key"])]).drop_nulls()
    keys = np.asarray(named.filter(named != "").to_list(), "S14")
    return np.unique(np.concatenate([keys, a3_keys()[0]])), set(ext["formula"].to_list())


def own_keys(groups: Path) -> pl.DataFrame:
    """(group, key): every key a group's list holds, stored or its structure's own (`ktrain.list_keys`), before any
    guard: a group's own rows are never drawn again."""
    from casmi.e2s.ktrain import list_keys

    c = pl.read_parquet(groups / "cands.parquet", columns=["group", "row", "key"])
    structure = c.select("group", "row").join(list_keys(groups), on="row", how="left").select("group", "key")
    return (pl.concat([c.select("group", "key"), structure])
            .filter(pl.col("key").is_not_null() & (pl.col("key") != "")).unique())


def tanimoto_max(fp: np.ndarray, of: np.ndarray) -> np.ndarray:
    """Per fingerprint row of `fp` (uint64 words), its largest Tanimoto to any row of `of`."""
    bits = np.bitwise_count(fp).sum(1, dtype=np.int64)
    best = np.zeros(len(fp))
    for x in of:
        inter = np.bitwise_count(fp & x).sum(1, dtype=np.int64)
        best = np.maximum(best, inter / np.maximum(bits + int(np.bitwise_count(x).sum()) - inter, 1))
    return best


def draw(out: Path, groups: Path = GROUPS, near: int = NEAR, uniform: int = UNIFORM_ROWS, members: int = MEMBERS,
         spectra: int = SPECTRA, seed: int = 0, workers: int = 6, log=print) -> dict:
    """The draw (module docstring). Writes `out`/draw.parquet (group, row: the isomer store's, src "near" or
    "uniform", key, smiles, tanimoto: its largest to the group's training members), `out`/rows.parquet (the
    scoring table `evaluate.pack` reads: qid, ik14, formula, smiles, is_true, group), `out`/queries.parquet (qid,
    mol_id, group, spectra) and draw.json, the counts it returns."""
    import torch

    from casmi.data.held_panels import exclusion
    from casmi.e2s.isomers import STORE, IsomerStore
    from casmi.e2s.kgroups import FWD_V2, SPLITS
    from casmi.e2s.ktrain import Groups, held_groups, list_keys
    from casmi.forward.score import load_model
    from casmi.omni.evaluate import readable_spectra
    from casmi.spectra import SpectrumStore

    t0 = time.monotonic()
    log_t = lambda msg: log(f"[{time.monotonic() - t0:6.0f}s] {msg}")  # noqa: E731
    rng = np.random.default_rng((seed, 0x6D696E65))
    exclude = exclusion()
    held = held_groups(SEL, groups)
    g = Groups.load(held, groups, exclude)
    store = IsomerStore.open(STORE, SPLITS)
    anchors = store.anchors
    formula = pl.read_parquet(groups / "members.parquet", columns=["mol_id", "formula"]).sort("mol_id")
    assert (formula["mol_id"].to_numpy() == g.mol_id).all()
    formula = formula["formula"].to_numpy()
    smiles = pl.read_parquet(groups / "smiles.parquet")
    assert (smiles["row"].to_numpy() == np.arange(smiles.height)).all(), "smiles.parquet is not in record order"
    smiles = smiles["smiles"].to_numpy()
    truth_key = (pl.DataFrame({"row": g.list_row}).join(list_keys(groups), on="row", how="left", maintain_order="left")
                 ["key"].fill_null("").to_numpy())
    banned, embargoed = banned_keys(groups, held, exclude)
    own = own_keys(groups)
    _, fwd_cfg = load_model(FWD_V2, torch.device("cpu"))
    usable = readable_spectra(SpectrumStore(), fwd_cfg.high_res_only)
    log_t(f"loaded; {len(banned)} banned keys, {len(embargoed)} embargoed formulas")

    # Proposals per group: the members' nearest isomers by their best similarity, then a uniform draw of the pool,
    # each oversampled for what the keys take out (the nearest overlap the list's own NEAREST rows; uniform rows
    # rarely meet a list or a banned key).
    trains = g.trains
    counts = {"list_groups": int((np.diff(g.g_off) > 0).sum()), "few_members": 0, "embargoed": 0, "no_formula": 0}
    prop, eligible = [], {}
    for grp in np.flatnonzero(np.diff(g.g_off) > 0).tolist():
        mem = np.flatnonzero((g.group == grp) & trains)
        if len(mem) < 2:
            counts["few_members"] += 1
            continue
        f = str(formula[mem[0]])
        assert (formula[mem] == f).all(), "a list group of two formulas"
        if f in embargoed:
            counts["embargoed"] += 1
            continue
        try:
            G = store.group(f)
        except KeyError:
            counts["no_formula"] += 1
            continue
        mol = g.mol_id[mem]
        knn, sim = anchors.knn[mol].ravel(), anchors.sim[mol].ravel()
        nb = (pl.DataFrame({"row": knn[knn >= 0].astype(np.int64), "sim": sim[knn >= 0]})
              .group_by("row").agg(pl.col("sim").max())
              .sort(["sim", "row"], descending=[True, False]).head(2 * near)["row"].to_numpy())
        k = min(G.reps, uniform + uniform // 4)
        uni = G.start + rng.choice(G.reps, k, replace=False).astype(np.int64)
        uni = uni[~np.isin(uni, nb)]
        prop.append(pl.DataFrame({"group": grp, "row": np.r_[nb, uni],
                                  "src": ["near"] * len(nb) + ["uniform"] * len(uni),
                                  "order": np.arange(len(nb) + len(uni))}))
        eligible[grp] = mem
    p = pl.concat(prop)
    p = p.filter(pl.Series(~store.blocked[p["row"].to_numpy()]))
    log_t(f"{len(eligible)} groups, {p.height} proposals; keying them")
    p = p.with_columns(key=pl.Series(store.metric_keys(p["row"].to_numpy(), workers).astype(str)))
    counts["proposals"] = p.height
    p = (p.filter((pl.col("key") != "") & ~pl.col("key").is_in(pl.Series(banned.astype(str)).implode()))
         .join(own, on=["group", "key"], how="anti")
         .sort("group", "order").unique(["group", "key"], keep="first", maintain_order=True))
    p = (p.filter(pl.int_range(pl.len()).over("group", "src")
                  < pl.when(pl.col("src") == "near").then(near).otherwise(uniform))
         .drop("order"))
    p = p.with_columns(smiles=pl.Series(store.smiles(p["row"].to_numpy()), dtype=pl.String))
    log_t(f"{p.height} drawn; queries")

    # Queries and the scoring table.
    parts, rows, queries = [], [], []
    for part in p.partition_by("group", maintain_order=True):
        grp = int(part["group"][0])
        mem = eligible[grp]
        parts.append(part.with_columns(tanimoto=pl.Series(tanimoto_max(
            np.asarray(store.fp[part["row"].to_numpy()]), np.asarray(anchors.fp[g.mol_id[mem]])))))
        for i in rng.permutation(mem)[:members].tolist():
            sp = g.spec[g.spec_off[i]:g.spec_off[i + 1]]
            sp = sp[usable[sp]]
            if not len(sp):
                continue
            qid = len(queries)
            queries.append({"qid": qid, "mol_id": int(g.mol_id[i]), "group": grp,
                            "spectra": np.sort(rng.choice(sp, min(spectra, len(sp)), replace=False)).tolist()})
            rows.append(pl.DataFrame({"qid": qid, "ik14": [str(truth_key[i]), *part["key"]], "formula": formula[i],
                                      "smiles": [str(smiles[g.list_row[i]]), *part["smiles"]],
                                      "is_true": [True] + [False] * part.height, "group": grp},
                                     schema_overrides={"qid": pl.UInt32}))
    out.mkdir(parents=True, exist_ok=True)
    p = pl.concat(parts)
    t = pl.concat(rows)
    q = pl.DataFrame(queries, schema={"qid": pl.UInt32, "mol_id": pl.Int64, "group": pl.Int64,
                                      "spectra": pl.List(pl.Int64)})
    p.write_parquet(out / "draw.parquet")
    t.write_parquet(out / "rows.parquet")
    q.write_parquet(out / "queries.parquet")
    counts |= {"groups": len(parts), "drawn": p.height, "near": int((p["src"] == "near").sum()),
               "queries": q.height, "rows": t.height,
               "instances": int(t.join(q.select("qid", n=pl.col("spectra").list.len()), on="qid")["n"].sum()),
               "distinct_smiles": t["smiles"].n_unique(),
               "tanimoto_median": {s: p.filter(pl.col("src") == s)["tanimoto"].median() for s in ("near", "uniform")},
               "seconds": time.monotonic() - t0,
               "config": {"near": near, "uniform": uniform, "members": members, "spectra": spectra, "seed": seed,
                          "groups": str(groups)}}
    (out / "draw.json").write_text(json.dumps(counts, indent=1) + "\n")
    log(json.dumps(counts))
    return counts


def build(out: Path, workers: int = 6) -> None:
    """The draw's table and queries packed for `evaluate score` (`evaluate.pack`, over the corpus's spectra)."""
    import torch

    from casmi.e2s.kgroups import FWD_V2
    from casmi.forward.score import load_model
    from casmi.omni.evaluate import pack
    from casmi.spectra import SpectrumStore

    t = pl.read_parquet(out / "rows.parquet")
    q = pl.read_parquet(out / "queries.parquet").select("qid", "spectra")
    _, fwd_cfg = load_model(FWD_V2, torch.device("cpu"))
    pack(out, t, q, SpectrumStore(), fwd_cfg, {"draw": out / "draw.parquet", "rows": out / "rows.parquet"}, workers)


def margins(out: Path, name: str) -> pl.DataFrame:
    """Per (group, drawn key): its largest margin over its query's truth across the group's queries under scores
    `name`, in how many of them it beat the truth, and its record in the scoring store (`srow`). A query whose
    truth went unscored, and an unscored row, are left out."""
    t = pl.read_parquet(out / "table.parquet")
    s = pl.read_parquet(out / "scores" / f"{name}.parquet")
    assert s.height == t.height and (s["qid"] == t["qid"]).all()
    t = t.with_columns(score=s["score"])
    truth = t.filter("is_true").select("qid", truth="score").drop_nulls()
    r = (t.filter(~pl.col("is_true")).join(truth, on="qid").drop_nulls("score")
         .with_columns(margin=pl.col("score") - pl.col("truth")))
    return r.group_by("group", "ik14").agg(margin=pl.col("margin").max(), beats=(pl.col("margin") > 0).sum(),
                                            queries=pl.len(), srow=pl.col("row").first())


def mined_table(g, groups: Path, picked: pl.DataFrame) -> pl.DataFrame:
    """The lists a run trains on (module docstring): per group of `g` (guarded, as a run loads it) its non-truth
    rows in list order less as many uniform rows as `picked` (group, row: the new store's, key) gives it, then
    those, in `picked`'s order."""
    from casmi.e2s.kgroups import UNIFORM
    from casmi.omni.data import list_keys

    key, vocab = list_keys(groups, g)
    grp = np.repeat(np.arange(len(g.g_off) - 1), np.diff(g.g_off))
    lt = pl.DataFrame({"group": grp, "row": g.l_row, "kind": g.l_kind, "owner": g.l_owner,
                       "key": np.where(key >= 0, vocab[np.maximum(key, 0)], "")}).with_row_index("i")
    lt = (lt.join(picked.group_by("group").agg(n=pl.len()), on="group", how="left", maintain_order="left")
          .with_columns(pl.col("n").fill_null(0), u=pl.int_range(pl.len()).over("group", "kind")))
    keep = lt.filter((pl.col("kind") != TRUTH) & ~((pl.col("kind") == UNIFORM) & (pl.col("u") < pl.col("n"))))
    first = (pl.col("kind") == NEAREST) & (pl.int_range(pl.len()).over("group", "owner", "kind") == 0)
    keep = keep.with_columns(near=pl.when(first).then(pl.col("owner")).otherwise(-1), src=0)
    new = picked.with_columns(kind=pl.lit(MINED, pl.Int64), near=pl.lit(-1, pl.Int64), src=pl.lit(1),
                              i=pl.int_range(pl.len(), dtype=pl.UInt32))
    cols = ["group", "row", "kind", "key", "near", "src", "i"]
    t = pl.concat([keep.select(cols), new.select(cols)], how="vertical_relaxed").sort("group", "src", "i")
    return t.select("group", "row", "kind", "key", "near", logw=pl.lit(0.0, pl.Float32))


def select(out: Path, name: str, groups: Path, dest: Path, log=print) -> dict:
    """The new lists and their store (module docstring, "Select")."""
    from casmi.data.held_panels import exclusion
    from casmi.e2s.kgroups import UNIFORM
    from casmi.e2s.kpack import PackedStore, pack_store
    from casmi.e2s.ktrain import Groups, held_groups

    t0 = time.monotonic()
    g = Groups.load(held_groups(SEL, groups), groups, exclusion())
    grp = np.repeat(np.arange(len(g.g_off) - 1), np.diff(g.g_off))
    n_uni = pl.DataFrame({"group": grp[g.l_kind == UNIFORM]}).group_by("group").agg(n=pl.len())
    ranked = (margins(out, name).join(n_uni, on="group")
              .sort(["group", "margin", "ik14"], descending=[False, True, False])
              .filter(pl.int_range(pl.len()).over("group") < pl.col("n")))
    new_s = ranked["srow"].unique(maintain_order=True).to_numpy()
    n_base = len(np.load(groups / "packed/status.npy"))
    at = pl.DataFrame({"srow": new_s, "row": np.arange(n_base, n_base + len(new_s), dtype=np.int64)})
    ranked = ranked.join(at, on="srow", how="left", maintain_order="left")
    picked = ranked.select("group", "row", key="ik14")
    lists = mined_table(g, groups, picked)

    dest.mkdir(parents=True)
    base, scored = PackedStore(groups / "packed"), PackedStore(out / "packed")
    pack_store([(base, i) for i in range(n_base)] + [(scored, int(i)) for i in new_s], dest / "packed")
    for f in ("members.parquet", "cands.parquet", "s2.parquet", "build.json"):
        (dest / f).write_bytes((groups / f).read_bytes())
    (dest / "spectra").symlink_to((groups / "spectra").resolve(), target_is_directory=True)
    record_smiles = (pl.read_parquet(out / "table.parquet", columns=["row"])
                     .with_columns(smiles=pl.read_parquet(out / "rows.parquet", columns=["smiles"])["smiles"])
                     .unique("row").rename({"row": "srow"}))
    added = at.join(record_smiles, on="srow", how="left").sort("row").select("row", "smiles")
    assert added["smiles"].null_count() == 0
    pl.concat([pl.read_parquet(groups / "smiles.parquet"), added]).write_parquet(dest / "smiles.parquet")
    lists.write_parquet(dest / "mined.parquet")
    summary = {"groups": picked["group"].n_unique(), "mined_rows": picked.height, "records": len(new_s),
               "uniform_rows": int(n_uni["n"].sum()), "beaters": int((ranked["margin"] > 0).sum()),
               "groups_with_beater": ranked.filter(pl.col("margin") > 0)["group"].n_unique(),
               "margin": {str(x): ranked["margin"].quantile(x) for x in (0.1, 0.5, 0.9)},
               "list_rows": lists.height, "base_records": n_base, "scores": name, "source": str(out),
               "seconds": time.monotonic() - t0}
    (dest / "mined.json").write_text(json.dumps(summary, indent=1) + "\n")
    log(json.dumps(summary))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("draw", "build", "select"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--groups", type=Path, default=GROUPS)
    ap.add_argument("--near", type=int, default=NEAR)
    ap.add_argument("--uniform", type=int, default=UNIFORM_ROWS)
    ap.add_argument("--members", type=int, default=MEMBERS)
    ap.add_argument("--spectra", type=int, default=SPECTRA)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--name", help="select: the scores' name")
    ap.add_argument("--store", type=Path, help="select: the new store's directory (must not exist)")
    a = ap.parse_args()
    if a.stage == "draw":
        draw(a.out, a.groups, a.near, a.uniform, a.members, a.spectra, workers=a.workers)
    elif a.stage == "build":
        build(a.out, a.workers)
    else:
        select(a.out, a.name, a.groups, a.store)


if __name__ == "__main__":
    main()
