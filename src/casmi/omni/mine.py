"""Training lists shaped like the served decision: rounds of self-mined same-formula negatives over the whole pool,
importance-weighted (`docs/history/omni-model-2026-11-15.md` C4; agent omni-scale, ABLATIONS 2026-11-20
"omni-scale: phase 2").

    python -m casmi.omni.mine draw --out DIR                          # CPU: per training group, a sample of its pool
    python -m casmi.omni.mine store --out DIR --store data/e2s/kmine2  # CPU: one store holding every sampled record
    python -m casmi.omni.mine table --out DIR --store data/e2s/kmine2 --spectra data/e2s/kgroups --name t128 \
        --edges-base data/e2s/omni/edges_kinetics.npz
    python -m casmi.omni.evaluate score --out DIR/t128 --ckpt <omni ema_*.pt> --name r0          # GPU, each round
    python -m casmi.omni.mine lists --out DIR --store data/e2s/kmine2 --table t128 --name r0        # CPU, each round
    python -m casmi.omni.train prepare ... --groups data/e2s/kmine2 --mined data/e2s/kmine2/universe.parquet ...
    python -m casmi.omni.train train ... --groups data/e2s/kmine2 --mined data/e2s/kmine2/lists_r0.parquet ...

(At 128 peaks: omni-p512, trained at 512 from a 128 start, gained nothing on W1 or Enveda; ABLATIONS, omni2.)

Why. Every scorer here was trained on lists unlike the ones it serves. kgroups' lists are a group's truths and at
most 64 rows (nearest isomers, natural products, generated rows, a uniform share). The served decision ranks the
truth against its formula's whole pool, a median of thousands of rows. On its own lists omni's train top1 is .87-.90
at a CE that barely moves: those lists are solved, and their CE is a poor estimate of the loss on the served pool.
Here each list is the group's truths, then H hard rows, then m rows drawn uniformly from the rest of the group's
candidates. The hard rows are the rivals the previous round's network ranks highest against the members' own truths.
The candidates are three strata: rows enumerated (kgroups' list rows, the nearest isomers), a uniform sample of the
rest of the catalogue and a uniform sample of the generated stratum. A sampled row of a stratum of N rows sampled s
stands for b = N / s rows: a hard row keeps log-weight log b, and the m_k uniform rows of a stratum's R_k rows left
carry log(b |R_k| / m_k) (two-phase sampling; an enumerated row has b = 1).
That makes the list CE an unbiased importance-sampled estimate of the CE over the group's whole served pool, each
stratum at its own size, so the rivals' composition is serving's per formula by construction, with no aggregate
share: the listed rows stand for the mass of everything not listed (`objective.matching` adds `q_logw` after donor
centring; `data.Lists.mined`). Serving's stage-1 cut (its top 500, spectrum-dependent and in-sample on training bags)
has no weight here: the hard rows, by the previous round's score across every stratum, are what stand for it. Round
r's hard rows come from round r-1's network (round 0: a trained omni run), so each round trains on its
predecessor's mistakes.

The pool (`ServedPool`): a shared served roster (`casmi.roster`), read rather than copied. Its catalogue is a
formula's database identities, uncut (no top-500 retrieval): `IsomerStore`'s representative rows, the roster's own
row ids, less the roster roles a negative may not hold, the split's masks and every blocked skeleton (kgroups'
rules). A draw takes a roster and role mask (default the roster's own and its sampler's default) and records both;
everything built on the draw (`widen`) runs under the same pair. Round 1 drew on roster v1 under `HELD_EXCLUDE`
(guard, embargo, the old split's held-out structures, eval's C3 truths). The generated stratum is serving's own
one-edit generation (`find_seeds`, as the roster replays it: `Roster.edit_routes_many`) for the members' training
bags: its products in the group's formula that are no database compound and not the bag's truth, keyed, off every
blocked skeleton, one per compound (every product has a drawing, so none is unidentified as reach rows could be).
On 300 eval bags those products match the served pool's edit rows (Spearman .98, median count ratio 1.04; ABLATIONS
2026-11-21, "m2's target"). Round 1's stratum was reach's (`casmi.generate.reach`, another seed world: its size per
group follows serving's at Spearman .37) at a fixed .43 of the mass; `lists` refuses a store drawn so. Serving's
guided rows (seeded from the stage-1 top candidates, in-sample on training bags) are not in the pool. Served c2
writes are never in the pool: they are in-sample for the c2 (it wrote the truth for 376/400 visible bags) and would
teach that looking generated means wrong, which penalises the absent truths generation exists for. Drawn truths
are listed at serving's share (kgroups); kgroups' generated-form list negatives (reach's) are dropped, so generated
negatives are serving's alone, at their own mass (the origin probe in `lists` reads the cue that leaves).

Draw (`draw`). Per training list group, a fixed sample of its pool, plus the sizes of its catalogue and generated
strata. A training list group
is one of kgroups' lists less S2's, with two or more training members after the series guard, and not of an
embargoed formula (the Enveda-180 external panel's). The sample is `near` rows from the members' nearest isomers
(`Anchors.knn`: exact by Tanimoto over the whole group, highest of any member first) and `uniform` more drawn
uniformly from the catalogue, and `edits` drawn uniformly from the generated stratum (keyed by their SMILES).
Excluded is every row whose metric key is:
  - a key of the group's list (stored, or its structure's own: `ktrain.list_keys`);
  - banned (`banned_keys`): a held structure's (`casmi.data.held_panels`), an S2 truth's (stored or its structure's
    own), that of any row of S1's lists, of the evaluation shortlists (a3's, W1's) or of a panel an omni read
    reports (truth or rival: `READ_PANELS`), of a prospective panel's truth (`FRESH`) or of the external panel;
    a set known by stored keys is read as every store identity holding one.
A group's candidates are its guarded kgroups list rows in their database form (src "list", their kind kept) whose keys, stored and its
structure's own, are not banned (`unbanned`: `Groups.load` drops S2 rows by stored key or row, not by structure
key, and never drops S1's), the
sample (src "near" and "uniform") and the generated sample (src "edit", kind REACH_GEN, kgroups' generated kind; `drawn`). Queries: up to `members` training
members (a fixed draw), each read through up to `spectra` of its training spectra (the guard's scans are not among
them), against its truth and every candidate of its group.

Store (`store`). kgroups' packed store, copied by reflink (no new extents on a copy-on-write filesystem), then the
sample's records appended (`kpack.append_store`) and put in group order (`group_order`, `regroup`: a read's
candidates are then a few runs of the store, not one cold extent each). kgroups' rows keep their ids and bytes, so
every edge count, member row and plan input stays valid, and no round repacks. A store built before the group order
is put in it by `reorder` (with the tables built over it). Alongside:
  - kgroups' members, lists and smiles.parquet (its list rows' SMILES, which the guard re-keys: linked, so
    the key cache holds);
  - pool.parquet: the candidates, with their store `row`;
  - groups.parquet: group, formula, pool size;
  - `universe.parquet`: every candidate as a mined table, for `train prepare`, so one edge count covers every row
    any round can list.
The store's spectra are kgroups' (128 peaks). `<store>512` is the same store over omni2's 512-peak pack
(`kgroups512`).
Appending (`append`): catalogue rows a later round needs (another arm's proposals) join the store in place, after
its last row (`kpack.append_records`, the records made from their drawn graphs: a sparse gather from the shared
cache costs ten times the wall), so existing rows keep their ids. `rows.parquet` maps every catalogue row (prow)
the store holds to its row, cumulatively; it is not pool.parquet, which is one row per group candidate and feeds the
lists. Two prows of one SMILES share one row, and both are listed.

Widen (`widen`, round 2). NP truths lose to ordinary same-formula database structures (common.md 7833c44), and a
draw's 64 uniform catalogue rows show an NP-like group about 2.6% of its formula's NP-database rows. So for chosen
groups (NP-like training groups), `wide` more uniform rows of the formula's served catalogue join the group's
candidates (src "slice"), under the draw's exclusions: its roster and role mask (read from its draw.json) and
the banned keys. A
table of them alone (`table --src slice`), scored by the round's network, adds their margins to the round's
(`lists --also`): hard rows are then mined from the wider slice, and the rest stay uniform catalogue rows.

Table (`table`). A scoring directory for `evaluate score` over the store's records, with no repack: table.parquet
(one row per query and candidate, the query's truth first), queries.parquet, and links to the store and a spectra
pack.

Lists (`lists`). The store's candidates less any whose key, stored or (a list row) its structure's own, is banned
now (`unbanned`; a store drawn before a ban joined is masked here, not redrawn). Per candidate, its largest margin
over a truth across the group's queries under a round's scores.
Per group, the negative budget is its kgroups list length less its truths: `hard_share` of it is hard and the rest
uniform. The uniform rows are split over the strata in proportion to their remaining mass (each stratum with
mass and rows left gets one or more), so no stratum is dropped from a list. The summary's origin probe reads how far
the drawn flag alone separates the truths (kgroups' drawn truths, at serving's share of truths) from the listed
negatives, unweighted and with each row at its weight exp(logw): an AUC of .5 is no origin cue. With each stratum at
its own mass it need not be .5 (the generated share of a formula's uncut pool is not the drawn share of truths);
the probe says how far it is. Rows of kgroups' NEAREST kind
keep their first-per-owner `near` mark, which is what kgroups' lists delete
at `delete_near` 1.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl

from casmi.e2s.kgroups import REACH_GEN, member
from casmi.e2s.ktrain import GROUPS, ROOT, SEL
from casmi.omni.data import MINED, NEAREST, TRUTH

# Every panel an omni read reports (W1, its complement and fix tables, the enveda-s1 shortlist, the np and enveda
# rosters): each table's rows, truths and rivals, are banned as negatives (`banned_keys`; lead, 2026-11-21).
READ_PANELS = tuple(ROOT / "data/e2s/omni" / name / "table.parquet"
                    for name in ("w1", "w1-rest", "w1-fix", "enveda-s1", "np-roster", "enveda-roster"))
# The prospective panels whose truths no negative may be (bench's fresh panels; lead, 2026-11-21).
FRESH = (ROOT / "data/bench/fresh/v1/fresh-enveda.parquet",)
# H1 (CASMI 2022, the policy-fresh panel): its keys and drawings.
H1 = ROOT / "data/splits/panel_policy_fresh.parquet"
# Every roster: the truths of its non-training queries (eval, the visible test, the np and enveda panels) and every
# row of a held role (`HELD_ROLES`), whichever regime a draw runs under: anything a line might read is masked.
ROSTERS = (ROOT / "data/roster/v1", ROOT / "data/roster/v2")
EXTERNAL = ROOT / "data/splits/panel_enveda_ext_frozen.parquet"  # the Enveda-180 external panel: keys and formulas
NEAR, UNIFORM_ROWS, EDIT_ROWS, MEMBERS, SPECTRA, HARD_SHARE = 32, 64, 64, 3, 2, 0.5
CATALOGUE_SAMPLES = ("uniform", "slice")  # uniform draws over a formula's catalogue: `round_lists`' catalogue stratum
SLICE_ROWS = 512  # `widen`: catalogue rows drawn per selected group, beyond its draw's
# `round_lists`' strata by candidate source: enumerated rows, the catalogue's uniform sample, the generated one's.
STRATA = {"certain": ("list", "near"), "catalogue": CATALOGUE_SAMPLES, "generated": ("edit",)}


class ServedPool:
    """The served same-formula catalogue, read from the shared roster (module docstring), under the training
    exclusions."""

    def __init__(self, exclude: int | None = None, roster: Path | None = None):
        """`roster`: the roster directory, default `casmi.roster.ROSTER`. `exclude`: the roster roles a training
        negative may not hold, default the roster sampler's own (`TRAIN_EXCLUDE`, the competition regime: held
        structures stay drawable, as a hidden test truth is). A run compared against a strict incumbent passes the
        incumbent's mask (`HELD_EXCLUDE`) and roster explicitly; a widen takes both from its draw."""
        from casmi.e2s.isomers import STORE, IsomerStore
        from casmi.e2s.kgroups import SPLITS
        from casmi.roster import ROSTER, Roster

        self.store = IsomerStore.open(STORE, SPLITS)
        self.roster = Roster.open(ROSTER if roster is None else roster, store=self.store)
        self.exclude = inspect.signature(Roster.sampler).parameters["exclude"].default if exclude is None else exclude
        self.anchors = self.store.anchors
        self.skels = self.store.blocked_skeletons()  # ascending: `member` tests it without a sort per call

    def regime(self) -> dict:
        """The negative-eligibility regime, as a draw records it: roster, role mask and its role names."""
        return {"roster": str(Path(self.roster.path).resolve()), "exclude": self.exclude,
                "exclude_roles": exclude_roles(self.exclude)}

    def allowed(self, rows: np.ndarray) -> np.ndarray:
        """Per row, whether training may list it: no role the roster excludes from training, unmasked, and off
        every blocked skeleton (kgroups' rule for its database rows, which covers the evaluation shortlists'
        structures whatever their stored keys)."""
        ok = ((np.asarray(self.roster.roles[rows]) & self.exclude) == 0) & ~self.store.blocked[rows]
        ok[ok] = ~member(self.skels, self.store.skel[rows[ok]])
        return ok

    def rows(self, formula: str) -> np.ndarray:
        """The formula's pool (store rows); empty if the catalogue has no such formula."""
        try:
            G = self.store.group(formula)
        except KeyError:
            return np.zeros(0, np.int64)
        r = np.arange(G.start, G.start + G.reps, dtype=np.int64)
        return r[self.allowed(r)]

    def nearest(self, mols: np.ndarray, k: int) -> np.ndarray:
        """The `k` pool rows nearest any of `mols` (corpus mol ids), by their best Tanimoto, highest first."""
        knn, sim = self.anchors.knn[mols].ravel(), self.anchors.sim[mols].ravel()
        ok = knn >= 0
        ok[ok] = self.allowed(knn[ok].astype(np.int64))
        return (pl.DataFrame({"row": knn[ok].astype(np.int64), "sim": sim[ok]}).group_by("row").agg(pl.col("sim").max())
                .sort(["sim", "row"], descending=[True, False]).head(k)["row"].to_numpy())

    def keys(self, rows: np.ndarray, workers: int) -> np.ndarray:
        """Each row's metric key (str; empty where RDKit gives none)."""
        return self.store.metric_keys(rows, workers).astype(str)

    def smiles(self, rows: np.ndarray) -> list[str]:
        return self.store.smiles(rows)

    def similarity(self, rows: np.ndarray, mols: np.ndarray) -> np.ndarray:
        """Per row, its largest Tanimoto to any of `mols`; NaN for a row the catalogue lacks (-1)."""
        out = np.full(len(rows), np.nan)
        have = rows >= 0
        out[have] = tanimoto_max(np.asarray(self.store.fp[rows[have]]), np.asarray(self.anchors.fp[mols]))
        return out


def exclude_roles(mask: int) -> list[str]:
    """The roster role names a role mask holds: what a draw records as its negative-eligibility regime."""
    from casmi.roster import ROLE_NAMES

    return sorted(name for name, bit in ROLE_NAMES.items() if mask & bit)


def tanimoto_max(fp: np.ndarray, of: np.ndarray) -> np.ndarray:
    """Per fingerprint row of `fp` (uint64 words), its largest Tanimoto to any row of `of`."""
    bits = np.bitwise_count(fp).sum(1, dtype=np.int64)
    best = np.zeros(len(fp))
    for x in of:
        inter = np.bitwise_count(fp & x).sum(1, dtype=np.int64)
        best = np.maximum(best, inter / np.maximum(bits + int(np.bitwise_count(x).sum()) - inter, 1))
    return best


def banned_keys(groups: Path, held: np.ndarray, exclude, store=None, workers: int = 4, opened=()
                ) -> tuple[np.ndarray, set[str]]:
    """The keys no candidate may hold (module docstring), sorted, and the embargoed formulas. Banned: held
    structures (`exclude`), S2's truths, S1's lists, every row, truth or rival, of the evaluation shortlists and of
    every panel an omni read reports (`READ_PANELS`: a rival trained as a negative flatters its read), the
    prospective panels (`FRESH`), H1, every roster's non-training truths and held-role rows (`ROSTERS`), the clean
    series guard (`held_panels.CLEAN_SERIES`: series guard v2 and the WFSR/Tübingen whole-source guard) and the
    external panel. Each in every form a set records, and as identities:
      - S2's truths by stored key and by their structure's metric key (`ktrain.list_keys`: a drawn row can carry
        no stored key);
      - a stored database key (S1's lists, the shortlists' and panels' ik14s; S1 holds no structures) as itself and
        as the metric key of every isomer-store identity holding it (`IsomerStore.idents_by_key`; `store`, the
        store open already, else opened here): 12% of W1's shortlist rows and 5,192 of S1's identities have a
        metric key other than their stored one;
      - a structure (the shortlist's and the prospective panels' SMILES) as its metric key (`casmi.chem.metric_key`,
        tautomer-canonical, through the key cache), which holds a generated row the store lacks.
    `opened`: rosters open already (a pool's), read in place of opening their path a second time."""
    from casmi.data.held_panels import CLEAN_SERIES
    from casmi.data.held_panels import exclusion as held_exclusion
    from casmi.e2s import evaluate as e2s_eval
    from casmi.e2s.isomers import STORE, IsomerStore, metric_keys_of
    from casmi.e2s.kgroups import A3_SHORT, SPLITS
    from casmi.roster import C3_ABSENT, GUARD, LEGACY, PANEL_TRUTH, Roster

    store = store or IsomerStore.open(STORE, SPLITS)
    c = pl.read_parquet(groups / "cands.parquet", columns=["group", "kind", "key", "row"])
    s2 = c.filter(pl.col("group").is_in(pl.Series(held).implode()) & (pl.col("kind") == TRUTH))
    keys = [s2["key"], s2.select("row").join(structure_keys(groups), on="row")["key"], exclude.keys]
    stored = [pl.read_parquet(SEL / "lists.parquet", columns=["ik14"])["ik14"],
              pl.read_parquet(A3_SHORT, columns=["ik14"])["ik14"]]
    smiles = []
    for path in (e2s_eval.W1_SHORT, *READ_PANELS):
        t = pl.read_parquet(path, columns=[c for c in ("ik14", "key", "smiles") if c in pl.read_parquet_schema(path)])
        stored.append(t["ik14"])
        keys += [t["key"]] if "key" in t.columns else []
        smiles += [t["smiles"]] if "smiles" in t.columns else []
    for path in FRESH:
        t = pl.read_parquet(path, columns=["key", "inchikey14", "catalogue_ik14", "smiles"])
        keys.append(t["key"])
        stored += [t["inchikey14"], t["catalogue_ik14"]]
        smiles.append(t["smiles"])
    h1 = pl.read_parquet(H1, columns=["key", "drawing"])
    keys.append(h1["key"])
    smiles.append(h1["drawing"])
    held_rows = []
    have = {Path(r.path).resolve(): r for r in opened}
    for path in ROSTERS:
        roster = have.get(path.resolve()) or Roster.open(path, store=store)
        keys.append(roster.table.filter(pl.col("pop") != "train")["key"])
        held_rows.append(np.flatnonzero(np.asarray(roster.roles) & (GUARD | LEGACY | C3_ABSENT | PANEL_TRUTH)))
    keys.append(held_exclusion(CLEAN_SERIES).keys)
    keys.append(pl.Series(store.metric_keys(np.unique(np.concatenate(held_rows)), workers).astype(str)))
    ext = pl.read_parquet(EXTERNAL, columns=["key", "formula"])
    keys.append(ext["key"])
    clean = lambda parts: pl.concat([x.cast(pl.String) for x in parts]).drop_nulls().unique()  # noqa: E731
    stored, smiles = clean(stored), clean(smiles)
    keys.append(stored)
    keys.append(pl.Series(store.metric_keys(store.idents_by_key(stored.to_numpy()), workers).astype(str)))
    keys.append(pl.Series(metric_keys_of(smiles.to_list(), workers).astype(str)))
    keys = clean(keys)
    return np.sort(keys.filter(keys != "").to_numpy().astype(str)), set(ext["formula"])


def structure_keys(groups: Path) -> pl.DataFrame:
    """(row, key): the metric key of every kgroups list row's structure (`ktrain.list_keys`)."""
    from casmi.e2s.ktrain import list_keys

    return list_keys(groups)


def unbanned(cands: pl.DataFrame, banned: np.ndarray, structure: pl.DataFrame) -> pl.DataFrame:
    """`cands` (with key, and krow: a kgroups list row, else -1) less every row whose key is `banned`, or whose
    kgroups row's structure key (`structure`: row, key) is: a list row's stored key need not be its structure's.
    An empty or missing key bans nothing (a row off the lists has no structure key)."""
    ban = pl.Series(banned, dtype=pl.String)
    ban = ban.filter(ban != "").implode()
    s = structure.select(krow=pl.col("row").cast(pl.Int64), skey=pl.col("key").cast(pl.String))
    hit = lambda c: pl.col(c).is_in(ban).fill_null(False)  # noqa: E731
    return cands.join(s, on="krow", how="left", maintain_order="left").filter(~hit("key") & ~hit("skey")).drop("skey")


def own_keys(groups: Path) -> pl.DataFrame:
    """(group, key): every key a group's list holds, stored or its structure's own (`ktrain.list_keys`), before any
    guard: a group's own rows are never sampled again."""
    c = pl.read_parquet(groups / "cands.parquet", columns=["group", "row", "key"])
    structure = c.select("group", "row").join(structure_keys(groups), on="row", how="left").select("group", "key")
    return (pl.concat([c.select("group", "key"), structure]).with_columns(pl.col("group").cast(pl.Int64))
            .filter(pl.col("key").is_not_null() & (pl.col("key") != "")).unique())


def widen(out: Path, dest: Path, chosen: np.ndarray, groups: Path = GROUPS, wide: int = SLICE_ROWS, seed: int = 0,
          workers: int = 4, pool: ServedPool | None = None, log=print) -> dict:
    """Round 2's database rivals (module docstring, "Widen"): per group of `chosen` (the store's groups), up to `wide`
    more rows of its formula's served catalogue, uniform over the rows its candidates do not hold, under the draw's
    exclusions (`banned_keys`). Their records join
    the store (`append`, in group order), and pool.parquet and universe.parquet gain them as src "slice"
    candidates (kind MINED): `lists` reads them as catalogue rows of the uniform stratum, and as hard rows by
    margin once a table of them is scored (`table --src slice`). The catalogue is the draw's: its roster and role
    mask (`draw_regime`; a `pool` under another is refused). Writes `out`/widen.json, the regime with it."""
    t0 = time.monotonic()
    log_t = lambda msg: log(f"[{time.monotonic() - t0:6.0f}s] {msg}")  # noqa: E731
    rng = np.random.default_rng((seed, 0x77696465))
    cands = pl.read_parquet(dest / "pool.parquet")
    assert not (cands["src"] == "slice").any(), "the store is widened already"
    gt = pl.read_parquet(dest / "groups.parquet").filter(pl.col("group").is_in(pl.Series(chosen, dtype=pl.Int64).implode()))
    assert gt.height == len(np.unique(chosen)), "a chosen group is not in the store"
    regime = draw_regime(dest)
    pool = pool or ServedPool(regime["exclude"], Path(regime["roster"]))
    same_regime(pool, regime)
    g, held, exclude = load_groups(groups)
    banned, embargoed = banned_keys(groups, held, exclude, pool.store, workers=workers, opened=(pool.roster,))
    assert not set(gt["formula"]) & embargoed, "an embargoed formula among the chosen groups"
    log_t(f"loaded; {len(banned)} banned keys; {gt.height} groups")
    taken = cands.filter(pl.col("prow") >= 0).group_by("group").agg("prow")
    taken = dict(zip(taken["group"].to_list(), [np.asarray(x, np.int64) for x in taken["prow"].to_list()], strict=True))
    prop, sizes = [], []
    for grp, f in gt.select("group", "formula").iter_rows():
        rows = pool.rows(f)
        rows = rows[~np.isin(rows, taken.get(grp, np.zeros(0, np.int64)))]
        pick = rng.choice(rows, min(len(rows), wide + wide // 4), replace=False)
        prop.append(pl.DataFrame({"group": grp, "prow": pick.astype(np.int64), "order": np.arange(len(pick))},
                                 schema_overrides={"group": pl.Int64}))
        sizes.append(len(rows))
    p = pl.concat(prop)
    log_t(f"{p.height} proposals; keying them")
    p = p.with_columns(key=pl.Series(pool.keys(p["prow"].to_numpy(), workers)))
    held_keys = pl.concat([own_keys(groups), cands.select("group", "key")]).unique()
    n_prop = p.height
    p = (p.filter((pl.col("key") != "") & ~pl.col("key").is_in(pl.Series(banned).implode()))
         .join(held_keys, on=["group", "key"], how="anti")
         .sort("group", "order").unique(["group", "key"], keep="first", maintain_order=True)
         .filter(pl.int_range(pl.len()).over("group") < wide).drop("order"))
    p = p.with_columns(smiles=pl.Series(pool.smiles(p["prow"].to_numpy()), dtype=pl.String))
    mem = {grp: g.mol_id[np.flatnonzero((g.group == grp) & g.trains)] for grp in gt["group"].to_list()}
    p = p.with_columns(tanimoto=pl.Series(np.concatenate(
        [pool.similarity(part["prow"].to_numpy(), mem[int(part["group"][0])])
         for part in p.partition_by("group", maintain_order=True)])))
    log_t(f"{p.height} sampled; appending their records")
    rows = append(dest, p["prow"].to_numpy(), pool.smiles, workers, log)
    p = p.join(rows.select("prow", "row", "featurised"), on="prow", how="left", maintain_order="left")
    new = p.select("group", src=pl.lit("slice"), kind=pl.lit(MINED, pl.Int64), owner=pl.lit(-1, pl.Int64),
                   krow=pl.lit(-1, pl.Int64), prow="prow", key="key", smiles="smiles", tanimoto="tanimoto",
                   drawn=pl.lit(False), row="row", featurised="featurised")
    new = new.with_columns(cand=pl.int_range(pl.len(), dtype=pl.Int64) + int(cands["cand"].max()) + 1)
    cands = pl.concat([cands, new.select(cands.columns)])
    write_parquet(cands, dest / "pool.parquet")
    write_parquet(universe_table(cands), dest / "universe.parquet")
    info = {"groups": gt.height, "wide": wide, "proposals": n_prop, "sampled": new.height,
            "unfeaturised": int((~new["featurised"]).sum()), "appended_records": int(rows["appended"].sum()),
            "slice_left_median": float(np.median(sizes)), "per_group_median": float(new.group_by("group").len()["len"].median()),
            "tanimoto_median": new["tanimoto"].median(), "banned_keys": len(banned), "seed": seed,
            "regime": pool.regime(), "draw": regime["draw"], "seconds": time.monotonic() - t0}
    (out / "widen.json").write_text(json.dumps(info, indent=1) + "\n")
    log(json.dumps(info))
    return info


def draw_regime(dest: Path) -> dict:
    """The regime (`ServedPool.regime`) the draw of store `dest` ran under, from its draw.json, and that draw's
    directory (`draw`)."""
    d = Path(json.loads((dest / "store.json").read_text())["draw"])
    d = d if d.is_absolute() else ROOT / d
    cfg = json.loads((d / "draw.json").read_text())["config"]
    if "exclude" not in cfg:
        raise ValueError(f"{d}/draw.json records no regime (a draw before regimes were recorded)")
    return {"roster": cfg["roster"], "exclude": int(cfg["exclude"]), "draw": str(d)}


def same_regime(pool: ServedPool, regime: dict) -> None:
    """Refuse `pool` unless it reads `regime`'s roster under its role mask: rows added to a draw's store are drawn
    under the draw's rules."""
    if pool.exclude != regime["exclude"] or Path(pool.roster.path).resolve() != Path(regime["roster"]).resolve():
        raise ValueError(f"the pool's regime ({pool.roster.path}, exclude {pool.exclude}) is not its draw's "
                         f"({regime['roster']}, exclude {regime['exclude']})")


def load_groups(groups: Path):
    """kgroups as a run loads it (S2 held out, the series guard applied), its S2 groups and the exclusion."""
    from casmi.data.held_panels import exclusion
    from casmi.e2s.ktrain import Groups, held_groups

    exclude = exclusion()
    held = held_groups(SEL, groups)
    return Groups.load(held, groups, exclude), held, exclude


def draw(out: Path, groups: Path = GROUPS, near: int = NEAR, uniform: int = UNIFORM_ROWS, edits: int = EDIT_ROWS,
         members: int = MEMBERS, spectra: int = SPECTRA, seed: int = 0, workers: int = 4, pool: ServedPool | None = None,
         log=print) -> dict:
    """The draw (module docstring). Writes:
      - `out`/cands.parquet: cand, group, src, kind, owner, krow (a list candidate's kgroups row, else -1), prow (a
        catalogue candidate's pool row, else -1), key, smiles, tanimoto (to the members; NaN off the catalogue),
        drawn (in the generated form);
      - `out`/groups.parquet: group, formula, pool (its catalogue's size), gen_pool (its generated stratum's);
      - `out`/queries.parquet: qid, mol_id, group, spectra, truth_row (the member's kgroups list row);
      - draw.json: the counts it returns."""
    from casmi.omni.data import list_keys as entry_keys

    t0 = time.monotonic()
    log_t = lambda msg: log(f"[{time.monotonic() - t0:6.0f}s] {msg}")  # noqa: E731
    rng = np.random.default_rng((seed, 0x6D696E65))
    g, held, exclude = load_groups(groups)
    pool = pool or ServedPool()
    if not (Path(pool.roster.path) / "edits").is_dir():
        raise FileNotFoundError(f"{pool.roster.path}: no edits/ (serving's one-edit generation): the generated "
                                "stratum needs a roster built with them (v2)")
    formula = pl.read_parquet(groups / "members.parquet", columns=["mol_id", "formula"]).sort("mol_id")
    assert (formula["mol_id"].to_numpy() == g.mol_id).all()
    formula = formula["formula"].to_numpy()
    smiles = pl.read_parquet(groups / "smiles.parquet")
    assert (smiles["row"].to_numpy() == np.arange(smiles.height)).all(), "smiles.parquet is not in record order"
    smiles = smiles["smiles"].to_numpy()
    structure = structure_keys(groups)
    structure_key = pl.DataFrame({"row": np.arange(len(smiles))}).join(
        structure, on="row", how="left", maintain_order="left")["key"].fill_null("").to_numpy()
    eid, vocab = entry_keys(groups, g)
    entry_key = np.where(eid >= 0, vocab[np.maximum(eid, 0)], structure_key[g.l_row])
    banned, embargoed = banned_keys(groups, held, exclude, pool.store, workers=workers, opened=(pool.roster,))
    own = own_keys(groups)
    log_t(f"loaded; {len(banned)} banned keys, {len(embargoed)} embargoed formulas")

    # Per group: its list candidates, then pool proposals (each share oversampled for what the keys take out).
    trains = g.trains
    counts = {"list_groups": int((np.diff(g.g_off) > 0).sum()), "few_members": 0, "embargoed": 0, "no_pool": 0}
    lists, prop, info = [], [], []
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
        rows = pool.rows(f)
        if not len(rows):
            counts["no_pool"] += 1
            continue
        a, e = int(g.g_off[grp]), int(g.g_off[grp + 1])
        neg = np.flatnonzero(g.l_kind[a:e] != TRUTH) + a
        lists.append(pl.DataFrame({"group": grp, "krow": g.l_row[neg].astype(np.int64),
                                   "kind": g.l_kind[neg].astype(np.int64), "owner": g.l_owner[neg].astype(np.int64),
                                   "key": entry_key[neg].astype(str), "drawn": g.l_drawn[neg].astype(bool)},
                                  schema_overrides={"group": pl.Int64}))
        nb = pool.nearest(g.mol_id[mem], 2 * near)
        uni = rng.choice(rows, min(len(rows), uniform + uniform // 4), replace=False)
        uni = uni[~np.isin(uni, nb)]
        prop.append(pl.DataFrame({"group": grp, "prow": np.r_[nb, uni].astype(np.int64),
                                  "src": ["near"] * len(nb) + ["uniform"] * len(uni),
                                  "order": np.arange(len(nb) + len(uni))}, schema_overrides={"group": pl.Int64}))
        info.append((grp, f, len(rows), mem))
    p = pl.concat(prop)
    log_t(f"{len(info)} groups, {p.height} proposals; keying them")
    p = p.with_columns(key=pl.Series(pool.keys(p["prow"].to_numpy(), workers)))
    counts["proposals"] = p.height
    p = (p.filter((pl.col("key") != "") & ~pl.col("key").is_in(pl.Series(banned).implode()))
         .join(own, on=["group", "key"], how="anti", maintain_order="left")
         .sort("group", "order").unique(["group", "key"], keep="first", maintain_order=True))
    p = (p.filter(pl.int_range(pl.len()).over("group", "src")
                  < pl.when(pl.col("src") == "near").then(near).otherwise(uniform))
         .drop("order"))
    p = p.with_columns(smiles=pl.Series(pool.smiles(p["prow"].to_numpy()), dtype=pl.String))
    gen, gen_pool, gen_counts = edit_sample(g, info, pool, banned, own, p.select("group", "key"), edits, rng, workers,
                                            log_t)
    counts |= gen_counts
    # Each group's generated rows after its catalogue sample: one contiguous run per group, which the similarities'
    # partition assumes.
    p = (pl.concat([p, gen.select("group", prow=pl.lit(-1, pl.Int64), src=pl.lit("edit"), key="key", smiles="smiles",
                                  owner="owner")], how="diagonal")
         .sort("group", maintain_order=True))
    lt = pl.concat(lists)
    n_list = lt.height
    lt = unbanned(lt, banned, structure)
    counts["banned_list_rows"] = n_list - lt.height
    # kgroups' list rows in the generated form are reach's, not serving's generator: the served pool's generated rows
    # are the edit sample's alone.
    n_list = lt.height
    lt = lt.filter(~pl.col("drawn"))
    counts["generated_list_rows"] = n_list - lt.height
    lt = lt.with_columns(smiles=pl.Series(smiles[lt["krow"].to_numpy()].tolist(), dtype=pl.String))
    log_t(f"{p.height} sampled; similarities and queries")

    mem_of = {grp: mem for grp, _, _, mem in info}
    sims = [pool.similarity(part["prow"].to_numpy(), g.mol_id[mem_of[int(part["group"][0])]])
            for part in p.partition_by("group", maintain_order=True)]
    p = p.with_columns(tanimoto=pl.Series(np.concatenate(sims)))
    cands = pl.concat([
        lt.select("group", src=pl.lit("list"), kind="kind", owner="owner", krow="krow", prow=pl.lit(-1, pl.Int64),
                  key="key", smiles="smiles", tanimoto=pl.lit(None, pl.Float64), drawn="drawn"),
        p.select("group", "src", kind=pl.when(pl.col("src") == "edit").then(REACH_GEN).otherwise(MINED).cast(pl.Int64),
                 owner=pl.col("owner").fill_null(-1), krow=pl.lit(-1, pl.Int64), prow="prow", key="key",
                 smiles="smiles", tanimoto="tanimoto", drawn=pl.col("src") == "edit"),
    ]).with_row_index("i").sort("group", "i").drop("i").with_row_index("cand").with_columns(pl.col("cand").cast(pl.Int64))
    queries = []
    for grp, _, _, mem in info:
        for i in rng.permutation(mem)[:members].tolist():
            sp = g.spec[g.spec_off[i]:g.spec_off[i + 1]]
            queries.append({"qid": len(queries), "mol_id": int(g.mol_id[i]), "group": grp,
                            "spectra": np.sort(rng.choice(sp, min(spectra, len(sp)), replace=False)).tolist(),
                            "truth_row": int(g.list_row[i])})
    out.mkdir(parents=True, exist_ok=True)
    q = pl.DataFrame(queries, schema={"qid": pl.UInt32, "mol_id": pl.Int64, "group": pl.Int64,
                                      "spectra": pl.List(pl.Int64), "truth_row": pl.Int64})
    gt = pl.DataFrame({"group": [i[0] for i in info], "formula": [i[1] for i in info],
                       "pool": [i[2] for i in info], "gen_pool": [gen_pool.get(i[0], 0) for i in info]})
    cands.write_parquet(out / "cands.parquet")
    gt.write_parquet(out / "groups.parquet")
    q.write_parquet(out / "queries.parquet")
    per_q = q.select("group", n=pl.col("spectra").list.len()).join(cands.group_by("group").len(), on="group")
    counts |= {"groups": gt.height, "candidates": cands.height,
               "by_src": dict(cands.group_by("src").len().iter_rows()), "queries": q.height,
               "cells": int((per_q["len"] + 1).sum()), "instances": int(((per_q["len"] + 1) * per_q["n"]).sum()),
               "new_smiles": p["smiles"].n_unique(), "pool_median": float(gt["pool"].median()),
               "tanimoto_median": {s: p.filter(pl.col("src") == s)["tanimoto"].median() for s in ("near", "uniform")},
               "gen_pool_median": float(gt["gen_pool"].median()),
               "generated_mass_share": float(gt["gen_pool"].sum() / (gt["gen_pool"].sum() + gt["pool"].sum())),
               "seconds": time.monotonic() - t0,
               "config": {"near": near, "uniform": uniform, "edits": edits, "members": members, "spectra": spectra,
                          "seed": seed, "groups": str(groups), "pool": type(pool).__name__, **pool.regime()}}
    (out / "draw.json").write_text(json.dumps(counts, indent=1) + "\n")
    log(json.dumps(counts))
    return counts


def edit_sample(g, info: list, pool: ServedPool, banned: np.ndarray, own: pl.DataFrame, taken: pl.DataFrame, k: int,
                rng: np.random.Generator, workers: int, log=print, chunk: int = 4096
                ) -> tuple[pl.DataFrame, dict[int, int], dict]:
    """The generated stratum (module docstring, "The pool") of each group of `info` (group, formula, pool size,
    members), and `k` of its rows drawn uniformly and keyed: (group, owner, key, smiles), less every row whose key is
    empty (RDKit gives none) or banned, the group's own (`own`) or of its catalogue sample (`taken`: group, key), or
    on a blocked skeleton, one per key. The stratum is
    serving's one-edit generation for the members' training bags (`Roster.edit_routes_many`, one bag a member, under
    the pool's role mask): their products in the group's formula that are not the bag's truth nor a database row of
    its window (a catalogue row, or one of a role no negative may hold), one per InChIKey14 as serving's pool. Its size
    per group is its distinct compounds times the share of its drawn sample that survived the filters (the sample is uniform, so that share
    estimates the whole stratum's; a stratum whose sample all went is empty). Returns the rows, the sizes and the
    counts."""
    from casmi.e2s.isomers import metric_keys_of
    from casmi.structure.digests import skeletons

    r = pool.roster
    owners = pl.DataFrame({"mol_id": np.concatenate([g.mol_id[m] for *_, m in info]).astype(np.int64),
                           "group": np.concatenate([np.full(len(m), gr, np.int64) for gr, _, _, m in info])})
    formula = pl.DataFrame({"group": [gr for gr, *_ in info], "gformula": [f for _, f, *_ in info]})
    bags = (r.table.with_row_index("row").filter(pl.col("pop") == "train")
            .select("row", "qid", "formula", "w_start", "w_stop", mol_id=pl.col("mol_id").cast(pl.Int64),
                    kgroup=pl.col("kgroup").cast(pl.Int64), tgroup=pl.col("tgroup").cast(pl.Int64))
            .join(owners, on="mol_id").unique("mol_id", keep="first", maintain_order=True)
            .join(formula, on="group", how="left", maintain_order="left"))
    assert (bags["row"] == bags["qid"]).all(), "a roster whose qid is not its row"
    if ((bags["kgroup"] != bags["group"]) | (bags["formula"] != bags["gformula"]) | (bags["tgroup"] < 0)).any():
        raise ValueError(f"{r.path}: a member's training bag is of another kgroups group or formula")
    counts = {"edit_owners": owners.height, "edit_bags": bags.height}
    # Bags in chunks of about `chunk` that end only at a group's end, so each chunk holds whole groups: they are
    # deduplicated and sampled within it, and only the samples outlive it (a bag routes ~1,650 products in its formula,
    # so all of them at once would be ~165M rows).
    bags = (bags.sort("group", "qid").with_row_index("part")
            .with_columns((pl.col("part") // chunk).first().over("group")))
    raws, parts, done = [], [], 0
    for (_,), b in bags.partition_by("part", as_dict=True, maintain_order=True).items():
        rt = r.edit_routes_many(b["qid"].to_numpy(), exclude=pool.exclude, smiles=False, group=b["tgroup"].to_numpy())
        # A database product in the bag's window is a catalogue row, or one of a role no negative may hold; one
        # outside it (its record of another formula) serving shows as generated.
        listed = pl.col("cat_row").is_between(pl.col("w_start"), pl.col("w_stop"), closed="left")
        # Lazy: the join, filter and aggregate run as one plan, no route-sized intermediate frame between them.
        t = (rt.lazy().select("qid", "product", "ik14", pgroup=pl.col("group").cast(pl.Int64), cat_row="cat_row",
                              is_truth="is_truth")
             .join(b.lazy().select(pl.col("qid").cast(pl.UInt32), "group", "tgroup", "w_start", "w_stop",
                                   owner="mol_id"), on="qid")
             .filter((pl.col("pgroup") == pl.col("tgroup")) & ~listed & ~pl.col("is_truth"))
             # One row per (group, compound by InChIKey14), as serving collapses its pool; a compound reached from
             # several members or spellings keeps its least (owner, product): the minimum of the two packed in one
             # integer, a hash aggregate (a sort of every route's columns peaked over 8 GB on m2's draw).
             .select("group", "ik14", op=pl.col("owner").cast(pl.Int64) * 2**32 + pl.col("product").cast(pl.Int64))
             .group_by("group", "ik14").agg(pl.col("op").min())
             .select("group", owner=pl.col("op") // 2**32, product=(pl.col("op") % 2**32).cast(pl.UInt32))
             .sort("group", "product").collect())
        del rt
        raws.append(t.group_by("group").len())
        parts.append(t.with_columns(rk=pl.Series(rng.random(t.height))).sort("group", "rk")
                     .filter(pl.int_range(pl.len()).over("group") < k + k // 4).drop("rk"))
        done += b.height
        log(f"generated stratum: {done}/{bags.height} bags routed")
    if not parts:
        raise ValueError(f"{r.path}: no member of the groups has a training bag")
    raw, t = pl.concat(raws), pl.concat(parts)
    counts["edit_products"] = int(raw["len"].sum())
    sampled = t.group_by("group").len().rename({"len": "sampled"})
    t = t.join(r.product_smiles(np.unique(t["product"].to_numpy())), on="product", maintain_order="left")
    sm = t["smiles"].to_list()
    t = t.with_columns(key=pl.Series(metric_keys_of(sm, workers).astype(str)),
                       skel=pl.Series(skeletons(sm, workers, extend=False), dtype=pl.UInt64))
    blocked = member(pool.skels, t["skel"].to_numpy())
    t = t.filter(pl.Series(~blocked))
    counts["edit_blocked"] = int(blocked.sum())
    n = t.height
    t = (t.filter((pl.col("key") != "") & ~pl.col("key").is_in(pl.Series(banned).implode()))
         .join(own, on=["group", "key"], how="anti", maintain_order="left")
         .join(taken, on=["group", "key"], how="anti", maintain_order="left")
         .unique(["group", "key"], keep="first", maintain_order=True))
    kept = t.group_by("group").len().rename({"len": "kept"})
    est = (raw.join(sampled, on="group").join(kept, on="group", how="left")
           .select("group", n=(pl.col("len") * pl.col("kept").fill_null(0) / pl.col("sampled")).round().cast(pl.Int64)))
    sizes = {grp: n for grp, n in est.iter_rows() if n > 0}
    t = t.filter(pl.int_range(pl.len()).over("group") < k)
    counts |= {"edit_keyed_out": n - int(kept["kept"].sum()), "edit_sampled": t.height,
               "edit_survival": float(kept["kept"].sum() / sampled["sampled"].sum()), "edit_groups": len(sizes)}
    return t.select("group", "owner", "key", "smiles"), sizes, counts


def universe_table(pool: pl.DataFrame) -> pl.DataFrame:
    """Every featurised candidate as a mined table (`data.Lists.mined`'s columns, log-weight 0), with each owner's
    first NEAREST row marked near it."""
    first = (pl.col("kind") == NEAREST) & (pl.int_range(pl.len()).over("group", "owner", "kind") == 0)
    return pool.filter("featurised").select("group", "row", "kind", "key",
                                            near=pl.when(first).then(pl.col("owner")).otherwise(-1),
                                            logw=pl.lit(0.0, pl.Float32))


def _packed(dest: Path, records: int) -> bool:
    """Whether a partial store at `dest` holds its committed pack of `records` rows: `append_store` grows status (its
    commit point) and then writes packed.json, so both at the full count mean every row is durable."""
    try:
        meta = json.loads((dest / "packed/packed.json").read_text())
        status = np.load(dest / "packed/status.npy", mmap_mode="r")
    except (FileNotFoundError, ValueError):
        return False
    return meta["molecules"] == len(status) == records


def group_order(pool: pl.DataFrame, n_base: int, n: int) -> np.ndarray:
    """The row order (a permutation of a store's `n` rows) that reads a group's candidates as a few runs: kgroups'
    `n_base` rows where they are, then the sampled rows in their first appearance in `pool` by (group, cand), then
    any row no candidate names. Appended in the cache's order (packing's sweep), a 6-query batch's candidates lie in
    about 400 runs of a 4M-row store, each a cold zstd extent; in this order, about 13 (ABLATIONS, "kmine's row
    order")."""
    r = pool.sort("group", "cand")["row"].to_numpy()
    r = r[r >= n_base]
    _, first = np.unique(r, return_index=True)
    listed = r[np.sort(first)]
    return np.r_[np.arange(n_base), listed, np.setdiff1d(np.arange(n_base, n), listed)]


def _inverse(order: np.ndarray) -> np.ndarray:
    inv = np.empty(len(order), np.int64)
    inv[order] = np.arange(len(order))
    return inv


def _swap_back(dest: Path) -> None:
    """Finishes `regroup`'s swap if a build died between its two renames (`packed` moved aside, the permuted copy
    not yet in its place): the copy is complete, so it goes in."""
    packed, staged = dest / "packed", dest / "packed.grouped"
    if not packed.exists() and staged.exists() and (dest / "packed.ungrouped").exists():
        staged.rename(packed)


def regroup(dest: Path, pool: pl.DataFrame, n_base: int, log=print) -> tuple[pl.DataFrame, dict]:
    """Puts the store at `dest`/packed in `group_order`, in place (`kpack.permute_store` builds it beside, then the
    two are swapped), and returns `pool` re-rowed with a record of the permutation (`order.npy` under `dest`). A
    store already permuted (it has a rows id) is taken as this permutation's: a build that died after the swap
    resumes past it (`_swap_back` for one that died inside it)."""
    from casmi.e2s.kpack import permute_store, rows_id

    _swap_back(dest)
    packed, staged, old = dest / "packed", dest / "packed.grouped", dest / "packed.ungrouped"
    n = len(np.load(packed / "status.npy", mmap_mode="r"))
    order = group_order(pool, n_base, n)
    tally = {}
    if rows_id(packed) is None:
        shutil.rmtree(staged, ignore_errors=True)
        permute_store(packed, staged, order, first=n_base, log=tally.update)
        packed.rename(old)
        staged.rename(packed)
        log(f"regrouped {tally['rows']} rows: {tally['swept_bytes'] / 2**30:.1f} GiB swept, "
            f"{tally['written_bytes'] / 2**30:.1f} GiB placed in {tally['seconds']:.0f} s")
    shutil.rmtree(old, ignore_errors=True)
    np.save(dest / "order.npy", order)
    inv = _inverse(order)
    return pool.with_columns(row=pl.Series(inv[pool["row"].to_numpy()])), tally | {"rows_id": rows_id(packed)}


def _rekey(path: Path, inv: np.ndarray, out) -> None:
    """The edge count at `path` (`keys`: (row, spectrum), sorted; `edges` theirs) with its rows mapped through `inv`,
    written to `out` (a path or file), sorted again."""
    from casmi.e2s.ktrain import keys_of

    with np.load(path) as z:
        e = dict(z)
    keys = keys_of(inv[e["keys"] >> 32], e["keys"] & 0xFFFFFFFF)
    by = np.argsort(keys)
    np.savez(out, **e | {"keys": keys[by], "edges": e["edges"][by]})


def _durable(*paths: Path) -> None:
    """Each of `paths` (a file or a directory) synced to disk."""
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _row_keyed(d: Path) -> list[tuple[Path, np.ndarray]]:
    """Each row-keyed file the store directory `d` holds of its own (symlinks, which are kgroups', are left) with
    its store rows: each parquet's `row` column (pool, universe, lists_*, rows, appended) and each edge count's
    (`train.prepare`'s, `keys` (row, spectrum))."""
    out = []
    for f in sorted(d.iterdir()):
        if f.is_symlink() or not f.is_file():
            continue
        if f.suffix == ".parquet" and "row" in pl.read_parquet_schema(f):
            out.append((f, pl.read_parquet(f, columns=["row"])["row"].fill_null(-1).to_numpy()))
        elif f.suffix == ".npz":
            with np.load(f) as z:
                if "keys" in z.files:
                    out.append((f, z["keys"] >> 32))
    return out


def _rerow_store_files(part: Path, inv: np.ndarray, to: str, packed: Path) -> list[str]:
    """`_row_keyed`'s files re-rowed through `inv`, in place and synced (kgroups' rows map to themselves); an edge
    count's .json record gains the store `packed` and the rows id `to` (`train.stale_rows`)."""
    done = []
    for f, _ in _row_keyed(part):
        if f.suffix == ".parquet":
            t = pl.read_parquet(f)
            t.with_columns(row=pl.Series(inv[t["row"].to_numpy()], dtype=t.schema["row"])).write_parquet(f)
            _durable(f)
        else:
            tmp = f.with_name(f".{f.name}.tmp")
            with open(tmp, "wb") as h:
                _rekey(f, inv, h)
                h.flush()
                os.fsync(h.fileno())
            tmp.replace(f)
            record = f.with_suffix(".json")
            if record.exists() and not record.is_symlink():
                record.write_text(json.dumps(json.loads(record.read_text()) | {"store": str(packed), "rows_id": to},
                                             indent=1) + "\n")
                _durable(record)
        done.append(f.name)
    return done


def reorder(dest: Path, tables: list[Path] = (), log=print) -> dict:
    """A store `store` built before it wrote `group_order` (rows in the cache's order), put in it: a reflink copy of
    `dest` regrouped (`regroup`), every row-keyed file it holds re-rowed (`_rerow_store_files`), synced, then swapped
    in for `dest` (under the store's append lock); store.json records the rows id it came from ("rows_from") and the
    one it has. `tables`: scoring directories built over the old row ids (`table`), re-rowed to the new ones
    (`retable`), each refused unless it is over this store. Idempotent and resumable: rerun after a crash at any
    point it finishes the swap, and a table already re-rowed is left as it is."""
    from casmi.cache import locked
    from casmi.e2s.kpack import rows_id

    t0 = time.monotonic()
    dest = dest.resolve()
    part, old = dest.with_name(dest.name + ".grouped.partial"), dest.with_name(dest.name + ".ungrouped")
    if not dest.exists() and part.exists() and old.exists():  # died between the swap's renames
        part.rename(dest)
    tables = list(dict.fromkeys(Path(d).resolve() for d in tables))
    for d in tables:  # refused before any work
        if (d / "packed").resolve() != dest / "packed":
            raise ValueError(f"{d}: not a table over {dest}")
    tally = {}
    with locked(dest / "append.lock"):
        if rows_id(dest / "packed") is None:
            for d in tables:
                _retable_from(d, None)
            n = len(np.load(dest / "packed/status.npy", mmap_mode="r"))
            for f, rows in _row_keyed(dest):  # an append that died before it committed leaves rows past the store
                if len(rows) and (rows.min() < 0 or rows.max() >= n):
                    raise ValueError(f"{f}: rows outside the store's {n}: finish its append (rerun it), then reorder")
            shutil.rmtree(part, ignore_errors=True)
            subprocess.run(["cp", "-r", "--reflink=auto", dest, part], check=True)
            info = json.loads((part / "store.json").read_text())
            _, tally = regroup(part, pl.read_parquet(part / "pool.parquet"), info["base_records"], log)
            tally["rerowed"] = _rerow_store_files(part, _inverse(np.load(part / "order.npy")), tally["rows_id"],
                                                  dest / "packed")
            (part / "store.json").write_text(json.dumps(info | {"rows_from": None, "rows_id": tally["rows_id"]},
                                                        indent=1) + "\n")
            _durable(part / "store.json", part / "order.npy", part)
            dest.rename(old)
            part.rename(dest)
            _durable(dest.parent)  # the swap durable before the old store goes
    shutil.rmtree(old, ignore_errors=True)
    info = json.loads((dest / "store.json").read_text())
    if info.get("rows_id") != rows_id(dest / "packed"):
        raise ValueError(f"{dest}/store.json names rows id {info.get('rows_id')}, its store another")
    if tables and "rows_from" not in info:
        raise ValueError(f"{dest}: permuted when it was built (`store`), not by reorder: its tables need no re-rowing")
    order = np.load(dest / "order.npy")
    for d in tables:
        retable(d, order, info["rows_from"], info["rows_id"])
    out = tally | {"rows_id": info["rows_id"], "tables": [str(d) for d in tables], "seconds": time.monotonic() - t0}
    log(json.dumps(out))
    return out


RETABLE_STAGED = ("table.parquet", "edges.npz", "build.json")  # renamed in this order, build.json (the rows id) last


def _retable_from(d: Path, frm: str | None) -> None:
    """Refuses to re-row the table `d` from rows id `frm` unless it holds its own files, built over `frm`."""
    for name in RETABLE_STAGED[:2]:
        if (d / name).is_symlink():  # a degraded build's (`evaluate.degrade`): its source's file, re-rowed there
            raise ValueError(f"{d}/{name} is a link: re-row the table it links to and rebuild this one")
    if (built := json.loads((d / "build.json").read_text()).get("rows_id")) != frm:
        raise ValueError(f"{d} was built over rows id {built}, not {frm}: rebuild it")


def retable(d: Path, order: np.ndarray, frm: str | None, to: str) -> None:
    """The scoring directory `d` (`table`) re-rowed from its store's row ids `frm` to the ones `order` gave them
    (rows id `to`): table.parquet's rows and edges.npz's (row, spectrum) keys. Every file is staged beside, then a
    journal (.retable.json) is written, then the staged files are renamed over the old ones, build.json (which
    records the rows id) last. A table already at `to` is left as it is; one whose journal survives a crash has its
    renames finished; one at neither id is refused."""
    journal = d / ".retable.json"
    if not journal.exists():
        if json.loads((d / "build.json").read_text()).get("rows_id") == to:
            return
        _retable_from(d, frm)
        inv = _inverse(order)
        t = pl.read_parquet(d / "table.parquet")
        t.with_columns(row=pl.Series(inv[t["row"].to_numpy()])).write_parquet(d / ".table.parquet.tmp")
        if (d / "edges.npz").exists():
            with open(d / ".edges.npz.tmp", "wb") as f:
                _rekey(d / "edges.npz", inv, f)
        build = json.loads((d / "build.json").read_text())
        (d / ".build.json.tmp").write_text(json.dumps(build | {"rows_id": to}, indent=1) + "\n")
        (d / ".retable.json.tmp").write_text(json.dumps({"from": frm, "to": to}) + "\n")
        (d / ".retable.json.tmp").replace(journal)
    for name in RETABLE_STAGED:
        if (d / f".{name}.tmp").exists():
            (d / f".{name}.tmp").replace(d / name)
    journal.unlink()


def store(out: Path, dest: Path, groups: Path = GROUPS, spectra512: Path = ROOT / "data/e2s/kgroups512",
          workers: int = 4, log=print) -> dict:
    """The store (module docstring) at `dest`, and `dest`512 over the 512-peak pack. `dest` must not exist; both are
    built at `.partial` names and renamed into place, `dest` last: a failed build leaves neither. A partial `dest` whose
    packing committed is kept, so a build that died in the pool and universe phases reruns only them; any other
    partial is cleared."""
    from casmi.e2s.kgroups import records
    from casmi.e2s.kpack import append_store
    from casmi.molstore import MolStore, mol_cache
    from casmi.omni.evaluate import UNSCORED

    t0 = time.monotonic()
    log_t = lambda msg: log(f"[{time.monotonic() - t0:6.0f}s] {msg}")  # noqa: E731
    cands = pl.read_parquet(out / "cands.parquet")
    new = cands.filter(pl.col("src") != "list")["smiles"].unique(maintain_order=True)
    found = records(new, workers, log_t).sort("idx", maintain_order=True)  # cache order: packing reads it in a sweep
    n_base = len(np.load(groups / "packed/status.npy"))
    at = found.with_row_index("i").select("smiles", row=pl.col("i").cast(pl.Int64) + n_base, idx="idx")
    assert not dest.exists(), dest
    final, d512 = dest, dest.with_name(dest.name + "512")
    dest, d512_part = dest.with_name(dest.name + ".partial"), d512.with_name(d512.name + ".partial")
    for d in (d512, d512_part):  # what a failed build left: `dest` itself is renamed last
        shutil.rmtree(d, ignore_errors=True)
    if dest.exists():
        _swap_back(dest)
    if _packed(dest, n_base + at.height):  # the packing committed (`append_store`): only the end phase reruns
        log_t(f"{dest}: packing committed, resuming at the pool")
    else:
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        for f in ("members.parquet", "cands.parquet", "build.json"):
            (dest / f).write_bytes((groups / f).read_bytes())
        for f in ("spectra", "smiles.parquet", "smiles.json"):
            (dest / f).symlink_to((groups / f).resolve())
        subprocess.run(["cp", "-r", "--reflink=auto", groups / "packed", dest / "packed"], check=True)
        tally = []
        rows = append_store(dest / "packed", MolStore(mol_cache()), at["idx"].to_numpy(), log=tally.append)
        assert (rows == at["row"].to_numpy()).all()
        t = tally[0]
        log_t(f"packed: {t['needed_bytes'] / 2**30:.1f} GiB of records, {t['read_bytes'] / 2**30:.1f} GiB read in "
              f"{t['seconds']:.0f} s ({t['read_bytes'] / 2**30 / t['seconds']:.2f} GiB/s logical)")
    cands = (cands.join(at.select("smiles", srow="row"), on="smiles", how="left", maintain_order="left")
             .with_columns(row=pl.when(pl.col("src") == "list").then(pl.col("krow")).otherwise(pl.col("srow")))
             .drop("srow"))
    assert cands["row"].null_count() == 0
    cands, regrouped = regroup(dest, cands, n_base, log_t)
    status = np.load(dest / "packed/status.npy")
    cands = cands.with_columns(featurised=pl.Series(status[cands["row"].to_numpy()] != UNSCORED))
    cands.write_parquet(dest / "pool.parquet")
    (dest / "groups.parquet").write_bytes((out / "groups.parquet").read_bytes())
    universe = universe_table(cands)
    universe.write_parquet(dest / "universe.parquet")
    summary = {"base_records": n_base, "records": len(status), "added": at.height,
               "unfeaturised": int((~cands["featurised"]).sum()), "universe_rows": universe.height,
               "rows_id": regrouped["rows_id"], "seconds": time.monotonic() - t0, "draw": str(out)}
    (dest / "store.json").write_text(json.dumps(summary, indent=1) + "\n")
    d512_part.mkdir()
    for f in dest.iterdir():  # links to the final paths: dangling until `dest` is renamed
        if f.name != "spectra":
            (d512_part / f.name).symlink_to(final.resolve() / f.name)
    (d512_part / "spectra").symlink_to((spectra512 / "spectra").resolve(), target_is_directory=True)
    d512_part.rename(d512)
    dest.rename(final)
    log(json.dumps(summary))
    return summary


def table(out: Path, dest: Path, spectra: Path, name: str, members: int = MEMBERS, per_query: int = SPECTRA,
          edges_base: Path | None = None, src: str | None = None) -> Path:
    """A scoring directory `out`/`name` over the store at `dest` and the spectra pack of the groups directory
    `spectra`: per query its truth, then every featurised candidate of its group. Of the draw's queries, each
    group's first `members`, each read through its first `per_query` spectra. `edges_base`: a kinetics count over
    kgroups' rows on that spectra pack (`evaluate.count`), so only the sampled rows' instances are counted. `src`:
    only the candidates of that source (e.g. `widen`'s "slice"), and only the queries of their groups: a round's
    added rows scored apart, their margins merged by `lists`."""
    from casmi.e2s.kpack import rows_id
    from casmi.spectra import SpectrumStore

    d = out / name
    d.mkdir()
    pool = pl.read_parquet(dest / "pool.parquet").filter("featurised")
    if src is not None:
        pool = pool.filter(pl.col("src") == src)
    q = (pl.read_parquet(out / "queries.parquet").filter(pl.int_range(pl.len()).over("group") < members)
         .with_columns(pl.col("spectra").list.head(per_query)))
    if src is not None:
        q = q.filter(pl.col("group").is_in(pool["group"].unique().implode()))
    truth = q.select("qid", "group", cand=pl.lit(-1, pl.Int64), row="truth_row", ik14=pl.lit(""),
                     is_true=pl.lit(True))
    rest = q.select("qid", "group").join(pool.select("group", "cand", "row", ik14="key"), on="group").with_columns(
        is_true=pl.lit(False))
    t = (pl.concat([truth, rest], how="vertical_relaxed").sort("qid", "cand").with_columns(ok=pl.lit(True)))
    t.write_parquet(d / "table.parquet")
    q.select("qid", "spectra").write_parquet(d / "queries.parquet")
    (d / "packed").symlink_to((dest / "packed").resolve(), target_is_directory=True)
    (d / "spectra").symlink_to((spectra / "spectra").resolve(), target_is_directory=True)
    build = {"store": str(SpectrumStore().path), "rows": t.height, "queries": q.height, "spectra": str(spectra),
             "instances": int(t.group_by("qid").len().join(q.select("qid", s=pl.col("spectra").list.len()), on="qid")
                              .select(pl.col("len") * pl.col("s")).sum().item()),
             "members": members, "per_query": per_query, "rows_id": rows_id(dest / "packed"), "src": src} | ({"edges_base": str(edges_base)} if edges_base else {})
    (d / "build.json").write_text(json.dumps(build, indent=1) + "\n")
    return d


ROW_MAP = pl.Schema({"prow": pl.Int64, "row": pl.Int64, "smiles": pl.String})


def row_map(dest: Path) -> pl.DataFrame:
    """`dest`/rows.parquet: (prow, row, smiles), the store row of every catalogue (roster) row it holds, one entry
    per prow; two prows of one SMILES share a row (both listed). Started from pool.parquet's catalogue candidates
    when absent; `append` extends it."""
    path = dest / "rows.parquet"
    if path.exists():
        return pl.read_parquet(path)
    return (pl.read_parquet(dest / "pool.parquet", columns=["prow", "row", "smiles"]).filter(pl.col("prow") >= 0)
            .unique("prow", keep="first", maintain_order=True).cast(dict(ROW_MAP)))


def append(dest: Path, prows: np.ndarray, smiles_of: Callable[[np.ndarray], list[str]] | None = None,
           workers: int = 4, log=print) -> pl.DataFrame:
    """Store rows for catalogue rows `prows` (roster/isomer rows), appending the records the store lacks
    (`kpack.append_records`, in place: existing rows keep their ids, so every edge count over them stays valid;
    made again from their drawn graphs, `molstore.featurise`, not gathered from the shared cache) and
    extending `rows.parquet` (`row_map`, cumulative). Returns (prow, row, smiles, appended, featurised) per distinct
    prow, in first-seen order. A prow whose SMILES the store holds already (a kgroups list row, a candidate, an
    earlier append) maps to that row: two prows can share one row, and neither is dropped. `featurised` is false
    where RDKit gave no record (the row is the unscored record). One appender at a time (a lock on the store); the
    512-peak twin (`store`) reads the same packed directory and map. `smiles_of`: a
    catalogue row's SMILES (default the isomer store's). Readers of the store must not run while it grows."""
    from casmi.cache import locked
    from casmi.e2s.kpack import append_records, roll_back
    from casmi.molstore import featurise
    from casmi.omni.evaluate import UNSCORED

    want = pl.Series("prow", np.asarray(prows, np.int64)).unique(maintain_order=True)
    with locked(dest / "append.lock"):
        # The store's rows as committed (an append that died part way rolled back), and the journal of every record
        # appended (`appended.parquet`: smiles, row), written before each append, cut to the committed rows: a
        # record a dead call committed but never mapped is still found by its SMILES, not appended twice.
        n = roll_back(dest / "packed")
        journal = dest / "appended.parquet"
        done = (pl.read_parquet(journal) if journal.exists() else pl.DataFrame(schema={"smiles": pl.String, "row": pl.Int64}))
        done = done.filter(pl.col("row") < n)
        have = row_map(dest)
        todo = want.filter(~want.is_in(have["prow"].implode()))
        if smiles_of is None and len(todo):
            from casmi.e2s.isomers import STORE, IsomerStore
            from casmi.e2s.kgroups import SPLITS

            smiles_of = IsomerStore.open(STORE, SPLITS).smiles
        new = pl.DataFrame({"prow": todo, "smiles": smiles_of(todo.to_numpy()) if len(todo) else []},
                           schema={"prow": pl.Int64, "smiles": pl.String})
        # Every SMILES the store holds already, and its row: kgroups' list rows, the candidates, earlier appends.
        held = pl.concat([
            pl.read_parquet(dest / "smiles.parquet").select(pl.col("smiles"), pl.col("row").cast(pl.Int64)),
            pl.read_parquet(dest / "pool.parquet", columns=["smiles", "row"]),
            have.select("smiles", "row"),
            done,
        ]).unique("smiles", keep="first")
        new = new.join(held, on="smiles", how="left", maintain_order="left")
        lacking = new.filter(pl.col("row").is_null())["smiles"].unique(maintain_order=True)
        tally = {}
        if len(lacking):
            got = pl.DataFrame({"smiles": lacking, "new_row": np.arange(n, n + len(lacking), dtype=np.int64)})
            write_parquet(pl.concat([done, got.rename({"new_row": "row"})]), journal)
            rows = append_records(dest / "packed", featurise(lacking.to_list(), workers), log=tally.update)
            assert (rows == got["new_row"].to_numpy()).all()
            new = (new.join(got, on="smiles", how="left", maintain_order="left")
                   .with_columns(pl.coalesce("row", "new_row").alias("row")).drop("new_row"))
        assert new["row"].null_count() == 0
        out = pl.concat([have, new.select(ROW_MAP.names()).cast(dict(ROW_MAP))])
        write_parquet(out, dest / "rows.parquet")
        for f in ("rows.parquet", "appended.parquet"):
            twin = dest.with_name(dest.name + "512") / f
            if twin.parent.exists() and not twin.is_symlink() and (dest / f).exists():
                twin.symlink_to((dest / f).resolve())
        status = np.load(dest / "packed/status.npy", mmap_mode="r")
        res = want.to_frame().join(out, on="prow", how="left", maintain_order="left")
        res = res.with_columns(appended=pl.col("row") >= n,
                               featurised=pl.Series(np.asarray(status)[res["row"].to_numpy()] != UNSCORED))
    log(json.dumps({"prows": len(want), "mapped_before": len(want) - len(todo), "appended_records": len(lacking),
                    "unfeaturised": int((~res["featurised"]).sum()), "append": tally}))
    return res


def write_parquet(df: pl.DataFrame, path: Path) -> None:
    """`df` to `path` atomically (a temporary name, then a rename)."""
    tmp = path.with_name(f".{path.name}.tmp")
    df.write_parquet(tmp)
    tmp.replace(path)


def margins(t: pl.DataFrame, score: pl.Series) -> pl.DataFrame:
    """Per (group, cand) of a scored table (`table`'s rows, `score` aligned): its largest margin over its query's
    truth across the group's queries, and how often it beat it. A query whose truth went unscored, and an unscored
    row, are left out."""
    t = t.with_columns(score=score)
    truth = t.filter("is_true").select("qid", truth="score").drop_nulls()
    r = (t.filter(~pl.col("is_true")).join(truth, on="qid").drop_nulls("score")
         .with_columns(margin=pl.col("score") - pl.col("truth")))
    return r.group_by("group", "cand").agg(margin=pl.col("margin").max(), beats=(pl.col("margin") > 0).sum(),
                                            queries=pl.len())


def round_lists(budget: np.ndarray, pool: pl.DataFrame, groups_t: pl.DataFrame, mg: pl.DataFrame,
                truths: pl.DataFrame, hard_share: float = HARD_SHARE, seed: int = 0) -> tuple[pl.DataFrame, dict]:
    """A round's mined table (module docstring, "Lists"): per group of `groups_t` (group, pool, gen_pool: its
    catalogue's and generated stratum's sizes), from its featurised candidates in `pool` with margins `mg`. Three
    strata (`STRATA`): the certain rows (kgroups' list rows and the nearest isomers, enumerated, so each stands for
    itself), the catalogue sample (uniform and slice rows, a uniform sample of the catalogue less the certain rows)
    and the generated sample (a uniform sample of the generated stratum). A sampled row of stratum k stands for
    b_k = N_k / s_k rows (N_k the stratum's size, s_k its rows here). Its hard rows, by margin across every stratum, keep
    log-weight log b_k; then m uniform rows of the rest, split over the strata by their mass b_k |R_k| (`allocate`),
    each log(b_k |R_k| / m_k). That is two-phase sampling: the list CE is an unbiased estimate of the CE over the
    group's whole served pool, each stratum at its own size. `budget`: per kgroups group, its list's non-truth rows.
    `truths` (group, drawn): the groups' list truths, for the summary's origin probe."""
    if pool["src"].is_in(["reach"]).any():
        raise ValueError("a reach-era store (round 1's draw): its generated stratum is not serving's; draw anew")
    rng = np.random.default_rng((seed, 0x6C697374))
    size = {grp: (n, n_gen) for grp, n, n_gen in groups_t.select("group", "pool", "gen_pool").iter_rows()}
    stratum = pl.col("src").replace_strict({s: k for k, srcs in STRATA.items() for s in srcs}, return_dtype=pl.String)
    # The certain rows the catalogue sample's frame leaves out: every one drawn, featurised or not.
    certain = dict(pool.filter(stratum == "certain").group_by("group").len().iter_rows())
    pool = pool.filter("featurised").join(mg, on=["group", "cand"], how="left").with_columns(stratum=stratum)
    out, stats = [], {"hard": 0, "uniform": dict.fromkeys(STRATA, 0), "groups_short_uniform": 0, "hard_beaters": 0,
                      "generated_mass": []}
    for part in pool.partition_by("group", maintain_order=True):
        grp = int(part["group"][0])
        b = int(budget[grp])
        n_cat, n_gen = size[grp]
        by = {k: part.filter(pl.col("stratum") == k) for k in STRATA}
        n = {"certain": by["certain"].height, "catalogue": max(n_cat - certain.get(grp, 0), by["catalogue"].height),
             "generated": max(n_gen, by["generated"].height)}
        unit = {k: n[k] / by[k].height if by[k].height else 0.0 for k in STRATA}  # b_k
        hard = (part.filter(pl.col("margin").is_not_null()).sort(["margin", "cand"], descending=[True, False])
                .head(round(hard_share * b)))
        rest = {k: x.filter(~pl.col("cand").is_in(hard["cand"].implode())) for k, x in by.items()}
        mass = {k: unit[k] * rest[k].height for k in STRATA}
        m = min(b - hard.height, sum(x.height for x in rest.values()))
        take = allocate(m, mass, {k: x.height for k, x in rest.items()})
        stats["groups_short_uniform"] += int(sum(take.values()) < b - hard.height)
        stats["generated_mass"].append(n["generated"] / (n["generated"] + n["catalogue"] + n["certain"]))
        first = (pl.col("kind") == NEAREST) & (pl.int_range(pl.len()).over("owner", "kind") == 0)
        parts = [hard.select("group", "row", "kind", "key", near=pl.when(first).then(pl.col("owner")).otherwise(-1),
                             logw=pl.col("stratum").replace_strict({k: math.log(u) if u else 0.0 for k, u in unit.items()},
                                                                   return_dtype=pl.Float32),
                             src="src", margin="margin", drawn="drawn", hard=pl.lit(True))]
        for k, x in rest.items():
            if take[k]:
                parts.append(x[np.sort(rng.choice(x.height, take[k], replace=False))].select(
                    "group", "row", "kind", "key", near=pl.lit(-1, pl.Int64),
                    logw=pl.lit(math.log(mass[k] / take[k]), pl.Float32), src="src", margin="margin", drawn="drawn",
                    hard=pl.lit(False)))
                stats["uniform"][k] += take[k]
        out.append(pl.concat(parts))
        stats["hard"] += hard.height
        stats["hard_beaters"] += int((hard["margin"] > 0).sum())
    t = pl.concat(out)
    gm = np.array(stats.pop("generated_mass"))
    w = t["logw"].cast(pl.Float64).exp()
    stats |= {"groups": len(out), "rows": t.height,
              "generated_mass": {"group_median": float(np.median(gm)) if len(gm) else None,
                                 "listed": float((w * t["drawn"]).sum() / w.sum())},
              "logw": {h: {str(x): t.filter(pl.col("hard") == (h == "hard"))["logw"].quantile(x) for x in (0.1, 0.5, 0.9)}
                       for h in ("hard", "uniform")},
              "hard_by_src": dict(t.filter("hard").group_by("src").len().iter_rows()),
              "origin": origin_probe(truths.join(groups_t.select("group"), on="group"), t)}
    return t.drop("src", "margin", "drawn", "hard"), stats


def allocate(m: int, mass: dict[str, float], avail: dict[str, int]) -> dict[str, int]:
    """`m` uniform rows over strata: one to each stratum with mass and rows left (while `m` allows), then each next row
    to the one furthest below its share of the mass (least rows per unit of mass after it), none more than it has."""
    take = dict.fromkeys(mass, 0)
    live = [k for k in mass if mass[k] > 0 and avail[k] > 0]
    for k in sorted(live, key=lambda k: -mass[k])[:m]:
        take[k] = 1
    live = [k for k in live if take[k] < avail[k]]
    while live and sum(take.values()) < m:
        k = min(live, key=lambda k: (take[k] + 1) / mass[k])
        take[k] += 1
        if take[k] == avail[k]:
            live.remove(k)
    return take


def origin_probe(truths: pl.DataFrame, t: pl.DataFrame) -> dict:
    """How far the drawn flag alone separates truths (`truths`: group, drawn) from a mined table's negatives (`t`:
    drawn, logw): the drawn shares and the AUC of the flag as a truth score, 0.5 (1 + share among truths - share
    among negatives); unweighted, and with each negative at its weight exp(logw) (what the list CE sees)."""
    tp = float(truths["drawn"].mean())
    w = np.exp(t["logw"].to_numpy().astype(np.float64))
    d = t["drawn"].to_numpy()
    neg = {"unweighted": float(d.mean()), "weighted": float((w * d).sum() / w.sum())}
    return {"truths": truths.height, "truths_drawn": tp, "negatives_drawn": neg,
            "auc": {k: 0.5 * (1 + tp - v) for k, v in neg.items()}}


def lists(out: Path, dest: Path, table_name: str, name: str, groups: Path = GROUPS, hard_share: float = HARD_SHARE,
          also: list[tuple[str, str]] = (), out_name: str | None = None, log=print) -> dict:
    """`dest`/lists_<out_name or name>.parquet from scores `name` of table `table_name` (`round_lists`), and its
    summary. `also`: more (table, scores) pairs over other candidates of the same queries (`table --src`), their
    margins merged; a candidate scored twice is refused."""
    g, held, exclude = load_groups(groups)
    pool = pl.read_parquet(dest / "pool.parquet")
    banned, _ = banned_keys(groups, held, exclude)
    n_pool = pool.height
    pool = unbanned(pool, banned, structure_keys(groups))
    grp = np.repeat(np.arange(len(g.g_off) - 1), np.diff(g.g_off))
    budget = np.bincount(grp[g.l_kind != TRUTH], minlength=len(g.g_off) - 1)
    is_truth = g.l_kind == TRUTH
    truths = pl.DataFrame({"group": grp[is_truth].astype(np.int64), "drawn": g.l_drawn[is_truth].astype(bool)})
    mg, used = [], []
    for tn, sn in [(table_name, name), *also]:
        d = out / tn
        t = pl.read_parquet(d / "table.parquet")
        s = pl.read_parquet(d / "scores" / f"{sn}.parquet")
        assert s.height == t.height and (s["qid"] == t["qid"]).all()
        mg.append(margins(t, s["score"]))
        used.append(str(d / "scores" / f"{sn}.parquet"))
    mg = pl.concat(mg)
    assert mg.select(pl.struct("group", "cand").is_unique().all()).item(), "a candidate scored in two tables"
    lt, stats = round_lists(budget, pool, pl.read_parquet(dest / "groups.parquet"), mg, truths, hard_share)
    out_name = out_name or name
    lt.write_parquet(dest / f"lists_{out_name}.parquet")
    stats |= {"scores": used, "hard_share": hard_share, "banned_candidates": n_pool - pool.height}
    (dest / f"lists_{out_name}.json").write_text(json.dumps(stats, indent=1) + "\n")
    log(json.dumps(stats))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("draw", "store", "reorder", "widen", "table", "lists"))
    ap.add_argument("--out", type=Path, required=True, help="the working directory (draw's output, the tables)")
    ap.add_argument("--groups", type=Path, default=GROUPS)
    ap.add_argument("--store", type=Path, help="store/table/lists: the store directory")
    ap.add_argument("--spectra", type=Path, help="table: the groups directory whose spectra pack is read")
    ap.add_argument("--table", help="lists: the scoring table's name")
    ap.add_argument("--tables", type=Path, nargs="*", default=[], help="reorder: scoring directories to re-row")
    ap.add_argument("--name", help="table: its name; lists: the scores' name")
    ap.add_argument("--near", type=int, default=NEAR)
    ap.add_argument("--uniform", type=int, default=UNIFORM_ROWS)
    ap.add_argument("--edits", type=int, default=EDIT_ROWS, help="draw: generated rows sampled per group")
    ap.add_argument("--members", type=int, default=MEMBERS)
    ap.add_argument("--spectra-per-query", type=int, default=SPECTRA)
    ap.add_argument("--hard-share", type=float, default=HARD_SHARE)
    ap.add_argument("--edges-base", type=Path, help="table: a kinetics count over kgroups' rows on --spectra's pack")
    ap.add_argument("--chosen", type=Path, help="widen: a parquet whose group column is the groups to widen")
    ap.add_argument("--wide", type=int, default=SLICE_ROWS, help="widen: catalogue rows per chosen group")
    ap.add_argument("--src", help="table: only this source's candidates (and their groups' queries)")
    ap.add_argument("--also", nargs="*", default=[], help="lists: TABLE:SCORES pairs whose margins are merged in")
    ap.add_argument("--out-name", help="lists: the lists' name (default the scores')")
    ap.add_argument("--roster", type=Path, help="draw: the roster directory (default casmi.roster.ROSTER)")
    ap.add_argument("--exclude", type=int, help="draw: the roster roles a negative may not hold (default the "
                    "roster sampler's; round 1's strict regime is casmi.roster.HELD_EXCLUDE, 51)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.stage != "draw" and (a.roster or a.exclude is not None):
        ap.error("--roster and --exclude are draw's: a later stage runs under its draw's regime")
    if a.stage == "draw":
        draw(a.out, a.groups, near=a.near, uniform=a.uniform, edits=a.edits, members=a.members,
             spectra=a.spectra_per_query, workers=a.workers, pool=ServedPool(a.exclude, a.roster))
    elif a.stage == "store":
        store(a.out, a.store, a.groups, workers=a.workers)
    elif a.stage == "reorder":
        reorder(a.store, a.tables)
    elif a.stage == "widen":
        widen(a.out, a.store, pl.read_parquet(a.chosen, columns=["group"])["group"].to_numpy(), a.groups, a.wide,
              workers=a.workers)
    elif a.stage == "table":
        print(table(a.out, a.store, a.spectra, a.name, a.members, a.spectra_per_query, a.edges_base, a.src))
    else:
        lists(a.out, a.store, a.table, a.name, a.groups, a.hard_share,
              [tuple(x.split(":", 1)) for x in a.also], a.out_name)


if __name__ == "__main__":
    main()
