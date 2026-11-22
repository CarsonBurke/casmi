"""Training lists from sources other than bench v3 dev, in the lab's feature space.

A list source is (queries, the component checkpoints that scored their candidates, the guard they were scored
under). Its lists enter training beside dev's only when every column the lab reads comes from a component that never
trained on the source's truths. The panel is the first instance: bench's clean replay of a series panel
(`scripts/bench/refit_panel_drive.py`, whole-source-v2 guard) supplies the stage-1 shortlist with its inverse,
library and catalogue columns and the forward and readout scores. omni-kin2 (series guard v2) is scored on the
panel's own spectra (`casmi.omni.evaluate build --shortlist --panel`, then `score`). The neighbour-only analogs are
read against the panel's clean analog hits. is_true comes from the panel's answers. Nothing here knows the panel
by name: a `Source` names its shards, the omni tables and the analog hits, and a cross-fit source (dev queries
scored out of fold by refitted components) is another instance.

    python scripts/ranker/lists.py assemble np-panel     # the candidate table and its query table
    python scripts/ranker/lists.py prep np-panel         # X_full, X_train, X_aug in the base's feature names

Outputs go to LAB/lists/<name>/. Qids continue past dev's, so arrays indexed by qid cover dev and the lists at once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402

from casmi import rank, usage  # noqa: E402

R = lab.R
LISTS = lab.LAB / "lists"
W = lab.DATA / "tmp/bench_20261120/refit/whole-source-v2"
ROLES = lab.DATA / "bench/series-guard/confirmation-v1/members.parquet"


@dataclass(frozen=True)
class Source:
    """A set of training lists. `shards`: bench panel work directories, each with shortlist/ and the `view`
    (with-f: forward and readout scored) under it; `omni`: per shard, the omni build whose scores/<net>_channels
    hold the shard's rows; `hits`: the analog search the anb_* read (qid in the panel input's numbering, mol_id
    in the library's); `panel`: the bench panel input (answers, input/queries); `arm`: its name in the
    confirmation roles; `role`: the role whose queries train; `pool`: the lists' pool label in the lab;
    `released`: the guard keys the source's reference mask released (a table with `key` and `attribution`, the
    rows marked "release"), None when it was scored under the full guard."""
    name: str
    arm: str
    panel: Path
    shards: tuple[Path, ...]
    omni: tuple[Path, ...]
    hits: Path
    view: str = "with-f"
    role: str = "dev"
    pool: str = "np-panel"
    net: str = lab.NET
    released: Path | None = None

    @property
    def out(self) -> Path:
        return LISTS / self.name


def np_panel(starts: tuple[int, ...] = (0,)) -> Source:
    """The np series panel's development bags, scored by the whole-source-v2 clean stack; one shard per
    128-query block of the panel's native numbering (the last block is 1920-2000)."""
    span = [(s, min(s + 128, 2000)) for s in starts]
    return Source(
        name="np-panel" if starts == (0,) else f"np-panel-{len(starts)}",
        arm="np-series", panel=lab.DATA / "bench/np-series/input-v1",
        shards=tuple(W / f"np-series/dev-{a:05d}-{b:05d}" for a, b in span),
        omni=tuple(lab.DATA / f"e2s/omni/np-clean-{a:05d}" for a, _ in span),
        hits=W / "np-series/analog-hits-dev/analogs.parquet")


BLIND = lab.LAB / "panel_lists/blind"


def np_panel_blind(starts: tuple[int, ...] = (0,)) -> Source:
    """`np_panel` replayed label-blind (lead beb0a6b6): the serving reference releases the guard keys held only on
    account of np-series dev truths (their neighbours and scaffold members; the truths stay withheld, the C2
    condition), so every candidate's library, reference and analogue evidence is computed against one mask that
    does not depend on which candidate is true (`panel_lists/blind/reference.py`)."""
    span = [(s, min(s + 128, 2000)) for s in starts]
    return Source(
        name="np-panel-blind" if starts == (0,) else f"np-panel-blind-{len(starts)}",
        arm="np-series", panel=lab.DATA / "bench/np-series/input-v1",
        shards=tuple(BLIND / f"dev-{a:05d}-{b:05d}" for a, b in span),
        omni=tuple(lab.DATA / f"e2s/omni/np-blind-{a:05d}" for a, _ in span),
        hits=BLIND / "analog-hits-dev/analogs.parquet", released=BLIND / "released-keys.parquet")


SOURCES = {"np-panel": np_panel, "np-panel-blind": np_panel_blind}


def digest(path: Path) -> dict:
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def roles(src: Source) -> pl.DataFrame:
    """(qid: the panel input's numbering, key, formula, molecule_id, role) for every panel query."""
    from casmi.omni.evaluate import panel_answers

    a = panel_answers(src.panel).select("qid", "molecule_id", "key", "formula")
    r = pl.read_parquet(ROLES, columns=["arm", "molecule_id", "role"]).filter(pl.col("arm") == src.arm).drop("arm")
    out = a.join(r, on="molecule_id", how="left", validate="1:1")
    assert out["role"].null_count() == 0, "a panel query without a confirmation role"
    return out


def shard_table(src: Source, shard: Path, omni: Path) -> tuple[pl.DataFrame, dict]:
    """One shard's stage-2 table, as bench's rank-stage2 joins it (`incumbent_replay.rank_stage2`), with omni's
    channels; and the checkpoints its columns came from."""
    view = shard / src.view
    chosen = pl.read_parquet(shard / "shortlist/shortlist.parquet")
    stage1 = pl.read_parquet(shard / "shortlist/stage1.parquet", columns=[*rank.KEYS, "score", "shortlist"])
    assert chosen.select(rank.KEYS).equals(stage1.filter("shortlist").select(rank.KEYS))
    forward = pl.read_parquet(view / "stage2/forward.parquet")
    readout = pl.read_parquet(view / "readout/forward-readout.parquet")
    f = forward.join(readout, on=rank.KEYS, how="left", validate="1:1")
    t = (chosen.rename({"score": "stage1"})
         .join(f, on=rank.KEYS, how="left", maintain_order="left", validate="1:1"))
    ch = (pl.read_parquet(omni / "scores" / f"{src.net}_channels.parquet")
          .select(*rank.KEYS, *[pl.col(k).cast(pl.Float64).alias(v) for k, v in R.OMNI_CHANNELS.items()]))
    t = t.join(ch, on=rank.KEYS, how="left", validate="1:1", maintain_order="left")
    missing = t["omni_total"].is_null().mean()
    assert missing < 0.01, f"{omni}: omni leaves {missing:.1%} of {shard.name} unscored"
    record = json.loads((omni / "scores" / f"{src.net}.json").read_text())
    provenance = {"shortlist": digest(shard / "shortlist/complete.json"),
                  "forward_inputs": json.loads((view / "forward-inputs.json").read_text()),
                  "omni": {"network": record["network"], "build": digest(omni / "build.json")}}
    return t, provenance


def anb(t: pl.DataFrame, hits: Path) -> pl.DataFrame:
    """The neighbour-only analog columns (`casmi.analogs.analog_features(withhold_own=True)`, as
    data/tmp/omnifull_20261120/ana_nb.py on dev) of `t`'s rows (sorted by panel qid) against `hits`, after checking
    that the same search without the withholding reproduces the shortlist's served ana_*."""
    from casmi.analogs import FEATURES, analog_features
    from casmi.data.library import reference_structures

    analogs = pl.read_parquet(hits, columns=["qid", "mol_id", "sim"])
    mols = reference_structures(["mol_id", "smiles", "key"]).cast({"mol_id": pl.Int64})
    cands = t.select("qid", "ik14", "smiles")
    full = analog_features(cands, analogs, mols, workers=lab.THREADS)
    for f in FEATURES:
        a, b = full[f].to_numpy().astype(float), t[f].to_numpy().astype(float)
        both = ~np.isnan(a) & ~np.isnan(b)
        agree = np.mean(np.isnan(a) == np.isnan(b))
        gap = float(np.abs(a[both] - b[both]).max()) if both.any() else 0.0
        print(f"reproduce {f}: null agree {agree:.6f}, max |diff| {gap:.2e}", flush=True)
        assert agree > 0.999 and gap < 1e-4, f"the analog hits do not reproduce the shortlist's {f}"
    # withheld by standard ik14, as dev's anb.parquet was (`R.NEIGHBOUR_ANALOGS`), so the two sources' anb_* agree
    own = analog_features(cands.with_columns(key=pl.col("ik14")), analogs, mols, workers=lab.THREADS,
                          withhold_own=True)
    return own.select(pl.col(f).alias(f.replace("ana_", "anb_")) for f in FEATURES)


def assemble(src: Source) -> None:
    """LAB/lists/<name>/cands.parquet (the lab's candidate columns, `R.candidates`'s, for the source's training
    queries; qid offset past dev's, `panel_qid` the source's own) and queries.parquet."""
    from casmi.eval.candidates import metric_keys

    t0 = time.time()
    src.out.mkdir(parents=True, exist_ok=True)
    parts, provenance = [], []
    for shard, omni in zip(src.shards, src.omni, strict=True):
        t, p = shard_table(src, shard, omni)
        parts.append(t)
        provenance.append(p)
    t = pl.concat(parts).sort("qid", maintain_order=True)
    assert t.select(rank.KEYS).is_unique().all()
    t = pl.concat([t, anb(t, src.hits)], how="horizontal")
    # is_true: the row's metric key against the query's answer (`casmi.omni.evaluate.panel_rows`)
    q = roles(src)
    t = (t.drop("is_true")
         .join(metric_keys(t["smiles"].unique().to_list(), lab.THREADS), on="smiles", how="left", validate="m:1",
               maintain_order="left")
         .join(q.select("qid", truth="key"), on="qid", how="left", validate="m:1", maintain_order="left"))
    assert t["truth"].null_count() == 0
    t = t.with_columns(is_true=(pl.col("key") == pl.col("truth")).fill_null(False)).drop("truth")
    served = q.filter(pl.col("qid").is_in(t["qid"].unique().implode()))
    assert (served["role"] == src.role).all(), f"a shard holds queries outside role {src.role}"
    # The lab's column set and dtypes (dev's `R.candidates`), with the source's own qid and metric key beside it.
    dev = pl.read_parquet_schema(R.assemble(src.net)) | pl.read_parquet_schema(R.NEIGHBOUR_ANALOGS)
    want = [c for c in dev if c in lab_columns()]
    absent = [c for c in want if c not in t.columns]
    assert not absent, f"the source lacks lab columns {absent}"
    base = int(pl.read_parquet(lab.LAB / "queries.parquet", columns=["qid"])["qid"].max()) + 1
    order = {int(v): i for i, v in enumerate(np.unique(t["qid"].to_numpy()))}
    t = t.select(*[pl.col(c).cast(dev[c]) for c in want], "smiles", "stage1", panel_qid=pl.col("qid"),
                 key=pl.col("key"))
    t = t.with_columns(qid=(pl.col("panel_qid").replace_strict(order, return_dtype=pl.UInt32) + base))
    t.write_parquet(src.out / "cands.parquet")

    truths = t.filter("is_true").group_by("qid").agg(pl.len().alias("n_true"))
    qs = (t.group_by("qid", "panel_qid").agg(pl.len().alias("rows")).sort("qid")
          .join(served.select(panel_qid="qid", truth_key="key", truth_formula="formula"), on="panel_qid",
                how="left", validate="1:1")
          .join(truths, on="qid", how="left"))
    qs = qs.with_columns(pool=pl.lit(src.pool), cls=pl.lit("C2"), stratum=pl.lit(f"{src.pool}/C2"),
                         has_pos=pl.col("n_true").fill_null(0) > 0, trainable=pl.lit(True)).drop("n_true")
    qs.write_parquet(src.out / "queries.parquet")
    rec = {"source": {k: str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, tuple) else v
                      for k, v in src.__dict__.items()},
           "rows": t.height, "queries": qs.height, "with_truth": int(qs["has_pos"].sum()), "qid_base": base,
           "shards": provenance, "hits": digest(src.hits), "ranker_sha": lab.sha(lab.REPO),
           "wall_s": time.time() - t0}
    (src.out / "assemble.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "shards"}, default=str), flush=True)


UNREAD = ("c2_", "lm_", "ana_self")  # dev candidate columns no lab feature reads (c2, libmatch, the self-match excess)


def lab_columns() -> set[str]:
    """The raw candidate columns the lab's features read: dev's candidate table's, less `UNREAD`."""
    names = json.loads((lab.LAB / "prep.json").read_text())["names"]
    dev = pl.read_parquet_schema(R.assemble(lab.NET)) | pl.read_parquet_schema(R.NEIGHBOUR_ANALOGS)
    assert not any(n.startswith(UNREAD) for n in names), "a lab feature reads a column lists.py leaves out"
    return {c for c in dev if not c.startswith(UNREAD)}


def held(src: Source, t: pl.DataFrame) -> np.ndarray:
    """Per row, whether nothing may train on its structure: dev's rule (`R.held_rows`: the held panels' guard keys
    and the confirmation panel's, by metric key or standard ik14) less the source's own training truths, which
    training on the source's lists exists to read. Only those exact keys are released: a neighbour or scaffold
    member of one of them stays held, as on dev's lists. A released truth is held for nothing else, because the
    confirmation roles were cut by cluster, so no dev-role truth shares a cluster, key or formula with a
    confirmation-role member (checked 2026-11-22 for np-series dev against both series' confirmation roles and the
    Enveda confirmation panel). A source scored under a released mask also releases those keys here: a rival the
    reference did not withhold is not withheld from training either."""
    from casmi.data.held_panels import exclusion

    keys = pl.concat([exclusion(corpus=lab.DATA / "corpus").keys,
                      pl.read_parquet(R.CONFIRMATION, columns=["key"])["key"]]).unique()
    own = roles(src).filter(pl.col("role") == src.role)["key"]
    conf = pl.read_parquet(R.CONFIRMATION, columns=["key"])["key"]
    release = own.filter(~own.is_in(conf.implode()))
    if src.released is not None:
        freed = pl.read_parquet(src.released).filter(pl.col("attribution") == "release")["key"]
        release = pl.concat([release, freed.filter(~freed.is_in(conf.implode()))]).unique()
    release = np.asarray(release.to_numpy(), "S14")
    keys = np.setdiff1d(np.asarray(keys.to_numpy(), "S14"), release)
    by_key = np.isin(np.asarray(t["key"].fill_null("").to_numpy(), "S14"), keys)
    return by_key | np.isin(t["ik14"].to_numpy().astype("S14"), keys)


def dev_links(qs: pl.DataFrame) -> list[list[int]]:
    """Per source query, the dev families in its family over dev and the source together (`lab.families` over the
    union of their truths: the same truth formula or Morgan r2 2048 Tanimoto >= .7, connected components), so a
    link through another source list counts. A fold may train on a source list only if none of these families is in
    the fold, so no dev query is read out of fold beside a training list of its own family."""
    dq = pl.read_parquet(lab.LAB / "queries.parquet", columns=["smiles", "truth_formula", "family"])
    union = pl.concat([dq.select("smiles", formula="truth_formula"), qs.select("smiles", formula="truth_formula")])
    comp = lab.families(union)
    dev_comp, src_comp = comp[:dq.height], comp[dq.height:]
    by_comp: dict[int, set[int]] = {}
    for c, f in zip(dev_comp.tolist(), dq["family"].to_list(), strict=True):
        by_comp.setdefault(c, set()).add(int(f))
    return [sorted(by_comp.get(c, ())) for c in src_comp.tolist()]


def prep(src: Source) -> None:
    """X_full (every row), X_train (the held-filtered lists, features recomputed without the held rows, as dev's
    X_train) and X_aug (the member-truth training queries' cleared copies, `rank.clear_np`) in the base's feature
    names, and the row and query tables beside them (`rows_full`, `rows_train`, and queries with `dev_families`)."""
    t0 = time.time()
    out = src.out
    names = json.loads((lab.LAB / "prep.json").read_text())["names"]
    with usage.Scope(whole=True) as scope:
        t = pl.read_parquet(out / "cands.parquet")
        assert t["qid"].is_sorted()
        h = held(src, t)

        def write(path: Path, table: pl.DataFrame) -> None:
            x = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(table.height, len(names)))
            k = 0
            for _, _, m in rank.feature_blocks(table, names):
                x[k:k + len(m)] = m
                k += len(m)
            assert k == table.height
            x.flush()

        write(out / "X_full.npy", t)
        train = t.filter(~pl.Series(h))
        write(out / "X_train.npy", train)
        member = np.isin(train["qid"].to_numpy(), rank.member_truth_queries(train))
        cleared = [n for n in rank.np_features(train) if n in names]
        xa = np.lib.format.open_memmap(out / "X_aug.npy", mode="w+", dtype=np.float32,
                                       shape=(int(member.sum()), len(names)))
        k = 0
        for rows, block, m in rank.feature_blocks(train, names, member):
            rank.clear_np(block, m, np.ones(len(rows), bool), names, cleared)
            xa[k:k + len(m)] = m
            k += len(m)
        assert k == member.sum()
        xa.flush()
        pl.DataFrame({"qid": t["qid"], "is_true": t["is_true"], "ik14": t["ik14"],
                      "mkey": t["key"].fill_null("").cast(pl.Binary), "formula": t["formula"], "held": h}
                     ).write_parquet(out / "rows_full.parquet")
        pl.DataFrame({"full_row": np.flatnonzero(~h), "aug": member}).write_parquet(out / "rows_train.parquet")
        qs = pl.read_parquet(out / "queries.parquet")
        # the truth's structure from its own row (a list without a listed truth never trains)
        qs = qs.join(t.filter("is_true").unique("qid", keep="first").select("qid", "smiles"), on="qid", how="left",
                     validate="1:1", maintain_order="left")
        members = set(rank.member_truth_queries(train).tolist())
        qs = qs.with_columns(member=pl.col("qid").is_in(list(members)),
                             has_pos=pl.col("qid").is_in(train.filter("is_true")["qid"].unique().implode()),
                             dev_families=pl.Series(dev_links(qs), dtype=pl.List(pl.Int32)))
        qs.write_parquet(out / "queries.parquet")
    trained = t.filter(pl.col("qid").is_in(qs.filter("has_pos")["qid"].implode()))
    rec = {"names": names, "rows_full": t.height, "rows_train": int((~h).sum()), "rows_aug": int(member.sum()),
           "held_rows": int(h.sum()), "held_truths": int((h & t["is_true"].to_numpy()).sum()),
           "queries": qs.height, "with_truth": int(qs["has_pos"].sum()), "members": len(members),
           "linked_to_dev": int((qs["dev_families"].list.len() > 0).sum()),
           "rows_per_list": float(trained.height / max(1, qs["has_pos"].sum())),
           "ranker_sha": lab.sha(lab.REPO), "wall_s": time.time() - t0, "usage": scope.report()}
    (out / "prep.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "names"}, default=str), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("assemble", "prep"))
    p.add_argument("source", choices=sorted(SOURCES))
    p.add_argument("--starts", type=int, nargs="+", default=[0], help="the panel shards' first native qids")
    a = p.parse_args()
    src = SOURCES[a.source](tuple(a.starts))
    {"assemble": assemble, "prep": prep}[a.stage](src)


if __name__ == "__main__":
    main()
