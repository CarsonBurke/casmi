"""The c2 head tables: per (bag, structure) pair, c2's per-token negative log likelihoods with the bag's spectra and
with the formula alone (`casmi.aligned.score.TokenReader`), over one drawing per metric key.

    PYTHONPATH=src python scripts/c2rank/tables.py spell-eval            # CPU: the eval side's spellings and pairs
    PYTHONPATH=src python scripts/c2rank/tables.py read eval             # GPU (mlq): its per-token table
    PYTHONPATH=src python scripts/c2rank/tables.py tanimoto eval         # CPU: each pair's Morgan Tanimoto to the truth
    PYTHONPATH=src python scripts/c2rank/tables.py spell-scan REQUESTS   # CPU: a single-scan side from a request table
    PYTHONPATH=src python scripts/c2rank/tables.py read s2scan           # GPU (mlq): its per-token table
    PYTHONPATH=src python scripts/c2rank/tables.py spell-t1              # CPU: T1's 2x2 measured-pair side
    PYTHONPATH=src python scripts/c2rank/tables.py read t1               # GPU (mlq): its per-token table

Eval side (`data/eval_lists/v1`): every query's rows of the truth formula and of W1's first formula (where the writes
were emitted: the placement replay's anchors and proposals) that are their metric key's representative drawing
(`is_key_rep`; listed and written), read against the query's own `q_spectra` under the row's formula; the spelling is
the row's `q_smiles`, the drawing behind the release's `q_cond`, so -sum(cond) reproduces `q_cond` (and -sum(prior)
`q_prior` on written rows): the read checks it.

Layout of a side `OUT/<side>/`: `cands/` (a `Candidates` store keyed by drawing id), `pairs.parquet` (one row per pair
in table order: bag, the candidate store row, and the side's own columns), `tok.npy` ((targets, 2) fp16: cond, prior;
NaN where unread) and `tok_off.npy` (pair p's targets are `tok[off[p]:off[p + 1]]`), `read.json` (cost, parity).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path("/home/marvin/Documents/repositories/casmi")
OUT = ROOT / "data/aligned/c2tables/v1"
EVAL = ROOT / "data/eval_lists/v1"
C2 = ROOT / "runs/aligned/c2"


def spell_eval() -> None:
    from casmi import usage
    from casmi.aligned.pack import vocab
    from casmi.aligned.score import write_candidates

    out = OUT / "eval"
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with usage.Scope() as scope:
        q = pl.read_parquet(EVAL / "queries.parquet", columns=["qid", "formula", "w1_formula"])
        rows = (pl.scan_parquet(EVAL / "rows.parquet")
                .filter("is_key_rep", pl.col("q_smiles").is_not_null())
                .join(q.lazy().select("qid", tf="formula", wf="w1_formula"), on="qid")
                .filter((pl.col("formula") == pl.col("tf")) | (pl.col("formula") == pl.col("wf")))
                .select("qid", "drawing_id", "metric_key", "is_true", "source", "formula", "q_smiles", "q_cond", "q_prior",
                        "w1_score", "weight2_score", "issued_smiles", "generated", "listed", "admitted50",
                        truth_formula=pl.col("formula") == pl.col("tf"))
                .sort("qid", "drawing_id").collect())
        rows = rows.with_columns(bag="qid")
        written = write_candidates(out / "cands", rows.select(ik14=pl.col("drawing_id").cast(pl.String), smiles="q_smiles"),
                                   vocab().tokens, 0, 8, spelled=True)
        rows.drop("q_smiles").write_parquet(out / "pairs.parquet")
    report = {"pairs": rows.height, "queries": rows["qid"].n_unique(), **written, "seconds": time.monotonic() - start,
              "scope": scope.report(), "main": usage.process()}
    (out / "spell.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


KGROUPS = ROOT / "data/e2s/kgroups"
KG_GROUPS, BAG = 5000, 9  # list groups in the subset; spectra a bag (c2's `config.spectra`)


def spell_kg() -> None:
    """The kgroups side, `kgroups5k`: the 5,000 list groups of lowest hash. A bag is one list member's spectra from
    one library (known adduct, the first BAG in store order), so a column contrast (one structure over its group's
    same-formula bags) can be drawn within a library; a bag sharing a mirror copy group with another member's bag in
    its group is dropped. A group's candidates are its `cands` records, one per metric key (a truth's record first,
    then by kind and record): each bag is paired with every candidate of its group."""
    from casmi import usage
    from casmi.aligned.pack import vocab
    from casmi.aligned.score import write_candidates
    from casmi.data.mirrors import Mirrors
    from casmi.eval.candidates import metric_keys
    from casmi.spectra import SpectrumStore

    out = OUT / "kgroups5k"
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with usage.Scope() as scope:
        cands = pl.read_parquet(KGROUPS / "cands.parquet")
        groups = cands.select("group").unique().with_columns(h=pl.col("group").hash(1)).sort("h").head(KG_GROUPS)["group"]
        cands = cands.filter(pl.col("group").is_in(groups.implode()))
        smiles = pl.read_parquet(KGROUPS / "smiles.parquet")
        cands = cands.join(smiles, on="row", how="left")
        assert cands["smiles"].null_count() == 0
        keys = metric_keys(cands["smiles"].unique().to_list(), 8)
        cands = cands.join(keys.rename({"key": "mkey"}), on="smiles", how="left")
        members = (pl.read_parquet(KGROUPS / "members.parquet", columns=["mol_id", "group", "formula", "e180", "spectra"])
                   .join(cands.filter(pl.col("kind") == 0).select(mol_id="owner", tkey="mkey").unique("mol_id"), on="mol_id"))
        unkeyed = int(cands["mkey"].null_count())
        cands = (cands.drop_nulls("mkey").sort("group", "kind", "row").unique(["group", "mkey"], keep="first", maintain_order=True)
                 .join(members.select("group", "formula").unique("group"), on="group"))
        st = SpectrumStore()
        meta = st.meta.select("lib", "adduct_id").with_row_index("sid")
        sp = (members.select("mol_id", "group", "tkey", sid=pl.col("spectra")).explode("sid").drop_nulls("sid")
              .join(meta.with_columns(pl.col("sid").cast(pl.Int64)), on="sid").filter(pl.col("adduct_id") >= 0)
              .sort("mol_id", "lib", "sid").with_columns(k=pl.int_range(pl.len()).over("mol_id", "lib")).filter(pl.col("k") < BAG))
        group_of = Mirrors.open().group
        sp = sp.with_columns(copy=pl.Series(group_of[sp["sid"].to_numpy()]))
        clash = (sp.select("group", "mol_id", "copy").unique().group_by("group", "copy").agg(pl.col("mol_id").n_unique().alias("m"))
                 .filter(pl.col("m") > 1))
        bags = sp.group_by("mol_id", "group", "tkey", "lib").agg(pl.col("sid").sort().alias("spectra"), pl.col("copy"))
        bad = bags.explode("copy").join(clash, on=["group", "copy"], how="semi").select("mol_id", "lib").unique()
        bags = (bags.join(bad, on=["mol_id", "lib"], how="anti").drop("copy").sort("group", "mol_id", "lib")
                .with_row_index("bag").with_columns(pl.col("bag").cast(pl.Int64)))
        bags.write_parquet(out / "bags.parquet")
        written = write_candidates(out / "cands", cands.select(ik14=pl.col("row").cast(pl.String), smiles="smiles"),
                                   vocab().tokens, 0, 8)
        from casmi.aligned.score import Candidates

        store = Candidates(out / "cands")
        cands = cands.with_columns(c=pl.Series(store.rows(cands["row"].cast(pl.String))))
        spelled = store.canonical[cands["c"].to_numpy()]
        cands = cands.filter(pl.Series(spelled))
        pairs = (bags.select("bag", "group", "mol_id", "tkey", "lib").join(
            cands.select("group", "c", "row", "kind", "drawn", "formula", metric_key="mkey"), on="group")
            .with_columns(is_true=pl.col("metric_key") == pl.col("tkey")).drop("tkey").sort("bag", "c"))
        pairs.write_parquet(out / "pairs.parquet")
    report = {"groups": len(groups), "candidates": cands.height, "unkeyed_dropped": unkeyed, "unspelled_dropped": int((~spelled).sum()),
              "bags": bags.height, "bags_dropped_copy": bad.height, "members": bags["mol_id"].n_unique(), "pairs": pairs.height,
              "pairs_true": int(pairs["is_true"].sum()), "bags_without_truth": int(bags.height - pairs.filter("is_true")["bag"].n_unique()),
              **{f"spell_{k}": v for k, v in written.items()}, "seconds": time.monotonic() - start, "scope": scope.report(),
              "main": usage.process()}
    (out / "spell.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


REQUESTS = ROOT / "data/tmp/physics_20261119/base_requests/requests.parquet"


def spell_scan(requests: Path) -> None:
    """The single-scan side `s2scan`: physics' S2 base requests (row: a kgroups drawing, `data/e2s/kgroups/smiles`;
    spectrum_row: one corpus spectrum; formula; instance), each read as a bag of that one spectrum. Bags are the
    distinct spectra; candidates are spelled as on the kgroups side (RDKit canonical, stereo-free)."""
    from casmi import usage
    from casmi.aligned.pack import vocab
    from casmi.aligned.score import Candidates, write_candidates

    out = OUT / "s2scan"
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with usage.Scope() as scope:
        req = pl.read_parquet(requests)
        assert not req.select("row", "spectrum_row").is_duplicated().any()
        written = write_candidates(out / "cands", req.select(ik14=pl.col("row").cast(pl.String), smiles="smiles"),
                                   vocab().tokens, 0, 8)
        store = Candidates(out / "cands")
        c = store.rows(req["row"].cast(pl.String))
        req = req.with_columns(c=pl.Series(c), bag=pl.col("spectrum_row").rank("dense").cast(pl.Int64) - 1)
        spelled = store.canonical[c]
        pairs = req.filter(pl.Series(spelled)).select("bag", "c", "row", "spectrum_row", "formula", "instance").sort("bag", "c")
        pairs.write_parquet(out / "pairs.parquet")
        (pairs.select("bag", "spectrum_row").unique().sort("bag")
         .select("bag", spectra=pl.concat_list(pl.col("spectrum_row").cast(pl.Int64))).write_parquet(out / "bags.parquet"))
    report = {"requests": req.height, "pairs": pairs.height, "unspelled_dropped": int((~spelled).sum()),
              "bags": pairs["bag"].n_unique(), **{f"spell_{k}": v for k, v in written.items()},
              "seconds": time.monotonic() - start, "scope": scope.report(), "main": usage.process()}
    (out / "spell.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


T1 = ROOT / "data/tmp/rethink_20261120/t1_pairs.parquet"
BACKGROUND = ROOT / "data/tmp/c2rank_20261119/background"


def spell_t1() -> None:
    """T1's side `t1` (rethink 2026-11-20): per measured same-formula pair (A the eval query's truth, B a measured
    molecule whose bag is one of the query's background bags), its four cells s(S_X, G), X, G in {A, B}: bags bid0 (the
    query's own) and bid (B's), structures A and B as the query's background rows spell them. One row per distinct
    (bag, structure); `qid` is the eval qid (its formula is the pair's), so heads score it out of fold."""
    from casmi import usage
    from casmi.aligned.pack import vocab
    from casmi.aligned.score import Candidates, write_candidates

    out = OUT / "t1"
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with usage.Scope() as scope:
        t = pl.read_parquet(T1, columns=["qid", "bid", "bid0", "A", "B", "tf"])
        rows = pl.read_parquet(BACKGROUND / "rows.parquet", columns=["qid", "ik14", "smiles"]).with_columns(pl.col("qid").cast(pl.Int64))
        cells = pl.concat([t.select("qid", bag=pl.col(b), ik14=pl.col(g), formula="tf") for b in ("bid0", "bid") for g in ("A", "B")]).unique()
        cells = cells.join(rows, on=["qid", "ik14"], how="left")
        assert cells["smiles"].null_count() == 0
        written = write_candidates(out / "cands", cells.select("ik14", "smiles"), vocab().tokens, 0, 8)
        store = Candidates(out / "cands")
        cells = cells.with_columns(c=pl.Series(store.rows(cells["ik14"])), bag=pl.col("bag").cast(pl.Int64))
        spelled = store.canonical[cells["c"].to_numpy()]
        pairs = cells.filter(pl.Series(spelled)).select("bag", "c", "qid", "ik14", "formula").sort("bag", "c")
        assert not pairs.select("bag", "ik14").is_duplicated().any()
        pairs.write_parquet(out / "pairs.parquet")
        bags = pl.read_parquet(BACKGROUND / "bags.parquet", columns=["bid", "spectra"]).select(bag=pl.col("bid").cast(pl.Int64), spectra="spectra")
        bags.join(pairs.select("bag").unique(), on="bag").sort("bag").write_parquet(out / "bags.parquet")
    report = {"t1_pairs": t.height, "pairs": pairs.height, "unspelled_dropped": int((~spelled).sum()), "bags": pairs["bag"].n_unique(),
              **{f"spell_{k}": v for k, v in written.items()}, "seconds": time.monotonic() - start, "scope": scope.report(),
              "main": usage.process()}
    (out / "spell.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


HARDNEG = ROOT / "data/tmp/hardneg_20261120/judge/curriculum/v1"  # Astra's signed mining side (`scripts/hardneg`)


def link_hn() -> None:
    """The side `hn1` over Astra's native mining side (its `cands/` store and its own per-token read `native/read/`,
    linked; its row order: `membership.parquet`'s; run after Astra's final job, which may drop bags):
    pairs keep every native column, read under the native hypothesis formula (`formula` here; the bag's truth formula
    as `truth_formula`); bags carry their ordered spectrum rows."""
    out = OUT / "hn1"
    out.mkdir(parents=True, exist_ok=True)
    pairs = pl.read_parquet(HARDNEG / "native/pairs.parquet")
    member = pl.read_parquet(HARDNEG / "ready/membership.parquet")  # the signed final arms (ready/binding.json)
    assert pairs.select("bag_id", "metric_key").equals(member.select("bag_id", "metric_key")), "membership order"
    pairs = pairs.rename({"formula": "truth_formula"}).with_columns(formula="hypothesis", bag=pl.col("bag").cast(pl.Int64),
                                                                     c=pl.col("c").cast(pl.Int64))
    assert (pairs["bag"].diff().drop_nulls() >= 0).all()
    pairs = pairs.hstack(member.select("base", "mined", "random"))
    pairs.write_parquet(out / "pairs.parquet")
    (pl.read_parquet(HARDNEG / "native/bags.parquet").select(pl.col("bag").cast(pl.Int64), pl.col("spectra").cast(pl.List(pl.Int64)))
     .write_parquet(out / "bags.parquet"))
    # Astra's reader writes the per-token read (native/read/, after its finiteness check): linked, never re-read here
    for name, target in (("cands", HARDNEG / "native/cands"), ("tok.npy", HARDNEG / "native/read/tok.npy"),
                         ("tok_off.npy", HARDNEG / "native/read/tok_off.npy")):
        (out / name).unlink(missing_ok=True)
        (out / name).symlink_to(target)
    off = np.load(out / "tok_off.npy", mmap_mode="r")
    assert len(off) == pairs.height + 1, "the native read and the pair table disagree"
    from casmi.receipt import file_digest

    report = {"pairs": pairs.height, "bags": pairs["bag"].n_unique(), "targets": int(off[-1]),
              **{k: int(pairs[k].sum()) for k in ("base", "mined", "random")},
              "bindings": {str(HARDNEG / f): file_digest(HARDNEG / f) for f in
                           ("native/pairs.parquet", "ready/membership.parquet", "ready/binding.json", "folds.parquet", "native/read/tok.npy",
                            "native/read/tok_off.npy")}}
    (out / "link.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def read(side: str, profile_out: Path | None = None, *, overlap: bool = True) -> None:
    import torch

    from casmi import usage
    from casmi.aligned.pack import Acquired
    from casmi.aligned.score import Candidates, TokenReader, _cuda, plan
    from casmi.denovo.tokens import Vocab
    from casmi.inverse.annotate import formula_counts
    from casmi.spectra import SpectrumStore

    out = OUT / side
    start = time.monotonic()
    pairs = pl.read_parquet(out / "pairs.parquet")
    bags = bags_of(side, pairs)
    with usage.Scope(whole=profile_out is not None) as scope:
        profile = {} if profile_out is not None else None
        setup = time.monotonic()
        model, state, device = _cuda(C2)
        if profile is not None:
            profile["model_s"] = time.monotonic() - setup
        st = SpectrumStore()
        sp = bags["spectra"].to_list()
        flat = np.concatenate([np.asarray(x, np.int64) for x in sp])
        edges = np.cumsum([0, *(len(x) for x in sp)])
        acq = Acquired.of(st, flat, Vocab(tuple(state["vocab"])))
        own = dict(zip(bags["bag"].to_list(), (np.arange(a, b) for a, b in zip(edges[:-1], edges[1:], strict=True)), strict=True))
        store = Candidates(out / "cands")
        c = store.rows(pairs["drawing_id"].cast(pl.String)) if side == "eval" else pairs["c"].to_numpy()
        bag = pairs["bag"].to_numpy()
        assert (np.diff(bag) >= 0).all(), "pairs are grouped by bag"
        bounds = np.flatnonzero(np.r_[True, bag[1:] != bag[:-1], True])
        formula = formula_counts(pairs["formula"].to_list())
        reader = TokenReader(model, device, overlap=overlap)
        tic = time.monotonic()
        with torch.inference_mode():
            p = plan(acq, model.config, store, c, bounds, [own[int(b)] for b in bag[bounds[:-1]]], formula, random=False)
            assert (p.table_row == np.arange(len(c))).all(), "one canonical spelling per pair"
            if profile is not None:
                profile["plan_s"] = time.monotonic() - tic
            tok, off = reader.read(p, store, profile=profile)
        scorer_s = time.monotonic() - tic
        if profile is None:
            np.save(out / "tok.npy", tok)
            np.save(out / "tok_off.npy", off)
        else:
            reference = np.load(out / "tok.npy", mmap_mode="r")
            np.testing.assert_array_equal(off, np.load(out / "tok_off.npy", mmap_mode="r"))
            if reference.shape != tok.shape or reference.dtype != tok.dtype:
                raise ValueError("reference and replay token arrays disagree on shape or dtype")
            profile["reference_shape"] = list(reference.shape)
            profile["identical_targets"] = sum(
                int(np.count_nonzero(np.all(a.view(np.uint16) == b.view(np.uint16), axis=1)))
                for i in range(0, len(tok), 1 << 19)
                for a, b in [(tok[i:i + (1 << 19)], reference[i:i + (1 << 19)])]
            )
        report = {"side": side, "pairs": len(c), "targets": int(off[-1]), "gpu_s": reader.gpu_s, "read_s": time.monotonic() - tic,
                  "batches": reader.batches, "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30}
        if profile is not None:
            from torch._dynamo.utils import counters

            profile["scorer_s"] = scorer_s
            profile["overlap"] = overlap
            profile["inductor"] = dict(counters["inductor"])
            report["profile"] = profile
        sums = np.add.reduceat(tok, off[:-1], axis=0, dtype=np.float64) if len(tok) else np.zeros((0, 2))
        if "q_cond" in pairs.columns:  # parity with the release's cached sums
            for col, k in (("q_cond", 0), ("q_prior", 1)):
                ref = pairs[col].to_numpy().astype(np.float64)
                ok = np.isfinite(ref) & np.isfinite(sums[:, k])
                d = np.abs(-sums[ok, k] - ref[ok])
                report[f"parity_{col}"] = {"n": int(ok.sum()), "p50": float(np.median(d)), "p99": float(np.quantile(d, .99)),
                                           "max": float(d.max()), "unread": int(np.isnan(sums[:, k]).sum())}
    report |= {"seconds": time.monotonic() - start, "scope": scope.report(), "main": usage.process()}
    (profile_out or out / "read.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    if profile is not None and profile["identical_targets"] != len(tok):
        raise ValueError("token replay differed from the published FP16 values")


def bags_of(side: str, pairs: pl.DataFrame) -> pl.DataFrame:
    """A side's bags (bag, spectra: full spectrum-store rows), the `bag` its pairs name."""
    if side == "eval":
        q = pl.read_parquet(EVAL / "queries.parquet", columns=["qid", "q_spectra"])
        return q.select(bag="qid", spectra="q_spectra").join(pairs.select(bag="qid").unique(), on="bag")
    return pl.read_parquet(OUT / side / "bags.parquet", columns=["bag", "spectra"])


def tanimoto(side: str) -> None:
    from casmi import usage
    from casmi.chem import morgan_cache

    out = OUT / side
    start = time.monotonic()
    with usage.Scope() as scope:
        pairs = pl.read_parquet(out / "pairs.parquet", columns=["qid", "issued_smiles"])
        truth = pl.read_parquet(EVAL / "queries.parquet", columns=["qid", "smiles"])
        cache = morgan_cache()
        qid = pairs["qid"].to_numpy()
        truth = truth.filter(pl.col("qid").is_in(pairs["qid"].unique().implode())).sort("qid")
        ft = packed(cache, cache.rows(truth["smiles"], workers=8))
        of = np.searchsorted(truth["qid"].to_numpy(), qid)
        rows = cache.rows(pairs["issued_smiles"], workers=8)
        sim = np.empty(len(rows), np.float32)
        for a in range(0, len(rows), 1 << 18):  # bounded: the bit scatter's index arrays are per chunk
            fp, t = packed(cache, rows[a:a + (1 << 18)]), ft[of[a:a + (1 << 18)]]
            inter = np.bitwise_count(fp & t).sum(1, dtype=np.int32)
            union = np.bitwise_count(fp).sum(1, dtype=np.int32) + np.bitwise_count(t).sum(1, dtype=np.int32) - inter
            sim[a:a + len(fp)] = inter / np.maximum(union, 1)
        pl.DataFrame({"tanimoto": sim}).write_parquet(out / "tanimoto.parquet")
    report = {"pairs": len(sim), "seconds": time.monotonic() - start, "scope": scope.report(), "main": usage.process()}
    print(json.dumps(report, indent=1))


def packed(cache, rows: np.ndarray) -> np.ndarray:
    """Packed Morgan bits (n, MORGAN_BITS / 64) u64 of cache rows, from the cache's CSR on-bit indices."""
    from casmi.chem import MORGAN_BITS

    idx, _, off = cache.arrays()
    start, n = off[rows], off[rows + 1] - off[rows]
    at = np.repeat(start - np.cumsum(np.r_[0, n[:-1]]), n) + np.arange(n.sum())
    bit = np.asarray(idx[at], np.int64)
    out = np.zeros((len(rows), MORGAN_BITS // 64), np.uint64)
    np.bitwise_or.at(out, (np.repeat(np.arange(len(rows)), n), bit >> 6), np.left_shift(np.uint64(1), (bit & 63).astype(np.uint64)))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "spell-eval":
        spell_eval()
    elif cmd == "spell-kg":
        spell_kg()
    elif cmd == "spell-scan":
        spell_scan(Path(sys.argv[2]) if len(sys.argv) > 2 else REQUESTS)
    elif cmd == "spell-t1":
        spell_t1()
    elif cmd == "link-hn":
        link_hn()
    elif cmd == "read":
        read(sys.argv[2])
    elif cmd == "profile-read":
        read(sys.argv[2], Path(sys.argv[3]), overlap="--overlap" in sys.argv[4:])
    elif cmd == "tanimoto":
        tanimoto(sys.argv[2])
    else:
        raise SystemExit(f"unknown command {cmd}")
