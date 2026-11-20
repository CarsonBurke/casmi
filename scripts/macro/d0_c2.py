"""D0: does c2 already separate truth from measured rival on Astra's 160 frozen reference-fidelity panels?

Astra's pilot (`challenge_reference_fidelity/reader/f0_blind_l8`) scored each panel's truth and same-formula measured
rivals against two fixed query scans (low and high CE) with a cosine reader, once with measured references and once
with f0-simulated ones. Here the same contests are scored by c2 (`runs/aligned/c2/best.pt`): each (query scan,
candidate structure) is read as a singleton bag under the panel formula, and a view's score is

* `c2_cond`: log p(spelling | scan, formula) = -sum of c2's per-token conditional NLL;
* `c2_pmi`: that minus log p(spelling | formula), c2's own formula-only prior.

Both are read twice: by the production path (teacher-forced `TokenScorer`, bf16 autocast, TF32, fp16 storage) and
in full fp32 (`*32` arms), because a bf16 log-softmax accumulation error in c2's log p is under investigation and
structure-vs-structure margins need not cancel it.

The two views add, as the cosine reader's do, so `c2_cond` carries c2's structure prior once per view. The scores enter Astra's assay unchanged
(`reader/assay.py`: `table`, `measure`, `summarize`) in the place of the simulated cosine, so its `all_synthetic` arm
is the c2 reader on the identical frozen pairs, beside the measured baseline. Only the sign of a margin enters err
and RR, so the substitution is exact there. The other assay arms, and the truth_shift / rival_shift columns, mix log
probabilities with cosines and are not read.

Exposure (c2's training pack `data/aligned/wpack2`, corpus spec_id = store row): a query scan is exposed if it or any
mirror copy (`Mirrors` groups) is in the training role; a structure is exposed if its key is a training molecule.
This is membership, not observed optimizer use.

    PYTHONPATH=.worktrees/c2-rank/src python .worktrees/macro/scripts/macro/d0_c2.py build    # CPU
    PYTHONPATH=.worktrees/c2-rank/src python .worktrees/macro/scripts/macro/d0_c2.py read     # GPU (mlq)
    PYTHONPATH=.worktrees/c2-rank/src python .worktrees/macro/scripts/macro/d0_c2.py assay    # CPU
    python .worktrees/macro/scripts/macro/d0_c2.py support                                    # CPU, seconds

Run from the repository root (Astra's assay opens repository-relative paths). `casmi.aligned` lives on the c2-rank
branch and arrives through PYTHONPATH, so ruff cannot place it; its import blocks keep first-party order.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path("/home/marvin/Documents/repositories/casmi")
READER = ROOT / "data/tmp/toys_20261119/astra/challenge_reference_fidelity/reader"
FROZEN = READER / "f0_blind_l8"
OUT = ROOT / "data/tmp/macro_20261120/d0"
SIDE = "c2side"
SIDE32 = "c2side32"
LIMIT = 8  # Astra's frozen pilot level: positions <= 8
PACK = ROOT / "data/aligned/wpack2"
ROLE_TRAIN = 1


def contests() -> pl.DataFrame:
    """The frozen pilot's contests: Astra's parent table restricted to the 160 scored panels at its level."""
    panels = pl.read_parquet(FROZEN / "panel_results.parquet", columns=["panel_id"]).unique()
    c = (
        pl.read_parquet(READER / "contests.parquet")
        .filter(pl.col("position") <= LIMIT)
        .join(panels, on="panel_id")
    )
    assert c["panel_id"].n_unique() == panels.height == 160
    return c


def build() -> None:
    from casmi import usage  # noqa: I001  casmi.aligned comes from the c2-rank worktree
    from casmi.aligned.pack import vocab
    from casmi.aligned.score import Candidates, write_candidates
    from casmi.data.library import reference_structures

    out = OUT / SIDE
    out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        c = contests()
        req = (
            pl.concat(
                [
                    c.select(spectrum_row=pl.col(f"row_{v}"), mol_id=pl.col(m), formula="formula")
                    for v in ("lo", "hi")
                    for m in ("mol_id", "other")
                ]
            )
            .unique()
            .sort("spectrum_row", "mol_id")
        )
        lib = reference_structures(["mol_id", "smiles"])
        mols = req.select("mol_id").unique().join(lib, on="mol_id", how="left")
        assert mols["smiles"].null_count() == 0
        written = write_candidates(
            out / "cands",
            mols.select(ik14=pl.col("mol_id").cast(pl.String), smiles="smiles"),
            vocab().tokens,
            0,
            8,
        )
        store = Candidates(out / "cands")
        req = req.with_columns(
            c=pl.Series(store.rows(req["mol_id"].cast(pl.String))),
            bag=pl.col("spectrum_row").rank("dense").cast(pl.Int64) - 1,
        )
        spelled = store.canonical[req["c"].to_numpy()]
        pairs = req.filter(pl.Series(spelled)).sort("bag", "c")
        pairs.write_parquet(out / "pairs.parquet")
        (
            pairs.select("bag", "spectrum_row")
            .unique()
            .sort("bag")
            .select("bag", spectra=pl.concat_list(pl.col("spectrum_row").cast(pl.Int64)))
            .write_parquet(out / "bags.parquet")
        )
    report = {
        "contests": c.height,
        "requests": req.height,
        "pairs": pairs.height,
        "unspelled_dropped": int((~spelled).sum()),
        "bags": int(pairs["bag"].n_unique()),
        "molecules": mols.height,
        **{f"spell_{k}": v for k, v in written.items()},
        "scope": scope.report(),
    }
    (out / "spell.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps(report, indent=1, default=str))


def read() -> None:
    """c2's per-token table for the side, by c2-rank's own reader (`scripts/c2rank/tables.py read`)."""
    sys.path.insert(0, str(ROOT / ".worktrees/c2-rank/scripts/c2rank"))
    import tables

    tables.OUT = OUT
    tables.read(SIDE)
    read_fp32(tables)


def read32() -> None:
    """The fp32 read alone (when the bf16 side is already read)."""
    sys.path.insert(0, str(ROOT / ".worktrees/c2-rank/scripts/c2rank"))
    import tables

    tables.OUT = OUT
    read_fp32(tables)


def read_fp32(tables) -> None:
    """The same read in full fp32 (no autocast, fp32 matmuls, fp32 storage), to bound c2's bf16 read error.

    The production read runs under bf16 autocast with TF32 matmuls and stores fp16 per-token NLLs. D0 compares
    different structures under the same scan, so precision error need not cancel; this side measures it.
    """
    import time  # noqa: I001  casmi.aligned comes from the c2-rank worktree

    import torch

    import casmi.aligned.score as score

    side = OUT / SIDE32
    side.mkdir(exist_ok=True)
    for name in ("cands", "pairs.parquet", "bags.parquet"):
        link = side / name
        if not link.exists():
            link.symlink_to(OUT / SIDE / name)

    class FP32Reader(score.TokenReader):
        def read(self, plan, store, log=None):
            lengths = np.diff(store.off)[plan.spelling] - 1
            off = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
            out = np.full((off[-1], 2), np.nan, np.float32)
            for b, buf, records in plan.batches:
                tic = time.perf_counter()
                step = self.steps[b]
                step(buf)
                got = step.out[: len(records)].float().cpu().numpy()
                at = np.arange(got.shape[1])
                held = at < lengths[records][:, None]
                out[(off[records][:, None] + at)[held]] = got[held]
                self.gpu_s += time.perf_counter() - tic
                self.batches += 1
            return out, off

    cuda = score._cuda

    def cuda_fp32(run):
        got = cuda(run)
        torch.set_float32_matmul_precision("highest")
        return got

    score.amp_dtype = lambda device: torch.float32  # CUDA autocast to fp32 is disabled autocast
    # After the bf16 read in this process the allocator settings are already fixed.
    if torch.cuda.is_initialized():
        score.use_expandable_segments = lambda: None
    score.TokenReader = FP32Reader
    score._cuda = cuda_fp32
    tables.read(SIDE32)


def scores(side_name: str = SIDE) -> pl.DataFrame:
    """Per (query scan, structure): c2_cond and c2_pmi in nats (NaN where unread)."""
    side = OUT / side_name
    pairs = pl.read_parquet(side / "pairs.parquet")
    tok = np.load(side / "tok.npy").astype(np.float64)
    off = np.load(side / "tok_off.npy")
    n = np.diff(off)
    sums = np.add.reduceat(tok, off[:-1], axis=0)
    sums[n == 0] = np.nan
    cond, prior = -sums[:, 0], -sums[:, 1]
    return pairs.select("spectrum_row", "mol_id").with_columns(
        c2_cond=pl.Series(cond), c2_pmi=pl.Series(cond - prior)
    )


def exposure(c: pl.DataFrame) -> pl.DataFrame:
    """Per contest: whether c2's training role holds either query scan (or a mirror copy) and each structure."""
    from casmi.data.mirrors import Mirrors

    spec = pl.read_parquet(PACK / "spectra.parquet", columns=["spec_id", "role"])
    train_rows = spec.filter((pl.col("role") & ROLE_TRAIN) > 0)["spec_id"].to_numpy()
    group = Mirrors.open().group
    train_groups = np.unique(group[train_rows])
    train_rows = np.sort(train_rows)

    def scan_exposed(rows: np.ndarray) -> np.ndarray:
        own = np.isin(rows, train_rows)
        return own | np.isin(group[rows], train_groups)

    mol = pl.read_parquet(PACK / "molecules.parquet", columns=["mol_id", "train"])
    trained = set(mol.filter("train")["mol_id"].to_list())
    q = scan_exposed(c["row_lo"].to_numpy()) | scan_exposed(c["row_hi"].to_numpy())
    return c.select("panel_id", "mol_id", "other").with_columns(
        query_trained=pl.Series(q),
        truth_trained=pl.col("mol_id").is_in(list(trained)),
        rival_trained=pl.col("other").is_in(list(trained)),
    )


def assay() -> None:
    sys.path.insert(0, str(READER))
    import assay as astra  # noqa: E402  Astra's frozen assay, unchanged

    from casmi import usage

    with usage.Scope() as scope:
        s = scores().join(
            scores(SIDE32).rename({"c2_cond": "c2_cond32", "c2_pmi": "c2_pmi32"}),
            on=["spectrum_row", "mol_id"],
            validate="1:1",
        )
        d = s.select(
            (pl.col("c2_cond") - pl.col("c2_cond32")).abs().alias("cond"),
            (pl.col("c2_pmi") - pl.col("c2_pmi32")).abs().alias("pmi"),
        )
        precision = {
            k: {"p50": float(d[k].median()), "p99": float(d[k].quantile(0.99)), "max": float(d[k].max())}
            for k in ("cond", "pmi")
        }
        uses = pl.read_parquet(FROZEN / "scored_template_uses.parquet")
        c = contests()
        ex = exposure(c).unique(["panel_id", "mol_id", "other"])
        report = {
            "unread_pairs": int(s["c2_cond"].is_nan().sum()),
            "bf16_minus_fp32_nats": precision,
            "exposure": {},
        }
        for k in ("query_trained", "truth_trained", "rival_trained"):
            report["exposure"][k] = float(ex[k].mean())
        subsets = {
            "all": pl.lit(True),
            "query_unexposed": ~pl.col("query_trained"),
            "query_and_truth_unexposed": ~pl.col("query_trained") & ~pl.col("truth_trained"),
            "all_unexposed": ~pl.col("query_trained") & ~pl.col("truth_trained") & ~pl.col("rival_trained"),
        }
        for arm in ("c2_cond", "c2_pmi", "c2_cond32", "c2_pmi32"):
            dest = OUT / arm
            dest.mkdir(parents=True, exist_ok=True)
            # The frozen use triples with c2's score of (query scan, candidate) in place of the simulated cosine;
            # c2 ignores the reference, so a triple's value is its (scan, structure) score.
            v = uses.join(
                s.select("spectrum_row", "mol_id", arm).rename(
                    {"spectrum_row": "query_row", "mol_id": "candidate"}
                ),
                on=["query_row", "candidate"],
                how="left",
                validate="m:1",
            )
            v.with_columns(f_cos=pl.col(arm).fill_nan(None).cast(pl.Float32)).drop(arm).write_parquet(
                dest / "scored_template_uses.parquet"
            )
            r, p, ids = astra.table(dest, LIMIT, None)
            tidy, pairs = astra.measure(r, p, ids)
            pairs = pairs.join(ex, on=["panel_id", "mol_id", "other"], how="left", validate="m:1")
            for name, keep in subsets.items():
                sub = dest / name
                sub.mkdir(exist_ok=True)
                astra.summarize(tidy, pairs.filter(keep), sub, "f0")
                if name != "all":
                    # summarize builds these from the panel table, which exposure does not split; only
                    # pair_bands.tsv is a subset result.
                    for unsplit in ("summary.tsv", "by_acquisition.tsv", "panel_results.parquet"):
                        (sub / unsplit).unlink()
                pb = pl.read_csv(sub / "pair_bands.tsv", separator="\t").filter(
                    pl.col("arm").is_in(["measured", "all_synthetic"]), pl.col("energy") == "combined"
                )
                report.setdefault(arm, {})[name] = pb.select(
                    "origin", "comparison", "arm", "band", "frozen_chemical_pairs", "err", "targets"
                ).to_dicts()
        report["scope"] = scope.report()
    (OUT / "assay.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps({k: report[k] for k in ("unread_pairs", "bf16_minus_fp32_nats", "exposure")}, indent=1))


def support() -> None:
    """How many frozen contests a historical W1 stage-2 score exists for.

    W1 stage-2 scores exist only on the release's eval lists (`data/eval_lists/v1`): one bag of withheld scans per
    query, scored against that query's shortlist. A contest is supported when one eval bag holds its query scan and
    lists both its truth and its rival; anything else would mean scoring a new view, which W1 stage-2 cannot do here.
    """
    lists = ROOT / "data/eval_lists/v1"
    c = contests()
    q = pl.read_parquet(lists / "queries.parquet", columns=["qid", "mol_id", "spectra"])
    bags = q.explode("spectra", empty_as_null=False).rename({"spectra": "spectrum_row"}).drop("mol_id")
    views = pl.concat(
        [c.select("panel_id", "mol_id", "other", spectrum_row=pl.col(f"row_{v}")) for v in ("lo", "hi")]
    ).unique()
    held = views.join(bags, on="spectrum_row")
    report = {
        "contest_views": views.height,
        "panel_scans": views["spectrum_row"].n_unique(),
        "views_in_an_eval_bag": held.height,
        "truths": c["mol_id"].n_unique(),
        "truths_that_are_eval_truths": c.join(q, on="mol_id")["mol_id"].n_unique(),
        "supported_contests_at_most": held.select("panel_id", "mol_id", "other").n_unique(),
    }
    (OUT / "support.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    {"build": build, "read": read, "read32": read32, "assay": assay, "support": support}[sys.argv[1]]()
