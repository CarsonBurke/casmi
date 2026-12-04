"""Test-time prediction: candidates for the competition test queries, ranked and written as a submission.

The test spectra are first converted by `casmi.data.test_set`. Candidate retrieval is the eval's
(`casmi.eval.candidates.build_candidates`), with the whole training library as reference.

Modes:

* `ranker`: the two-stage pipeline. Stage 1: retrieved candidates plus generated class-3 analogs
  (`casmi.generate.pipeline`), scored by the inverse model, library matches and spectral analogs
  (`casmi.analogs`), and ranked by the saved fold boosters of `casmi.rank`. With a guided stage-1 ranker
  (`--ranker-guided`), spectrum-guided generation (`casmi.generate.guided`) follows: edits of the database
  structures most like each query's best candidates join the pool, and stage 1 runs again over it with the
  new rows scored (`ranker_scores`). Stage 2, when a forward model
  is present (`--forward`): each query's stage-1 top `--top` scored by the forward model
  (`casmi.forward.score`), ranked again by the stage-2 boosters (`casmi.rank --rerank`), and placed
  above the rest. With a per-peak readout (`--readout`, `casmi.forward.readout`), the forward scoring
  also dumps its per-peak densities and the readout's `fwd_readout` joins the stage-2 scores. With a
  combined readout (`--combined`, `casmi.combined`), the shortlist's further per-peak evidence is dumped too
  (`peak_evidence`) and its `comb_readout` joins them. With a critic (`--critic`, `casmi.critic.score`), the
  shortlist is scored by it too and its `omni_score` joins them, with that score on the novel candidates
  alone (`casmi.rank.novel_only`); the boosters read whichever they were trained on.
* `prior`: database popularity only (`casmi.eval.report.prior_score`), a leaderboard calibration probe. Its
  score measures how well studied the hidden test's class-2 structures are, which sets the eval's
  obscurity weight (`casmi.eval.report`).
* `np-prior`: COCONUT/LOTUS members first, each group by popularity, a probe of how many hidden class-1/2
  structures are natural-product database members. Every eval C2 truth is one (the `pub` pool is drawn
  from them), the ranker relies on it (`np_likeness`, `in_coconut`), and the `prior` probe cannot see it.
* `np-last`: the reverse, members last. Its score comes from truths outside both databases; a popular
  one scores about 0.74 in class 1 and 0.08 in class 2, so with the other two probes it separates
  popular from unpopular non-members and places them by class (`NON_NP_SHARE` in `casmi.eval.report`).
* `novel-first`: the ranker's order, with each query's novel candidates (generated, in no database and not
  in the library) above its known ones. Its score is the hidden test's share of novel structures that
  generation reaches times their reciprocal rank among the generated candidates: what a perfect
  known-or-novel decision could add (ABLATIONS.md, "Known or novel"), and the share the LB calibration
  cannot separate from the truths no system finds.
* `inverse`: the primary inverse model's `inv_mean` alone over the same candidates the prior probes rank
  (`inverse_only`). A token probe pairs two runs of it differing only in the domain token the inverse reads
  every spectrum under (`INVERSE_DOMAIN`), so the pair reads that token's worth on the hidden set with no
  ranker fit to one token in between.

`--gate-library T` leaves queries whose best library spectral similarity is >= T (likely class 1)
without an answer, so the probe's score comes from classes 2 and 3 only.

    uv run python -m casmi.submit --mode ranker --out data/submissions/ranker.csv
    uv run python -m casmi.submit --mode prior --gate-library 0.7 --out data/submissions/prior_gated.csv
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl

from casmi.analogs import K_ANALOGS, analog_features, build_index, index_ready, search_analogs
from casmi.eval.candidates import build_candidates, library_structures, query_masses
from casmi.eval.extend import extend
from casmi.eval.library import library_features
from casmi.eval.pool import merge_generated, merge_guided
from casmi.eval.report import prior_score
from casmi.generate.guided import guided, reference_smiles
from casmi.generate.pipeline import generate
from casmi.metric import MAX_RANK
from casmi.queries import read_queries
from casmi.rank import (
    KEYS,
    NOVEL_SCORE,
    above_shortlist,
    aligned,
    known,
    named_scores,
    novel_only,
    predict,
    shortlist,
)
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[2]
FALLBACK = "CCO"  # an answer for queries without candidates; scores nothing
# A token probe's switch, set by the kernel from the overlay header's `inverse_domain`: the domain every query spectrum
# is read under by the inverse models (`inverse_store`).
INVERSE_DOMAIN = "CASMI_INVERSE_DOMAIN"
OMNI_DOMAIN = "CASMI_OMNI_DOMAIN"  # omni reads every query spectrum under this domain (`omni_store`); unset: its own
ISOFORMER_MODE = "CASMI_ISOFORMER_MODE"  # shadow writes the replay; rerank also applies the replay's order
C3_CAPTURE = "CASMI_C3_CAPTURE"
C3_BEAM_SHADOW = "casmi.c3.served-only-shadow.v1"
# The run's ledger, a JSON-lines file the kernel names (unset: none kept). Each line is an event:
# - `reached`: a ranking level whose submission this process wrote (`interim`);
# - `fell_back`: a stage that raised, replaced by the level before it (`fell_back`).
# The kernel reads it to keep the best submission written and, on a probe that asks for it, to mark the score with
# the stage that raised (kaggle/writer/casmi_w1_writer.py).
LEDGER = "CASMI_LEDGER"
# Fault injection for the kernel's local check of its fallbacks (scripts/kaggle/stress_e2e.sh): a comma-separated list
# of stages (prior, stage1, guided, stage2, writer) that raise as they start, or with a `kill-` prefix die as an OOM
# kill would (SIGKILL). Unset on Kaggle.
FAULT = "CASMI_FAULT"


def inverse_store(qstore: SpectrumStore) -> SpectrumStore:
    """The query store the inverse models read: `qstore`, or under `INVERSE_DOMAIN` a view of it whose every spectrum
    carries that domain's token. Only the inverse reads the view (its stage-1 scores and the cross head's attributions);
    omni, library matching and the analog search keep each spectrum's own domain."""
    if not (domain := os.environ.get(INVERSE_DOMAIN)):
        return qstore
    from casmi.data.domains import DOMAIN_INDEX

    if domain not in DOMAIN_INDEX:
        raise ValueError(f"{INVERSE_DOMAIN}={domain!r} names no domain of {sorted(DOMAIN_INDEX)}")
    view = copy.copy(qstore)
    view.domain_id = np.full_like(qstore.domain_id, DOMAIN_INDEX[domain])
    print(f"inverse: every query spectrum read under the {domain} token ({INVERSE_DOMAIN})", flush=True)
    return view


def omni_store(qstore: SpectrumStore, work: Path) -> Path:
    """The spectrum store omni's serve call reads: `qstore`'s, or under `OMNI_DOMAIN` a copy at `work`/spectra whose
    every spectrum carries that domain (`domain`, `domain_id` in its meta; the peaks, adducts and the rest linked
    from `qstore`'s), as omni-scale's forced-domain read relabelled them (23080: W1's domain ids rewritten, nothing
    else). Inverse has its own switch (`INVERSE_DOMAIN`); library matching and the analog search keep each spectrum's
    own domain."""
    if not (domain := os.environ.get(OMNI_DOMAIN)):
        return qstore.path
    from casmi.data.domains import DOMAIN_INDEX

    if domain not in DOMAIN_INDEX:
        raise ValueError(f"{OMNI_DOMAIN}={domain!r} names no domain of {sorted(DOMAIN_INDEX)}")
    src, out = Path(qstore.path), work / "spectra"
    out.mkdir(parents=True)
    for f in src.iterdir():
        if f.name != "meta.parquet":
            (out / f.name).symlink_to(f.resolve())
    meta = pl.read_parquet(src / "meta.parquet")
    meta.with_columns(pl.lit(domain, meta.schema["domain"]).alias("domain"),
                      pl.lit(DOMAIN_INDEX[domain], meta.schema["domain_id"]).alias("domain_id")).write_parquet(
        out / "meta.parquet")
    print(f"omni: every query spectrum read under the {domain} domain ({OMNI_DOMAIN})", flush=True)
    return out


def inverse_only(cands: pl.DataFrame, queries: pl.DataFrame, qstore: SpectrumStore, ckpt: Path, unseen_lib: str,
                 workers: int) -> pl.DataFrame:
    """`cands` scored by the primary inverse model's `inv_mean` alone (`score`), read through `inverse_store`: a token
    probe's ranking, with no prior, membership, generation or ranker, so a pair of runs differing only in
    `INVERSE_DOMAIN` reads what the domain token is worth on the hidden set. A row the model leaves unscored ranks
    last."""
    import torch

    from casmi.inverse.score import load_inverse, score_candidates

    device = torch.device("cuda")
    model, cfg = load_inverse(ckpt, device, unseen_lib)
    scored = score_candidates(model, cfg, cands.select("qid", "ik14", "smiles", "formula"), queries, inverse_store(qstore),
                              device, workers=workers)
    if not scored.select("qid", "ik14").equals(cands.select("qid", "ik14")):
        raise ValueError("the inverse scores are not the candidates' rows, in order")
    print(f"inverse only: {cands.height} candidates of {cands['qid'].n_unique()} queries by inv_mean "
          f"({scored['inv_mean'].is_nan().sum()} unscored)", flush=True)
    return cands.with_columns(score=scored["inv_mean"].cast(pl.Float64).fill_nan(None))


def best_library_similarity(cands: pl.DataFrame, queries: pl.DataFrame, qstore: SpectrumStore,
                            lstore: SpectrumStore) -> pl.DataFrame:
    """(qid, lib_best): best entropy similarity of any query spectrum to a library spectrum of any
    candidate structure (all within the mass window); 0 without library candidates."""
    lib = library_features(cands.filter(pl.col("in_library")), queries, qstore, lstore, np.ones(len(lstore), bool))
    best = lib.group_by("qid").agg(pl.col("lib_sim_max").max().alias("lib_best"))
    return queries.select("qid").join(best, on="qid", how="left").with_columns(pl.col("lib_best").fill_null(0.0))


def unseen_lib_default() -> str:
    """The library the test spectra are conditioned as: `data/models/unseen_lib` when the staged models carry
    one (a model trained with the test's own library, `enveda-np-examples`, is conditioned as it), else "unknown"."""
    path = ROOT / "data/models/unseen_lib"
    return path.read_text().strip() if path.exists() else "unknown"


def inverse_models(specs: list[str] | None) -> dict[str | None, Path]:
    """Inverse checkpoints by ensemble name (`casmi.rank.named_scores`) from `name=path` or `path` (unnamed)
    specs; by default `data/models/inverse.pt` (unnamed) and every `data/models/inverse_<name>.pt`."""
    if specs is None:
        models = ROOT / "data/models"
        return {None: models / "inverse.pt"} | {p.stem.removeprefix("inverse_"): p for p in sorted(models.glob("inverse_*.pt"))}
    named = [s.rpartition("=") for s in specs]
    return {name or None: Path(path) for name, _, path in named}


def stopwatch() -> Callable[[str], None]:
    """A printer of finished stages, each with the seconds since the stopwatch started."""
    t0 = time.time()

    def done(stage: str) -> None:
        print(f"[{time.time() - t0:7.0f}s] {stage}", flush=True)

    return done


INVERSE_DEVICES = "CASMI_INVERSE_DEVICES"  # parts the pool's inverse scores split into, one per GPU; default the GPUs
SPLIT_ROWS = 1 << 16  # fewer candidates are not split: a few blocks, and the second GPU's compile would cost more
PART_TIMEOUT_S = 3600  # parts not all done by then are killed and the pool scored unsplit (v7: 1,169 s unsplit)
PART_PARENT = "CASMI_PART_PARENT"  # a part's parent pid: the part dies with it (`score_part`)
# A part's process (`score_part`), run as `python -c PART ARGS...` with the parent's environment and path.
PART = "from casmi.submit import score_part; score_part()"


def query_parts(cands: pl.DataFrame, queries: pl.DataFrame, n: int) -> list[pl.DataFrame]:
    """`cands` (sorted by qid) in at most `n` runs of whole queries of about equal cost, in order: a candidate costs
    its molecule's tower call and one cross-head call per spectrum of its query."""
    spectra = queries.select("qid", pl.col("spectra").list.len().alias("spectra"))
    per = (cands.group_by("qid", maintain_order=True).len()
           .join(spectra, on="qid", how="left", maintain_order="left").fill_null(0))
    rows = per["len"].to_numpy()
    cost = np.cumsum(rows * (1 + per["spectra"].to_numpy()))
    last = np.minimum(np.searchsorted(cost, np.arange(1, n) * cost[-1] / n, side="left"), per.height - 1)
    edges = np.unique(np.r_[0, np.cumsum(rows)[last], cands.height])
    return [cands.slice(a, b - a) for a, b in zip(edges[:-1], edges[1:], strict=True)]


def visible_gpus() -> list[str]:
    """The GPUs this process may use, as `CUDA_VISIBLE_DEVICES` names them, counted by NVML: counting through the
    CUDA runtime would start this process's own use of the devices before the parts have them. The names are read
    as CUDA reads them, up to the first entry that names no device or repeats one, and NVML's count caps them. None
    when NVML counts none (e.g. an empty or "-1" `CUDA_VISIBLE_DEVICES`). When NVML cannot count, only the first
    is kept, so the pool is not split on a guess."""
    import torch

    n = torch.cuda.device_count() if torch.cuda.is_initialized() else torch.cuda._device_count_nvml()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        names = [str(i) for i in range(max(n, 1))]
    else:
        names = []
        for v in (v.strip() for v in visible.split(",")):
            if not (v.isdigit() or v.startswith(("GPU-", "MIG-"))) or v in names:
                break
            names.append(v)
    return names[:n] if n >= 0 else names[:1]


def score_part() -> None:
    """One part of `scored_on_devices` in its own process, which sees one GPU (`CUDA_VISIBLE_DEVICES`). Arguments:
    the checkpoint, the unseen-library mode, the part's candidates and the queries (parquet), the query store, the
    part's workers and its output (parquet). It is killed when its parent dies (PR_SET_PDEATHSIG), so an orphan
    never keeps a GPU from what runs next."""
    import ctypes
    import signal

    # PR_SET_PDEATHSIG: SIGKILL when the thread that started this process ends (`scored_on_devices` runs on submit's
    # main thread, so in effect when the parent ends); not inherited by this part's own workers, whose session the
    # parent kills whole instead
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL):
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_PDEATHSIG) failed")
    if str(os.getppid()) != os.environ.get(PART_PARENT):  # the parent died before the line above
        raise SystemExit("the parent of this inverse part is gone")
    import torch

    from casmi.inverse.score import load_inverse, score_candidates

    ckpt, unseen_lib, cands, queries, qstore, workers, out = sys.argv[1:]
    device = torch.device("cuda", 0)
    model, cfg = load_inverse(Path(ckpt), device, unseen_lib)
    scores = score_candidates(model, cfg, pl.read_parquet(cands), pl.read_parquet(queries),
                              inverse_store(SpectrumStore(Path(qstore))), device, workers=int(workers))
    scores.write_parquet(f"{out}.partial")
    os.replace(f"{out}.partial", out)


def scored_on_devices(ckpt: Path, unseen_lib: str, cands: pl.DataFrame, queries: pl.DataFrame, qstore: SpectrumStore,
                      work: Path, workers: int,
                      while_running: Callable[[], None] | None = None) -> pl.DataFrame:
    """`score_candidates` of `cands` (qid, ik14, smiles, formula; sorted by qid), split (`query_parts`) across the
    GPUs (`INVERSE_DEVICES` parts, round robin over them), each part a process of its own (`score_part`) on one GPU
    with its own model and a share of `workers` (and of Inductor's compile workers); rows in `cands`' order. A
    candidate's scores are its own (its molecule against its query's spectra), up to the float rounding of the
    batch its part packs it in. Nothing compiled or on a device is shared between the parts or with this process,
    which starts no GPU work until they have ended (an earlier stage's cached blocks are released first). A part
    that fails, however (out of memory, a sticky CUDA error, not all done at `PART_TIMEOUT_S`), stops the others,
    and so does anything this process meets while splitting. Each part runs in a session of its own, which is
    killed whole, its workers included. The pool is then scored again unsplit here, on the first GPU that no
    part outlived its kill on (on Kaggle a T4 alone scores it in v7's time). The molecule caches are filled first,
    here and on every CPU, so the parts only read them. A pool under `SPLIT_ROWS`, fewer than two parts, or no GPU
    to split over is scored here, as v7 did.

    When `while_running` is provided and the split path launches multi-GPU subprocesses, `while_running()` executes
    on the main thread while the GPU parts are running (overlapping independent CPU stages such as library/analog
    features at 0.0 ULP parity). Any exception raised by `while_running()` terminates the child parts cleanly and
    propagates rather than falling back to unsplit GPU scoring.

    The parts die with the thread that starts them (PR_SET_PDEATHSIG follows the parent thread), so this runs on
    a thread that outlives them: submit's main thread."""
    import signal
    import tempfile

    import torch

    from casmi.inverse.data import fp_cache
    from casmi.inverse.score import load_inverse, score_candidates
    from casmi.molgraph import graph_cache

    def unsplit(index: int = 0) -> pl.DataFrame:
        device = torch.device("cuda", index)
        model, cfg = load_inverse(ckpt, device, unseen_lib)
        try:
            return score_candidates(model, cfg, cands, queries, inverse_store(qstore), device, workers=workers)
        finally:
            del model
            torch.cuda.empty_cache()

    gpus: list[str] = []
    failed: list[str] = []
    survivors: set[str] = set()  # GPUs a part still runs on after its kill and the wait for it
    cb_error: list[BaseException] = []

    def split() -> pl.DataFrame | None:
        """The pool scored in parts, or None when it is not split or a part failed (then `failed` says why)."""
        gpus.extend(visible_gpus())
        n = int(os.environ.get(INVERSE_DEVICES) or len(gpus))
        if n < 2 or not gpus or cands.height < SPLIT_ROWS:
            return None
        parts = query_parts(cands, queries, n)
        if len(parts) < 2:
            return None
        try:
            from casmi.stage1_fast import prepopulate_stage1_caches

            prepopulate_stage1_caches(cands["smiles"], workers=workers)
        except Exception:  # noqa: BLE001 - safe fallback to separate cache fills
            fp_cache().rows(cands["smiles"])
            graph_cache().rows(cands["smiles"])
        devices = [gpus[k % len(gpus)] for k in range(len(parts))]
        print(f"inverse scores: parts of {[p.height for p in parts]} candidates on GPUs {devices}", flush=True)
        if torch.cuda.is_initialized():  # an earlier stage's (the GPU forest's): its cached blocks go to the parts
            torch.cuda.empty_cache()
        share = "1" if (while_running is not None and workers <= 4) else str(max(1, workers // len(parts)))
        work.mkdir(parents=True, exist_ok=True)
        processes: list[subprocess.Popen] = []
        with tempfile.TemporaryDirectory(prefix=".inverse-parts-", dir=work, ignore_cleanup_errors=True) as scratch:
            scratch = Path(scratch)
            try:
                queries.write_parquet(scratch / "queries.parquet")
                for k, (part, gpu) in enumerate(zip(parts, devices, strict=True)):
                    part.write_parquet(scratch / f"{k}.parquet")
                    processes.append(subprocess.Popen(
                        [sys.executable, "-c", PART, str(ckpt), unseen_lib, str(scratch / f"{k}.parquet"),
                         str(scratch / "queries.parquet"), str(qstore.path), share, str(scratch / f"{k}.out.parquet")],
                        env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "TORCHINDUCTOR_COMPILE_THREADS": share,
                             PART_PARENT: str(os.getpid())}, start_new_session=True))
                if while_running is not None:
                    try:
                        while_running()
                    except BaseException as exc:  # noqa: BLE001
                        cb_error.append(exc)
                        raise
                deadline = time.monotonic() + PART_TIMEOUT_S
                while None in (codes := [p.poll() for p in processes]):  # every part polled, each round
                    if any(codes):
                        break
                    if time.monotonic() > deadline:
                        failed.append(f"parts not all done in {PART_TIMEOUT_S} s")
                        break
                    time.sleep(1)
                failed.extend(f"part {k} exited {p.returncode}" for k, p in enumerate(processes) if p.returncode)
                if not failed:
                    return pl.concat([pl.read_parquet(scratch / f"{k}.out.parquet") for k in range(len(parts))])
            finally:
                for p in processes:  # each part's session: the part and every worker it started
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(p.pid, signal.SIGKILL)
                for p, gpu in zip(processes, devices, strict=False):
                    try:
                        p.wait(timeout=60)
                    except subprocess.TimeoutExpired:  # stuck in the driver: left behind, and its GPU avoided
                        survivors.add(gpu)
                        failed.append(f"a part on GPU {gpu} outlived its kill")
        return None

    try:
        if (scores := split()) is not None:
            return scores
    except Exception as error:  # noqa: BLE001 - the split only saves time; the pool is scored unsplit
        if cb_error:
            raise cb_error[0] from None
        failed.append(f"{type(error).__name__}: {error}")
    if cb_error:
        raise cb_error[0]
    if not failed:
        return unsplit()
    free = [k for k, gpu in enumerate(gpus) if gpu not in survivors]
    index = free[0] if free else 0
    print(f"inverse scores: the split failed ({'; '.join(failed)}); scoring unsplit on GPU {index}", flush=True)
    return unsplit(index)



def _wide_live_donors(iso: dict) -> bool:
    width = iso.get("live_donor_width", 4)
    return bool(iso.get("requires_library") and type(width) is int and 4 < width <= 25)


def _live_donor_search(release: Path) -> bool:
    try:
        iso = json.loads((release / "omni.json").read_text()).get("isoformer", {})
    except (OSError, ValueError, AttributeError):
        return False  # Stage 2 owns the release error and its fallback.
    return isinstance(iso, dict) and _wide_live_donors(iso)


def _write_hybrid_receipt(work: Path, query: Path, reference: Path, hits: str = "analogs.parquet") -> None:
    # The release uses the frozen runtime here and a separate modern IsoFormer source tree.
    files = ("mz.npy", "intensity.npy", "peak_off.npy", "ce.npy", "meta.parquet", "adducts.txt")

    def generation(root):
        records = {}
        for name in files:
            st = (root / name).stat()
            records[name] = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]
        return records

    record = {"format": "casmi.isoformer.live-frozen-corpus.v1",
              "query": generation(query), "reference": generation(reference)}
    for role, name in (("hits", hits), ("queries", "analog-queries.parquet")):
        with (work / name).open("rb") as stream:
            record[role] = {"sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                            "bytes": os.fstat(stream.fileno()).st_size}
    marker = work / "analog-input.json"
    partial = marker.with_suffix(".partial")
    partial.write_text(json.dumps(record) + "\n")
    partial.replace(marker)


def stage1_evidence(pool: pl.DataFrame, queries: pl.DataFrame, qstore: SpectrumStore, inverse: dict[str | None, Path],
                    unseen_lib: str, work: Path, workers: int, done: Callable[[str], None],
                    analogs: pl.DataFrame | None = None, *, wide_live_donors: bool = False,
                    ) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(evidence, analogs): `pool`'s candidates (qid, ik14, in its order, which is by qid) with every stage-1
    evidence column (the inverse models' scores, library matches, analog features), and the analog search
    those read. A search `analogs` of the same queries is reused: its features of a candidate depend on that
    candidate alone (as `casmi.analogs --reuse-analogs` extends a pool's). Without one, it runs and is written
    to `work`, with each analog's best spectrum, for stage 2's per-peak evidence.

    When multi-GPU inverse scoring launches subprocesses (`scored_on_devices`), the independent CPU evidence
    stages (`library_features`, `search_analogs`, `analog_features`) overlap on the main thread while both GPUs
    run `inverse.pt` (0.0 ULP exact parity; saves ~6-7 min on 2xT4 Kaggle)."""
    inv_tables: list[pl.DataFrame] = []
    cpu_tables: list[pl.DataFrame] = []
    analogs_box: list[pl.DataFrame | None] = [analogs]
    cpu_done = False

    def _run_cpu_evidence(cpu_workers: int) -> None:
        nonlocal cpu_done
        if cpu_done:
            return
        try:
            from casmi.cache import wait_ready_marker
        except ImportError:
            wait_ready_marker = None
        if wait_ready_marker is not None and not wait_ready_marker("CASMI_CORPUS_WAIT", "stage1 corpus/analog assets"):
            raise RuntimeError("stage1 corpus/analog background staging failed or timed out")
        corpus = SpectrumStore()
        everything = np.ones(len(corpus), bool)
        cpu_tables.append(library_features(pool.filter(pl.col("in_library")).select("qid", "ik14", "lib_mol_id"),
                                           queries, qstore, corpus, everything))
        done("library features")
        cur_analogs = analogs_box[0]
        if cur_analogs is None:
            index = work / "analog_index"
            if not index_ready(index, everything):
                build_index(corpus, everything, index, cpu_workers)
            searched = queries.select("qid", "spectra")
            work.mkdir(parents=True, exist_ok=True)
            hits = "analogs.parquet"
            if wide_live_donors:
                from casmi.spectral_tail import search_analog_depths

                # Retrieve enough physical rows to refill the tail after alias/copy screening.
                cur_analogs, wide = search_analog_depths(searched, qstore, index, (K_ANALOGS, 64), cpu_workers, rows=True)
                hits = "iso-analogs.parquet"
                wide.write_parquet(work / hits)
            else:
                cur_analogs = search_analogs(searched, qstore, index, cpu_workers, rows=True)
            cur_analogs.write_parquet(work / "analogs.parquet")
            searched.write_parquet(work / "analog-queries.parquet")
            _write_hybrid_receipt(work, qstore.path, corpus.path, hits)
            analogs_box[0] = cur_analogs
        # ana_* as the frozen stage 1 reads them, and anb_* (each candidate's own structure withheld) for S2o-nbL's
        # stage 2, in one pass: they differ only on candidates that are one of their query's analogs.
        mol_smiles = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "smiles", "key"])
        cpu_tables.append(analog_features(pool.select("qid", "ik14", "smiles"), cur_analogs,
                                          mol_smiles.cast({"mol_id": pl.Int64}), cpu_workers, withhold_own=True))
        done("analog features")
        cpu_done = True

    overlap_workers = max(1, workers - 1)
    for idx, (name, ckpt) in enumerate(inverse.items()):
        cb = (lambda: _run_cpu_evidence(overlap_workers)) if idx == 0 else None
        inv_tables.append(named_scores(scored_on_devices(ckpt, unseen_lib, pool.select("qid", "ik14", "smiles", "formula"),
                                                         queries, qstore, work, workers, while_running=cb), name))
        done(f"inverse scores ({name or 'primary'}: {ckpt.name}), {pool.height} candidates")

    if not cpu_done:
        _run_cpu_evidence(workers)

    evidence = pool.select(KEYS)
    for scores in [*inv_tables, *cpu_tables]:
        evidence = evidence.join(scores, on=KEYS, how="left", maintain_order="left")
    assert analogs_box[0] is not None
    return evidence, analogs_box[0]


def ranker_scores(queries: pl.DataFrame, qstore: SpectrumStore, masses: pl.DataFrame, cands: pl.DataFrame,
                  inverse: dict[str | None, Path], unseen_lib: str, ranker: Path, work: Path, workers: int, ppm: float,
                  guided_ranker: Path | None = None, guided_k: int = 20, guided_refs: int = 5,
                  checkpoint: Callable[[pl.DataFrame, str], None] | None = None, *,
                  wide_live_donors: bool = False) -> pl.DataFrame:
    """The candidate pool (sorted by qid, ik14) with every stage-1 evidence column and the ranker's `score`.

    With `guided_ranker`, stage 1 runs twice, as the eval's guided chain does (`casmi.generate.guided`;
    ABLATIONS.md, "Spectrum-guided C3 generation through stage 2"): `ranker`'s scores pick each query's top
    `guided_refs` candidates, the `guided_k` database structures per (query, guided edit) most similar to
    them are seeded, and their products join the pool (`casmi.eval.pool.merge_guided`). Only the new rows
    are scored, the old ones keeping their evidence as `casmi.eval.extend` keeps theirs, and
    `guided_ranker`, fit on the guided eval pool, ranks the grown pool. `masses`: (qid, query_mass).

    With `checkpoint`, it is called with each ranking as it is made (`checkpoint(ranked, level)`: "stage1", then
    "guided"), and a guided stage that raises leaves stage 1's ranking as the result (`fell_back`)."""
    done = stopwatch()
    gen = generate(masses, ppm, workers)
    pool = merge_generated(cands.with_columns(is_true=pl.lit(False)), gen, None, workers)
    done(f"pool: {pool.height} rows ({pool['generated'].sum()} generated)")
    evidence, analogs = stage1_evidence(pool, queries, qstore, inverse, unseen_lib, work, workers, done,
                                       wide_live_donors=wide_live_donors)
    ranked = aligned(pool, evidence)
    ranked = ranked.with_columns(pl.Series("score", predict(ranker, ranked)))
    done("ranked")
    if checkpoint is not None:
        checkpoint(ranked, "stage1")
    if guided_ranker is None:
        return ranked
    try:
        grown = guided_scores(queries, qstore, pool, ranked, evidence, analogs, inverse, unseen_lib, guided_ranker,
                              work, workers, ppm, guided_k, guided_refs, done)
    except Exception as error:
        if checkpoint is None:
            raise
        fell_back("guided", error)
        return ranked
    if checkpoint is not None:
        checkpoint(grown, "guided")
    return grown


def guided_scores(queries: pl.DataFrame, qstore: SpectrumStore, pool: pl.DataFrame, ranked: pl.DataFrame,
                  evidence: pl.DataFrame, analogs, inverse: dict[str | None, Path], unseen_lib: str,
                  guided_ranker: Path, work: Path, workers: int, ppm: float, guided_k: int, guided_refs: int,
                  done: Callable[[str], None]) -> pl.DataFrame:
    """`ranker_scores`' guided stage: the pool grown by spectrum-guided generation from stage 1's `ranked`, its new
    rows' evidence added, ranked by `guided_ranker`."""
    injected("guided")
    refs = reference_smiles(ranked.lazy(), ranked.lazy(), guided_refs, "score")
    pool_masses = pool.group_by("qid").agg(pl.col("query_mass").first()).sort("qid")
    grown = merge_guided(pool, guided(pool_masses, refs, guided_k, ppm, workers), None, workers)
    new = grown.join(pool.select(KEYS), on=KEYS, how="anti").sort(KEYS)
    done(f"guided pool: {grown.height} rows ({grown['guided'].sum()} guided, {new.height} new)")
    if new.height:
        new_evidence, _ = stage1_evidence(new, queries, qstore, inverse, unseen_lib, work, workers, done, analogs)
        evidence = extend(grown.select(KEYS), [evidence, new_evidence])
    ranked = aligned(grown, evidence)
    ranked = ranked.with_columns(pl.Series("score", predict(guided_ranker, ranked)))
    done(f"ranked the guided pool ({guided_ranker.name})")
    return ranked


def peak_evidence(need: set[str], sub: pl.DataFrame, queries: pl.DataFrame, qstore: SpectrumStore, peaks: Path, work: Path,
                  workers: int, inverse: Path | None, unseen_lib: str) -> dict[str, Path]:
    """The per-peak sources `need` (`casmi.combined.SOURCE`) of the shortlist `sub` (sorted by qid; qid, ik14,
    smiles, formula), by source: the forward dump `peaks` itself (its peaks' explanations), and under
    `work` the fragment and formula evidence, the cross head's attributions (a second pass of the primary
    inverse model `inverse`, over the shortlist only) and the analog evidence (`casmi.peaks`)."""
    import torch
    from casmi.peaks import (
        analog_evidence,
        dump_max_peaks,
        formula_evidence,
        fragment_evidence,
        peak_layout,
        write_layout,
    )

    sources = {"expl": peaks}
    max_peaks = dump_max_peaks(peaks)
    used = set(sub["qid"].unique().to_list())
    layout = peak_layout(qstore, {q: s for q, s in queries.select("qid", "spectra").iter_rows() if q in used}, max_peaks)
    if "evidence" in need:
        sources["evidence"] = out = work / "peaks_evidence"
        code, stat = fragment_evidence(sub, layout, qstore, workers)
        ann, ann_off = formula_evidence(sub, layout, qstore)
        write_layout(out, sub, layout, ann_off=ann_off)
        for name, x in (("frag", code), ("fstat", stat), ("ann", ann)):
            np.save(out / f"{name}.npy", x)
    if "cross" in need:
        from casmi.inverse.score import load_inverse, score_candidates

        assert inverse is not None, "the cross head's attributions are the primary inverse model's"
        sources["cross"] = work / "peaks_cross"
        device = torch.device("cuda")
        model, cfg = load_inverse(inverse, device, unseen_lib)
        score_candidates(model, cfg, sub.select("qid", "ik14", "smiles", "formula"), queries, inverse_store(qstore), device,
                         workers=workers, peaks=sources["cross"], layout_peaks=max_peaks)
        del model
        torch.cuda.empty_cache()
    if "analogs" in need:
        sources["analogs"] = out = work / "peaks_analogs"
        mol_smiles = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "smiles"])
        amatch, aweight, atan = analog_evidence(sub, pl.read_parquet(work / "analogs.parquet"), mol_smiles.cast({"mol_id": pl.Int64}),
                                                layout, qstore, SpectrumStore(), workers)
        write_layout(out, sub, layout, ana_row=np.arange(sub.height))
        for name, x in (("amatch", amatch), ("aweight", aweight), ("atan", atan)):
            np.save(out / f"{name}.npy", x)
    return sources


def rerank(pool: pl.DataFrame, queries: pl.DataFrame, qstore: SpectrumStore, forward: Path, ranker: Path, top: int,
           workers: int, work: Path, forward_lib_as: dict[str, str] | None = None,
           readout: Path | None = None, combined: Path | None = None, inverse: Path | None = None,
           unseen_lib: str = "unknown", critic: Path | None = None, omni: Path | None = None) -> pl.DataFrame:
    """`pool` (sorted by qid, ik14, with the stage-1 `score`) with stage 2's score on each query's top `top`,
    above the rest (`casmi.rank.above_shortlist`). `readout`: fold readouts (`casmi.forward.readout`),
    whose per-peak densities go to `work`. `combined`: fold scorers of the combined readout
    (`casmi.combined`), whose further sources go there too (`peak_evidence`; the cross head's from the
    inverse model `inverse`, conditioned as in stage 1). `critic`: a critic checkpoint (`casmi.critic.score`),
    whose `omni_score` of the shortlist joins the stage-2 scores, beside that score on the shortlist's novel
    candidates alone (`casmi.rank.NOVEL_SCORE`, by `pool`'s flags, as `casmi.critic.score --novel` makes the
    boosters' training table). It scores every query as unseen, and reads the test spectra as the library they
    carry (`casmi.data.test_set`: `enveda-np-examples`), whose own condition a critic with natural products
    released has trained; one without reads it as the library its checkpoint records (`lib_as`).

    A v7 critic (`casmi.critic.seven`: its checkpoint carries fusion constants) comes after stage 2 instead: it
    scores each query's best `casmi.critic.fuse.TOP` candidates by the stage-2 score, and those are reordered by
    that score fused with the critic's and a constant for the novel candidates (`casmi.critic.fuse.fused_scores`);
    the boosters read nothing of it.

    `omni`: an omni release (`omni_channels`), whose channels of the shortlist join the stage-2 columns before the
    boosters read them (S2o)."""
    from casmi.forward.score import forward_scores

    t0 = time.time()
    short = pool.select(shortlist(top, "score"))["score"].to_numpy()
    sub = pool.filter(pl.Series(short))
    peaks = work / "peaks" if readout is not None or combined is not None else None
    need: set[str] = set()
    if combined is not None:
        from casmi.combined import combined_scores, model_sources

        need = model_sources(combined)
    table = sub.select("qid", "ik14", "smiles")
    iso_mode = os.environ.get(ISOFORMER_MODE)
    iso_release = omni
    c3_capture = os.environ.get(C3_CAPTURE)
    counted = None
    try:
        iso_binding = json.loads((omni / "omni.json").read_text()).get("isoformer") if omni is not None else None
        iso_mode = iso_mode or (iso_binding or {}).get("mode")
        if iso_mode is not None and (iso_mode not in {"shadow", "rerank"} or not iso_binding):
            raise ValueError("IsoFormer requires a staged head and a shadow or rerank mode")
        if iso_mode is not None or (c3_capture is not None and omni is not None):
            counted = work / "iso-counted"
            if counted.exists():
                shutil.rmtree(counted)
            table = sub.select("qid", "ik14", "smiles", "formula")
    except (OSError, ValueError, AttributeError, pl.exceptions.ColumnNotFoundError) as error:
        counted = None
        isoformer_failure(iso_mode, error)
    retain = {"counted_pack": counted} if counted is not None else {}
    spectra = dict(queries.select("qid", "spectra").iter_rows())
    with contextlib.ExitStack() as children:
        collect = None
        devices = visible_gpus() if omni is not None else []
        peer = None
        if len(devices) > 1:
            import torch

            peer = devices[1] if torch.cuda.current_device() == 0 else devices[0]

        def start_omni() -> None:
            nonlocal collect
            share = max(1, workers // 2)
            try:
                collect = children.enter_context(omni_on_peer(omni, table, queries, qstore, share, work / "omni", peer,
                                                              **retain))
            except OSError as error:
                print(f"omni launch on GPU {peer} failed ({error!r}); retrying serially", flush=True)

        # Forward writes the shared molecule records first, just as in the serial path. Its loader keeps the
        # original worker count and batching, while the second GPU reads the same shortlist in its own process.
        scored = fwd = forward_scores(forward, table, spectra, qstore, workers, lib_as=forward_lib_as, peaks=peaks,
                                      detail="expl" in need, **({"after_cache": start_omni} if peer is not None else {}))
        print(f"[{time.time() - t0:7.0f}s] forward scores: {sub.height} candidates, {fwd['fwd_ll'].is_null().sum()} unscored",
              flush=True)
        if readout is not None:
            from casmi.forward.readout import readout_scores

            fwd = fwd.join(readout_scores(readout, peaks, scored), on=["qid", "ik14"], how="left")
            print(f"[{time.time() - t0:7.0f}s] per-peak readout ({readout.name})", flush=True)
        if combined is not None:
            sources = peak_evidence(need, sub, queries, qstore, peaks, work, workers, inverse, unseen_lib)
            print(f"[{time.time() - t0:7.0f}s] per-peak evidence ({', '.join(sorted(need)) or 'none'})", flush=True)
            fwd = fwd.join(combined_scores(combined, peaks, scored, sub, sources), on=["qid", "ik14"], how="left")
            print(f"[{time.time() - t0:7.0f}s] combined per-peak readout ({combined.name})", flush=True)
        if omni is not None:
            channels = None
            if collect is not None:
                try:
                    channels = collect()
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError, OSError) as error:
                    if counted is None and isinstance(error, (ValueError, OSError)):
                        raise
                    children.close()
                    print(f"omni scores on GPU {peer} failed ({error!r}); retrying serially", flush=True)
                    if counted is not None:
                        shutil.rmtree(counted, ignore_errors=True)
            if channels is None:
                try:
                    channels = omni_channels(omni, table, queries, qstore, workers, work / "omni", **retain)
                except (OSError, ValueError, subprocess.CalledProcessError) as error:
                    if counted is None:
                        raise
                    isoformer_failure(iso_mode, error)
                    shutil.rmtree(counted, ignore_errors=True)
                    counted = None
                    channels = omni_channels(omni, table, queries, qstore, workers, work / "omni")
            fwd = fwd.join(channels, on=["qid", "ik14"], how="left")
            print(f"[{time.time() - t0:7.0f}s] omni channels joined", flush=True)
    fusion = None
    if critic is not None:
        from casmi.critic.score import critic_scores, fusion_of
        from casmi.critic.train import usable_queries

        fusion = fusion_of(critic)
    if critic is not None and fusion is None:
        omni = critic_scores(critic, sub.select("qid", "ik14", "smiles"), usable_queries(qstore, queries), qstore, workers,
                             other_views=False)
        fwd = fwd.join(omni, on=["qid", "ik14"], how="left")
        print(f"[{time.time() - t0:7.0f}s] critic scores ({critic.name}): {omni['omni_score'].is_null().sum()} unscored", flush=True)
    sub = sub.join(fwd, on=["qid", "ik14"], how="left", maintain_order="left")
    if critic is not None and fusion is None:
        sub = sub.with_columns(novel_only("omni_score").alias(NOVEL_SCORE))
        print(f"{sub[NOVEL_SCORE].is_not_null().mean():.3f} of the shortlist is novel and scored by the critic", flush=True)
    stage2 = predict(ranker, sub)
    if fusion is not None:
        from casmi.critic.fuse import TOP, fused_scores

        lists = sub.select("qid", "ik14", "smiles", generated=~known(), prior=pl.Series(stage2)).filter(
            pl.col("prior").rank("ordinal", descending=True).over("qid") <= TOP)
        omni = critic_scores(critic, lists, usable_queries(qstore, queries), qstore, workers, other_views=False)
        omni = sub.select("qid", "ik14", novel=~known()).join(omni.select("qid", "ik14", "omni_score"), on=["qid", "ik14"], how="left", maintain_order="left")
        print(f"[{time.time() - t0:7.0f}s] critic scores ({critic.name}): {lists.height} candidates, {omni['omni_score'].is_null().sum() - (sub.height - lists.height)} "
              f"unscored; fused at a = {fusion['a']}, b = {fusion['b']}", flush=True)
        stage2 = fused_scores(omni["qid"].to_numpy(), stage2, omni["novel"].to_numpy(), omni["omni_score"].fill_null(float("nan")).to_numpy(),
                              fusion["a"], fusion["b"], TOP)
    score = above_shortlist(pool["score"].to_numpy(), short, stage2)
    kept_counted = False
    if counted is not None and c3_capture is not None:
        try:
            # Only runtime measurements and their physical row references reach the C3 router.
            from hashlib import file_digest

            def digest(path):
                with path.open("rb") as stream:
                    return {"bytes": path.stat().st_size, "sha256": file_digest(stream, "sha256").hexdigest()}

            dest = Path(c3_capture)
            dest.mkdir(parents=True, exist_ok=False)
            columns = ["qid", "ik14", "smiles", "omni_total", "joint_mean", "anb_wmean", "lib_sim_max"]
            exported = dest / "proposals.parquet"
            sub.select(*columns).write_parquet(exported)
            capture = {"format": "casmi-c3-producer-v1", "pack": str(counted.resolve()),
                       "build": digest(counted / "build.json"), "proposals": digest(exported)}
            (dest / "capture.json").write_text(json.dumps(capture) + "\n")
            kept_counted = True
        except Exception as error:
            note("shadow_failed", "c3_capture", error=str(error)[:2000])
    if counted is not None and iso_mode is not None:
        try:
            beam_incumbent = None
            if iso_mode == "shadow" and iso_binding.get("beam_shadow") == C3_BEAM_SHADOW:
                try:
                    beam_incumbent = pool.select(*KEYS, "smiles", "formula", pl.Series("score", score),
                                                 db_eligible=pl.any_horizontal(
                                                     pl.col("in_pubchem", "in_coconut", "in_lotus").fill_null(False)))
                except pl.exceptions.PolarsError as error:
                    note("shadow_failed", "isoformer_beam", error=str(error)[:2000])
            iso = isoformer_scores(iso_release, sub, counted, workers, work, qstore=qstore,
                                   beam_incumbent=beam_incumbent)
            if iso_mode == "rerank":
                score[short] = isoformer_order(sub, score[short], iso)
        except Exception as error:
            isoformer_failure(iso_mode, error)
    if counted is not None and not kept_counted:
        shutil.rmtree(counted, ignore_errors=True)
    print(f"[{time.time() - t0:7.0f}s] reranked", flush=True)
    return pool.with_columns(pl.Series("score", score))


# The largest share of the shortlist omni may leave unscored: its channels were fitted with under 1% missing, so far
# more means its serve call failed in part, and the boosters would read the channels as absent everywhere.
# Of the rows of queries omni read (one row scored or more), the share it may leave unscored (W1's eval: 23 structures
# without a record in 808,614), and the share of queries it read nothing of, by design those without a readable
# spectrum, whose rows are null as in S2o's fit (W1's eval: 2% of rows).
OMNI_MAX_UNSCORED = 0.05
OMNI_MAX_UNREAD_QUERIES = 0.10
# An omni release's channel columns (`casmi.omni.serve`'s output) by the candidate columns `casmi.rank.SCORES` reads
# them as; the count of a query's spectra omni read is a raw feature.
OMNI_CHANNELS = {"score": "omni_total", "ll": "omni_ll", "r_cell": "omni_r_cell", "r_list": "omni_r_list",
                 "spec_max": "omni_spec_max", "spec_mean": "omni_spec_mean", "spec_min": "omni_spec_min", "n_spec": "spec_n"}

# The guard waits without initializing CUDA. If submit dies, it kills the scorer's session, workers included.
OMNI_PART = """
import ctypes, os, signal, subprocess, sys

def stop(_signal, _frame):
    os.killpg(os.getpgrp(), signal.SIGKILL)

signal.signal(signal.SIGTERM, stop)
if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM):
    raise OSError(ctypes.get_errno(), "prctl(PR_SET_PDEATHSIG) failed")
if str(os.getppid()) != sys.argv.pop(1):
    raise SystemExit("the parent of the omni scorer is gone")
raise SystemExit(subprocess.call([sys.executable, "-m", "casmi.omni.serve", *sys.argv[1:]]))
"""

def omni_channels(release: Path, table: pl.DataFrame, queries: pl.DataFrame, qstore: SpectrumStore, workers: int,
                  work: Path, *, counted_pack: Path | None = None) -> pl.DataFrame:
    """(qid, ik14, `OMNI_CHANNELS`' columns) of `table`'s rows: omni's serve call (`casmi.omni.serve`: the rows packed
    and read in one process, the network rebuilt from its checkpoint alone) run from its release's source tree
    (`release`/omni.json: `src`, `ckpt` relative to `release`, `precision`) on the test's spectrum store, whose adduct
    vocabulary it checks against the network's.

    The tree is copied beside this one (`ROOT`/src-omni) as real files: its modules find the molecule cache from their
    own location (`casmi.cache.ROOT`), which must be this run's tree, where the records omni featurises stay for later
    stages. The card is handed over with this process's cache emptied, and the work directory (the pack, deleted by
    the call once read, and the read) is removed once the channels are taken."""
    import torch

    if torch.cuda.is_initialized():  # the omni process needs the card this one has finished with
        gc.collect()
        torch.cuda.empty_cache()
    options = {"counted_pack": counted_pack} if counted_pack is not None else {}
    args, env = omni_command(release, table, queries, qstore, workers, work, **options)
    try:
        subprocess.run([sys.executable, "-m", "casmi.omni.serve", *args], check=True, cwd=ROOT, env=env)
        return read_omni_channels(table, work)
    finally:
        shutil.rmtree(work, ignore_errors=True)


@contextlib.contextmanager
def omni_on_peer(release: Path, table: pl.DataFrame, queries: pl.DataFrame, qstore: SpectrumStore, workers: int,
                 work: Path, gpu: str, *, counted_pack: Path | None = None):
    """Start Omni on the second visible GPU and yield the call that joins it and returns its channels."""
    import signal

    process = None
    try:
        options = {"counted_pack": counted_pack} if counted_pack is not None else {}
        args, env = omni_command(release, table, queries, qstore, workers, work, **options)
        cmd = [sys.executable, "-c", OMNI_PART, str(os.getpid()), *args]
        print(f"omni scores: overlapping forward on GPU {gpu}", flush=True)
        process = subprocess.Popen(cmd, cwd=ROOT, env={**env, "CUDA_VISIBLE_DEVICES": gpu,
                                                        "TORCHINDUCTOR_COMPILE_THREADS": str(workers),
                                                        "POLARS_MAX_THREADS": str(workers)},
                                   start_new_session=True)
        deadline = time.monotonic() + PART_TIMEOUT_S

        def collect() -> pl.DataFrame:
            if code := process.wait(timeout=max(0, deadline - time.monotonic())):
                raise subprocess.CalledProcessError(code, process.args)
            return read_omni_channels(table, work)

        yield collect
    finally:
        if process is not None and process.returncode != 0:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=60)
        shutil.rmtree(work, ignore_errors=True)


def omni_command(release: Path, table: pl.DataFrame, queries: pl.DataFrame, qstore: SpectrumStore, workers: int,
                 work: Path, *, counted_pack: Path | None = None) -> tuple[list[str | Path], dict[str, str]]:
    header = json.loads((release / "omni.json").read_text())
    src = ROOT / "src-omni"
    shutil.rmtree(src, ignore_errors=True)
    shutil.copytree(release / header["src"], src, ignore=shutil.ignore_patterns("__pycache__"))
    work.mkdir(parents=True, exist_ok=True)
    cols = ["qid", "ik14", "smiles"] + (["formula"] if counted_pack is not None else [])
    table.select(cols).write_parquet(work / "table.parquet")
    queries.select("qid", "spectra").filter(pl.col("qid").is_in(table["qid"].unique().implode())).write_parquet(
        work / "queries.parquet")
    return (["--table", work / "table.parquet", "--queries", work / "queries.parquet", "--spectra",
             omni_store(qstore, work), "--ckpt", release / header["ckpt"], "--work", work / "serve",
             "--out", work / "channels.parquet", "--precision", header["precision"], "--workers", str(workers),
             *(["--counted-pack", counted_pack] if counted_pack is not None else [])],
            {**os.environ, "PYTHONPATH": str(src)})


def isoformer_scores(release: Path, sub: pl.DataFrame, counted: Path, workers: int, work: Path, *,
                     qstore: SpectrumStore | None = None, beam_incumbent: pl.DataFrame | None = None) -> pl.DataFrame:
    import torch

    cols = ("qid", "ik14", "smiles", "omni_total", "joint_mean", "anb_wmean", "lib_sim_max", "fwd_ll")
    proposals, out = work / "iso-proposals.parquet", work / "iso-scores.parquet"
    sub.select(c for c in cols if c in sub.columns).write_parquet(proposals)
    if torch.cuda.is_initialized():
        gc.collect()
        torch.cuda.empty_cache()
    iso = json.loads((release / "omni.json").read_text())["isoformer"]
    library_args = []
    if iso.get("requires_library"):
        if qstore is None:
            raise ValueError("live library evidence requires the physical query spectra")
        query_path = omni_store(qstore, work / "omni")
        hits = "iso-analogs.parquet" if _wide_live_donors(iso) else "analogs.parquet"
        library_args = ["--query-store", qstore.path, "--counted-query-store", query_path,
                        "--reference-root", ROOT / "data/corpus", "--hybrid-hits", work / hits,
                        "--hybrid-queries", work / "analog-queries.parquet", "--hybrid-manifest", work / "analog-input.json"]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src-omni")}
    with contextlib.ExitStack() as scratch:
        beam_args = []
        if beam_incumbent is not None:
            try:
                directory = Path(scratch.enter_context(tempfile.TemporaryDirectory(dir=work, prefix="c3-shadow-")))
                incumbent, export = directory / "incumbent.parquet", directory / "inputs"
                beam_incumbent.write_parquet(incumbent)
                beam_args = ["--beam-incumbent", incumbent, "--beam-inputs", export]
            except (OSError, pl.exceptions.PolarsError) as error:
                note("shadow_failed", "isoformer_beam", error=str(error)[:2000])
        subprocess.run([sys.executable, "-m", "casmi.isoformer.kaggle_serve", "--release", release, "--pack", counted,
                        "--proposals", proposals, "--output", out, "--workers", str(min(2, workers)),
                        *library_args, *beam_args], check=True, cwd=ROOT, timeout=900, env=env)
        if beam_args:
            isoformer_beam_shadow(export, incumbent, out, work, qstore, workers, env)
    scores = pl.read_parquet(out, columns=[*KEYS, "score"])
    expected = pl.read_parquet(out.with_name("iso-slate.parquet"), columns=[*KEYS, "draws"])
    if not scores.select(KEYS).equals(expected.select(KEYS).cast(scores.select(KEYS).schema)):
        raise ValueError("IsoFormer scores do not cover the exact nominated roster in order")
    return scores.with_columns(expected["draws"])


def isoformer_beam_shadow(export: Path, incumbent: Path, scores: Path, work: Path, qstore: SpectrumStore,
                          workers: int, env: dict) -> None:
    try:
        manifest = export / "input.json"
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        output = work / f"iso-beam-shadow-{export.parent.name.removeprefix('c3-shadow-')}"
        subprocess.run([sys.executable, "-m", "casmi.absent.kaggle_beam", "--served-only",
                        "--scores", scores, "--slate", scores.with_name("iso-slate.parquet"),
                        "--candidates", export / "candidates.parquet", "--bags", export / "bags.parquet",
                        "--founders", export / "founders.parquet", "--incumbent", incumbent,
                        "--spectra", qstore.path, "--input-manifest", manifest, "--input-sha256", digest,
                        "--out", output, "--workers", str(min(2, workers))],
                       check=True, cwd=ROOT, timeout=150, env={**env, "CUDA_VISIBLE_DEVICES": ""})
        note("shadow_complete", "isoformer_beam", input_sha256=digest, output=str(output))
    except (OSError, subprocess.SubprocessError) as error:
        print(f"C3 beam shadow failed ({error!r})", flush=True)
        note("shadow_failed", "isoformer_beam", error=str(error)[:2000])


def isoformer_failure(mode: str | None, error: Exception) -> None:
    if mode == "shadow":
        print(f"IsoFormer shadow failed ({error!r})", flush=True)
        note("shadow_failed", "isoformer", error=str(error)[:2000])
    else:
        fell_back("isoformer", error)


def isoformer_order(sub: pl.DataFrame, stage2: np.ndarray, iso: pl.DataFrame) -> np.ndarray:
    """Reassign the nominated metric keys' incumbent rank slots to the drawings IsoFormer read."""
    iso = iso.cast({k: sub.schema[k] for k in KEYS})
    if not np.isfinite(stage2).all() or not iso["score"].is_finite().fill_null(False).all():
        raise ValueError("IsoFormer ordering requires finite incumbent and nominee scores")
    if iso.select(KEYS).is_duplicated().any():
        raise ValueError("IsoFormer returned repeated keys or nonfinite scores")
    candidates = sub.select(KEYS).with_row_index("row").with_columns(incumbent=pl.Series(stage2))
    draws = iso.explode("draws").rename({"draws": "draw"}).join(
        candidates.rename({"ik14": "draw"}), on=["qid", "draw"], how="left", validate="1:1")
    cells = draws.group_by(*KEYS).agg(pl.col("score").first(), pl.col("incumbent").max(),
                                      row=pl.col("row").filter(pl.col("ik14") == pl.col("draw")).first())
    if draws["row"].null_count() or cells["row"].null_count():
        raise ValueError("IsoFormer drew aliases outside the incumbent shortlist or omitted a nominated drawing")
    # A key's incumbent slot is its best drawing. A tie with another key has no unique slot to reassign.
    rank_slots = ["qid", "incumbent"]
    outsiders = candidates.join(draws.select("row"), on="row", how="anti")
    all_slots = pl.concat([cells.select(rank_slots), outsiders.select(rank_slots)])
    tied = all_slots.filter(pl.struct(rank_slots).is_duplicated()).unique()
    unsafe = cells.join(tied, on=rank_slots, how="semi").select("qid").unique()
    if len(unsafe):
        print(f"IsoFormer kept the incumbent order for {len(unsafe)} queries with tied slots", flush=True)
        cells = cells.join(unsafe, on="qid", how="anti")
    slots = cells.sort("qid", "incumbent", descending=[False, True])["incumbent"].to_numpy()
    order = cells.sort("qid", "score", "incumbent", descending=[False, True, True])["row"].to_numpy()
    result = stage2.copy()
    result[order] = slots
    # Keep redundant drawings below the query's distinct keys so top_answers sees the scored representative.
    floors = candidates.group_by("qid").agg(floor=pl.col("incumbent").min() - 1)
    alternates = draws.filter(pl.col("ik14") != pl.col("draw")).join(unsafe, on="qid", how="anti").join(floors, on="qid")
    result[alternates["row"].to_numpy()] = alternates["floor"].to_numpy()
    return result


def read_omni_channels(table: pl.DataFrame, work: Path) -> pl.DataFrame:
    channels = pl.read_parquet(work / "channels.parquet", columns=["qid", "ik14", *OMNI_CHANNELS])
    if not channels.select("qid", "ik14").equals(table.select("qid", "ik14")):
        raise ValueError("omni's channels are not the table's rows in its order")
    channels = (channels.rename(OMNI_CHANNELS)
                .with_columns(pl.col("qid").cast(table.schema["qid"]), pl.col("spec_n").cast(pl.Float64)))
    per_query = channels.group_by("qid").agg(rows=pl.len(), scored=pl.col("omni_total").is_not_null().sum())
    read = per_query.filter(pl.col("scored") > 0)
    unscored = 1 - read["scored"].sum() / max(read["rows"].sum(), 1)
    unread = 1 - read.height / max(per_query.height, 1)
    print(f"omni channels: {read['rows'].sum() - read['scored'].sum()} of {read['rows'].sum()} rows of read queries "
          f"unscored ({unscored:.4f}); {unread:.4f} of queries read nothing", flush=True)
    if unscored > OMNI_MAX_UNSCORED:
        raise ValueError(f"omni left {unscored:.3f} of the read queries' rows unscored (fitted with under .01)")
    if unread > OMNI_MAX_UNREAD_QUERIES:
        raise ValueError(f"omni read nothing of {unread:.3f} of queries (W1's eval: rows of 2%)")
    return channels


def _dedupe_tautomers_fast(rows: pl.DataFrame, score: str, workers: int) -> pl.DataFrame:
    """Exact tautomer-key deduplication within each `qid` without running `TautomerEnumerator` on unique skeletons.

    Two structures in the same query can share a `metric_key` ONLY if they share both `(composition, rings)`
    and `heavy_skeleton`. Only those colliding candidates run `metric_keys` (`TautomerEnumerator.Canonicalize`);
    guaranteed-singleton rows only validate RDKit parse + InChIKey (~230x faster, bit-identical order).
    """
    if rows.is_empty():
        return rows
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    from casmi.stage1_fast import _skel_chunk, _valid_smiles_chunk

    from casmi.eval.candidates import metric_keys
    from casmi.structure.composition import composition_rings

    work = rows.with_row_index("_row")
    uniq = work["smiles"].drop_nulls().unique()
    if uniq.is_empty():
        return rows.head(0)

    comp, rings = composition_rings(uniq)
    tag = pl.DataFrame({"smiles": uniq, "_c": comp, "_r": rings})
    tagged = work.select("_row", "qid", "smiles").join(tag, on="smiles", how="left")
    loose = pl.col("_c").is_null() | (pl.col("_c") == 0)
    n_loose = loose.sum().over("qid")
    by_c = pl.len().over("qid", "_c")
    unk_r = (pl.col("_r") < 0).sum().over("qid", "_c")
    partner = pl.when(loose).then(pl.len().over("qid") > 1).otherwise(
        (n_loose > 0)
        | pl.when(pl.col("_r") < 0).then(by_c > 1)
        .otherwise(pl.len().over("qid", "_c", "_r") + unk_r > 1)
    )
    near_smiles = tagged.filter(partner)["smiles"].drop_nulls().unique().to_list()
    singleton_smiles = tagged.filter(~partner)["smiles"].drop_nulls().unique().to_list()

    eff_w = max(1, min(workers, len(os.sched_getaffinity(0))))

    def _run_pool(fn, items: list[str]) -> list:
        if not items:
            return []
        if eff_w <= 1 or len(items) < 256:
            return fn(items)
        step = max(64, -(-len(items) // (4 * eff_w)))
        parts = [items[i : i + step] for i in range(0, len(items), step)]
        with ProcessPoolExecutor(eff_w, mp_context=mp.get_context("forkserver")) as ex:
            return [v for part in ex.map(fn, parts) for v in part]

    # Step 1: heavy_skeleton ONLY for composition/ring partners (torch-free workers)
    skel_vals = _run_pool(_skel_chunk, near_smiles)
    skel_df = pl.DataFrame({"smiles": near_smiles, "_sk": skel_vals}, schema={"smiles": pl.String, "_sk": pl.String})
    near_rows = tagged.filter(partner).join(skel_df, on="smiles", how="left")
    coll_mask = pl.col("_sk").is_null() | (pl.len().over("qid", "_sk") > 1)
    coll_smiles = near_rows.filter(coll_mask)["smiles"].drop_nulls().unique().to_list()
    extra_singletons = near_rows.filter(~coll_mask)["smiles"].drop_nulls().unique().to_list()
    all_singletons = sorted(set(singleton_smiles) | set(extra_singletons) - set(coll_smiles))

    # Step 2: Validate singletons (~0.1 ms/mol) and run exact metric_keys ONLY on skeleton collisions (~15% of rows!)
    valid_flags = _run_pool(_valid_smiles_chunk, all_singletons)
    valid_set = {s for s, ok in zip(all_singletons, valid_flags, strict=True) if ok}
    coll_keys_df = metric_keys(coll_smiles, workers) if coll_smiles else pl.DataFrame(schema={"smiles": pl.String, "key": pl.String})
    coll_map = {s: k for s, k in coll_keys_df.select("smiles", "key").iter_rows() if k is not None}

    # Build exact dedup key: real metric_key for collisions, deterministic "~s:<smiles>" for valid singletons
    dedup_keys: list[str | None] = []
    for s in work["smiles"].to_list():
        if s in coll_map:
            dedup_keys.append(coll_map[s])
        elif s in valid_set:
            dedup_keys.append(f"~s:{s}")
        else:
            dedup_keys.append(None)

    return (
        work.with_columns(pl.Series("_dkey", dedup_keys, dtype=pl.String))
        .drop_nulls("_dkey")
        .sort(["qid", score, "ik14"], descending=[False, True, False], nulls_last=True)
        .unique(["qid", "_dkey"], keep="first", maintain_order=True)
        .sort(["qid", score, "ik14"], descending=[False, True, False], nulls_last=True)
        .drop("_row", "_dkey")
    )


def top_answers(cands: pl.DataFrame, score: str, workers: int, shortlist: int = 4 * MAX_RANK) -> pl.DataFrame:
    """(qid, smiles list): the best MAX_RANK distinct metric keys per query, best first.

    Ties are broken by ik14 so the output is deterministic. Uses progressive head sizing (`MAX_RANK + 7` first,
    exact backfill up to `shortlist` only for queries with `< MAX_RANK` unique keys) and exact skeleton-collision
    gating so `TautomerEnumerator` only runs on colliding candidates (~20x fewer calls, bit-identical output).
    """
    short = (cands.sort("qid", score, "ik14", descending=[False, True, False], nulls_last=True)
             .group_by("qid", maintain_order=True).head(shortlist))
    head_k = min(shortlist, MAX_RANK + 7)
    if head_k >= shortlist:
        ranked = _dedupe_tautomers_fast(short, score, workers)
        return ranked.group_by("qid", maintain_order=True).agg(pl.col("smiles").head(MAX_RANK))

    head = short.group_by("qid", maintain_order=True).head(head_k)
    ranked_head = _dedupe_tautomers_fast(head, score, workers)
    got = ranked_head.group_by("qid").len().rename({"len": "_got"})
    avail = short.group_by("qid").len().rename({"len": "_avail"})
    need_more = (
        avail.join(got, on="qid", how="left")
        .with_columns(pl.col("_got").fill_null(0))
        .filter((pl.col("_got") < MAX_RANK) & (pl.col("_avail") > head_k))
    )
    if need_more.is_empty():
        return ranked_head.group_by("qid", maintain_order=True).agg(pl.col("smiles").head(MAX_RANK))

    retry_qids = need_more["qid"].implode()
    ranked_retry = _dedupe_tautomers_fast(short.filter(pl.col("qid").is_in(retry_qids)), score, workers)
    ranked = pl.concat([ranked_head.filter(~pl.col("qid").is_in(retry_qids)), ranked_retry], how="vertical")
    ranked = ranked.sort(["qid", score, "ik14"], descending=[False, True, False], nulls_last=True)
    return ranked.group_by("qid", maintain_order=True).agg(pl.col("smiles").head(MAX_RANK))


def write_submission(answers: pl.DataFrame, queries: pl.DataFrame, sample: Path, out: Path) -> None:
    """Rows in `sample`'s order; `answers` has qid and a smiles list, `queries` qid and molecule_id. A missing
    or empty SMILES is no answer, and a query without one gets FALLBACK. The written file is checked as the
    scorer reads it (`check_submission`) before it is renamed to `out`."""
    order = pl.read_csv(sample, columns=["molecule_id"], infer_schema=False)
    guesses = pl.col("smiles").list.eval(pl.element().filter(pl.element().str.strip_chars() != ""))
    sub = (order.join(queries.select("qid", "molecule_id"), on="molecule_id", how="left", maintain_order="left")
           .join(answers, on="qid", how="left", maintain_order="left")
           .select("molecule_id", pl.when(guesses.list.len() > 0).then(guesses.list.join(";")).otherwise(pl.lit(FALLBACK))))
    out.parent.mkdir(parents=True, exist_ok=True)
    # Checked before it takes its name: a file the scorer would reject is never left as the submission.
    tmp = out.with_name(f".{out.name}.tmp")
    sub.write_csv(tmp)
    try:
        check_submission(tmp, sample)
    except ValueError:
        tmp.unlink()
        raise
    tmp.replace(out)
    print(f"wrote {out}: {sub.height} rows, {(sub['smiles'] == FALLBACK).sum()} without an answer")


# This module's own answer and write functions, which `interim` calls: `top_answers` and `write_submission` are
# the seams a writer release hooks (its `w1.py`), and a level's submission is that level's ranking alone.
ANSWER = (top_answers, write_submission)


def note(event: str, stage: str, **detail: object) -> None:
    """An event of `LEDGER`'s, appended to the file the kernel names (no file: nothing kept)."""
    if path := os.environ.get(LEDGER):
        with open(path, "a") as f:
            f.write(json.dumps({"event": event, "stage": stage, "time": time.time(), **detail}) + "\n")


def injected(stage: str) -> None:
    """Raise, or die, at `stage`'s start if `FAULT` names it."""
    faults = os.environ.get(FAULT, "").split(",")
    if f"kill-{stage}" in faults:
        import signal

        print(f"FAULT: {stage} killed ({FAULT})", flush=True)
        os.kill(os.getpid(), signal.SIGKILL)
    if stage in faults:
        raise RuntimeError(f"{stage}: injected fault ({FAULT})")


def fell_back(stage: str, error: Exception) -> None:
    """`stage` raised `error`: logged with its traceback and noted in `LEDGER`; the caller answers from the level
    before it. The card is emptied of what the stage held, for the stages after it."""
    import traceback

    traceback.print_exception(error)
    print(f"FALLBACK: {stage} raised {type(error).__name__}: {error}; answering from the level before it", flush=True)
    note("fell_back", stage, error=f"{type(error).__name__}: {str(error)[:2000]}")
    gc.collect()
    if "torch" in sys.modules and sys.modules["torch"].cuda.is_initialized():
        try:
            sys.modules["torch"].cuda.empty_cache()
        except Exception as cuda:  # a sticky CUDA error: the stages after this one run in their own processes
            print(f"FALLBACK: the card could not be emptied ({cuda})", flush=True)


def interim(cands: pl.DataFrame, level: str, queries: pl.DataFrame, sample: Path, out: Path, workers: int) -> None:
    """The submission of ranking level `level` (`cands`' `score`), written to `out` and noted in `LEDGER`: if a later
    stage raises, or this process dies, it stands. A level that cannot be written leaves the last one standing."""
    answer, write = ANSWER
    try:
        write(answer(cands, "score", workers), queries, sample, out)
    except Exception as error:
        print(f"interim submission of {level} not written ({type(error).__name__}: {error})", flush=True)
        return
    note("reached", level)


# What pandas' read_csv, the scorer's reader, takes for a missing value.
PANDAS_NA = {"", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>", "N/A",
             "NA", "NULL", "NaN", "None", "n/a", "nan", "null"}


def check_submission(path: Path, sample: Path) -> None:
    """Raise unless the scorer accepts the submission at `path`: the columns molecule_id and smiles, exactly
    `sample`'s molecule ids once each, and in every row 1 to MAX_RANK non-empty semicolon-separated guesses,
    with no field the scorer's reader takes for missing (the rejections of the competition's metric and
    Kaggle's format check). A failed check stops the notebook, an error Kaggle reports as such, where a
    rejected file reports only that its format is wrong."""
    sub = pl.read_csv(path, infer_schema=False)
    ids = pl.read_csv(sample, columns=["molecule_id"], infer_schema=False)["molecule_id"]
    problems = []
    if sub.columns != ["molecule_id", "smiles"]:
        problems.append(f"columns {sub.columns}")
    else:
        if sub.height != ids.len() or set(sub["molecule_id"]) != set(ids):
            problems.append(f"{sub.height} rows, {sub['molecule_id'].is_in(ids.implode()).sum()} of the sample's "
                            f"{ids.len()} molecule ids")
        if sub["molecule_id"].is_duplicated().any():
            problems.append(f"{sub['molecule_id'].is_duplicated().sum()} repeated molecule ids")
        missing = sub.select(pl.all().is_null() | pl.all().str.strip_chars().is_in(list(PANDAS_NA))).sum().row(0)
        if any(missing):
            problems.append(f"missing values (molecule_id, smiles): {missing}")
        n = sub["smiles"].fill_null("").str.split(";").list.eval(pl.element().filter(pl.element().str.strip_chars() != "")).list.len()
        if not n.is_between(1, MAX_RANK).all():
            problems.append(f"{(~n.is_between(1, MAX_RANK)).sum()} rows without 1 to {MAX_RANK} guesses")
    if problems:
        raise ValueError(f"{path} would be rejected: " + "; ".join(problems))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ranker", "novel-first", "prior", "np-prior", "np-last", "inverse"], required=True)
    ap.add_argument("--test", type=Path, default=ROOT / "data/test", help="output of casmi.data.test_set")
    ap.add_argument("--sample", type=Path, default=ROOT / "data/raw/competition/sample_submission.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ppm", type=float, default=10.0)
    ap.add_argument("--gate-library", type=float, default=None)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--inverse", nargs="+", default=None,
                    help="inverse checkpoints as path (primary) or name=path (an ensemble's further models); "
                         "default: data/models/inverse.pt and every data/models/inverse_<name>.pt")
    ap.add_argument("--unseen-lib", default=unseen_lib_default(),
                    help="inverse model: library to condition the test spectra as (they come from no training library)")
    ap.add_argument("--ranker", type=Path, default=ROOT / "data/models/ranker")
    ap.add_argument("--ranker-guided", type=Path, default=ROOT / "data/models/ranker_g",
                    help="stage-1 fold boosters fit on the guided eval pool; when they exist, spectrum-guided generation "
                         "(`casmi.generate.guided`) follows stage 1 and they rank the grown pool")
    ap.add_argument("--guided-k", type=int, default=20, help="guided generation: seeds per (query, edit), as trained")
    ap.add_argument("--guided-refs", type=int, default=5,
                    help="guided generation: the top stage-1 candidates the seeds are compared with, as trained")
    ap.add_argument("--forward", type=Path, default=ROOT / "data/models/forward.pt",
                    help="forward checkpoint; stage 2 runs when it exists")
    ap.add_argument("--ranker-s2", type=Path, default=ROOT / "data/models/ranker_s2", help="stage-2 fold boosters")
    ap.add_argument("--forward-lib-as", nargs="*", default=[], metavar="LIB=AS",
                    help="stage 2: condition the forward model's spectra of library LIB as AS (`casmi.forward.score --lib-as`)")
    ap.add_argument("--readout", type=Path, default=ROOT / "data/models/readout.pt",
                    help="stage 2: the per-peak readout's fold models (`casmi.forward.readout --model-out`); used when it exists")
    ap.add_argument("--combined", type=Path, default=ROOT / "data/models/combined.pt",
                    help="stage 2: the combined per-peak readout's fold models (`casmi.combined --model-out`); used when it exists")
    ap.add_argument("--critic", type=Path, default=ROOT / "data/models/critic.pt",
                    help="stage 2: a critic checkpoint (`casmi.critic.train`, `casmi.critic.one_train`); used when it exists")
    ap.add_argument("--omni", type=Path, default=ROOT / "data/models/omni",
                    help="omni release (omni.json, its checkpoint and source tree) whose channels stage 2 reads")
    ap.add_argument("--top", type=int, default=500, help="stage-2 shortlist size per query (as trained)")
    ap.add_argument("--work", type=Path, default=ROOT / "data/test/work", help="intermediate files")
    args = ap.parse_args()

    if args.mode in ("ranker", "novel-first"):
        assert not args.forward.exists() or sorted(args.ranker_s2.glob("fold*.txt")), f"no stage-2 boosters in {args.ranker_s2}"
        assert not args.ranker_guided.exists() or sorted(args.ranker_guided.glob("fold*.txt")), \
            f"no boosters in {args.ranker_guided}"
        from casmi.cuda_graph import use_expandable_segments

        use_expandable_segments()
    queries = read_queries(args.test / "queries.parquet")
    qstore = SpectrumStore(args.test / "spectra_store")
    masses = query_masses(queries, qstore.meta.select("adduct", "precursor_mz"))
    cands = build_candidates(masses, library_structures(), args.ppm)
    print(f"candidates: {cands.height} rows for {cands['qid'].n_unique()} of {queries.height} queries")
    # The release (ranker mode, ungated) writes each ranking level's submission as it is made, and a stage after the
    # first that raises leaves the level before it (`interim`, `fell_back`). A probe's answers are its cut alone.
    safe = args.mode == "ranker" and args.gate_library is None
    checkpoint = (lambda ranked, level: interim(ranked, level, queries, args.sample, args.out, args.workers)) if safe else None
    if args.mode in ("ranker", "novel-first"):
        if checkpoint is not None:
            checkpoint(cands.with_columns(prior_score().alias("score")), "prior")
        injected("stage1")
        inverse = inverse_models(args.inverse)
        cands = ranker_scores(queries, qstore, masses, cands, inverse, args.unseen_lib, args.ranker, args.work, args.workers,
                              args.ppm, args.ranker_guided if args.ranker_guided.exists() else None, args.guided_k,
                              args.guided_refs, checkpoint,
                              wide_live_donors=args.forward.exists() and _live_donor_search(args.omni))
        if args.forward.exists():
            try:
                injected("stage2")
                cands = rerank(cands, queries, qstore, args.forward, args.ranker_s2, args.top, args.workers, args.work,
                               dict(x.split("=", 1) for x in args.forward_lib_as),
                               args.readout if args.readout.exists() else None,
                               args.combined if args.combined.exists() else None, inverse.get(None), args.unseen_lib,
                               args.critic if args.critic.exists() else None,
                               args.omni if args.omni.exists() else None)
            except Exception as error:
                if checkpoint is None:
                    raise
                fell_back("stage2", error)
            else:
                if checkpoint is not None:
                    checkpoint(cands, "stage2")
        else:
            print(f"no forward model at {args.forward}: stage 1 only", flush=True)
        if args.mode == "novel-first":
            lift = 2 * float(cands["score"].abs().max()) + 1
            cands = cands.with_columns(pl.when(known()).then(pl.col("score")).otherwise(pl.col("score") + lift).alias("score"))
            print(f"novel first: {cands.select((~known()).mean()).item():.3f} of the candidates are novel", flush=True)
    elif args.mode == "inverse":
        cands = inverse_only(cands, queries, qstore, inverse_models(args.inverse)[None], args.unseen_lib, args.workers)
    elif args.mode == "prior":
        cands = cands.with_columns(prior_score().alias("score"))
    else:
        member = (pl.col("in_coconut") | pl.col("in_lotus")).cast(pl.Float64)
        sign = 1 if args.mode == "np-prior" else -1
        cands = cands.with_columns((sign * 100 * member + prior_score()).alias("score"))
    if args.gate_library is not None:
        lib = best_library_similarity(cands, queries, qstore, SpectrumStore())
        gated = lib.filter(pl.col("lib_best") >= args.gate_library)["qid"]
        print(f"library gate {args.gate_library}: {gated.len()} queries left unanswered")
        cands = cands.filter(~pl.col("qid").is_in(gated.implode()))
    write_submission(top_answers(cands, "score", args.workers), queries, args.sample, args.out)


if __name__ == "__main__":
    main()
