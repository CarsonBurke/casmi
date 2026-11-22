---
date: 2026-11-20
line: kaggle
arm: the-public-board-as-an-instrument-cpu-only
status: legacy
result: unknown
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
moved_from: ABLATIONS.md line 23307 at b2b89c7b
---
### 2026-11-20 · kaggle: the public board as an instrument (submission path, paired power, candidates, a probe) · CPU only

No Kaggle action was taken. Scripts: `scripts/kaggle/lb_power.py` (power, transfer, candidates, probes) and
`scripts/kaggle/rehearsal_score.py` (scores archived T4 commit outputs on the 400 visible molecules, whose truths are
recovered by exact spectrum match to Enveda-180 records). Outputs: `data/tmp/kaggle_20261120/{power,rehearsal}/`.
One independent red-team review was run. It corrected the transfer fit (below) and a probe-matching defect, both
fixed before this record.

**1. Submission path today.**
- A full run of the served .510 kernel (`casmi-w1-writer` v4, the script at insert f13f5d1) takes 11,969 s
  (3.32 h) on T4 against the 9 h limit. Every submission is a full rerun on the hidden set: a commit run on the
  visible 400 (about 3.3 h) and then the scoring rerun (about 3.4-3.7 h).
- There is no rerank-only path; the `casmi-ranked.json` check mode writes no submission.
- A variant at the writer seam (policy, insert gate, probe) is one new writer-release dataset (208 MB,
  `build_assets.py --writer SLUG --frozen-writer data/kaggle/casmi-writer-c2-insert ...`) plus a kernel push. It
  needs no new W1 datasets.
- Main's `kaggle/writer/kernel-metadata.json` still attaches the tail release, and main's kernel script carries the
  pipefast hooks, so pushing from main does not reproduce v4.
- Pipefast's faster runtime (projected 36-98 min on T4, never measured there) is blocked. It needs an 85-121 GB
  upload, and its full-catalogue issued-list gate 22086 failed strict parity (2 of 40 lists).
- Determinism, measured on Kaggle's own outputs:
  - Two T4 commit runs of the .498 kernel are byte-identical. Four local replays of W1 are byte-identical.
  - Plain W1 lists from T4 runs on different days differ on 0, 9 and 16 of 400 molecules. In every case the first
    difference is at rank 5 or deeper (median 16), and no rehearsal RR changes.
  - Public jitter from rerunning identical code is therefore below about .001. Pipefast found no 3-repeat
    byte-identical gate on record.

**2. Paired power of the 133-molecule board.**
- Model: D = mean over the board of d_i = RR_B − RR_A, so the SD of D is sqrt(f·m2 − Δ²)/sqrt(133). Here f is the
  share of queries a change touches and m2 = E[d² | touched].
- With ρ = E[d | touched]/sqrt(m2), the minimum touched share for one-sided α .05 and power .8 is k/(ρ²(1+k)),
  where k = (z_α + z_β)²/133. That gives 6 board molecules at ρ = 1, 16 at ρ = .6, 66 at ρ = .3, and none
  possible at ρ = .15.
- Historical steps touched 15-36% of queries at ρ .4-.7 (eval mix), giving a one-sided MDE of .03-.07 on the board.
  The observed steps were +.014 and +.012.
- Transfer from offline to the board, fitted by GLS through the origin with the full covariance of arm errors:
  - Every public delta shares the reference's 133 draws; the mean error correlation is .29 against W1 and .59
    against .510. The first, independent-error fit (k ≈ .35-.38 against .510) was wrong for that reason.
  - Near-incumbent family (10 arms, eval-uniform mix): **k = .23 ± .16**, chi²/dof 1.9, the same for either
    reference. Per source it is unstable: pub −.11, np −.14, e180 .11.
  - All 23 arms: k ≈ .72 ± .10, chi²/dof about 5. Large differences transfer; small ones barely do.
  - So an offline gain must be ≳ .1 before the board can see it. The `sd_public` reported is for the population
    effect. For public against private with N hidden molecules it scales by sqrt(1 + 133/(N − 133)).
- Prediction check:
  - .498 → .510 was +.012 public. Offline it is +.012 pub-only, +.0006 np, +.135 e180, +.056 eval-uniform.
  - The board matches pub-like and is about 5 SD from e180-like, agreeing with Astra's public_insert read.

**3. Candidates (against .510; offline Δ eval-uniform [pub / np / e180]; board Δ = .23 × offline ± board SD).**

| candidate (branch `gate`) | offline Δ | predicted public | board SD | verdict |
|---|---|---|---|---|
| `nomem_lopo` (membership-free gate, panel held out) | +.0016 [−.0037 / −.0048 / +.0111] | +.0004 | .008 | don't submit: invisible and negative on pub/np |
| `nomem` (formula folds, in-distribution) | +.0080 | +.0019 | .008 | not a transfer read |
| `full_lopo` (membership-aware gate) | −.0080 | −.0019 | .010 | closed |
| `full` (in-distribution) | +.0107 | +.0025 | .009 | not a transfer read |
| oracle per-query shift (ceiling) | +.0386 | +.009 | .012 | even the ceiling is barely visible |

Astra's saved-output policies (public_insert RESULT) and denovo's rank-25 reserve (+.0003) are all within
±.005 of .510. No ready candidate has an expected public or private gain above noise, so none is worth a slot for
score.

**4. A probe that is worth a slot: NP-head mask.**
- What it does: the .510 run, with answers kept only where the issued head is a COCONUT/LOTUS candidate row. Every
  other query is left unanswered (fallback `CCO`).
- What it measures: the share F of the board's .510 credit on NP-headed queries. probe(S) + probe(not S) = .510 up
  to the ≤.001 jitter and 3-decimal rounding.
- Offline F by mix (from the eval fused-head flags, which differ from the issued head on 4 of 2,749 queries): pub
  .78, np .80, native judge .80, eval-uniform .49, e180 .00. On the visible rehearsal 0 of 400 heads are NP
  members. The board SD of the probe score is about .04, so the SD of F is about .08.
- **Pre-registered:** probe score .40 [.32, .48] if the hidden set is NP/pub-like (working assumption from H1 and
  the .498 → .510 step); ≤ .02 if Enveda-like; .25 at the eval mix. The Enveda-like share of hidden credit is then
  e ≈ 1 − F/.79 ± .1.
  - Read F ≥ .65 as: board credit sits on catalogue-NP queries, so weight the np-series panels and NP/catalogue
    features.
  - Read F ≤ .30 as: Enveda-like synthetic chemistry dominates, so weight enveda-series.
- Implementation:
  - `kaggle/writer/w1.py` reads `probe` from the release header (`PROBES`) and matches the head by (qid, ik14)
    through the stage's table, so a written spelling of a ranking row counts as that row.
  - `build_assets.py --probe` writes the header field. Tests are in `tests/test_kaggle_writer.py`.
  - On the archived eval lists the probe answers exactly the 1,315 of 2,749 queries whose fused head is an NP
    member (1,315/1,315 agree, 0 extra).
  - Staged release: `data/kaggle/casmi-writer-c2-insert-probe-nphead`. Its `src` and checkpoint are byte-identical
    to the .510 release; only the header, `w1.py` and `compile_cache.py` differ. Kernel directory:
    `data/tmp/kaggle_20261120/kernel-probe-nphead`.
- Submitted 2026-11-21 02:00 UTC as 58645536, with the pre-registered message. Score pending.
  - Full T4 commit: "probe np_head: 0 of 400 queries answered", as predicted for the visible rehearsal. Submission
    written at 12,596 s.
  - Its W1 lists before the writer (`writer/plain.csv`) match v4's on 304 of 400 molecules. The other 96 differ from
    rank 2 at the earliest, and no rank-1 answer differs. This run had the same 400-molecule composition as v4. So T4
    gives different lists from run to run with no change of batch composition, which settles the parity cause in the
    `rows_not_pubchem` entry below.
  - The bound for this probe is the same as there: the head (rank 1) never moved, and the mask keys on the head.
    Answered queries carry only the rank ≥ 2 jitter.

**What would make the board sharper.** Variants with high ρ (changes confined to queries where the evidence says
they help) need far fewer touched molecules. Subset probes, which split .510's credit along a runtime-observable
property, give about .04-SD reads of quantities no offline panel identifies. The cheapest speed-up per variant is a
commit run on a few visible queries, with the full set only on the scoring rerun. It gives up the full-scale T4
rehearsal, which is acceptable only for seam-level variants of the proven .510 path. The lead approved building it
(below).

**5. Reduced commit run (built, not yet run on Kaggle).**
- Mechanism:
  - `build_assets.py --writer SLUG --commit-queries N` writes `commit_queries = {molecules: N, test_sha256}` into
    the writer header. The digest is of the local visible `test.parquet`.
  - The kernel (`kaggle/writer/casmi_w1_writer.py`, `commit_subset`) converts only the first N molecule_ids' spectra,
    and only when three things hold: the run is not the scoring rerun, it is not a stage check, and the attached
    test set has the pinned digest.
  - The full `sample_submission.csv` is still passed, so the commit output has 400 rows and the rest get `CCO`.
  - The hidden set can never be cut: it fails both the rerun flag and the digest. If the Kaggle mount differs from
    the local bytes, the run fails safe to a full commit and logs it.
  - A frozen clone drops the key unless it is set again.
  - Tests cover the commit, rerun and other-test-set cases in the kernel, and the header pin and clone drop in the
    builder.
- Expected saving:
  - v4's log shows a commit run that is almost entirely per-query: candidates and features (≈ 7,000 s), guided
    seeds and pool (≈ 3,500 s) and the writer (794 s) all scale with the number of queries.
  - Fixed costs are a few hundred seconds: the analog index (~340 s), the conversion and the compile warm-up.
  - So N = 40 should commit in about 25-40 min instead of 3.3 h. This is a projection, not a measurement.
- Validation plan, on the probe's successor:
  - The commit log must say `commit run answers 40 of 400`.
  - `writer/plain.csv` on those 40 must match v4's plain lists within the measured jitter. If not, W1 has a
    cross-query dependence, which does not affect the scored rerun but would make the subset a poor rehearsal.
  - The scored rerun must post a score consistent with the variant's prediction.
- The kernel script to push for it is main's `casmi_w1_writer.py` plus this change, not f13f5d1's.
  - With no pins and no archive attached, its pipefast hooks are inert.
  - Its only remaining difference from v4 is that it passes the worker count explicitly:
    `min(affinity, 8)`. The old default was `os.cpu_count()` (capped at 8 in `w1.py`). The two agree unless the
    container's affinity is narrower than its CPU count, which is unverified on T4. Worker count should change only
    parallelism; that is also unverified, and the 40-list parity check would catch it.

