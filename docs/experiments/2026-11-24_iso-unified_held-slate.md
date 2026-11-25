---
date: 2026-11-24
line: iso-unified
arm: held-slate
status: completed
topics: eval-protocol, dev-panels, metric-key, ranker-gbdt, decision-layer-2q
code: scripts/iso_unified/evaluate.py
result: Sealed exact counted inputs for W1 union-128 and both NP500/H1 views. W1 e-m1 +2q .62934; NP500 K128 475 ABSENT twins; H1 full 145/154 truth reach.
---

## 2026-11-24: held-slate (iso-unified)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

## 2026-11-24 · Frozen standalone and matched-arm protocols

[SetRank nomination](2026-11-24_setrank_multi-reader-nomination.md) supplies 351,632 frozen W1 rows with 2,107 reachable truths. Bind W1 full archived family-fold LightGBM scores and writer q before applying frozen +2q and projecting onto the union. H1 uses fixed archived full release stage-2 logits and its writer correction within scope. Report NP500 missing historical LightGBM coverage explicitly and read the frozen Kin2 control there. Preserve all W1, H1 and NP500 query denominators. NP500 and H1 model views cap at 128 unique metric keys using archived Kin2 or Omni, respectively, with no truth insertion. Report any resulting reach loss. NP500 absent twins remove only truth-equivalent keys and reuse their spectra and rival rows, without a new rank cutoff. Require matching physical model evidence and joint fit/fold contracts across comparative and independent arms. ECE and AUROC use a frozen P(absent). Compare normalized structure logits by exact expected ties with one row per competition identity.

**Compute.** Expect 30–95 CPU-s (15 CPU-s floor for archived joins, rank projections, and present/masked writes) and 1.0–2.3 GiB peak anon (.6 GiB minimum). Read three panel projections under one CPU job with 4 GiB cap, three CPUs and 150 s attempt. No GPU.

CPU job 25199 stopped before writing a panel because the archived W1 current-roster receipt keys output by stem. Accept the recorded stem or filename convention and verify the same content digest. The retry also publishes exact baseline-only rank and reach reads while the matched Stage 3 checkpoints are pending. The registered panel definitions and CPU budget are unchanged.

The 25213 retry materialized W1 and constrained NP500/H1 inputs in 11.06 CPU-s with .80 GiB peak anon. W1 union-128 retains 2,107 of 2,750 truths. Its exact archived e-m1:mk@300+2q is .62934 expected MRR@25, with raw no-provenance .49970 and no-provenance +2q .56579. NP500 K128 retains 480/500 truths at Kin2 .60023 and provides 475 verified masked twins. H1 K128 retains 126/154 truths and scores .47249 with the archived release +2q. The original H1 full archive has 145 reachable truths. Also preserve uncapped H1 and NP500 views so the full denominators and nomination loss remain reproducible. Forecast 3–12 CPU-s and .6–1.3 GiB anon (minimum .3 GiB) for two additional cached-geometry slate writes. Use two CPU slots, 2.5 GiB cap and 75 s limit, zero GPU.

## 2026-11-24 · Full model views

CPU 25216 published the uncapped NP500 and H1 views. NP500 retains 500 queries, all 303,162 DB candidates and 495 removable-truth twins. Its exact expected-tie Kin2 read is .60017. No compatible frozen NP500 LightGBM feature path was found. H1 retains 154 queries, all 76,600 physical rows in its all-formula view and 145 reachable truths. The archived H1 release +2q reads .50255 all-formula and .50392 in the explicit same-formula view. It is identified separately from W1 family-held LightGBM.

The model-dependent read requires the partner's matched comparative and independently trained control outputs, with both checkpoint hashes and shared evidence digest. Do not substitute an r_iso ablation for that read.

Read the matched held result with the supplied release directories once both arms are scored.

```sh
python -m scripts.iso_unified.evaluate read \
  --eval-pack data/tmp/iso_unified_20261124/eval/w1 \
  --evidence-manifest <shared-physical-evidence.json> \
  --comparative <signed-comparative-score-directory> \
  --independent <signed-independent-score-directory> \
  --out <matched-report.json>
```

Each score directory contains candidates.parquet (bag_id, qid, ik14, key, formula, score), bags.parquet (bag_id, p_absent) and score.json. Use the selected panel's exact eval.json and the common evidence manifest digests. Record each independent checkpoint and shared fit identity. The evaluator matches the ordered physical keys and probability coverage before scoring.

## 2026-11-24 · Native Stage 3 scorer inputs

Project W1 to the counted merged namespace and NP500 to its existing right-spectrum table. Check exact candidate, acquisition and count coverage. Export score-bags input tables without truth labels. Both trained arms must read the same projection. Reuse the H1 native count archive being prepared under [fixed panels](2026-11-24_omni-np_fixed-panels.md).

**Compute.** W1 plus constrained and full NP500 projections should take 8–25 CPU-s and .7–1.5 GiB peak anon. Exact joins, sorted count lookups and hashing about 45 MiB of counts and the final lists set a 5 CPU-s and .5 GiB minimum. Use two CPU slots, a 2.5 GiB cap and 100 s attempt, with zero GPU.

CPU 25241 verified nine focused tests and completed all three native projections. W1 binds 351,632 rows to 864,784 exact physical count keys. NP500 K128 binds 83,678 present and masked rows to 290,634 count keys. NP500 full binds 605,824 present and masked rows to 1,632,027 keys. The three projections took 3.79 CPU-s with a .94 GiB largest observed anon peak. The count keys are physically deduplicated across twins.

`scripts.iso_unified.score stage` writes each model-facing bundle and its `evidence.json`. The paired `score` command uses the partner Stage 3 score-bags implementation with that bundle. Give it the original `--eval-pack`, the staged `--inputs`, the relevant `--arm`, `--ckpt`, and `--fit-contract`. The contract must bind both checkpoint train configurations under `arms.comparative` and `arms.independent`, with the common update count in `step`. Use the registered same inference protocol for both arms. Rank and calibration inputs retain every frozen hypothesis and query. The score receipt records exactly one probability per bag.

The strict arms must use a backbone and replay path qualified on all joint guard panels. The [Omni-NP fit audit](2026-11-24_omni-np_joint-fit.md) found three outer truth keys, 1,902 broader veto keys and 1,121 held edit-source rows in the archived legacy S2 list. Legacy Kin2 also has clean-z fit exposure. Its release output can be used as a diagnostic comparison. A strict Stage 3 score requires audited inherited as well as new exposure.

The primary matched gate uses intact capped K128 bags and one unit per batch. In the current partner scorer, overlapping chunks reselect their attention context by backbone likelihood. Tail candidates can displace repeated anchors. For wider uncapped bags, `--allow-approximate-chunks` records the approximate inference protocol in the receipt and its report. Full-roster chunked ABSENT values do not establish full-context calibration. Library, analog and writer channels are withheld in these evaluation bundles, so this gate measures the packed spectral reader. The ABSENT read measures routing decisions on truth removal. Writer recovery after routing is a separate outcome.

The follow-up CPU restaging also binds the external raw peak-count input when it is read from the source spectrum store. It verifies candidate formula on native tables that carry it. Budget for W1 and both NP500 views is the same as the first staging run. A later counted H1 pack adds two cached projections, estimated 2–5 CPU-s plus import overhead and .6–1.3 GiB peak anon, with a .5 CPU-s and .5 GiB floor. Allow 60 s under cpujob at 2.5 GiB and two CPUs.

Partner revision 5f351568 adds a fresh strict fit on the sealed Omni-NP backbone, separately trained comparative and per-candidate arms, and pinned nomination context for optional wider chunked inference. Their common backbone, checkpoint configuration, update count and physical inference settings are now verified by the A/B receipts. The capped comparison retains whole-bag context. Wider pinned-context results remain an approximation to that intervention.

CPU 25259 passed 25 focused tests with one expected Stage 3 skip in the pre-partner tree and restaged all three W1/NP500 inputs under `scorer-input-v2/`. The model-facing W1 and capped NP500 views never exceed K128. Use `python -m scripts.iso_unified.score fit-contract --comparative <checkpoint> --independent <checkpoint> --out <fit.json>` to bind the actual common update count and model/training protocol before launching inference. Supply that output to both `score` calls.

CPU 25281 sealed both H1 views using the H1 counts from Omni-NP job 25240. The K128 projection binds 38,540 candidate rows across 308 bag views to 255,562 exact keys. The full projection binds 140,119 rows across those views to 995,899 keys, with up to 500 candidates in one bag. Both use the same original 154 queries and retain a separate same-formula read. The two projections took .78 CPU-s and peaked at .68 GiB anon. [Counted K128 input](../../data/tmp/iso_unified_20261124/scorer-input-v2/h1-k128/evidence.json) · [Counted full input](../../data/tmp/iso_unified_20261124/scorer-input-v2/h1-full/evidence.json)
