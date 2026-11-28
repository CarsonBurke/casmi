---
date: 2026-11-27
line: specrefine-rl
arm: v2-serving
status: running
result: "W1 archived 6/6/4 union lost 4/439 disjoint hits (.7335→.7244); disjoint DB candidate MRR .4584→.4488. NP500 same-formula cap read running."
topics: writer, generation, metric-key, c3-absent-truth, eval-protocol
scratch: data/tmp/specrefine_rl_20261127/serving-v2
---

## 2026-11-27: v2-serving (specrefine-rl)


The V2 record and active-v7 bundle found by `records find k16_3eng surprisal GRPO` distinguish raw draw recall from issued reach. Replay the archived W1 queries with the serving caps of 6 V4, 6 V5 or V2, and 4 CoreDecorator candidates, after score ordering and removing incumbent keys. Compare the raw 16 draws per engine separately. Predict a smaller gain than in V2's standalone raw draws because two fixed engines cover many of the same truths. NP500 blind writer recall is already registered. The archived NP500 K128 shortlist restricts to the truth formula, so any portfolio or router replay on that shelf is a conditional diagnostic.

For DB scoring, reuse the same frozen candidate SMILES, spectra, analog context, V4 and e2e inputs. Substitute V2 only for V5 in canonical NLL and the per-Dalton C3 router. Predict routing changes because the policy objective can change sequence likelihood calibration. Evaluate truth and candidate NLL, ranking and paired routing at the fixed 20% quota. W1 is guarded. NP500 DB uses the fixed same-formula shortlist. H2 remains sealed.

The W1 archive replay needs eight 64-draw slices on 892 frozen prompts for V2 only. The 512-draw control already exists. Forecast 150–480 GPU lease seconds, 4.5–6 GiB resident including the packed guard stores and token tape, and 6–8 GiB CUDA reserve. CPU canonicalization need only inspect high-scoring token rows down to six novel keys or the 48-key boundary; the old tape permits direct control parity. NP500 needs two 500×512 V5-arm draws plus at most 500×512 each for V4 and CoreDecorator where no eligible tapes exist. Its score and decode inputs must be fixed across arms.

DB replay minimum is one canonical score for each of 349,840 W1 and 43,359 NP500 candidates, plus NP500 priors for PMI. The existing list reader reuses evidence/context by group and token length buckets. Forecast 45–150 GPU lease seconds with warmed graph shapes, about 4.5 GiB host resident and 5 GiB CUDA reserve. Declare 6G host and 6 GiB VRAM. The CPU read is a paired join, key ranking and bootstrap on fixed query vectors.

### Fixed DB candidates and router

Scored 349,840 guarded W1 rows and 43,359 same-formula NP500 rows with the v2 checkpoint, paired to archived SFT values on the same rows and acquisitions. Job 27936 wrote the complete W1 score spool before CUDA rejected reuse of a graph pool after its last graph closed. NP500 completed in its own pool in 27952, with 20 s in the scoring scope, 1.74 GiB host anon and 2.02 GiB allocator reserve. Read 27968 verified frozen score file and input digests. MRR includes shortlist misses as zeros and uses one ranked slot per metric key. NLL averages paired, jointly scorable candidate rows within query.

| Panel | Candidate NLL, nats | Truth NLL, nats | Candidate MRR |
| --- | ---: | ---: | ---: |
| W1 guarded | 26.921 → 35.232 | 5.399 → 6.025 | .47932 → .46997 |
| W1 guarded disjoint | 28.707 → 37.592 | 5.375 → 6.023 | .45837 → .44883 |
| NP500 fixed same-formula K128 | 45.492 → 60.052 | 15.674 → 19.218 | .50119 → .49881 |

The W1 disjoint MRR change is −.00955, paired 95% CI [−.01486, −.00401]. NP500 canonical MRR change is −.00237 [−.01238, +.00850] and PMI MRR .49749 → .49136. The frozen Stage-2 ranker was not refit or rerun. Keep the SFT checkpoint for DB scoring and the existing router.

The release rehearsal's Stage-2 rows contain no mass column. The router's fallback checked for a nonexistent `precursor_mz.npy`, so it divided both writers' NLL by a constant 300 Da. Fix the fallback to read actual precursor and adduct values from indexed spectra metadata. The real-mass replay held V4 and e2e fixed, applied the same 20% quota before acquisition guard, and gave the following:

| Panel | Mean V5 best DB NLL per Da | Requests SFT → V2 | Common | Shortlist-absent admitted |
| --- | ---: | ---: | ---: | ---: |
| W1 guarded | .011326 → .010690 | 464 → 459 | 439 | 313 → 313 |
| NP500 fixed same-formula K128 | .018580 → .020794 | 100 → 100 | 98 | 3 → 3 |

Physical-mass W1 disjoint shortlist-absent requests fell 286 → 283 while strict parent-absent requests rose 289 → 290. With the old 300 Da fallback, W1 requested 459 → 457 with 439 common, and NP500 requested 100 → 100 with 97 common. The report at `data/tmp/specrefine_rl_20261127/serving-v2/db/report.json` records both reads. The standalone router repair requires release requalification before switching runtime routing.

### W1 three-engine caps

Job 27938 decoded eight 64-draw slices per V2 query with archived batch size 32 and the original slice RNG IDs. The 892-query formula arrays matched the V5 archive exactly. The full pass took 311 s, 2.5 GiB peak host anon and 7.88 GiB peak allocated GPU. CPU read 27971 used 166 CPU-s and 2.90 GiB peak host anon. It reused V4, SFT and CoreDecorator archives and obtained the same V5 control of 322/439 disjoint truths. It matched the full incumbent novelty shelf, retained each writer's best 48 keys before novelty, then applied the production 6/6/4 caps. This replays issuance inputs before verifier and placement on the archived cohort. Live serving uses batch size 16 and production acquisitions and retrieval.

| W1 parent-absent panel | Fixed V4 + CD2 at caps | SFT union at caps | V2 union at caps | Raw 16 draws per engine, SFT → V2 |
| --- | ---: | ---: | ---: | ---: |
| Disjoint, 439 | 304 | 322 | 318 | 304 → 306 |
| Strict, 531 | 368 | 390 | 385 | 370 → 369 |

The disjoint cap difference is −0.91 pp, paired 95% CI [−2.28, +0.46]. Unique offered keys increased from 13.29 to 13.62 per disjoint query, but marginal hits beyond V4 and CoreDecorator fell from 18 to 14. The raw disjoint union gain is +0.46 pp [−1.14, +1.82]. The capped W1 replay does not support replacing the current C3 sampling arm. `data/tmp/specrefine_rl_20261127/serving-v2/w1/portfolio.json` binds the tapes, archive summaries and incumbent shelf.

### NP500 cap replay input

The frozen NP500 E2E shortlist uses the true formula by construction. Replay its 475 frozen absent siblings and 20 already-absent singleton queries. The five remaining singleton bags each contained only the truth and are scored in the denominator after supplemental key masking, with the production no-shelf fallback. This tests extraction and cap ranking conditional on the same-formula shelf. The masks and inference inputs are fixed across the two V5 arms. Full verification and placement are outside this read.

Job 27975 decodes 768,000 writer draws, plus up to 256,000 CoreDecorator edits, in the production batch shape. Splitting chemistry resolution into CPU job 27978 avoids holding GPU admission through canonicalization. Resolve only as many writer keys as the top-48 and novelty boundaries require. CoreDecorator must resolve all eligible unique programs to preserve exact frequency ordering. Forecast .15–.55 CPU-hours under four CPUs at 3 GiB anon peak, with about .12 CPU-hours needed for the distinct structures.

The selective writer resolver reproduced the archived SFT candidate keys and order on 18 evenly spaced W1 queries (27982).

GPU job 27975 completed with 686 s wall time, 5.08 GiB host anon and 4.59 GiB CUDA allocator reserve. It used the SHA-verified released SFT, V4 and CoreDecorator checkpoints and exported V2 with the same BF16 serving procedure, retaining FP64 buffers. The paired tape uses the production batch width of 16 on the local GPU's BF16 path.
