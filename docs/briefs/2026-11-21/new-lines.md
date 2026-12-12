# New lines opened 2026-11-21 (lead): npchem, prior2, joint

All three lines start from main at d550861 in their own worktree (.worktrees/<line>, branch <line>). Read
docs/briefs/2026-11-20/common.md first: its rules bind you. Those rules cover host-resource caps, the 8 GB design line,
mlq for every GPU job, no smoke runs, one seed, no Kaggle actions of any kind, and never NIST or proprietary libraries.
Then read docs/briefs/2026-11-21/state.md, and common.md's newest sections: generated rows, omni's NP weakness and
multiplicity, and the board posterior.

The lead is a colleague, not the user; reply to the lead's messages through cagents. Register predictions before every
read. Record results in your experiment's record (`python -m casmi.records new <line> <arm>` starts one), with
scope stated: panel, class, strict HELD_EXCLUDE or not,
known-only or all rows, single- or multi-truth for np. Report each finished milestone to the lead.

## What the board looks like (why these lines)

- The private test set's acquisition and chemistry are unprofiled. The local test.parquet (timsTOF, 20/40/60 eV, about
  79% [M+H]+, about 230 peaks) is a bit-for-bit copy of Enveda-180 training records, a rehearsal file, not the private
  set (data/tmp/hidden_20261120/RESULT.md). Board probes give an e180-like share of .14 [.08, .23]. Whether the rest is
  NP-like or pub-like isn't identified (its posterior equals its prior), so "the board is NP" is a working assumption.
- The present-truth ranking deficit is about 30% against eval. The absent share is .20-.27, and absent truths read RR
  about .24-.32.
- On NP, our gains over the raw inverse come mostly from the explicit prior (+.16 raw) and c2. Neither is guard-clean.
  With the guided-literature term removed, the forward and omni models add +.19 on NP, so a spectral lever exists.
- omni reads .13 on single-truth np C2 against .77 on e180 C2: the same lab and instrument, so the gap is chemistry.
  omni's score falls with NP-likeness. omni-full is running the CPU test that separates training composition from
  architecture (ABLATIONS eba2af9 on branch omni-full).
- Spectral scores alone are diluted by generated rows. Any new score enters the served path through a ranker that sees
  provenance and prior features (common.md, adccd88).

## npchem: make the spectral models strong on NP chemistry

Goal: close most of omni's np-against-e180 gap (.13 against .77 single-truth like-for-like) by changing what omni learns
from, how it represents molecules, or both. This is a build line, not a diagnosis line. omni-full owns the diagnosis;
take its result as it lands and don't duplicate it.

Start by measuring omni's training data (data/omni*, and the omni-scale and omni2 worktrees) by NP-likeness: members,
spectra per member, peaks per spectrum, and source collection. Find where NP-like chemistry is missing or
underweighted. Then design the strongest intervention you can defend. Candidates, not a menu:
- Allowed public NP spectra not yet in training: GNPS NP libraries, MassBank, MoNA, RIKEN, and others. Check each
  licence against the rules, and confirm none is NIST-derived.
- An NP-targeted training mixture.
- Molecule-encoder pretraining on the catalogued NP structures (COCONUT and LOTUS, hundreds of thousands of molecules).
- NP-aware fragmentation structure: glycosidic and acyl losses, terpenoid and alkaloid cores.
- Anything better you find.

omni-scale owns omni's next training run (m1 at 128 peaks); coordinate through the lead rather than editing its code.
Your arms run as your own mlq jobs, priced first. Evaluation: np, pub and e180 C2 under strict HELD_EXCLUDE, np split by
truth multiplicity. Read known-only and all rows separately, and the board-weighted mixture.

## prior2: a learned, guard-clean prior over which structures are analytes

Goal: replace today's hand-built prior features with a learned, calibrated prior p(structure | formula, context). The
context is an NP screen of plant extracts by a drug-discovery lab. On np the prior currently does more than any
spectral score, and it isn't guard-clean.

Possible inputs, all from allowed public sources:
- LOTUS and COCONUT organism and occurrence counts;
- PubChem presence, literature and patent counts;
- NP-likeness, biosynthetic class (NPClassifier or similar), substructure statistics;
- route and provenance features.

Possible targets: membership in public spectral libraries (what gets measured), LOTUS occurrence, or anything better.
Look hard at selection: bench's leave-series-out panel shows panel selection inflates a prior's standalone RR. So
report the prior's standalone RR on that panel, and the gain it adds inside a W1-style ranker on top of the spectral
scores. Never train on panel truths or held families. Use the exclusion lists from bench (data/bench/series-guard).
The deliverable is a prior that a ranker can take as one feature or a few, with an ablation against today's prior
features.

## joint: rank the hidden queries jointly, not one at a time

The hidden test is 400 molecules. If it comes from one lab's screening, molecules from the same extracts are likely related:
shared scaffolds, glycosylation and methylation series, biotransformation mass differences. We rank each query
independently today. Goal: find out whether joint inference over the test set adds RR, and build it if it does.

1. Measure, without labels, how related the 400 visible Kaggle test queries are. Use spectral similarity between
   queries (a molecular network), precursor mass differences matching common transformations, and shared top
   candidates' scaffolds. Do the same on the Enveda and NP series panels, where truths are known (bench owns them:
   data/bench/{enveda-series,np-series}). That shows whether the panels reproduce the test's relatedness structure, and
   how much relatedness predicts structural similarity between truths.
2. If the structure is there, design joint scoring. For example, rescore a candidate by its consistency with other
   queries' confident candidates (scaffold sharing and transformation edges, weighted by spectral similarity), or run
   proper joint inference over assignments. It must be label-free at test time and cross-fitted on the panels.
3. Read on the series panels under strict HELD_EXCLUDE, with family-level resampling for the intervals, because
   queries within a family are not independent.

An earlier transductive idea (a few global instrument nuisance parameters) was dropped because acquisition is not the
lever. This line is about chemistry shared between queries, which nobody has tested.

## librival: treat a rival's library reference as a likelihood ratio, not as evidence for the rival (added later the same day)

The largest measured failure mode on catalogue-truth queries: in 60% of NP C2 failures the best non-truth row has a
public library reference, against 25% of runners-up in solved queries. A library rival takes NP's failure rate from
.10 to .34, and the analogue channel (ana_max) sides with the rival in .95 of failures (omni-full anatomy 871f633;
.worktrees/omni-full/ABLATIONS.md around L22450-22510). The forward models show no such bias. The eval analogue library
keeps the eval's congener series, so stage 2 learned to trust the channel too much. S2o-nbL (withhold_own=True) removes
the self-match and gains np C2 +.026 [+.007, +.050]. That treats the symptom.

Goal: the principled channel. "The query resembles this rival's own reference" should enter as a likelihood ratio: how
likely is this similarity if the query is the referenced molecule measured in another lab, against if it is an
unmeasured isomer of it? Fit it from the cross-collection same-molecule groups (about 30,947) against the measured
isomer pairs (about 3,029), conditioned on what you find matters (instrument pair, energy, peak counts, isomer type).
libmatch's GBM already ranks the null above referenced rivals in 92-99.8% of served lists, and its effect on RR has
never been read; start there. Read on np, pub and e180 C2 under strict HELD_EXCLUDE through omni-full's strict readout,
and on C1 separately, where the truth is in the library: C1 must not regress. Report against S2o-nbL as the incumbent.
Size, per the critique: +.04-.06 on np C2 if the failure rate falls from .34 to about .15, about +.02-.045 on the board.

## ranker: fix how the stage-2 ranker is trained and selected (added later the same day)

An independent audit of ranking (scripts copied to .worktrees/ranker/data/tmp/audit_rank_20261121/) found the served
order sound in structure but its training and selection weak. All on bench v3 dev, out of fold, with the shipped
(unguarded) S2o-nbL + 2q:
1. Query weights (src/casmi/core/eval/report.py:112-139, OBSCURITY=1.0) leave a Kish effective size of 241 of 1,313 trained
   queries. Pub C2 carries .48 of the weight, its heaviest query 15.9x the mean, and np C1+C3 (106 queries) 26% of the
   loss. S2o-nbLh, trained at the board-mix class weights, lost −.015 on that same mix, which is a sign of variance, not
   target matching. Test: refit guarded S2o-nbL with tempered weights (w^α, α in {0, .5}, or a cap). Each refit is
   about 1,100 CPU-s and 4.2 GB.
2. 600 rounds were never tuned. From 200 to 600 rounds board mix rises .7525 to .7800, mostly np C3 (+.08), while e180
   (never trained on, the one out-of-population cell) peaks at 200. Formula folds leave congener series on both sides
   of a fold. Choose rounds and leaves on a family-grouped or held-population read.
3. The forward readout is trained on one held-out head but served as a five-head mean (src/casmi/models/forward/readout.py
   L7, L192). Its family is 34% of the ranker's gain, so split thresholds see a compressed distribution at serving.
   This was already true of the .510 release. Test: score dev both ways (GPU, minutes) and re-score with the boosters.
4. Lambdarank labels every drawing of the truth positive (53% of np C2 queries have several), but MRR counts the best
   key. Untested optimum: a softmax over metric keys (log-sum-exp across drawings).
5. Non-NP training copies (rank.as_non_np) put the cleared truth among 52% generated rivals, against 32% for real pub
   plain truths and 2% for e180. Train on real non-member truths, or clear the copies' rivals realistically.
Plus the drawing-count question omni-full is auditing: whether any per-key feature counts drawings.
Goal: a ranker training and selection procedure whose gains transfer. Every arm reads on bench v3 dev (guarded fit)
and on bench's series panels, and the board-matched panel once it exists. Coordinate with omni-full (S2o-nbL owner,
cagents session b101c8d1) and with kaggle for anything that ships.

## inverse2: fix the inverse model, and build its release fit (added later the same day)

The inverse (spectrum-to-structure scorer) is where NP collapses most among the spectral channels, and two independent
audits found concrete causes. The scripts are copied to .worktrees/inverse2/data/tmp/audit_inverse_20261121/. Bench owns
the clean refit's panels and receipts; this line owns improving the model. Coordinate through the lead.
1. Domain shortcut: the refit has domain_dropout 0 and serve_domain "" (runs/inverse/guarded-w1-whole-source-v2/
   config.json; score.py:58). Every served spectrum is conditioned as timsTOF, which in training means Enveda-180
   (781,255 scans against 541 np-examples). A frozen qtof swap already gave +.069 to +.077 within formula on npx
   (ABLATIONS ~9698). Test now: rescore f844f216 on the matched 113 NP bags with --domain qtof (about 100 GPU-s).
   Optimum: domain_dropout about .1 and serve_domain unknown at retrain.
2. Wrong rivals and selection: the refit trains contrastively against 15 random same-formula isomers (median Tanimoto
   .16), with hard and mined both 0, and selects on val_mrr against random decoys. It's served against about 10k
   near-isomers. The list objective in inverse/lists.py (ANCE-mined plus generated rivals, joint loss) scored .364 to
   .424 on npx. Fine-tune with objective=lists (about 45 GPU-min), after extending the negative-exclusion manifest to
   the mined and generated tables.
3. Release data: the evaluation guards remove 51% of NP-like scans from training (common.md 6c77cb7). The clean refit
   trails split-only inv_v3 by −.065 on matched NP but ties it on e180. Test: retrain the refit recipe with split-only
   exclusions (about 11 GPU-min) and read it on the same matched NP and e180 scopes. The release inverse trains on all
   allowed data.
4. Series memorisation, suspected: the global token starts from a 7168x2048 hashed fingerprint table (14.7M
   parameters) with no weight decay; graph layers added only +.010 over it; 67% of training structures are
   Enveda-180-only. Arms: fp_weight_decay or fp_bit_dropout; a global token without the fingerprint; e180_share .3.
   Read on inv_mean for NP.
5. MAX_SPD=16 (forward/data.py:201): 17.7% of NP truths have graph diameter above 16, against 1.9% of e180. Split the
   existing NP results by diameter within size bands first; then MAX_SPD=32 if it shows.
Free on the readout side: the fixed 1:1 inv+xe joint sum costs NP .03 (the best inv weight is 0 on NP and about .5 on
e180); every "inverse .26" read understates the cross head. The weight belongs inside the fused ranker. Also, the
fragment penalty charges an ordinary even-electron one-H shift as much as an extra cut (fragments.py:154).
Remember the audit's caution: inverse gains have mostly washed out downstream (the list objective's raw +.249 on NP
reached +.035 at stage 2). So every arm reads standalone and through the fused ranker, on bench v3 np, pub and e180
C2 under strict HELD_EXCLUDE, known and all rows, with the canonical-drawing read beside the issued one.

### joint: closed (lead, 2026-11-21; ABLATIONS "Joint line", merged e496604)
Over the bare inverse, realistic joint scoring helps on bench v3 np (+.049 [+.010, +.090], placebo +.008). Over the
strongest clean stack (inverse plus catalogue prior, .907) nothing helps, not even the oracle with every neighbour's true
structure (+.003 [−.013, +.023]). Related NPs are popular NPs, so relatedness duplicates the prior. The one regime left
(a related batch with obscure truths) exists in no local set, and the visible test reads unrelated (detector .045 against
np .186), so a gated term can't be checked and isn't built.

### prior2: closed (lead, 2026-11-21; ABLATIONS prior2 entries, branch prior2 24ef9f8)
The calibrated land-plant occurrence and public-measurement heads don't replace NP-first: across unannotated series rows
.131/.117 against .173, and at annotated shares .40-.90 plant minus NP-first is −.17 to −.34. Fused into the
common-evidence W1-style surrogate with an obscurity gate and family cross-fit, they add +.0001 on bench v3 np (zero on
the 30 referenced-rival queries) and −.166 [−.201, −.132] on obscure unannotated series rows. The gate saw zero positives
against 20k-24k negatives: metric-key-obscure truths don't exist in training, so it learned "obscure = negative". This
closes the design, not the information question. Any future prior work needs obscure positives first (e.g. an
obscurity-matched synthetic or held-out deposit). NP-first plus popularity stays the prior.

## Release train: how a component gets into the submission (lead, 2026-11-21)
Lines have been producing standalone reads with no path into the kernel. From now on, a component counts as done only
when it has gone through the train:
1. Standalone read, strict, by stratum (common.md d119b47).
2. Integration read: features or scores added to stage 2 (S2o-nbL's matrices) and refit, through the ranker line's
   lab harness (scripts/ranker/lab.py), against the current stage 2 by stratum. Component gains have repeatedly washed
   out here, so this read is the one that decides.
3. Serving cost: T4 runtime and memory added to the kernel, priced against the 9 h limit (about 4-6 h used).
4. Packaging: kaggle stages it with parity checks. A release is cut when the train holds a net board-mix gain of at
   least +.01 offline (about +.002 to +.007 on the board at k ≈ .23, kaggle's transfer factor), or a large one-stratum
   gain with no stratum losing more than .005.
Owners: omni-full owns stage 2 (the refit that absorbs each component), ranker owns the harness and the ranker recipe,
and kaggle owns packaging. Next candidates on the train: omni-scale m1 (replacing omni-kin2's channels), npchem's NP
fine-tune, inverse2's retrained inverse, omni-full's LR feature and self-match fix, and ranker's weight-scale winner.

## Architecture lines from the scout (lead, 2026-11-21; data/tmp/archscout_20261121/REPORT.md)
The scout ranked three builds by the measured bottleneck each targets. It judged delta-rule and linear attention,
hyper-connections, differential attention, MoE, latent diffusion, flow-matching emission, GRPO, process-guided SMC,
H-Net and HiT-style grouping to address no bottleneck measured here (reasons in §4-5). The FRIGID authors report that a
widely reused MIST checkpoint is contaminated, so 2026 de novo headline numbers need discounting.
1. Bag-level mass-RoPE spectrum encoder with cross-CE packing. It goes to inverse2 as arms A/B/C, about 35 GPU-min,
   registered C−A +.04 [0, +.08] on NP xe. Mechanism: peaks are linked by neutral losses +.23 to +.42 above chance, and
   43-94% of groups have two or more CEs; the encoder sees only absolute m/z, scan by scan.
2. editsearch (new line, .worktrees/editsearch): seed-anchored edit search (GEMS-style edit policy trained on
   catalogue shortest-edit paths), complete-molecule verification by inverse plus omni, FRIGID-style focusing by
   fragment attribution. For absent truths: c2 reaches .08 of NP truths at 512, while seeds lie within 12 edits for .50.
   Registered reach@512 .15 [.08, .25]. Up to 2.5 GPU-h after a red-team.
3. crosshead (new line, .worktrees/crosshead): peak-by-atom cross head over omni's per-peak explanations, with a
   listwise readout, built on the judge's design. For the C2 bucket (.058). Registered NP C2 +.02 [0, +.04] at the
   ranker. Up to 2 GPU-h after a red-team.
All three go through the release train. Scout's estimate for the three together: +.015 to .04 of the .19 headroom;
they aren't additive, because all pass through the same ranker.

### Second architecture review, and the omnirow line (lead, 2026-11-21; data/tmp/archscout_agy_20261121/REPORT.md)
An independent agy review agrees on mass-difference attention, metric-key pools, release fits without guards, and
dismissing delta-rule attention, MoE and latent diffusion. It disagrees on two points:
- HiT-style grouping: it backs it. The first review doubts it at our sequence sizes.
- RL-tuned c2 with process-guided (FK/SMC) sampling: it backs this for absent truths. The first review rejected it on
  arXiv 2609.35472, where process guidance lost to reranking complete samples.
Its numbers run optimistic, so treat its predictions as upper bounds. Its sharpest finding is concrete: omni scores
formula rows with no interaction (frag_layers=0), so fragment intensities can't compete beyond normalisation. omnirow
(new line, .worktrees/omnirow) first verifies that premise in code, then tests flat cross-row attention against
control (and HiT grouping only if justified), up to 70 GPU-min. Registered: standalone NP C2 +.02 to +.05, fused +.005
to +.015.

## Release train: the integration harness is live (lead, 2026-11-21; ranker a13c676)
Contract for every component line: one parquet with
- qid (u32);
- ik14, the shortlist row's InChIKey-14, unique per row over S2o-nbL's 1,371,319 rows;
- numeric score columns.
Dev scores must be strict: out of fold and under stage 2's guards. A score that isn't strict isn't read.

`lab.py component NAME PATH` derives stage 2's six context features for the new columns (bit-exact against S2o-nbL's
own) and records the file's sha256 and coverage. `lab.py fit inc:NAME`, or `fit <recipe>:NAME` once ranker's recipe
wins, refits out of fold on the same folds. `lab.py read inc:NAME@600 --ref inc@600` reads it per population, best-of
and one-representative. A fit costs about 25-35 min wall at 5 threads.

Who runs it and in what order:
- omni-full (the refit owner) runs the integration fits in its own budget. Component lines deliver the parquet and
  their standalone strict read to omni-full and to me.
- A component that has passed its standalone strict read goes ahead of ranker's exploratory tier-2 arms in the
  queue. ranker's selection arms keep the rest of its share.
- Until ranker's recipe wins, integration reads at `inc` are provisional: the incumbent's effective L2 of about
  1,500 understates new columns. Each component is re-read under the winning recipe before it ships.

### editsearch: closed (lead, 2026-11-21; branch editsearch eaeaa5d1, handoff data/tmp/handoff_20261121/editsearch.md)
The best deployable reach@512 on the NP strata is .016-.035, against the scout's .15 prediction and the .10 kill line. The red-team (data/tmp/handoff_20261121/redteam-editsearch.md) also found that its strongest supporting reads were not evidence. The np-series panel kept close analogues of the seeds, the "noisy" guide was nearly an oracle, and "selection, not reach" doesn't follow, because past depth 1 only oracle-like guides add products. This closes the design: guided local edits from database seeds don't reach absent truths often enough at deployable guide quality. It doesn't close the question. An absent-truth generator needs either a guide much stronger than today's predicted fingerprints, or seeds that are already near the truth. Any successor starts from the red-team's fixes (switch-distance families, the decoy guide, plausibility filtering) before spending GPU.
