---
date: 2026-11-28
line: ranker-union
arm: matched-formula-stack
status: stopped
result: "Appending legacy formula V7 K128 raises the fixed blend from .370 to .385 MRR on chemistry-weighted W1 (+.016 [.009,.023]), and .424 to .503 on H1 (+.079 [.031,.137]). Fixed blend NP500 SwapGuard fails rho .13843."
topics: neural-ranker, formula-adduct, retrieval-recall, shortcut-leakage, eval-protocol, speed
scratch: data/tmp/ranker_union_20261128/matched-formula-stack/
---

## 2026-11-28 · Before the fit

Experiment approved by lead ed97bc12 after the measured legacy
Stage-1 cost. Use the same label-free measured precursor formula
picker and identical top-three hypothesis allocation for fit,
selection and held serving. Preserve formula scores' original
full-window denominator. Issue one bounded V7 slate, deduplicate
by exact metric key, and retain source-rank and formula provenance.
Apply the C3 catalogue embargo before top-K. Legacy enters only
as a separately evaluated fixed union on the held reads. Admit
clean generated offers only after their checkpoint, reference and
issuance ancestry qualifies. H2 stays sealed.

Fit on all 240,400 V4 owners through the four signed family/copy
complements, preserving an empty slate where no formula or rival
support exists. Use query-centered V7 log-likelihood and rank,
formula-posterior evidence, native isotope Physics-v5 and stock
monoisotopic Forward-v4.0. The independent plateau roster has 134
owners. Train exact-key listwise set attention to selection plateau
and measure a real V4 epoch under 720 seconds. Report W1 masked,
H1 and NP500 proposal and ranking contributions, panel MRR@25
against active-v7 on matching co-observed controls, board chemistry
weighting and SwapGuard. Keep the two serving policies distinct
in the scoring receipts.

Predict V4 formula R@3 near .971 (already measured in the
four-fold formula study). The H1 stock blind R@3 was .922.
A distinct K128 three-formula catalogue allocation is likely
near .65–.70 recall on H1 compared with .695 for V7 on the
archived first legacy formula. Ranking should recover substantial
loss among shared offers. Predict positive stock-Physics lift
against the V7 source order on H1; the prior same-slate read was
+.387 MRR@25 on a different nominee menu. No positive delta over
the full served release is assumed before matched controls exist.

Choose a common K from real cap/throughput diagnostics. Measure
scoring work by true physical candidate/acquisition terms and
avoid whole-fold materialization of transient V7 score geometry
where exact shards can be resumed. A right-only tape does not
qualify as the matched shuffled-spectrum view. Price and verify
right and wrong roles, all score routes and held control preparation
before admission. No ground-truth formula substitutes for a missing
blind parent, and no old fit weights score their own fold.
[Formula fit record](2026-11-28_ranker-union_formula-picker.md) ·
[Previous fixed-cap H1 read](2026-11-28_ranker-union_joint-formula-slate.md) ·
[Stock Forward complements](2026-11-28_ranker-union_forward-crossfit.md).

### Top-three census and V7 profile admission

Recount exact catalogue work from the first three entries of the already
signed formula tapes. This takes one formula-group lookup per distinct
hypothesis and one vectorized reduction over actual recipient scan counts.
The five-formula census took 5 s of lease wall and .35 GiB peak anonymous
memory. Expect 3–12 CPU-s (floor 1.2), .3–.8 GiB anonymous and zero GPU.
Reserve two CPUs, 1.5 GiB and 45 seconds including cold cache variance.

Profile paired V7 parts 0, 31 and 62 against the complete fold-0 resident
bank. Each view has about 8,600 formula lanes in the selected parts. The
fold has 60,941 recipients and 182,358 formula lanes, with 59,278 paired
recipients and 177,436 paired lanes. Each full view requires 318 padded
spectrum-context and 953 formula-head batches at width 192, before output
hashing. The physical bank needs 126 MiB before indices and model state.
The three profile parts write approximately .53 GiB. Estimate 6–30 GPU-s
of repeated work, 20–180 s including cold compile and admission, and up
to 2.4 GiB anonymous and 3 GiB device. Reserve four CPUs, 3 GiB process
memory, 4 GiB device and 300 seconds. This measures the real path under
the complete physical bank and cannot seal the fold or yield a held read.

CPU 28817 counted 1,459,104,629 V4 drawing comparisons over 719,471
blind hypotheses. The right-view physical pair bounds at K32/64/128/512
are 21,626,393 / 43,101,319 / 85,578,836 / 330,613,494. Each of
240,400 owners had at least one formula. The census used 2.18 CPU-s,
.47 GiB anonymous from the in-job scope and no GPU.
[Signed census](../../data/tmp/ranker_union_20261128/matched-formula-stack/top3-census.json).

### Catalogue eligibility and held preparation

The lead approved using the declared V7 inventory as it exists for V4 and
the independent plateau reserve. Neither has an imposed catalogue-absence
class. The W1 rehearsal keeps its signed pre-top-K exclusion of all 739 C3
exact keys. The future clean-Writer arm will randomly assign 39% of fit
queries to simulated C3 and apply the same exact-key and copy-closure
embargo to both the writer's training inventory and the ranker's offers.

Materialize the existing signed V4 and reserve owner roles once for
nomination and training. Check both manifests, the physical route digest,
owner disjointness and the catalogue generation. One projected sort and
two key-sized writes are the minimum, about 1 CPU-s and 30 MiB of key
data. Allow 2–8 CPU-s and .5 GiB peak anonymous with two CPUs, 1.25 GiB
and 45 seconds. The packed exclusion flag records the imposed embargo
policy. Naturally absent keys cannot enter the catalogue nomination.

Prepare signed exact held geometry for K512 issuance, which permits a
prefix grid without rescoring the catalogue. The preflight matched all
physical qids, bags and full scan lists to the archived stock stages.
W1 uses 4,282 scans, 5,093 formula lanes and 8,286,419 drawing comparisons;
H1 uses 1,997 scans, 455 lanes and 337,638 comparisons; NP500 uses 3,569
scans, 1,495 lanes and 1,142,535 comparisons. Three W1 recipients have
empty formula menus and remain in the denominator. Preparation takes one
projected scan/menu join and source receipt verification per panel, at
an estimated 5–18 CPU-s per panel (floor 2 CPU-s) and at most 1.1 GiB
peak anonymous. Prepare panels sequentially in one two-CPU job with
1.5 GiB and 100 seconds. No held spectra are scored in this job.

The signed V4 catalogue role job 28823 verified 240,400 fit and 134
independent selection owners, and wrote all 240,534 explicit policy flags.
The preparation scope used .22 CPU-s with .70 GiB peak anonymous. Held
jobs 28821 and 28824 emitted all three physical plans. The first job
completed W1 and exited on a panel-name mismatch before H1 or NP500.
The second used the exact H1 and NP500 identifiers and verified both.

Encode the three held panels in one bounded GPU lease after the fold-0
V7 profile. The work comprises 2,364 unique spectrum trunks and 7,043
formula heads over shared packed evidence, with a projected 231 MB of
FP32 score slopes. Predict 10–40 GPU-s for the active work (floor roughly
10 GPU-s), at most 2.5 GiB anonymous and 3.5 GiB device. Allow 120 s for
startup and cache variance. Use a 4 GiB queue cap, 3 GiB process cap,
4 GiB device and two CPUs. Keep the held label files out of encoding.

The V7 profile is job 28831, followed by held encode 28832. They
occupy one lease sequence between Forward folds 0 and 2, while
Forward folds 1 and 3 remain the other sequence. Jobs 28815,
28825 and 28792 were cancelled before start when the sequence changed.

### Nomination profile admission

Run the exact joint ordinal frontier at K128 on the paired fold-0
parts 0, 31 and 62. Together they contain 2,880 queries, 8,613
formula lanes and 18,435,286 right-view drawing comparisons.
Grouped formula access visits 11,821,660 distinct row positions
before splitting large formula buckets. Retain at most 295 MB of
scored drawing winners for adaptive exact key resolution. The
joint frontier initially probes at most 362,492 keys compared
with 703,844 independent per-lane offers. Masked or invalid keys
and aliases can extend the frontier. Score the wrong view only
for the resulting issued drawings. The earlier H1 independent
path used 293.66 CPU-s for 104,546 offers. Allow .3–.8 CPU-h,
with an approximate .08 CPU-h floor for cached dot products,
exact-key reads and receipts, 4.5 GiB host, four CPUs and 1,100 s.
Report actual key work, paired draws and peak anon.

Run the held H1 K512 native path first because its 455 blind lanes
have 337,638 drawing comparisons and known 73,344 per-lane offers.
The matching archival 753-lane five-formula path took 84.5 s,
293.66 CPU-s and 1.23 GiB anonymous. Expect 95–210 CPU-s, with
25 CPU-s as the hot exact-key and scoring floor, 30–85 s wall and
up to 1.45 GiB anonymous. Reserve 3 GiB, four CPUs and 115 s
for scoring, fixed ordinal issuance and the signed prefix read.
The cap read uses a second sealed truth ledger and preserves the
full cohort. It is a proposal and source-order diagnostic.

### Independent plateau preparation admission

Prepare the identical blind Top3/K512 cap grid for the 134 independent
reserve owners and 364 physical scans. Reuse signed V4 donor inputs and
verify the stock formula selector has no owner, scan or family overlap
with the reserve. The minimum is one 364-scan query projection and
the shared donor keyed lookup. Expect 8–32 CPU-s (floor 4 CPU-s),
.6–1.5 GiB anonymous, two CPUs, 2.5 GiB and 75 seconds.
Use the reserve and physical throughput to select a common K.

### Component measurements and further admission

CPU 28834 prepared all 134 independent recipients and 400
hypotheses in 17.66 scoped CPU-s and .97 GiB anonymous. GPU 28831
completed the paired V7 profile at .86 GiB reserved and 2.33 GiB
peak anonymous. Admission and bank setup were .88 s and 1.23 s.
The first right batch included 87.36 s of compile and execution.
The subsequent paired parts took .240 and .229 s for GPU replay
and .098 and .510 s to write and hash. First-touch compilation
dominated this scope. Held encode 28832 finished W1/H1/NP500 in
24.96/9.79/4.38 s measured per panel, including repeated setup.
These are 5090 timings for V7 encoding only.

CPU 28837 issued 362,492 exact candidate keys across 2,880 real
owners and scored wrong spectra on 354,461 fixed candidates. It
read 356,061 key rows in one lookup, used 444.35 scoped CPU-s and
4.04 GiB peak anonymous, and finished in 154 s. Key lookup took
106.92 s, fixed wrong scoring 13.93 s and all score work 148.21 s.
Unlike these cold V4 samples, held H1's existing keys were warm.
[V7 encode profile](../../data/tmp/ranker_union_20261128/matched-formula-stack/v7-profile/profile.json) ·
[V7 nomination profile](../../data/tmp/ranker_union_20261128/matched-formula-stack/nomination-profile/profile.json).

The exact native H1 read (CPU 28841, .86 GiB anonymous) reproduced
the archived Top3 lane reissue on all 154 owners. Top3 R@32/64/128/256/512
was .403/.506/.584/.701/.773. V7 on the first legacy formula had
R@128 .695 and R@512 .831. The Top3 deltas were −.110 [−.180, −.047]
and −.058 [−.122, −.007]. V7 source-order MRR@25 fell from .189 to .122,
Δ −.067 [−.109, −.032], with −.032 attributable to coverage changes
and −.035 to ordering of jointly supported truths. The intervals are
paired 95% family bootstrap intervals (143 families). The tested
Top3 recall at K128 missed the registered expectation. Physical
observation widths can differ under transfer. H1 and NP500 formula
inference used more than three scans on 148/154 and 203/500 owners,
and W1 on 370/1,713. V4 fit and reserve use up to three scans.
[Native H1 read](../../data/tmp/ranker_union_20261128/matched-formula-stack/held/h1-k128/native-prefixes.json) ·
[Paired archive read](../../data/tmp/ranker_union_20261128/matched-formula-stack/held/h1-k128/archived-pair.json).

The lead retained the picker-only match for training and evaluation
arm (a). A second serving arm (b) explicitly adds the measured-release
first legacy formula to those picker lanes and uses the same fitted
ranker. Compare both on the same held queries to measure the train/serve
shift. The fixed legacy candidate union remains its own arm. Formula
selector replacement is outside this experiment.

For native paired scoring, first inspect one K64 prefix of the exact
fold-0 part 0. It has 960 owners, up to 339,520 paired candidate/scan
terms and 61,440 distinct drawings. Read the exact existing MolStore
and drawn graph rows without filling. Expected 2–18 CPU-s from one
shared-index lookup and the signed row reduction (floor 2 CPU-s),
1.5 GiB peak anonymous, 2.5 GiB cap, two CPUs and 60 s. That census
sets the budget for any missing physical records and the first exact
count-and-likelihood GPU profile.

### Four-fold V7 and reserve encode admission

The measured warm paired 960-owner parts took .23–.24 s for
V7 and .10–.51 s to seal the result. The computational minimum per
fold is about 15 GPU-s for 318 spectrum batches and 953 formula
batches per view. Expect 15–22 s of V7 replay, 7–35 s for the
part writes and digests, and cold setup up to the measured 90 s.
Reserve 3.4 GiB host process, 4.5 GiB queue, 3 GiB VRAM, four CPUs
and 210 seconds per fold. Shards are individually sealed and resumable.
They use about 11 GiB per fold before nomination and preserve the
same top-three formula tape regardless of the selected K. The four
encodes run in the existing two serial GPU chains behind Forward.
The reserve encode uses 134 spectrum trunks and 400 formula heads.
Expect 1–8 GPU-s of active work, floor .3 GPU-s, 2.2 GiB anonymous,
2.5 GiB VRAM and 60 s including warm-cache setup.

GPU jobs 28844–28847 cover the four exact V7 complements. Job
28848 encodes the independent reserve after folds 1 and 3.

CPU 28843 checked the real first K64 prefix, with 336,559 paired
physical terms and 60,184 exact drawings. There are 22,296 missing
fragment records and zero missing drawn graph rows. The census took
1.81 scoped CPU-s and .76 GiB anonymous. The first preparation
attempt stopped before reading the cache because it used the wrong
fold-field name. Regenerate only the 22,296 missing records into the
existing MolStore. The earlier two-worker H1 fill reused drawn graphs
and verified its records. Estimate 75–200 CPU-s, floor about 30 CPU-s
for cached graph reads and fragment packs, .95–2.4 GiB anonymous,
.55–1.2 GiB additional persistent fragment records. Declare 3.25 GiB,
two CPUs and 270 s. Both exact native producer requests share the
same drawing bridge.
[Cache census](../../data/tmp/ranker_union_20261128/matched-formula-stack/native-profile-k64.cache-census.json).

The W1 and NP500 right-view K512 native reads use 8,286,419 and
1,142,535 drawing comparisons. At most 2.61M and .77M lane offers
could require key lookup before catalogue, mask and within-lane caps.
H1's warm reread took 4.96 s for 73,344 lane offers. The cold V4
frontier checked 356,061 keys and took 106.92 s for key resolution.
Allow W1 400–2,800 CPU-s (cached floor 70) and NP500 95–1,000
CPU-s (cached floor 25). Reserve 5 GiB for four CPUs and 1,050 s
on W1, and 3.5 GiB for four CPUs and 420 s on NP500. Report exact
prefix recalls against frozen physical denominators. These reads
keep all signed C3 embargoes and contain only V7 source-order MRR.

CPU 28849 sealed the shared 960-owner native profile bridge without
creating any new drawn graphs. The fill reused all 22,296 cached
drawn graphs, used 45.13 CPU-s and 2.15 GiB peak anonymous, and
completed in 42 s wall including startup. The output contains 60,559
exact nominee keys and 336,559 paired physical terms.

Count and score both physics producers on this real shared shard.
Profile each exact matching law with one warm-session entry point.
The archived H1 Physics-v5 job counted 576,125 terms with 409.95M
matching path/peak positions and scored the same terms at 1,138
likelihood tiles. Scaling gives about 2–3 sampled useful count GPU-s
and 7–14 sampled useful scoring GPU-s as shape-reference floors.
Expect 18–45 s count and 40–115 s scoring, 25–90 CPU-s and up to
3.2 GiB anonymous per producer. Allow 250 s each for setup and stock
monoisotopic compile variance. Reserve 4.5 GiB queue host, 3.75 GiB
GPU-scoped host, 4 GiB VRAM and two CPUs. These are real-path scorer
measurements, with the K64 profile excluded from model fitting.
[Native shard](../../data/tmp/ranker_union_20261128/matched-formula-stack/native-profile-k64/manifest.json).

The smaller native profile can use the available device admission while
the remaining Forward fold waits on a larger lease. It is queued as
28859, replacing unstarted 28852. Fold 2 retains its queued job and
downstream dependencies and waits while the smaller profile is admitted.

Replay wrong-spectrum formula evidence on the exact same 960 recipients
and signed original Top3 lanes. The picker keeps recipient precursor,
adduct and all hypotheses inside the full 20 ppm window. The native
comparison clips each paired peak set at the lower raw precursor and
returns null when no slot provides usable peaks. Compare the recomputed
right formula probabilities against the signed archive. The first
960 owners include 933 assigned partners and 27 unmatched. Original
full folds used 434–454 CPU-s for 4.28–4.42M hypotheses. Forecast
15–55 CPU-s (floor 11), .9–1.5 GiB anonymous, four CPUs, 2.6 GiB and
100 seconds including cold native code.

For W1, read whole-roster K128/512 proposal and source order with the
existing .16/.45/.39 class mix and the six-cell kaggle-v8 chemistry probe.
Use 5,000 paired family resamples to compute 95% intervals for each
absolute estimate. Expect 3–12 CPU-s (floor 2) and .8–1.25 GiB anonymous
from one projected key join and the small resampling reductions. Use a
two-CPU, 1.8 GiB scope with 60 seconds. Both weights describe the
catalogue-only control while W1 has the prescribed absences.

### W1 and NP500 proposal reads

On NP500 (500 owners), picker-only catalogue R@128/R@512 was
.736/.780 and fixed V7 source MRR@25 was .324. CPU 28850 finished
in 197 s with 1.28 GiB anonymous. The W1 disjoint right-view issued
on 1,710 of 1,713 owners and reached 778 truths at K128 and 838 at
K512. All 739 C3 truths remained excluded from catalogue issuance.
One excluded C3 owner also had no formula menu. W1 fixed source
MRR@25 was .235 [.218, .254]. CPU 28861 verified the following
family-bootstrap recall estimates in 2.66 scoped CPU-s and .73 GiB
anonymous. The chemistry probe and class mixture are distinct.

| W1 disjoint weight | R@128 | R@512 | Source MRR@25 |
| --- | ---: | ---: | ---: |
| Unweighted | .454 [.430, .478] | .489 [.466, .513] | .235 [.218, .254] |
| .16/.45/.39 class mix | .488 [.468, .507] | .522 [.503, .539] | .249 [.228, .270] |
| Kaggle six-cell chemistry | .621 [.598, .641] | .645 [.624, .665] | .360 [.318, .400] |

[W1 weighted receipts](../../data/tmp/ranker_union_20261128/matched-formula-stack/held/w1/catalogue-weighted.json) ·
[NP500 native prefixes](../../data/tmp/ranker_union_20261128/matched-formula-stack/held/np500-k128/native-prefixes.json).

CPU 28860 used all 933 assigned formula-pair owners and preserved
the 27 unmatched owners. It replayed 2,620 usable paired spectra,
verified the frozen right prefix on every paired owner, and returned
2,794 wrong formula ranks for the original 2,874 issued Top3 lanes.
The job used 13 s wall and .82 GiB peak anonymous.
[Conditioned formula](../../data/tmp/ranker_union_20261128/matched-formula-stack/native-profile-k64/formula-wrong/prediction.json).

### Full conditioned formula admission

The 960-owner replay used 11.62 scoped CPU-s for 53.69M counted
lattice partitions. Run the four admitted owner folds on those same
roles, keeping the fixed right formula lanes and independently scored
wrong probabilities. Scaling the actual traversal gives about 740
CPU-s per fold. Allow .68–1.45k CPU-s per fold, with 600 CPU-s as
the initial traversal floor, .9–1.6 GiB anonymous, and 3 GiB cap.
Run two four-CPU jobs each streaming two folds with a 1,200-second
attempt cap. The output remains K-independent. For the whole-spectrum
control, recompute V7's ordinal rank using the wrong formula rank and
posterior on the fixed issued rows. On the 960-owner profile that
adjustment changes 36,408 V7 ranks across 786 owners.

### Stock native dependency admission

Stock Physics-v5 and Forward-v4.0 checkpoint and raw physical admission
verify the H1, NP500 and W1 right views against the original archive.
The independent plateau stock audit checked every V4 fit scan against
family and copy routes, then bound 134 distinct outside owners and
364 right scans. Its signed null pairs cover 54 owners and 158 scans.
The stock held right-only receipts cover H1 154/1,997, NP500 500/3,569
and W1 disjoint 1,713/4,282 owners/scans. The raw and fixed NP500 gate
views still require separately sealed inputs.

Prepare the exact H1 native Top3 K128 fixed shelf for a stock component
read. The prior source read measured 15,639 offers and 218,130 physical
terms. Approximately 3,144 drawings were missing fragment records in
the earlier cache view. Reuse existing graph and fragment stores
and fill only missing records. Expect 8–60 CPU-s (floor 7),
.75–1.8 GiB anonymous, two CPUs, 2.5 GiB and 110 seconds to allow cold
digest and cache variance. This bridge supports a component diagnostic
without choosing the ranker's K or tuning its fit.

CPU 28868 sealed 15,639 exact rows across 15,021 native drawings on
the 154 H1 owners. It filled 3,143 fragment records, all from existing
drawn graphs, in 6.27 scoped CPU-s and .76 GiB peak anonymous.
The signed full native job includes 218,130 drawing/acquisition pairs
per producer. Run stock isotope and monoisotopic count and score in
one serial two-CPU GPU lease. Scaling the same physical count and
likelihood work gives floors of 1–2 and 5–10 sampled useful GPU-s
per producer. Expect 12–45 s count, 30–95 s score, 20–85 CPU-s and up
to 3 GiB anonymous per producer. Allow 400 seconds combined for two
native graph and model setups with 4.5 GiB queue host, 3.75 GiB
scoped host and 4 GiB VRAM. These are component measurements on
the same fixed H1 keys and do not select a ranker.

The real V4 paired attempt 28859 stopped before CUDA in the native
physical peak bank. It detected a mismatch between the requested
slot coordinates and the archived native peak/scan representation.
The remaining Forward fold was released at once. Diagnose the
failed coordinate proof before rerunning paired scoring.

On the 5,305 signed right and wrong slots, all retained scans and per-scan
peak counts agree with the independent native14 store. Absolute offsets
differ on 5,297 slots because the physical and native14 stores pack into
separate arrays. Each view must read from its own offsets and preserve
the shared row lengths. This leaves the underlying measured arrays and
control allocation intact.

Job 28871 will compare the two stock likelihoods with the V7 source
order on the H1 K128 shelf. Separately, score the K512 reserve prefix
grid once its 400 lanes are encoded. The reserve has 659,003 drawing
comparisons before the cap. Expect 45–250 CPU-s, a 20 CPU-s exact
cached floor, up to 1.75 GiB anonymous, four CPUs and 3.5 GiB.
Allow 175 seconds for the first-touch keys and receipt publication.

The complete measured fold reads 28866 and 28867 verified all 240,400
owners and all 236,124 right-prefix comparisons with signed partners.
The conditioned picker scored 706,768 original Top3 lanes over
236,094 owners and 668,068 usable paired scans. Thirty assigned
partners had no usable peaks under the picker's own lower-precursor
filter. Their formula features stay null in the conditioned read.
For their V7 ordinal comparison use equal allocation across the
existing fixed menu, with chemical formula text breaking formula ties.
Wrong V7 likelihood and both native wrong likelihoods still use the
original measured partners. The four folds used 667–690 CPU-s each
and 1.05–1.12 GiB anonymous.
[Full conditioned picker](../../data/tmp/ranker_union_20261128/matched-formula-stack/formula-wrong-full/).

The NP500 raw permutation reuses an original right acquisition bag
verbatim for each recipient. The exact 500 right qid/scan ordered
roles match the archived guard. Reindex the fixed source-order
read through the signed donor map to measure the raw-permutation
baseline. This requires only a join over the nominee rows and 500
recipient roles. Expect 2–10 CPU-s (floor 1) and less than .95 GiB
anonymous. Reserve 1.65 GiB, two CPUs and 45 seconds, zero GPU.
Fixed-right Spearman still requires its own wrong-spectrum evidence.

CPU 28875 verified the 500 official raw donor assignments. At K128
the original source-order control had MRR@25 .324 [.290, .360].
The donor reassignment issued zero exact recipient truths, so raw
permutation recall and MRR both measured .000. Its ranking is
uninformative about retention of evidence on the fixed right shelf.
The scope used .12 CPU-s and .59 GiB peak anonymous.
[Raw NP500 control](../../data/tmp/ranker_union_20261128/matched-formula-stack/held/np500-k128/raw-source-permutation.json).

### Freeze the common K

The independent 134-owner reserve reached 109/117/119/121 exact
truths at K64/128/256/512, corresponding to .813/.873/.888/.903.
Freeze K128 for the first matched fit. This recovers eight extra
reserve truths over K64 and misses the four added by quadrupling
the maximum width. The measured V4 physical pair bound nearly
doubles from K64 to K128 and quadruples from K128 to K512.
The held external cap grids remain diagnostics. CPU 28878 finished
the reserve in 57 s, using 1.18 GiB peak anonymous.
[Independent cap read](../../data/tmp/ranker_union_20261128/matched-formula-stack/reserve/native-prefixes.json).

Issue exact K128 on the complete paired V7 fold slopes using
two-part catalogue blocks. A typical fold needs about 349–388M
drawing comparisons and at most 7.8M issued keys. The measured
2,880-owner profile used 444 CPU-s including first-touch exact
keys and bounded wrong-score replay. At its rate a 60k-owner
fold takes about 9.25k CPU-s. Allow 7–12k CPU-s, with an approximate
1.8k CPU-s warm exact-scoring floor before first-touch key work,
four CPUs, 5 GiB host and 4,400 seconds per fold. Open folds 1
and 3 first because their complete V7 slope receipts are ready.

The K128 plateau prep uses the same graph bridge and roughly
40k right terms and 18–20k null terms. Predict 5–30 CPU-s (floor 4),
.7–1.4 GiB anonymous, 2.5 GiB, two CPUs and 80 seconds. Keep
the same signed stock source, two peak views and exact drawings.

### First paired native feature shard

Project the first complete native K64 profile into the four exact
ranker feature tables. Read the original nomination and formula
receipts, both native scoring manifests, and their fixed drawing and
owner rows. Estimate 2–8 CPU-s (floor 1.2), under 1.05 GiB anonymous,
two CPUs, 1.75 GiB and 55 seconds. Do not add the profiled cap to the
actual K128 training tape. This is a production geometry and pairing
check before the full native pass.

The complete K64 shard has 336,559 paired physical terms for each
producer. Physics-v5 used 19.53 seconds to count and about 69 s to score
497 tiles, with 105.82M matched edges. Forward-v4.0 used 14.13 seconds
to count and about 46 s to score 497 tiles, with 44.79M edges. The scopes
reserved 1.79 and 1.31 GiB device respectively. Both consumers read the
same exact 60,559 candidate keys. The score sessions took 72.0 and 47.5
scoped CPU-s. First-touch file-backed memory caused frequent reclaim
under the 4.5 GiB queue cap. The first assembler run rejected the boolean
paired scope encoding. Read the format's actual field and retry against
unchanged sealed scores.

### Training width and native cost gate

The lead rejected the projected 21 GPU lease-hours for both native
K128 passes. Use the agreed training width K40 with the first 32 found
keys and eight label-free sampled keys from ranks 33–512. Serving
keeps the full ranked shelf. This sampling introduces a training and
serving width difference and retains exposure to deeper competitors.
Both full K128 CPU nomination jobs stopped when this change arrived.
The reserve still gives the independent inference depth diagnostic.

The current V4 roster yields at most 53.87M paired physical terms
per engine at K40. The lead's full-tape budget is at most one GPU
lease-hour for both engines. At full width this requires an aggregate
rate near 29.9k engine terms/s across count and likelihood. Current
shard throughput scales to about 6.6 lease-hours at K40 before a
larger geometry or warm reuse profile. Measure fragment/peak
staging before fitting, and report the limiting operations if the
one-hour budget remains outside the exact path's reach.

### Fixed H1 component read

The completed stock score sessions on the exact 15,639-row H1 K128
Top3 slate permit a paired estimate of ordering alone. Score neither
new candidates nor alternative formulas for this read. Verify each
native request, drawing map and output digest. Compare V7 source,
Physics-v5 and Forward-v4.0 and a predeclared equal-weight average
of the two likelihoods after query-standardization. Use the signed
154-query H1 roster and 143 families. Expect 2–10 CPU-s (floor 1.5),
.7–1.15 GiB anonymous, two CPUs, 1.6 GiB cap and 50 seconds.

On the same 154 H1 queries and 15,639 drawings, source V7 MRR@25
was .122, Physics-v5 .424, Forward-v4.0 .418, and their equal-weight
query-standardized mean .424. Since candidate support is fixed,
the mean's +.302 [.232, .374] over source order is entirely ranking.
The mean differs from Physics by −.00018 [−.022, .021], using 95%
paired family intervals. This read measures a standalone component
diagnostic on the Top3 shelf. The exact native feature assembly also
sealed all 60,559 K64 profile rows across the four sources in .21
scoped CPU-s and .68 GiB anonymous.
[H1 scores](../../data/tmp/ranker_union_20261128/matched-formula-stack/held/h1-k128/native-k128/read.json) ·
[Paired feature shard](../../data/tmp/ranker_union_20261128/matched-formula-stack/native-profile-k64/features/manifest.json).

### Pinned likelihood profile admission

Reuse the first two complete K64 count receipts, exact 336,559 physical
terms per producer, and the original canonical 497 score tiles. Replace
the per-tile pinned allocation and separate peak transfer with one
fixed-size asynchronous graph/native14 ring. Sample CUDA copy and
warm graph replay with events and collect CPU collation and host queue
times. Expect 70–130 s combined from the original 115 s scoring scope
and cold setup variance. Allow 240 seconds, two CPUs, 5 GiB queue host,
4.1 GiB GPU-scope host, and 4 GiB VRAM. The original score scope had
frequent cache reclaim at 4.5 GiB. Compare physical rows and scores
against the original receipts. At the old count rate (33.67 s combined
per 336,559 terms), counting alone projects to 1.50 lease-hours at
the K40 upper bound. This run measures the score path separately.

### Formula-only native count profile

The current shared gathered-store path constructs all packed drawing
columns per count tile. Counting uses two of those columns, the formula
and its mass. Retain the same physical universe, shape, native search,
and stable per-drawing mass order. Read only those two existing cached
arrays, so no graph code or fragment remapping is repeated for count.
Profile the unchanged signed 336,559 terms for both laws and compare
edge arrays and maximum capacity exactly. Expect 10–28 s combined
from 364 canonical count tiles, with 4–10 useful GPU-s as the existing
shape-based floor, 12–32 CPU-s and less than 2 GiB anonymous.
Allow 120 s with two CPUs, a 4.5 GiB queue cap, 3.75 GiB process cap and
3 GiB VRAM. Both measurements are scored separately from the full tape.

### Measured native throughput and parity

Jobs 28891 and 28898 completed on the unchanged signed K64 proposal
part. Pinned scoring reduced the observed combined likelihood scope
from about 115 s to about 42 s, with 497 tiles each. It staged 4.02 GB
per producer, waited 12.39/14.75 s for the host ring, and averaged
23.80/20.54 ms device replay across 19 warm sampled tiles per
producer. These were shared-device measurements. All fixed drawing
and missingness roles matched. The maximum likelihood difference
was 1.94e-6, one right score in each producer changed its FP16
rounding, and no per-query ordinal rank changed.

The formula-only count reproduced the exact keys, edges and bounds.
It took 25.43/18.98 s in its leases, against 19.53/14.13 s for the
original count. Keep the original count for production. The measured
timings confound resource contention with implementation. Faster
likelihood plus original count projects about 3.4 shared GPU
lease-hours at K40. The warm replay events alone project roughly 59
minutes for both likelihoods at the observed tile geometry and load,
before counting, host staging or I/O. The full-tape one-hour gate remains
unmet. Report that bound before admitting the full tape.
[Measured parity and timing receipts](../../data/tmp/ranker_union_20261128/matched-formula-stack/native-profile-k64/pinned-parity.json) ·
[Formula-count implementation](../../data/tmp/ranker_union_20261128/matched-formula-stack/native-profile-k64/formula_only_countstore.py).

### Approved one-time tape, serial fold issuance

The lead accepted the measured one-time K40 cost after the faster
likelihood profile. Issue each physical V4 fold in turn and fit the
set ranker as each complete sealed fold lands. Keep the full independent
K128 selection shelf and evaluate with the separately specified full
serving shelves. Treat one-to-three-fold checkpoints as intermediate
training artifacts. Reserve the full V4 speed gate and release claims
for four-fold coverage. Continue measuring the count-path cost.

The stock plateau bridge contains 15,480 rows and 62,372 paired
physical terms. Score both stock producers on that fixed geometry so
the independent early-stopping read can use their right likelihoods.
Predict roughly 2–8 sampled GPU-s for count and likelihood per
producer, 10–45 s wall after startup, 15–60 CPU-s and 2.6 GiB peak
anonymous both individually. Allow 240 s for cold setup and capture,
two CPUs, 4 GiB queue host, 3.2 GiB process host and 3 GiB VRAM.

Profile exact sampled training issuance on fold-0 part 0, preserving
global V7 source ranks 1–32 and eight uniformly sampled absolute ranks
within 33–512. Match the right menu and make the deterministic sample
without query labels, then score its fixed wrong rows. The signed part
has 960 owners, 2,874 measured formula lanes and 5,889,060 catalogue
draw comparisons. Up to 461,109 exact issued keys may be needed for
the global K512 ordering. This part already resolved 119,945 at K128.
Expect at most 38,005 retained candidates, 37,040 paired draws,
200–550 CPU-s (cached floor 20–55), 65–180 s wall, four CPUs,
5.5 GiB memory and 240 seconds. Reprice the complete first fold from
the actual key count and cache misses. Resume under exactly the same
sampling policy and source-rank coordinates.

The stock plateau score job 28900 completed both signed native laws.
Publish only the exact right values from 42,463 right-view terms on
all 134 reserve owners, since training selection reads right loss.
Bind the real native checkpoints, source recipe and ancestry, and mark
the wrong spectrum fields null throughout selection. Expect 3–12 CPU-s
(floor 2), .55–1.0 GiB anonymous, 2 GiB, two CPUs and 35 seconds.

CPU 28905 sealed 15,480 exact reserve rows across the four stock
features with separate per-producer ancestry. The measured scope
used .42 CPU-s and .80 GiB anonymous.

CPU 28902 retained 38,005 of 461,109 absolute K512 offers and
evaluated 37,040 fixed wrong draws. It resolved 454,779 frontier key
rows, with 99.87 s in that stage, and used 399.63 CPU-s and 3.51 GiB
peak anonymous over 129 lease s. Apply the same single-part frontier
to the complete 60,941-owner fold 0. Scaling 5.89M to 387.54M drawing
comparisons and the measured per-part rate gives about 25.4k CPU-s
before cache reuse. Expect 16–29k CPU-s (warm geometry floor 1.8k),
up to 4.6 GiB anonymous and the same four CPUs. Declare 5.5 GiB and
9,600 seconds for unequal query parts and cold-key variance. Reuse
the existing metric-key store and stream each part to its own seal.

Prepare the sampled pilot's graph bridge at the absolute rank cap 512
and actual 40-key width. It addresses at most 38,005 draws and about
211k physical candidate/acquisition pairs. Predict 12–85 CPU-s
(floor 5), .8–2.3 GiB anonymous, 3 GiB queue host, two CPUs and 130 s.
Use the measured physical term count to price the complete fold.

Fold 0 is running as CPU 28907. The source proof preserves absolute
right rank positions for the sampled neighbours. In the conditioned
view, reorder the same rank slots using the wrong V7 and formula
scores, so the distribution of absolute rank positions does not expose
whether a row came from the right or wrong view. Stock selection remains
right-only. Later stages can warm-start a strictly larger fold set only
when the previous fold features and the independent plateau score tape
match by digest. The external scorer requires all four fit folds.

The sampled pilot bridge verified 38,005 rows and 210,796 actual
paired candidate/acquisition terms. Its 37,839 exact drawings needed
3,192 shared fragment records and zero fresh graph parses. CPU 28906
used 4.93 scoped CPU-s and .86 GiB anonymous.

Interleave formula-only and original counting on that unchanged
sampled part, with the native session and device graph held across
four passes per producer. Use the same source conditions, candidate
rows, and exact isotope/monoisotopic search in every pass. Compare all
keys, edges and bounds. Exclude each method's first touch separately
when reporting warm timings. Expect 80–200 scoped wall s including
two first-touch timings, 70–240 CPU-s, roughly 25–55 sampled useful
GPU-s, and 2.3 GiB peak anonymous. Allow 300 seconds with two CPUs,
4.5 GiB queue host, 3.75 GiB process host and 3 GiB VRAM. This
checks the original one-shot negative result under nearer conditions.

GPU 28916 reproduced identical counts and bounds across the interleaves.
Warm formula-only versus original wall seconds were 5.72 versus 8.29
for Physics and 6.19 versus 4.13 for Forward. Keep the common original
count path pending a clearer gain on occupied-host wall time. Warm
scoped CPU seconds decreased from 7.99 to 3.40 and 7.45 to 3.10,
respectively. The scope peaked at 1.87 GiB anonymous.

Build the fold 0 measured-owner ancestry from the signed V4 routes,
three native fitting receipts, the V7 scratch fit and source calibration
proofs, and the existing independent stock selection exposure. The
bound independent V7 role audit also covers structural rivals and
spectral donors against the held fold. A separate structural check
found 44 Fold 0 rival drawings sharing a scaffold with 19 selection
owners. These owners' measured spectra and copy groups were outside
the fits. Treat reserve metrics as selection diagnostics and report
held-panel results separately. Predict 2–15 CPU-s (1.5 CPU-s floor
for reading and joining the signed tables), 0.6–1.4 GiB anonymous,
two CPUs, a 2.5 GiB host cap and 50 wall seconds.

CPU 28917 sealed all four fold 0 measured-owner ledgers and the
checked V7 scratch chain, using 1.50 CPU-s and .96 GiB anonymous.

Prepare all sampled Fold 0 parts and build the two signed native
session requests after nomination 28907 succeeds. Roughly 64 parts
at 4.93 CPU-s each gives a 315 CPU-s warm floor before cache fills.
Allow 315–4,200 CPU-s for variation in first-touch fragment rows,
cache writes and reads, two CPUs, up to 2.6 GiB anonymous, a
3.75 GiB cap and 3,100 seconds. Exact emitted and physical widths
come from the signed nomination and scan geometry.

Score the Fold 0 physical tape after preparation. At roughly
13.5M paired terms per producer, the 336,559-term paired pilot
projects about 3,040 wall seconds for both engines. Device events
project about 880 useful GPU-s over the two engines, with the balance
mainly feature collection and matching. Allow 4,100 seconds in the
shared lease, two CPUs, a 5.5 GiB queue host cap, a 4.5 GiB GPU-scope
host cap and 3 GiB VRAM. Both sessions reuse the pinned buffer path.

Preparation 28918 and native scoring 28919 wait on their immediate
predecessors. Assemble and pack after both producers finish. The full
formula replay is loaded once. The combine and pack passes hold
bounded batches over the candidate tables and preserve the full
60,941-owner denominator. Budget 75–280 CPU-s, with a 35 CPU-s floor
for digest verification, Parquet decode/encode and writing the FP16
tape. Expect 1.1–2.4 GiB anonymous. Allow two CPUs, a 3.5 GiB host
cap and 300 wall seconds.

Fit Fold 0 to the independent exact-key loss plateau after the pack
is sealed. Expect no more than 69 MiB of resident feature, label and
index tensors, about 957 steps per epoch across training buckets and
3–15 useful GPU-s per epoch. Allow an additional 200–450 wall s for
initial compilation and graph capture, 150–600 CPU-s, 2.4 GiB
anonymous and up to 2 GiB VRAM including allocator space. Admit two
CPUs, 4 GiB queue host cap, 3 GiB GPU-scope host cap, 3 GiB VRAM
and 900 seconds. Report measured warm epochs and GPU-busy share
on the actual subset. The four-fold epoch requirement is measured
only after the full V4 pack.

The pack is queued as 28920 and the first plateau fit as 28921.

Complete the stock right Top3 K128 inputs on W1 and NP500. The
sealed W1 donor-disjoint slate contains 203,733 exact rows and
514,496 right drawing/acquisition terms across 1,713 owners. NP500
has 49,763 rows and 331,815 terms across 500 owners. H1's stock
likelihood scores are already sealed. Prepare W1 and NP500 with
the signed held scope and shared fragment store. Predict 30–230
CPU-s and .9–2.3 GiB anonymous, with a floor of 15 CPU-s for reading,
joining and writing the fragment mapping. Allow 185 wall seconds,
two CPUs and a 3.75 GiB cap.

The two held panels total 846,311 right terms per producer. The
native paired pilot projects about 190 scoped wall seconds and
55 useful GPU-s for both likelihood engines, before first touch.
Declare 370 wall seconds, two CPUs, a 5.5 GiB queue host cap,
4.5 GiB GPU-scope host cap and 3 GiB VRAM. W1's masked catalogue
truths cannot re-enter during physical scoring.

CPU 28923 sealed both stock preparations using 36.71 and 65.46
CPU-s for NP500 and W1, respectively. Peak anonymous was 2.17 GiB.
GPU 28924 scores them. The new held feature exporter checked all
15,639 previously scored H1 drawings against the exact stock
receipts, preserving the 154-owner roster.

For the second serving policy, append the first legacy formula's
V7 K128 lane to the intact picker Top3 K128 slate. Preserve the
Top3 drawing on a shared metric key and retain each added
drawing's actual lane rank, stock V7 likelihood, and full-window
picker rank and posterior when available. This permits up to
256 distinct keys. These are the same producer channels used
in the first policy. Fit only on the Top3 training tapes.

The held proposal read recovered 19 additional H1 truths and
73 additional W1 donor-disjoint truths; all 739 W1 C3 catalogue
exclusions held. H1 recall moved .584→.708, paired delta .123
[.065,.191]. W1 moved .454→.497, delta .043 [.033,.053].
W1 class-weighted recall moved .488→.541, delta .053 [.038,.069].
Chemistry-weighted recall moved .621→.674, delta .053 [.035,.074].
The additional widths are 2,344 H1 and 40,809 W1 exact rows.
See the paired 5,000-family bootstrap in
`matched-formula-stack/held/{h1-k128,w1}/legacy-delta-proposal.json`.
The NP500 result requires a label-free legacy nomination receipt.

Score only the appended rows and reuse the first policy's stock
features on every shared drawing. The H1 and W1 increments have
29,148 and 97,738 physical right terms. Native bridge prep has
about a 4 CPU-s warm floor. Predict 10–65 CPU-s, 1.2–2.3 GiB
anonymous and at most 95 wall seconds, two CPUs and 3.5 GiB host
cap. Score the two native engines in about 28 scaled wall seconds
plus four first touches. Predict 9–15 useful GPU-s, 50–110 CPU-s,
2.3 GiB anonymous and 2.3 GiB VRAM. Allow 160 wall seconds, two
CPUs, 4.75 GiB queue host cap, 3.75 GiB GPU-scope host cap and
3 GiB VRAM. The output supports the paired ranker read once the
four-fold checkpoint seals.

GPU 28924 hit the 370-second two-panel limit after sealing both
NP500 producers and all W1 Physics scores. W1 Forward's first
499,900-term count is sealed and its score is incomplete. The
shared lease peaked at 2.9 GiB anonymous and 3.6 GiB VRAM.
Resume W1 Forward from the signed count, followed by its
14,596-term tail. Feeder work is forecast at 35–130 CPU-s,
device work at 28–50 GPU-s and total wall at 105–190 seconds
including model and graph cold start. Allow 230 seconds, two
CPUs, 5.5 GiB queue host, 4.5 GiB GPU-scope host and 4 GiB VRAM.
The append preparation 28926 sealed both increments. Its
original dependent lease 28927 skipped. Use a 250-second ceiling
for the replacement to account for the four measured cold
starts under contention.

Resume job is 28928 and append scoring is 28929.

Build the two NP500 SwapGuard inputs with the archived official
raw donor assignment. The independently nominated perm slate
can reuse the exact donor's stock right feature rows because the
served raw bags are byte-bound to the archive. The fixed-slate
rho instead needs all 49,763 unchanged right drawings with
337,844 raw donor terms per native producer. Keep the recipient's
three unchanged blind V7 formula prompts, feed donor spectra and
archived permutation analogue context, and use the original donor
formula posterior where a fixed lane is in its measured window.
Absent formula evidence stays null. For the V7 ordinal alone,
give absent lanes zero allocation mass when a lane is supported
and use equal masses and lexical tie-breaks otherwise. Record
the fixed-slate estimate separately from a recipient-conditioned
or an independently shuffled control.

Prepare the exact raw native and V7 requests in 6–40 CPU-s
(4 CPU-s floor), up to 2 GiB anonymous, two CPUs, cap 3.5 GiB and
70 wall seconds. The full raw fixed replay adds roughly 180
GPU-lease seconds before cold-start variance. Allow 300 seconds
for both native producers and the stock V7 encoder, expect 45–100
useful GPU-s and 120–300 CPU-s, 3.2 GiB anonymous and 3.6 GiB VRAM.
Use the existing pinned stock endpoints under 5.5 GiB queue host,
4.5 GiB GPU-scope host and 4 GiB VRAM.

CPU 28932 sealed those 49,763 drawings, 337,844 terms and 1,437
formula lanes. The old NP500 raw archive uses qid as the bag alias.
Its qids and signed scans match the served physical donor assignment
despite that alias differing from some held K128 bag IDs. Native
replay permits reuse of a signed donor bag across recipients and
retains unique scans within each bag. The 3,618 assignments address
2,796 distinct acquisitions. GPU 28933 is queued for the sealed
inputs. A full independent shuffle uses a fixed label-free cycle of
all 500 raw bags and includes queries with empty donated output.

After the resumed first arm and the append scores seal, assemble
the five held feature tapes and both exact unions. Reuse scored
Top3 rows and preserve append provenance in the analysis tape.
For the fixed NP500 permutation export, count out-of-window
formula features as missing and retain the held metric keys and
drawings. Expect 12–85 CPU-s (floor 5) and 0.8–2 GiB anonymous
for each of the two assembly stages, two CPUs, a 3 GiB cap,
and 95 wall seconds.

The export jobs are 28935 for right panels and both menu
appends, and 28936 for raw NP500 fixed evidence. W1 Forward
recovered both scorer parts in 28928 from its sealed count.
The paired held comparison also reports each stock likelihood
score and their equal-average within-query standardized
blend. It uses the same drawings within each policy. Compare
the blend between policies with the same 5,000 paired family
resamples and report the proposal and ranking terms. No fitting
or new features enter this diagnostic. Predict 12–45 CPU-s
(6 CPU-s floor for read, sorting, and resampling), about
1 GiB anonymous, cap 2.5 GiB and 80 wall seconds with two CPUs.

CPU 28935 sealed the complete right feature tapes and both exact
menu appends. CPU 28938 used 5.45 scoped CPU-s and .66 GiB
anonymous for the fixed expert read. The fixed likelihood blend
with the legacy formula append gains MRR@25 on W1 and H1. The
newly proposed truths drive the gains. The additional rivals
slightly hurt the ranking on queries supported by both policies.

| Panel and weighting | Top3 blend | Append blend | Paired delta, 95% CI | Proposal | Ranking |
|---|---:|---:|---:|---:|---:|
| W1 donor-disjoint, chemistry | .36964 | .38529 | +.01564 [.00858,.02298] | +.01912 | −.00347 |
| W1 donor-disjoint, .16/.45/.39 | .33812 | .36113 | +.02302 [.01259,.03480] | +.02563 | −.00261 |
| W1 donor-disjoint, plain | .33469 | .35447 | +.01978 [.01300,.02683] | +.02125 | −.00147 |
| H1 | .42399 | .50335 | +.07936 [.03073,.13704] | +.08593 | −.00657 |

On the original Top3 NP500 slate the blend is .45889
[.41907,.49750], against V7 .32438, paired delta +.13451
[.09349,.17506] entirely from ranking. On W1 with chemistry
weighting, the same fixed-slate ranking contrast is only
+.00985 [−.03696,.05920], compared with +.09969 [.08207,.11719]
unweighted. Chemistry weighting changes the ordering diagnostic
by about .09. The outputs are
`matched-formula-stack/held/{h1-k128,np500-k128,w1}/native-control-read.json`.
These results apply to an equal-weight expert control on the
stock slate. The learned ranker and release comparisons are pending.

GPU 28933 and CPU 28936 sealed the complete NP500 fixed raw donor
features. The fixed Physics/Forward blend scores .45889 right,
.000 official raw perm, .000 on the independent bag shuffle, and
.04359 on the unchanged right drawings with donor spectra. Fixed
median rho .13843 across 497 usable qids exceeds .12. Three qids
have undefined rho. This tests the fixed likelihood blend; the
learned ranker's guard remains open. See
`matched-formula-stack/held/np500-k128/native-blend-swapguard.json`.

### 2026-11-28 · Isolate the NP500 raw fixed-slate dependence

Run the same 500-qid official raw perm and fixed-right comparison
for Physics and Forward individually. Also subtract their candidate
means within each issued physical formula before ranking and recompute
the standalone arms and the equal-weight blend. This changes only
between-formula score offsets. It preserves ordering within any formula
with two candidates and turns singleton evidence into zero. Predict that
at least one constituent exceeds .12 and that within-formula centering
moves the blend rho by up to .03. Report the right MRR change, raw
permutation and undefined-rho count with the same exact drawings.
The work reads five small signed projections and runs a few candidate
ranks, about 4–20 CPU-s, under .9 GiB anonymous and zero GPU.

Read the exact incumbent Stage2-v5.3 capped-prior archive on the
same 1,713 donor-disjoint W1 queries. Apply the catalogue C3
mask while retaining qualifying generated rows, and report the
same ordinary, .16/.45/.39 and chemistry-weighted MRR and coverage.
Restrict the first append test to exact physical draws supported by
incumbent evidence. Report its coverage and nonoverlap explicitly.
Expect the audited incumbent to beat the .385 chemistry fixed blend.
The inexpensive archive join should need 10–45 CPU-s and 1.1 GiB.

Compare the legal incumbent's exact archived query-level RR to the
fixed Physics/Forward blend on the append shelf, by W1 class and
on the chemistry target as a sum of class contributions. Use the
same 1,713 owners and 5,000 paired family resamples. Predict that
the absent-catalogue C3 class explains at least half the chemistry
gap, with some residual C2 loss. This read requires only signed
scores and the incidence metadata, about 3–15 CPU-s and .8 GiB.

Both native engines miss the .12 rho gate. Physics raw/highest
value is .12462, Forward .16192 and their blend .13843. Centering
within each exact formula yields .14663, .15517 and .15545.
The overall blend's right MRR drops .45889→.43805. On the same
493 usable observations, raw blend rho .13754 rises to .15545.
Within-formula correlations cannot change under translation.
`matched-formula-stack/held/np500-k128/native-engine-rho.json`.
[Per-drawing null calibration](2026-11-28_ranker-union_native-candidate-null.md).

| W1 donor-disjoint class | n | Incumbent own shelf | Fixed append | Incumbent gap, 95% CI |
|---|---:|---:|---:|---:|
| C1 | 67 | .70958 | .47234 | .23724 [.16247,.31706] |
| C2 | 907 | .85883 | .63458 | .22425 [.19858,.25147] |
| C3 | 739 | .36029 | .00000 | .36029 [.31815,.40644] |

The chemistry-weighted .42254 gap [.38176,.46149] decomposes
into C1 .02581, C2 .22754 and C3 .16919. C2 supplies 54% and
C3 40%. The C2 gap on queries whose truth is already drawn is
.19901 weighted MRR [.16076,.23548], so fixing C3 alone does
not address the dominant reached-query gap. Under class weights
the gap is .27939 and C3 contributes .14051.
`matched-formula-stack/held/w1/incumbent-class-gap.json`.
[Incumbent shelf replay](2026-11-28_ranker-union_incumbent-shelf-replay.md).

### 2026-11-28 · Close the wide fit

The lead shelved the V4-wide set-ranker fit after the
[incumbent-plus comparison](2026-11-28_ranker-union_incumbent-plus.md).
MLQ 28918–28921 were cancelled before their first attempts.
No legacy Stage 1 crossfit was started. The clean Writer V5
ranking and route audit use separate C3 evidence.
