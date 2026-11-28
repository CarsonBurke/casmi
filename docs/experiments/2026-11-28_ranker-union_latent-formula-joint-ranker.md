---
date: 2026-11-28
line: ranker-union
arm: latent-formula-joint-ranker
status: stopped
result: "Calibrated K128 W1 chemistry recall .635 vs .651 legacy-first (−.016 [−.030,+.002]); H1 paired proposal union reaches 109/154 vs 98 Top5, +.071 [.033,.114]. Full V4 fit stopped at the unchanged Physics budget."
topics: formula-adduct, neural-ranker, shortlist, eval-protocol, training-recipe, speed
parent: 2026-11-28_ranker-union_latent-formula-top5.md
scratch: data/tmp/ranker_union_20261128/latent-formula-joint-ranker/
---

## 2026-11-28 · Calibrated merge and learned exact-key ordering

First replay the signed five-lane V7 offers at total K128.
The primary calibration adds the original formula log-posterior
to the within-lane V7 log-softmax at the registered temperature 8.
The normalizer is over that lane's issued K128 prefix. Also
report additive V7 score divided by 8 without a lane normalizer
as a sensitivity. Apply the same global exact-key cap. Compare
the fixed result with ordinal Top5 and legacy-first V7 on the
complete signed W1 disjoint roster, using the six-cell board
chemistry weights. NP500 compares with the old blind Top3
and the same nominal Top5. Reuse the archived H1 K512
calibrated comparison at its registered lane normalization depth.
Predict the W1 primary calibrated merge will stay within .02
recall of ordinal Top5 and will trail legacy-first on H1 at
matched K128. The fixed allocation isolates neither formula
accuracy nor learned cross-formula structural ordering.

Then fit on exact K128 V4 slates issued by the five-lane
posterior-rank policy. Each producer has the same four signed
family/copy complements. Use the formula posterior and provenance,
V7 and Physics-v5 only. Preserve the independent 134-owner
stock selection role and the paired wrong-spectrum inputs.
The architecture reads query-centered candidate evidence with
attention and exact metric-key listwise loss. H2 stays sealed.

Serve the tested stock model on both the training-style Top5
slate and the same slate unioned with legacy-first V7 on H1.
Legacy-first remains an external control. The deployed union
has different rival distribution and width from the training
slate. Use the same model on both H1 slates and decompose the
MRR@25 difference into proposal and ranking changes. Predict
the union expands recall by at least .03 and the additional
truths add positive proposal MRR. Learned ranking of shared
truths could change in either direction.

The fixed calibrated read costs two streaming score allocations
over .58M lane rows and one paired family bootstrap per arm.
Expect 6–38 CPU-s, with a 4 CPU-s scan/aggregation floor, up
to 1.1 GiB anonymous, two CPUs, 2 GiB and 100 wall seconds
for W1 and 65 for NP500. No GPU. Inputs are the already sealed
offers and the original frozen panel roles.

### 2026-11-28 · Fixed calibrated read

| K128 panel | Within-lane normalized R | Additive V7 R | Ordinal Top5 R | Legacy-first V7 R |
| --- | ---: | ---: | ---: | ---: |
| W1 disjoint | .46351 | .45768 | .46527 | .48511 |
| W1 board chemistry | .63491 | .62675 | .64369 | .65123 |
| NP500 | .78200 | .77800 | .77600 | — |

The primary W1 chemistry recall delta against legacy-first
is −.01632 [−.03038,.00196] and the unweighted delta is
−.02160 [−.03222,−.01081]. The additive sensitivity improves
chemistry-weighted source-order MRR from .36114 ordinal
to .37830, +.01716 [.00642,.03021]. It remains below
legacy-first .40278 by −.02449 [−.04492,−.00433].
The NP500 additive sensitivity gains .03408 MRR
[.02058,.04777] over ordinal, alongside a .002 recall
difference [−.01207,.01620]. All intervals are paired
family bootstrap. On H1 the earlier calibrated normalized
read reached .64286 at K128 against legacy-first .69481,
with −.05195 [−.09617,−.01282], using K512 lane normalizers.

Keep legacy-first primary for serving and retain the higher
recall ordinal Top5 policy for OOF training. These fixed scores
compare proposal and allocation laws. They do not identify
formula accuracy as the sole limiting mechanism. CPU 29102
and 29103 used 2.65/.46 CPU-s and .969/.657 GiB anonymous.
[W1](../../data/tmp/ranker_union_20261128/latent-formula-joint-ranker/calibrated-w1.json) ·
[NP500](../../data/tmp/ranker_union_20261128/latent-formula-joint-ranker/calibrated-np500-k128.json) ·
[H1 archive](../../data/tmp/ranker_union_20261128/h1-multiformula/score-merge-read/manifest.json).

### 2026-11-28 · Full producer staging

Use each of the four deployed-family fold formula prefixes,
fresh V7 teacher and matching signed conditioned acquisition.
Reuse the exact K128 law and signed catalogue exclusions.
The three-part production encode pilot used 8.3 wall seconds
and 1.95 GiB anonymous. Each 60k-owner fold contains roughly
300k formula lanes and about 20 GiB paired slopes. Expected
GPU device work is 5–25 seconds per fold, with a 4 second
warm-trunk/replay floor. Allow four CPUs, 4.75 GiB queue host,
3.75 GiB gpuscope host, 4 GiB VRAM and 310 wall seconds.
Run at most two encoders simultaneously.

Replaying the wrong formula menu has the same full-menu
model work as the earlier Top3 projection. The old scoped
folds used 667–690 CPU-s and about 1.1 GiB anonymous.
Expect 630–850 CPU-s with a 600 CPU-s measured work floor.
Use four CPUs, 2.7 GiB and 430 wall seconds per fold. The
extra issued lanes add only the final fifth-order projection.

The Top5 K128 nomination pilot used 54.99 CPU-s and
27.39 scoring wall seconds for 960 owners, with 3.60 GiB
anonymous. Expect 2900–5000 CPU-s per full fold, warm replay
floor about 1700 CPU-s, and 1400–2600 wall seconds, with
5.5 GiB host and four CPUs for 3100 seconds. Stage complete
drawings and native manifests under a separate CPU lease.
The pilot took 28.88 CPU-s, including shared cache fills.
Expect 700–2800 CPU-s per fold, about 500 CPU-s warm I/O
floor, 2.1–3.2 GiB anonymous, two CPUs, 4 GiB and 2600
wall seconds for preparation plus scan and checkpoint proof.
Native execution is subject to the earlier budget decision.

Stage the independent Top5 stock Physics selection evidence.
Reuse the sealed 16268-key, 134-owner reserve. The analogous
Top3 reserve had 42463 right and 62372 paired terms. Expect
3–35 CPU-s for the bridge (3 CPU-s cached graph/receipt floor),
.7–1.3 GiB anonymous, two CPUs, 2.5 GiB and 90 seconds.
Expect 12–95 GPU lease seconds including cold launch and
2–8 active GPU-s, matching the earlier stock reserve probe.
Use two CPUs, 4.75 GiB queue host, 3.75 GiB scoped host, 4 GiB
VRAM and 145 seconds. Bind the same archived peak-source
ABI used by the previous exact cost probe. Only the right
selection likelihood enters the plateau loss.

### 2026-11-28 · Identity recovery and H1 serving proof

The first full-V4 staging and stock reserve attempts stopped
at the signed raw store. Only the 206-byte adduct vocabulary's
ctime had changed. Its bytes match the registered W1 acquisition
source SHA `154a3879e57401fd0c7229edbfcfa232cbde5903c299003a767072d74b0eadb6`.
Issue independent content-verified physical identity receipts
for the original V4 and native views. Preserve the other stat
checks. The native alias covers exactly the pre-existing device
mapping for this file. Re-admit the same stages using those
receipts and the exact old peak-feature kernel source.

Before learned scoring, seal the H1 Top5 and serving union
physical geometry. The previous 154-owner slates yield 16477
Top5 rows, 13823 legacy-first V7 rows and 19199 exact union
rows. The joined Physics archives cover 17447 drawings. The
remaining 1752 drawings have 20751 physical terms. Estimate
10–35 CPU-s for preparation and cached graph lookups, floor
about 2 CPU-s, .7–1.4 GiB anonymous, two CPUs, 2.5 GiB and
100 seconds. Use two CPUs, 4.5 GiB queue host, 3.5 GiB scoped
host, 3 GiB VRAM and 100 seconds for stock Physics dispatch.
Expect 15–65 lease seconds, with 1.4 useful GPU-s warm work
floor and 5–12 useful seconds with shape and source variation.
Assembly reads the three exact-scope Physics score receipts
and full-menu formula probabilities. Expect 3–14 CPU-s,
floor 1, .65–1.0 GiB anonymous, 1.75 GiB and two CPUs for
60 seconds. The measured set ranker read uses those exact
served and training-style feature rows.

Seal the six-channel FP16 feature ABI once independent
Physics scores land. Reserve assembly reads one 16k-row
producer tape. Expect 2–12 CPU-s with a 1 CPU-s cached
read/join/write floor, about .8 GiB anonymous, two CPUs,
1.75 GiB and a 50 wall-second cap. Score availability on the
reserve remains right-only. Formula provenance is the
original formula rank and log-posterior; the serving-only
legacy indicator is analysis metadata, since it is absent
from the training distribution.

The reserve assembler consumes a native session receipt. Wrap
the sealed count and score pair with the existing resume verifier
so no GPU work is repeated. The wrapper and assemble pass share
the small CPU lease budget above.

### 2026-11-28 · Sealed held geometry and stop decision

The signed W1 C1/C2 slice has 974 owners. The exact formula
is present in the first five on 901 owners. Their per-lane
K128 offers contain 809 truth keys, of which the ordinal
global cap retains 797. This separates misses already in the
formula menu, within-lane V7 retrieval and global allocation.
W1 C3 exact catalogue hits remain excluded. On NP500, the
analogous full-cohort counts are 431/401/388 over 500 owners.

H1 Physics completed all 1752 uncached drawings and the
read sealed both exact feature slates. Their shared candidates
retain the same drawing and producer values. The union reaches
109/154, .70779, against 98/154 Top5 (.63636) and 107/154
legacy-first V7 (.69481). Paired family bootstrap gains are
+.07143 [.03333,.11392] and +.01299 [.00000,.03311] in proposal
recall. The comparison changes the rivals and cap opportunity
seen by the model. It measures structure reach only, since
no learned checkpoint scored either geometry. The independent
stock Physics reserve was sealed and the tested exact K128
packer accepts the three-producer ABI.

The lead retained the one-hour native lease cap and stopped
the full V4 arm. Three short V7 encoders sealed. The remaining
fold staging and nominations were cancelled, and no full-fold
Physics tape or learned checkpoint was produced. The lead
redirected ranking work to clean Writer candidates on the
incumbent W1 recipe. H2 remained sealed.

[H1 feature seal](../../data/tmp/ranker_union_20261128/latent-formula-joint-ranker/h1/features/manifest.json) ·
[H1 proposal comparison](../../data/tmp/ranker_union_20261128/latent-formula-joint-ranker/h1/proposal-support.json) ·
[Independent stock features](../../data/tmp/ranker_union_20261128/latent-formula-joint-ranker/reserve/plateau-features/manifest.json).
