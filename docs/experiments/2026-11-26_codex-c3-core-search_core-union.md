---
date: 2026-11-26
line: codex-c3-core-search
arm: core-union
status: completed
result: "Frozen writer+Omni+Forward union .21767 NP500 vs .21462 published and .05892 z_np vs .04689; Gate 0 55→70/267 NP500 both-miss exact cores; independent-formula Hop 2 finds four new NP500 truths, +.00089 fixed-slot MRR@25, and zero z_np truths."
topics: c3-absent-truth, generation, eval-protocol, shortcut-leakage
code: scripts/c3_core_search
scratch: data/tmp/c3_core_search_20261126
---

## Frozen experiment

On each of 500 NP500 and 204 z_np queries, compare the first
48 archived canonical v4_24k proposals with their union with
the first 48 CoreDecorator proposals under the same canonical
writer score. A fixed per-source cap prevents the larger
CoreDecorator archive from overwhelming the matched verifier
read. Common metric keys keep the frozen original writer
drawing and score. No candidate is inserted by using truth
labels. The prior whole-draw reach remains a separate ceiling.
These archives use supplied formula hypotheses. Reuse their
literal physical acquisitions and matched baseline ranking
protocol. Do not fit reader weights or ranking parameters.

Read clean Omni V4 and the terminal peak Forward-v3.1
likelihood. Expect greater MRR with the union under writer plus
Omni, with a primary gain over .21462 on NP500. Forward is a
new orthogonal control on both pools. Freeze equal-weight
RRF (offset 10), standalone and writer plus each reader, and
the three-way fusion. Preserve ordered canonical writer-score
slots while substituting generated ranks next to the same
DB decoys. Report exact-key reach, expected-tie MRR@25,
primary paired intervals and acquired truth contribution.
The native physical archives bind the acquisition prefixes.
Keep full query denominators and unsupported rows.

The clean .21462 reference used Omni V4. Legacy Kin2 has
165/171 exact truth exposure on its z_np audit slice.
TreeCross-v4 has nine eligible owner-copy scans across three
NP500 queries, broad veto overlap and no z_np qualification.
Exclude those weights from the primary gate. Forward peak
and Omni inherit the signed common guarded positive fit.
Report Forward fit-seen candidate identities separately.

Gate 0 freezes top-8 generated-core selections using the
orthogonal order, compares identical-cap static, generated,
and a fixed static/generated blend, and evaluates exact
single-anchor completion plus metric-key round trip on the
original v4@512 misses and the stricter both-generators miss
mask. Before seeing the gate, require at least five extra
exact witnesses on a both-miss panel or at least a two-heavy-
atom matched reduction with no material hit loss. Include
the writer order control. A blind formula replay must use a
separately declared label-free formula hypothesis. A
supplied-formula diagnostic is conditional and cannot
authorize a truth-formula-only blind claim.

## Work and resources

Pool CPU floor one small parquet pass and exact joins,
about 3 CPU-s, expect 5–20 CPU-s, .6 GiB anon, 2 GiB cap.
Native staging floor one shared graph/match input read per
distinct drawing and candidate acquisition. For at most
67,584 candidates before overlaps and roughly 220k physical
pairs, floor .028 CPU-h and 2.4 GiB anon. Expect .05–.18
CPU-h, 4.6 GiB anon under 6 GiB cap at four slots. Record
geometry, then reserve native scoring from matched receipts.
The Omni scan reads the same single count and a single set
of fixed-weight forward passes. Forecast 90–250 device-s
including 50–90 warm useful seconds, 6.5 GiB peak and
4.5 GiB anon. Forward staging uses the exact saved native
counts to tile 16 cells at a time and reads raw intensities.
Forecast .035–.12 CPU-h and 4 GiB anon. Forward scoring floor
scales the measured 20 warm GPU-s / 67,671 physical pairs.
Use priority 2 and reprice after staged geometry.

Gate CPU floor is one graph-cut pass per admissible seed
plus one exact truth/core witness per unique key, expected
.04–.15 CPU-h, floor .025, 2 GiB anon plus shared arrays.
Use at most four CPU slots and a 4 GiB cap. All heavy CPU
uses cpujob, all device work uses frozen mlq snapshots.

[Baseline](2026-11-26_codex-c3-rerank_frozen-proposals.md) ·
[CoreDecorator](2026-11-26_writer-analog_core-decorator-v1.md) ·
[Forward qualification](2026-11-26_forward-v3_c3-k16.md) ·
[TreeCross exposure](2026-11-26_gemini_treecross-v4-dualbi.md)

CPU 27395 found nonfinite canonical writer slots in the
frozen archive. Preserve their identities and null values.
Like the published comparator, score reassignment leaves
unsupported canonical slots fixed. The first attempt stopped
before writing any slate or entering native packing.

The sealed slate has 45,499 NP500 and 18,935 z_np selected
keys and 176,336 / 32,861 native physical pairs. No acquisition
is dropped. This is 83% of the earlier 251,253-pair Omni run
(300 wall seconds, 4.7 GiB process peak, 3.3 GiB anon). Budget
6m for the exact native count and score with cold shape variance,
6 GiB process VRAM and 4.5 GiB host at priority 2. The detector
reuses the same trained checkpoint and touches each physical
pair once during count and once during scoring.

27396 completed the staged geometry in 75 s and 2.93 GiB
peak anon. 27397 scored all 64,434 rows in 209 lease seconds,
5.3 GiB device and 3.6 GiB host peak. CPU 27399 reproduced
the published NP500 .2146195 paired canonical-slot fusion
and z_np .0468942. Expanded Omni fusion moves to .2134468
NP500 and .0511966 z_np. NP500 reaches 220/500 versus
189/500 with the original retained slate, including 26
truths missed by all 512 original draws. These 26
contribute +.006614 MRR, while the existing @48 truths lose
.008626 MRR, leaving the enlarged slate neutral overall.
The corresponding z_np reach is 24/204 to 25/204.

CPU 27400 staged Forward using counted geometry in 48 s and
.91 GiB anonymous memory. It kept 209,498 forward pairs in
2,030 exact tiled batches and identified 113 NP500 / 60 z_np
fit-seen candidate rows. The 67,671-instance endpoint took
58 seconds warm and reserved 2.50 GiB in its existing
C3 read. The 2,030 tiles at the earlier rate put the floor
at 85 useful GPU seconds. Budget six GPU minutes including
cache variance, 5 GiB device and 4 GiB host at priority 2.
The separate CPU gate uses the sealed Omni/writer order
for search, so Forward timing and results cannot steer
which generated sub-cores enter the audit.

## Gate 0 and Forward recovery

27402 sealed the CPU gate before truth adjudication. Exact
top-eight witnesses on original writer misses were 80→91 of
295 for NP500 and 39→37 of 179 for z_np with the mixed arm.
The stricter audit requires full formula and exact metric-key
reconstruction, so its static counts differ from the earlier
88/295 and 41/179. On both-generator misses, NP500 went
55→70 of 267 (+17, −2), with median remaining heavy atoms
14→13 (paired median change zero). Generated-only went to
62/267, writer-only stayed at 55/267. z_np went 39→37 of 178
and its paired remaining-heavy-atom median was unchanged.
NP500 clears the announced structural gate.

The desktop reboot between staging and GPU admission changed
the btrfs device field of all observed file identities from
33 to 55. 27401 failed closed before scoring. Recover only if
the full recorded inventory retains inode, size, mtime and
ctime, the mapping is one-to-one, and all available input and
output digests verify. Preserve the original manifests with
the receipt. Preflight both panel readers under CPU admission.
The recovery floor is one pass over stat records and existing
signed digests, expected <15 CPU-s with 2 GiB memory cap.
The scoring retry keeps the same geometry and budget.

CPU 27403 stopped at module import before touching inputs.
27405 validated the 33→55 remap and opened both staged packs
with the original strict readers in 5 s at .56 GiB anon.
GPU retry 27406 reuses the exact failed snapshot.

## Hop 2 protocol

Freeze a new formula for each physical query using the
median recorded-adduct neutral precursor mass and the
nearest catalogue composition within 20 ppm. Use no fitted
formula prior, label, exact structure key, or supplied-formula
fallback. Keep the whole roster. Admit only archived proposals
whose composition agrees with that independent request.
Those proposals came from a supplied-formula experiment,
so the test isolates label-free second-hop transfer from
that archive. Its reach cannot be treated as an end-to-end
blind writer benchmark.

Use the verifier-ranked generated-only K8 core bank, since
the historical static bank excludes true candidates using
held labels. This arm independently cleared the NP500
structural gate (+7 net both-miss witnesses). Decode 16 draws
per core with the existing checkpoint. Recover and deduplicate
exact formula and metric keys on CPU, exclude keys already
in the capped first-hop union, and score at most K16 additions
with the SHA-pinned Omni V4. The blind nomination order uses
number of represented cores, then draw support, then key.
Only after sealing all scores read full-panel exact-key reach,
generated MRR@25 and unchanged finite canonical-slot-budget
MRR@25 by ordering the same number of slots with Omni.
This slot comparison gives the incremental value of search
under the existing verifier. It does not imply canonical
writer probabilities for the new proposals. Predict 1–8
new NP500 exact truths and at most 2 on z_np, with ≤.01
incremental canonical-slot MRR@25 on either panel.

The CPU input floor is one acquisition metadata projection,
two binary-search neighbours per median precursor, and one
graph-cut pass on compatible seeds. Expect 10–45 CPU-s,
<1.5 GiB anon with 4 CPU slots and 3 GiB cap. Bind the measured
menu before any truth-based audit. Estimate actual decode
work from realized graph draws before GPU admission.

The fixed-slot read uses the additive Omni per-spectrum
likelihood for both hops. The full Omni score also has a
list-context residual, so comparing that score across two
independently scored slates could move candidates solely
because their list companions changed.

27409 sealed 791 NP500 and 504 z_np query–core pairs,
covering 99/500 and 63/204 queries with formula-compatible
predecessors. The decode minimum is 1,295 unique evidence
rows or fewer and 20,720 independent edit trajectories.
Deduplicate acquisition/context tensors to 162 query rows
on CPU. The earlier 132 s decode issued more than 360k draws.
Width and bank reduce that count by over 17×. Budget
12–65 device seconds depending on fixed model load and
tokens to stop, a 150 s lease, at most 4.8 GiB prior device
peak scaled to a 6 GiB declaration, and 4.2 GiB host.
Canonical recovery requires one edit replay per distinct
(core, edit program, formula) plus exact key reduction.
Expect <90 CPU-s, <2 GiB anon at four slots and 3.5 GiB cap.
Seal all generated results before opening truth labels.

CPU 27424 staged the 162 label-free query evidence rows
with no acquisition drops in 14 s and .75 GiB peak anon.
Use 32 query–core pairs per batch and 16 draws per pair
for the registered 20,720 total generation requests.

## Matched first-hop result

27406 completed all 64,434 candidates and 209,498 instances
with zero edge or hit overflows in 139 device-lease seconds,
3.7 GiB device and 2.8 GiB host peak. The peak gate ran with
shared device contention. The query-paired result is:

| C3 MRR@25 | NP500 | z_np |
|---|---:|---:|
| Original writer + Omni (published policy) | .21462 | .04689 |
| Union writer + Omni | .21345 | .05120 |
| Original writer + Omni + Forward | .21223 | .05640 |
| Union writer + Omni + Forward | .21767 | .05892 |
| Union DB-only oracle | .30409 | .10245 |

The same-policy three-way expansion adds .00545 CI95
[−.00474, +.01653] on NP500 and .00253
[−.00087, +.00844] on z_np. Relative to the published policy,
the paired deltas are .00305 [−.01594, +.02184] and .01203
[−.00354, +.02863]. NP500 archived-draw misses contribute
+.01319 in the three-way comparison, while the 189
previously retained truths lose .00895. Exact reach grows
189→220 and 24→25, while neither panel reaches its proposed
MRR target. Removing 113/60 fit-seen distractor rows
leaves .21707/.05888 on the union; neither panel loses a
truth key from this restriction.

The verification floor for the second-hop stage is at most
2,592 distinct candidate–query cells, one native count and
one additive likelihood evaluation per candidate acquisition.
At 99/63 eligible owners, worst case is 23,328 physical pairs.
Measure the realized native width and pairs before submitting
GPU work. CPU preparation reuses the native molstore, caps
at four CPUs and 3.5 GiB, and should need 10–40 CPU-s for
packing plus at most 90 CPU-s for canonicalization.

Independent review checked the actual formula→selection→core
pack chain and the loaded checkpoint's 52-token vocabulary
and cohort digest 9d905f2a… against its guarded writer pack.
The reader now enforces those checks and records physical
store and context array identities. Replay the same 162
evidence tensors on CPU and verify exact SHA-256 equality
against the decode input, retaining the first manifests.
Floor is one measured-query/context extraction. Use the
measured evidence job as the budget, about 14 CPU-s wall,
3 CPUs, .75 GiB anon and 2 GiB cap.

27426 decoded all 20,720 requests in 16 lease seconds at
2.3 GiB VRAM and 1.4 GiB anon. A future repeat of this exact
geometry should reserve 3 GiB device and 2 GiB host. 27432
repacked both evidence tensors with the strengthened
provenance guards and matched both decode input SHA-256s.

27431 finished exact formula/key reduction and native K16
packing in 96 s at 2.41 GiB anonymous peak. NP500 and z_np
produced 4,769 and 2,915 distinct exact candidates before
duplicate removal against earlier draws and the K16 cap.
16,669 of 20,720 draws passed exact formula validation
(81.2% NP500, 79.2% z_np). This yields 1,410 / 947 new
nominees and 5,977 / 2,407 unique physical pairs with zero
acquisition drops. Verification floor is one count and
one eval per 8,384 physical pairs, about 5–15 useful GPU-s.
For CUDA setup and shape variance, budget a 150 s lease,
4.5 GiB VRAM and 4.2 GiB anon cap at priority 2. The CPU
held read is one exact-key join and paired bootstrap,
forecast <5 CPU-s, .9 GiB anon and 3 GiB cap.

27434 completed both physical counts but reached the 150 s
cap after cold graph capture (107.8 s, three FX and AOT
misses, three compiled AOT entries saved) and before writing
any scores. Reuse signed counts and the same cached graph
geometry, model and snapshot. Preserve the empty failed
output directory. Allow a 210 s retry cap for contention
and CUDA capture variance at the original 4.5 GiB device
and 4.2 GiB host declarations.

## Final second-hop read

27435 scored every K16 nominee in order, using the same
checkpoint, physical acquisitions, and count geometry as
the preregistered read. FX and AOT both hit three of three.
Capture took 15.61 s and both panels' physical read took
2.44 s. The whole lease was 27 s, 2.3 GiB anon and 4.9 GiB
process VRAM. The 4.5 GiB reservation undershot the measured
peak. Use 6.2 GiB for a future exact replay. 27436 read the
sealed candidate and score tapes in 2.22 CPU-s with .82 GiB
anonymous peak.

| Full-denominator diagnostic | NP500 | z_np |
|---|---:|---:|
| Admitted queries with new scorable candidates | 97/500 | 63/204 |
| Exact reach with K16 additions | 220→224 | 25→25 |
| Previously unseen truths before / after K16 cap | 4 / 4 | 0 / 0 |
| Generated-only additive Omni MRR@25 | .14316→.14397 | .05290→.05255 |
| Matched fixed-slot MRR@25 | .13620→.13709 | .05140→.05125 |
| Delta CI95 | [−.00051, +.00326] | [−.00047, 0] |
| Previously issued top-25 truths evicted | 2 | 0 |

The four NP500 recoveries (640, 1057, 1497, 1899) are
absent from the full 512-draw writer and full exact-formula
CoreDecorator candidate archives. Generated sub-cores can
extend exact reach under an independently nominated formula.
The added coverage did not produce a material MRR gain,
and two existing successes fell out of the top 25. The
test covers the subset whose archived generation agrees with
the independent precursor menu. It gives no guarantee for
the remaining queries or for a blind end-to-end first hop.
All fixed-slot comparisons use matched additive Omni ranks,
so their absolute scores differ from the first-hop RRF
comparison. The original Omni endpoint's list term was zero
on both first-hop panels. Close this arm without promotion.

25 focused tests passed in CPU 27433. Exact label-free
canonicalization, order guards, fit cohort and vocabulary
binding, and fixed-slot capacity have regression coverage.

[First-hop metrics](../../data/tmp/c3_core_search_20261126/report/report.json)
· [Forward seal and remount provenance](../../data/tmp/c3_core_search_20261126/forward-prep/preparation.json)
· [CPU core witness gate](../../data/tmp/c3_core_search_20261126/gate-audit/audit.json)
· [Independent formula receipt](../../data/tmp/c3_core_search_20261126/hop2-formula/formula.json)
· [Replay evidence](../../data/tmp/c3_core_search_20261126/hop2-evidence-parity/np500_evidence.json)
· [Frozen replay recovery script](../../data/tmp/c3_core_search_20261126/rebind-forward.py)
· [Second-hop held read](../../data/tmp/c3_core_search_20261126/hop2-verification/report.json)
