---
date: 2026-11-28
line: ranker-union
arm: latent-formula-top5
status: stopped
result: "K128 Top5 V7 vs legacy-first recall: H1 .636/.695 (−.058 [−.105,−.014]), chemistry-weighted W1 .644/.651 (−.008 [−.025,+.016]); NP500 Top5 vs Top3 .776/.736 (+.040 [.020,.060]). Exact Physics-v5 paired tape projects 7.1 GPU lease-hours from the profile, above the one-hour training-tape budget."
topics: formula-adduct, neural-ranker, shortlist, retrieval-recall, eval-protocol, speed
parent: 2026-11-28_ranker-union_formula-picker.md
scratch: data/tmp/ranker_union_20261128/latent-formula-top5/
---

## 2026-11-28 · Five formula hypotheses per structure slate

Use the stock 47-column MS2 formula-posterior recipe for the
held transfer read and its four signed fresh complements for V4.
The previous H1 result was 151/154 at five versus 150/154 for
legacy first. The difference was .00649 [−.01935,.03378].
H1 has only 154 owners and cannot by itself establish a gain.
Check W1 donor-disjoint and NP500 on their full signed families.
The isotope/lattice scorer's separate negative read used a
different model and does not supply this posterior.

Run V7 in each of the top five formula lanes. Deduplicate by
exact metric key and cap the union globally at K128 under
the existing posterior/rank proposal policy. Keep each
candidate's original formula log-probability for the
query-centered set ranker. The formula remains an input
the model can trade against structure evidence. Legacy-first
V7 at the same total K is an external control. W1 retains its
739 C3 exclusions. H2 stays sealed.

The earlier H1 archive already measures the same K128, K256,
and K512 posterior-rank proposal policy. Reuse it with
its signed timing. Predict the W1 Top5 K128 delta against the
old Top3 V7 will be within .03 recall and that first-legacy-formula
V7 will remain ahead. Predict NP500 Top5 K128 will improve by
less than .03 over old Top3. NP500's historical analogue
shortlist uses the true formula and is not a blind legacy
comparator. Read the NP500 formula and proposal denominators
on the exact 500 signed owners and state that scope.

Prior W1/NP500 Top3 K512 used 5093/about 1500 lanes and
8.29M/1.14M drawing comparisons. W1 Top3 K128 took 11.66 s
encode and 74.65 s CPU scoring. Estimate Top5 W1/NP500 prep
at 1–8/1–6 CPU-s, floor roughly 1 CPU-s, under .9 GiB anon,
two CPUs, 1.5 GiB and 60 s. Expect 13–35/6–25 GPU-s, floors
about 6/3 GPU-s for the shared spectrum trunk and batched
formula heads. Use 2 CPUs, gpuscope 2.5 GiB host and 2 GiB
VRAM with 105/75 s caps. Expect 320–1700/70–600 CPU-s
for exact K128 scoring and paired reads, floors 85/25 CPU-s
for dense comparison and key reads. Allow four CPUs and
3.5/2.5 GiB, and 660/245 wall seconds. Expected anonymous
peaks are 1.7/1.1 GiB. A separate OOF fit budget depends
on the exact shortlist and producer profiles.

[Formula posterior result](2026-11-28_ranker-union_formula-picker.md) ·
[Earlier matched slate read](2026-11-28_ranker-union_matched-formula-stack.md).

### 2026-11-28 · Exact V4 cost check

Use fold-0 parts 0, 31 and 62 for the same measured physical
roles as the earlier Top3 V7 A/B. Profile exact Top5 slopes
and measure one K128 nomination part using the measured
right and fixed wrong V7 inputs. It retains the original
full nominal shelf because these are training rivals. If the
full learning tape exceeds the registered one-hour native
GPU lease budget, report the measured limiting path.

The earlier paired probe ran 2364 physical trunks and 7043
formula heads, with 87.36 s first-touch compile and .23–.24 s
warm encode plus publication per part. At five lanes expect
about 11,800 formula heads, 2–10 useful GPU-s across the three
parts (1–2 GPU-s floor), 80–195 scoped wall seconds including
cold compilation and 2.4–3.1 GiB anon. Allow two CPUs, 3.75 GiB
gpuscope host, 4 GiB VRAM and a 275 s cap. Prior Top3
part 0 performed 5.89M dense comparisons and read 119945
keys at K128. Predict Top5 part 0 6–11M comparisons and
at most 122880 emitted K128 rows. Expect 120–520 CPU-s
(floor 25–55 CPU-s), up to 2.8 GiB anonymous, four CPUs
and a 4.5 GiB cap with 220 wall seconds. The old fallback
uses sampled K40 from K512 and is kept separate.

Price the Physics-v5 production count and likelihood on the
same complete V4 probe part, with the exact signed wrong
drawings. The 960-owner mask and partner law are unchanged.
Expect about .6–.68M paired terms, bounded by per-owner
native shards of 500000 terms. Prior K40 prep staged 210796
terms in 4.93 CPU-s after a warm cache. Allow 15–220 CPU-s
for cached graph resolution and fragment fills (floor 9),
.8–2.2 GiB anon, two CPUs, 3.25 GiB and 240 wall seconds.
On the earlier Physics paired shard with 336559 terms the
count and likelihood were priced at tens of seconds. Expect
130–250 lease seconds here including setup, 35–80 useful
GPU-s (floor 35) and 100–350 CPU-s. Allow two CPUs, 4.75 GiB
queue host, 3.75 GiB scope, 4 GiB VRAM and 330 seconds.
Scale the measured occupied lease to the V4 paired scan
counts, and show the one-engine budget separately from the
earlier both-engine estimate. This is an exact execution-cost
profile rather than a partial model fit.

Prepare the independent Top5/K128 plateau slate on the same 134
measured owners and 364 acquisitions. The old Top3 preparation
took 17.66 CPU-s. Price parsing the same roster, formula posterior,
and cached donor projections at 12–40 CPU-s (4 CPU-s floor),
about 1 GiB anonymous, two CPUs, 2 GiB and 80 wall seconds.
Price V7 at 8–25 GPU-s with a 3 GPU-s floor, a 2.5 GiB host
scope, 2 GiB device and 75 wall seconds. The old slate had
15480 rows. Price exact K128 nomination and issuance at
10–105 CPU-s, floor roughly 6 CPU-s, up to 1.3 GiB anonymous,
four CPUs and 2.5 GiB for 115 seconds. This is a stock inference
slate, independent of every ranker fit fold.

### 2026-11-28 · Sealed formula and structure proposal reads

The exact raw formula posterior top-five accuracy was .98052
[.95706,1.00000] on H1 (154 owners, 143 families), .92820
[.91553,.94058] on W1 disjoint (1713 owners, 1460 families), and
.86200 [.83000,.89200] on NP500 (500 owners, 485 families).
Chemistry-weighted W1 is .94024 [.92879,.95103] against .94193
for archived first, paired delta −.00169 [−.02285,.02530].
The raw/archived W1 precursor-policy difference remains part
of that comparison. NP500 top-one and top-three are .670
and .808. The old stock posterior's exact V4 excluded-fold
top five is 236808/240400 (.98506).

| Matched total K128 | Top5 V7 R@128 | Top3 V7 R@128 | First-legacy-formula V7 R@128 |
| --- | ---: | ---: | ---: |
| H1 | .63636 | .58442 | .69481 |
| W1 disjoint | .46527 | .45417 | .48511 |
| W1 board chemistry | .64369 | .62131 | .65123 |
| W1 board class mix | .49948 | .48816 | .53148 |
| NP500 | .77600 | .73600 | — |

The paired H1 Top5 minus legacy-first V7 gap is −.05844
[−.10494,−.01351] at K128 and −.01299 [−.04516,.01370]
at K512 (.81818 versus .83117). Fifty-three H1 keys whose
formulas are in the first five miss the K128 slate. The
chemistry-weighted W1 Top5 margin against legacy-first V7 is
−.00754 [−.02547,.01559] at K128. Top5 gains .02238
[.00773,.04288] against Top3 on chemistry-weighted W1 and
.04000 [.02004,.06024] on NP500. The release class-mix
sensitivity gives W1 legacy-first delta −.03200
[−.04897,−.01672]. All intervals are paired family bootstrap.
The full W1 C3 mask covers 739 owners, of whom 738 have a lane.
None of the 739 contribute a catalogue truth hit. NP500's
paired comparator is the previous blind Top3 slate.

Fixed source-order MRR@25 on chemistry-weighted W1 is .36114.
The delta against legacy-first V7 is −.04165 [−.06461,−.02011],
contributed by −.00699 from proposal and −.03466 from ranking
among shared truths. NP500 reaches .32547, +.00109
[−.00106,.00322] against its Top3 comparison. The extra
formula reach improves the fixed-depth slate against Top3
without a reliable V7 source-order MRR gain.

On local 5090 jobs 29077 and 29080 V7 encoded 8438 W1 and
2480 NP500 formula lanes in 9.33 lease seconds each.
CPU nomination took 116.87 and 64.66 wall seconds. The
archived H1 five-lane execution used 753 lanes, 20.84 encode
seconds and 79.83 nomination seconds at K512. These are
component measures, with local cache and startup behavior.

[H1 archive](../../data/tmp/ranker_union_20261128/h1-multiformula/read/manifest.json) ·
[W1 read](../../data/tmp/ranker_union_20261128/latent-formula-top5/w1/read.json) ·
[NP500 read](../../data/tmp/ranker_union_20261128/latent-formula-top5/np500-k128/read.json).

### 2026-11-28 · Exact V4 profile so far

GPU 29082 handled 14318 formula lanes over three paired parts
in about 8.5 scoped CPU-s and 8.3 scoped wall seconds.
First right encoding took 5.06 seconds. Warm right and wrong
per part each took .032–.034 seconds plus publication. Peak
anonymous memory was 1.95 GiB and peak VRAM .80 GiB.
CPU 29084 resolved 119679 distinct key rows in one batch,
issued 120636 K128 rows, and scored 117837 paired V7 drawings.
It used 54.99 CPU-s, 27.39 seconds in scoring, 7.19M dense
comparisons, and 3.60 GiB anonymous. A linear all-V4 projection
from this part is about 3.8 CPU-hours for exact nomination.
CPU 29087 prepared 671808 paired native terms and filled
25885 missing fragment records from the existing drawing
cache. No graph parse was required. It used 28.88 CPU-s and
2.04 GiB anonymous. CPU 29085 first rejected the incorrectly
named part argument. GPU 29088 rejected the stale mount
identity, and 29093 uses the existing signed device rebind.

### 2026-11-28 · Native training cost and independent slate

The remote mount rebind fixed the archived file identities.
A later serving optimization had also changed the SHA of the
module containing the registered peak-feature law. The strict
sidecar loader correctly stopped. Replay worktree commit
77283a9b uses the exact archived module SHA
`bf6ef382a044f0cdab425aef267301ac7348ee15b1d6f6471b1982104e18d91a`
with the current native evaluator. It verifies the original
sidecar manifest and evidence before scoring.

GPU 29095 sealed the first 499808 Physics-v5 terms. Its profile
summary then stopped because the scorer stores `score_profile`
rather than `stats`. GPU 29097 verified and kept those sealed
bytes, scored the remaining 172000 terms and signed the
complete probe. Count plus likelihood used about 102 scoped
wall seconds and 130.99 CPU-s across the two subshards.
Peak anonymous memory was 2.81 GiB. Extrapolating the single
960-owner sample gives 168.24M paired terms and roughly
7.1 occupied GPU-hours for Physics-v5 alone. Separate job
leases, with repeated setup, give an 8.4-hour extrapolation.
Even treating all 53.53 measured uncaptured-launch seconds
as removable, the same extrapolation is about 3.4 hours.
The 36 sampled warm likelihood tiles imply about .81 hours
of likelihood device replay alone, before counting and
host staging. These are sample-based projections rather than
measured full-tape costs.

CPU 29090, GPU 29091 and CPU 29092 sealed the independent
134-owner Top5 K128 slate (665 formula lanes and 16268 exact
keys). The existing four complement formula tapes and fresh
V7 and Physics teachers support the exact lineage. The
existing feature assembler maps the original full-menu
posterior to the candidate's log-probability. The legacy
control stays external.

The current matched packer still expects its registered
Top32 plus eight sampled training law. No exact Top5 K128
feature pack or learned ranker was fitted. The fit is held
at the registered one-hour native lease budget. A budget
change or a separately matched sparse Physics policy is
required before producing that tape. No SwapGuard or T4
end-to-end qualification is claimed.

[V7 profile](../../data/tmp/ranker_union_20261128/latent-formula-top5/v7-fold0-profile/profile.json) ·
[Exact K128 nomination profile](../../data/tmp/ranker_union_20261128/latent-formula-top5/v7-fold0-k128-profile/profile.json) ·
[Physics profile](../../data/tmp/ranker_union_20261128/latent-formula-top5/physics-fold0-profile/manifest.json) ·
[Independent slate](../../data/tmp/ranker_union_20261128/latent-formula-top5/plateau/slate/manifest.json).

### 2026-11-28 · Release comparison scope

The release owner found an exact issued active-v7 and v7-fix pair
only on the 16 common visible training-copy IDs. That pair is a
serving replay. The W1 disjoint archive is a different-roster
family-OOF Stage-2 comparison. The NP500 receipts bind engine
scores and controls. H1 has an archived v7-fix output and
standalone same-slate scores. The combined active Stage-2 H1
attempt timed out. The available z_np result is a standalone
backbone comparison. The five-formula reads above therefore
retain the matched V7 proposal controls and exact panel
denominators.

The release protocol requires paired issued reciprocal ranks on
all 2750 W1 IDs and its primary family bootstrap uses the 1250
timsTOF queries. The six-cell disjoint chemistry read above is a
development comparison. Preserve the unsupported queries as
unmeasured for the release gate. The historical protocol-panel
pair measures the .498 to .510 release comparison.

[Exact cloud replay](../../data/tmp/kaggle_v8_20261128/remote/summary.json) ·
[Release protocol receipt](../../data/tmp/kaggle_v8_20261128/protocol_panel/report.json) ·
[W1 historical Stage-2 read](../../data/tmp/gemini_20261125/stage2_v5/run_v53_w1d_e2e_v10_2/stage2_v5_report.json) ·
[NP500 engine scope](../../data/tmp/kaggle_v8_20261128/standalone_readers.json) ·
[z_np standalone read](../../data/tmp/e2e_v10_2_20261127/omni_3ep/z-np.json).
