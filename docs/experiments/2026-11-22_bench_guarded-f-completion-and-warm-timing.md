---
date: 2026-11-22
line: bench
arm: guarded-f-completion-and-warm-timing
status: unknown
result: unknown
parent: 2026-11-21: Matched inverse read on omni-full's bench v3 C2 scope
---
### Guarded F completion and warm timing

The packed resume completed as job 22523 under its plateau rule.
It performed 5,131 updates after step 271, ending at step 5,402.
It selected EMA step 3,242 at val_ll -1.345913, with 40 cumulative
validation reads. The packed lease used 511.47 GPU-s and 471.75
host CPU-s with 2.72 GiB peak anon. The two fit leases used
807.19 GPU-s combined.

The receipt has 4,997 post-warmup updates in 405.22 s of fit
intervals, excluding validation. It averages 81.09 ms/update
with median 73.67 ms across measured fit intervals of at least
50 updates. The admitted 66.65 ms of collation plus update
accounts for about 82% of warm interval wall time under that
profile. This is an inferred service fraction. No packed-run
NVML utilization samples were retained.

Physical read deltas were .176 GB at checkpoint restore, then
.090 GB to the start of upload, 3.052 GB during upload, and
2.335 GB from upload to step 300 including warmup. After step 300
the fit through final validation used .118 GB, including .080 GB
inside the 38 validation intervals. Those intervals took 21.76 s
and recorded .507 GB of writes. Buffered writes can be charged
after the phase that triggered them. The scope ended at 5.843 GB
read and 3.578 GB written, including .073 GB read and .080 GB
written after the last validation marker.
[Packed phase receipt](runs/forward/guarded-wfsr-tuebingen-v2-packed/leases/002.json) ·
[Completion](data/tmp/bench_20261120/refit/whole-source-v2/forward-resident-leases/complete.json)

The formula-overlap scan audit used 1.30 CPU-s and .26 GiB peak
anon. NP inverse RR is .55668 on the 734 unseen-formula bags and
.46051 on the 754 shared-formula bags. In-window it is .55647
(n=706) and .46751 (n=733). The respective median catalogue
widths are 39 and 992.5 identities across all bags. Enveda inverse
RR is .91522 on 123 unseen-formula bags and .83109 on 1,427 shared
ones, with median widths 165 and 1,649. These strata measure the
joint differences in catalogue width, chemistry and exposure.

Resume NP development CPU preparation over the signed native ranges
with only development IDs active. At 69.43 CPU-s for the 128-query
pilot, budget .18–.40 CPU-h for the remaining base retrieval, with
one window read and merge per query as the minimum and peak 1.8 GiB
anon per scope. Search development analogues once against the signed
serving reference, expecting .25–.65 CPU-h and under .9 GiB anon.
The minimum is one indexed lookup per development acquisition.
No confirmation scans enter the search. Use two CPU workers and
separate 4 GiB idle scopes for preparation and search.

For the 128-bag clean NP full-W1 measurement, the base roster needs
6.813M inverse pairs. The admitted catalogue score rate gives a base
minimum near 116 GPU-s with cold lease startup excluded. Expect
120–220 GPU-s for base inverse plus guided inverse and a separate
120–240 GPU-s for F and readout, using up to 64,000 shortlist rows
and approximately 303,000 F pairs. CPU minimum is the two native
score packs and one streamed forward batch layout per candidate
acquisition. Expect .20–.55 CPU-h with 3.3 GiB peak anon in the
inverse pack scopes. This tranche qualifies the full-stack path and
prices the development replay. All NP development scores will use
both their signed bag count and the mass-window subset.

The optional e180 comparison targets the reported catalogue
headline. Its 517 matched bags need 8,411,437 pairs over
2,917,483 catalogue drawings. Expect .15–.35 CPU-h and 150–260
leased GPU-s over up to three score parts, with 142 GPU-s at
the qualified full-pair rate. Use the same one-worker pack and
4 GiB scoped ceiling as NP. Score the e180 catalogue scope
only. The broader e180 all-key scope would add 1.96M pairs.
The incumbent-paired summary for each arm reads only the
matching inverse rows and ranks keys with casmi.metric.
Expected 8–35 CPU-s on NP and 15–65 CPU-s on e180, 0 GPU,
with peaks under 1.5 and 2.5 GiB respectively.

The matched NP prep completed in 285.85 CPU-s with 2.56 GiB peak
anon. It sealed 72 native blocks with 17.13 GB of payload. The
worker charged 7.91 GB physical reads and 17.13 GB writes.
Census cost was 12.70 CPU-s and 2.15 GiB anon. Its memory overshoot
came from collecting scoped query rows before the truth-formula
filter. The raw IK14 roster has medians 779 catalogue and 6,713
all candidates, with 76.8% noncatalogue identities pooled over
queries. The per-query counts agree exactly with omni-full.
[NP pack and leases](data/tmp/bench_20261120/refit/whole-source-v2/matched-inverse/np/pack-0000/manifest.json)

For packed F, the post-warm fit intervals and gaps between validation
markers account for the remaining .038 GB of read I/O and 2.989 GB
of write I/O before the final validation marker. Warmup through
step 300 charged .002 GB of writes. The two warm phase write totals
include deferred writeback of checkpoint and logging output.

Within 50 warm fit-to-fit or fit-to-validation intervals, 3,134
updates averaged 71.17 ms, implying about 94% CUDA service under
the admission profile. The 37 intervals starting immediately after
validation averaged 97.78 ms over 1,863 updates. This accounts for
the difference between steady fit throughput and the 81.09-ms
warm aggregate. TensorBoard records two cumulative native batch
splits. The 51 intervals with at least 50 updates have 66.83 /
73.67 / 104.23 ms per update at p10 / median / p90.

#### Matched NP outcome

Job 22532 scored the full 113-bag NP scope with EMA 4805,
checkpoint f844f216. It used 105.78 leased GPU-s alongside
one other inverse score lease. The scoped score read used
75.39 CPU-s and 2.12 GiB peak anon. Device reserve was
9.32 GiB. The paired readout used 68.28 CPU-s and 1.11 GiB
peak anon. It resolved the projection misses through the
existing literal cache, including newly keyed misses. One
physical drawing remains keyless. All 113 truths have finite
scores from both checkpoints in all four channels.

Expected-tie metric-key MRR@25 uses the raw same-formula
inverse reductions. The 95% intervals on differences resample
the same query indices for both models (20,000 draws).

| Score | Catalogue inv_v3 | Catalogue refit | Paired delta [95% CI] | All keys inv_v3 | All keys refit | Paired delta [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Joint mean | .32392 | .25919 | -.06473 [-.11233, -.02054] | .15168 | .08902 | -.06266 [-.10320, -.02717] |
| Joint max | .30116 | .27573 | -.02543 [-.07077, .01985] | .12690 | .09749 | -.02941 [-.06260, .00115] |
| XE mean | .33750 | .29191 | -.04560 [-.09378, .00102] | .15989 | .12311 | -.03678 [-.08000, .00368] |
| XE max | .29833 | .27867 | -.01967 [-.06487, .02504] | .13526 | .12212 | -.01314 [-.04375, .01697] |

Refit joint mean loses .17017 [.13046, .21381] when generated
rivals enter the same-formula roster. The refit's .50795 on
NP-series dev does not transfer to these NP bags and this W1
roster. The matched incumbent leads joint mean in both scopes.
Differences in bag acquisitions, chemistry and catalogue selection
between panels remain entangled. All 113 truth metric keys have
a single corpus owner, that owner is train-excluded, and the
exact ordered scan bags match bench v3. No truth owner enters
refit selection. Reference and refit use the same 128-peak
input, 64-peak cross head and two-cut setup.
[Paired result](data/tmp/bench_20261120/refit/whole-source-v2/matched-inverse/np/result.json) ·
[Score lease](data/tmp/bench_20261120/refit/whole-source-v2/matched-inverse/np/leases/0000.json)

Resume CPU packing ahead of the donor cursor with one separate
4 GiB scope for base part 0006. The existing controller is packing
part 0004 after publishing score parts 0000–0003. Part 0006 has
3,999,999 pairs and uses the same physical plan and cache order.
The three earlier parts predict 230–385 CPU-s, up to 3.3 GiB
scoped anon and 18–24 GB wire. Reuse the signed pack when the
controller reaches that part. This submits no GPU work.

Jobs 22537 and 22538 started within .07 s of one another.
Both hit the 205-s limit, before any native block progress or
score receipt, while the prepared packs remained intact. Both
scopes were gone after termination. The preceding NP job 22532
and donor job 22534 completed with overlapping leases, so the
timeout does not establish a general concurrency defect. Add
restore and setup timestamps. Retry the mandatory NP pilot
score with its original cap as an exclusive lease to separate
startup contention from a bad pack. Defer further optional
e180 scoring while this diagnosis runs.

The two timeout scopes used 2.22 and 1.96 CPU-s according to
systemd accounting. They reached 1.0 GiB and .73 GiB peak
cgroup memory and emitted no scorer checkpoints. Neither
was OOM killed. This places the delay before normal scoring
and leaves the loader phase and external contention unresolved.
The serial pilot retry preserves the original pack and run
limit. Its score controller will reattach to the same job ID.

The development-only analogue search published in 2,171.27 CPU-s
with .36 GiB anon. It stays in the forecast CPU band and
retains the signed development-role binding. Prepare pilot base
reference features now. The measured donor feature stages price
the minimum as one row-aligned reference read and feature write
per physical candidate. Expect 15–75 CPU-s and up to 1.8 GiB
anon in a 4 GiB idle scope with two workers.

The NP pilot base reference features published for 1,416,941
rows in 14.83 CPU-s and 1.43 GiB anon. Continue bounded replay
preparation. With the two analogue workers released, prepare
donor base parts 0007 and 0009 independently while the replay
controller handles 0005 and 0006. Expect a combined 405–730
CPU-s, each scope under 3.3 GiB anon, and 34–44 GB of native
wire. The physical plan and minimum per-pair layout are unchanged.

The exclusive retry of NP pilot job 22538 completed. It bound the
spectrum input and runtime in .39 s, restored the checkpoint in
5.49 s and scored all 49 blocks in 48.96 s. The successful attempt
used 65.17 leased GPU-s. Including its failed attempt the signed
total is 300.76 GPU-s. Retry e180 with an exclusive lease at lower
priority than the donor scores, using its intact first part. Keep
the original per-part time caps and preserve the failed receipt.

The e180 exclusive retry 22542 scored its first 4.00M pairs
in 106.20 leased GPU-s. Prepare the last 411,440 pair tail
in parallel with part 0001. Expect 25–65 CPU-s and under
2.5 GiB anon, with one layout per pair and no GPU use.

Base donor 0005 and 0006 published at 357.54 and 300.49 CPU-s,
respectively. Their peak anon was 3.62 and 3.61 GiB, above the
3.3 GiB forecast and within the 4 GiB scope. Prepare the last
unstarted base pack, 0008, with the same one-worker, 4 GiB
configuration. Predict 250–390 CPU-s and 3.7 GiB peak anon.

The complete signed NP development base census has 1,488
bags, 10,672 acquisitions, and 116,664,831 candidate–scan
pairs in 39 bounded inverse parts. The two successful pilot
parts used 65.17 and 69.37 leased GPU-s for 4.00M and 2.81M
pairs. These attempts had 54.65 and 59.21 scored-phase
seconds, including input transport. Holding each measured
per-pair score rate and fixed overhead constant, the all-dev
base stage prices at 33.40 and 47.54 GPU-min. The latter
attempt shared the device with another scorer. The 500-row
shortlist gives an upper bound of 5,336,000 forward
candidate–scan pairs. The guided and F/readout phase prices
remain dependent on the full-stack pilot.
[Complete base census](data/tmp/bench_20261120/refit/whole-source-v2/np-series/base-price.json)

All 16 NP base preparation scopes used 3,869.32 CPU-s with
1.71 GiB peak anon. The 69.43-CPU-s pilot underpriced the later
tranches. Their logs include new edit-product cache batches.
All ten donor base packs now bind 39.268M pairs. They used
3,145.20 CPU-s, a 3.62 GiB maximum anon peak and 220.13 GB
of native wire, with blocks retired after each signed read.

The ahead preparation and resumed controller overlapped on base
part 0008. The ahead path published the valid pack first. Stop
the duplicate scope, which used 270.90 CPU-s and held 20 GB
of unpublished blocks. Resume the controller from the validated
pack with all earlier score receipts intact. A per-part lock
now serializes donor pack and reference preparation, including
ahead preparation. The duplicate charge is separate from the
3,145.20 CPU-s for the ten published packs.

#### Matched e180 catalogue outcome

The same refit and incumbent comparison covered 517 e180 C2
bags and 2,917,483 catalogue drawings. All truths have finite
scores in the four channels and 13 physical rival drawings
remain keyless. The three exclusive score leases used 214.90
GPU-s combined. The failed concurrent startup used another
235.42 charged GPU-s. The paired readout used 25.09 CPU-s
and 2.46 GiB peak anon.

| Score | inv_v3 | Refit | Paired delta [95% CI] |
|---|---:|---:|---:|
| Joint mean | .79684 | .79444 | -.00239 [-.02344, .01886] |
| Joint max | .77562 | .76120 | -.01443 [-.03857, .00980] |
| XE mean | .79291 | .78542 | -.00749 [-.02745, .01279] |
| XE max | .77602 | .74908 | -.02694 [-.05068, -.00352] |

The e180 catalogue joint mean is close to the matched incumbent
and below the separate .83776 Enveda-series read. The NP joint-mean
deficit is larger in the matched comparison. The e180 read addresses
catalogue scope only.
[Paired e180 result](data/tmp/bench_20261120/refit/whole-source-v2/matched-inverse/e180/result.json)

The first donor evidence assembly reused the part directory
variable while checking scorer provenance. It attempted to
load the reference table from a nonexistent runtime-named
directory. The fix keeps the part identity separate, with a
fixture through the actual score assembler. All score parts
remained intact. Restart the final donor publisher from
those receipts.

The NP pilot can attach its already scored base and generate
guided rows as soon as fit-base publishes. Its earlier exposed
guide wrote 493,643 new candidate–scan pairs. Predict .3–.9M
pairs, 55–180 CPU-s for guide and pack, peak anon under 2.3
GiB, then 17–45 GPU-s for an exclusive read. The minimum is
one guide rank and edit generation pass over the actual seeds
plus one inverse score per new pair. The full-stack pilot
reuses these signed phases.

The repaired donor base publisher signed all three evidence
tables in 40.70 CPU-s with .61 GiB peak anon. The durable
`casmi-bench-clean-np-stack-20261121.service` continues
the approved donor fits and the bounded full-stack pilot.
`casmi-bench-clean-np-pilot-guide-20261121.service` attaches
the pilot's two signed base score parts and prepares its
guided phase after fit-base. The full-dev replay requires a
shared-GPU allocation decision at the measured base price.
Retain all 16 preparation receipts and the 1488/1439 target
denominators. No full-dev stage-two RR has been published.

