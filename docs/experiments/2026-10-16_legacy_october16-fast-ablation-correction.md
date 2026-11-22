---
date: 2026-10-16
line: legacy
arm: october16-fast-ablation-correction
status: completed
result: fast ablations: relational action head test64 RR25 .172 vs frozen stage-1 incumbent .622; fast48 raw hits U6/A9/F4; intensity p0 vs p.5 -0.00003 (NP -.024, Pub +.008); FCP query head -0.034 vs control; chunk8 decode no speedup
topics: neural-ranker, generation, spectrum-density, speed
moved_from: ABLATIONS.md line 5149 at b2b89c7b
---
### October16: fast-ablation correction

The user requested fast, information-dense comparisons rather than broad preparation before feedback.
Unstarted action chemistry13787 was cancelled; dependent export/materialization/proof/pricing13791–94
were consequently skipped. Parent24k population, normalization cache and all source packets remain.
Unstarted alignment continuation13777 was cancelled and13778–81 skipped; running13776 keeps its finite
12-minute session and durable shards. No held jobs, scheduler settings or unrelated jobs changed.

The first attention comparison now uses complete20-epoch exclude-fold0 heads from the three finished
exports. Existing v2 head13790 is reused; matched control/query fits13802/13803 have3-minute leases.
13800/13801 were cancelled before start after a command-argument error; they ran no models.
The direct forward/readout ranking and rescue/loss comparison is heldout-fold development evidence,
not learned-fusion or whole-chain performance. The45-fit nested validation grid is deferred.

The first action task is being explicitly defined as1024 training identities with hard rivals and128
fixed held-out queries, reusing parent bindings and candidates. New chemistry is restricted to that
task; exact-cache filtering of the parent training set would leave only10 trainable queries and was
rejected. No atom-remapping migration is needed before this comparison. Original24k task remains
available if the smaller mechanism comparison warrants expansion.

Fast execution sources are now frozen. Action120-source-v2 manifest51c8f0c7… binds task producer
fc928b4a… and telemetry runtime d3a03794…. CPU task13805 uses1024windows,128heldout queries,
12691molecules; train acquisition cap4 selects3408positions and records12677omissions. Full evaluation
acquisitions/candidates remain. Its short preparation chain13806–09 has5/5/5/4-minute leases;
no46GB cache verification or three-batch-size pricing grid precedes the first mechanism comparison.
Eight epochs are the fixed exposure recipe, not a convergence claim; training curves record cost/loss.

FCP quick report13804 follows complete control/query heads13802/13803; both native reviews approved
sourceb44e50f9…. Primary is query-head minus control-head on reserved-outer fold0; allfold0/raw scores
are descriptive. The frozen protocol is data/tmp/fcp_quick_20261016_v1/protocol.json.

Alignment13776 succeeded at its12-minute checkpoint with483arm-shards=161complete triples, not a
completed436query benchmark. New hash-stratified48 protocol ce78184d… reuses51verified arm-shards
without rerunning them. Panel13810 has a5-minute lease/4-minute checkpoint; original6af runner,
protocol and every original shard remain. Final core602dcf74…/paneld2dfe4eb… passed23model-free tests
and native implementation/methodology reviews. Selection did not read panel truth outcomes; prior
prefix inspection still makes this exploratory. Combined fast-change checks passed38tests/Ruff.

**First bounded outcomes:** temporal13796 SUCCEEDED in51.195s,18cases (U/A/F ×first/last/first ×sample/beam),
exact rawtokens/scores/selection/post-RNG parity. Summed counterbalanced replay: samplechunk1
7.681892s/chunk8 7.704765s (0.9970x); beam4.395191/4.390198s (1.0011x). No useful speed benefit;
retain defaultchunk1 and stop this optimization for the tested128draws/beam32 shapes. Full immutable
report: data/tmp/temporal_decode_20261016_v1/profile-v2/report.json.

Sealed alignment13776 prefix161complete triples: rawU15hits, measuredA25, formulaF15;
A−U12rescues/2losses, A−F11/1. Sum per-arm work672.318s excludes source/setup/lease overhead.
The1.667x reach ratio and+10net identities are promising exploratory prefix evidence, not436benchmark,
independent validation or MRR. Prefix readout was made after freezing panel48; original shards/protocol
rehashes passed. Receipt: data/tmp/alignment_panel48_20261016_v1/parent_prefix_diagnostic.json.

Full observed-exclusion spelling audit13798 PASSED:3650original/canonical exclusions,0changedkeys,
0trainingtruth/candidate overlaps across24k. Intensity full-feature build13797 completed11.280s;
standalone uniform-vs-intensity diagnostic13811 is queued separately from any ranker/fusion experiment.

Fast action fits13812/13814/13816 and final scores13813/13815/13817 are finite, normal-priority
jobs gated on actual native proof13809 and exclusion audit13798 success. Each matched eight-epoch
fit has10min hardlimit; no extraepochs/autoresume/largevalidation is implied. Per-role report must
separate64test from64dev. Selective clean checkout:79tests passed/1local-artifact test skipped;
all425unrelated initialsources unchanged,7explicitowned changes,0missing/unexpected.

**Fast48 completed:**13810 succeeded in160.571s,51oldarm-shards reused/93new. RawU6/A9/F4
truth hits; A−U3rescues/0losses, A−F5/0; e180-containing16 hasU1/A2/F0, other32 U5/A7/F4.
Frozen allocation rule returns promising_advance_mechanism_or_independent_rescoring_contrast;
no96/436 automatic continuation. Original-prefix overlap prevents independent-confirmation claims.
Independent read-only edit-overlap audit found ZERO identity overlap between all436 gate queries and
B1/evaluation pools: marginal support beyond existing edits is UNKNOWN, not zero. Do not join by qid.
Bound receipt: data/tmp/alignment_edit_overlap_20261016_v1/receipt.json.

**Quick intensity13811:**13.830s standalone comparison, reservedouter1248 weightedRR25 p.5=.08025535,
p0=.08022517 (−.00003018). NP148: .06649178→.04283953 (−.02365225), Pub1100:
.08471393→.09233590 (+.00762197). p0 has109top25rescues/77losses overall, hence complementary
support is plausible despite the nearly tied mean. Keep intensity weighting; no replacement/adoption
or full fusion grid from these scores. All2750 remain in descriptive accounting; e180 is separate
uniform diagnostics, zero weight in the NP/Pub headline. Data/tmp/intensity_quick_20261016_v1/report.json.

**Quick FCP13804:**43.988s inference/report after full20epoch heads. Actual fit stage times32.017s
v2/25.024scontrol/24.650squery. Reservedouter fold0 n246: rawv2/control/query=.174876/.175839/.171625;
head=.198258/.216946/.183433 RR25. Primaryquery−control=−.033513 (9top25rescues/17losses);
query−freshv2=−.014825 (12/20). Control−freshv2=+.018687 is promising direct-forward evidence.
Allfold0 NP47/Pub293 tradeoff is conditional and includes development; queryhead−control is−.216712
NP/+.036396Pub, not reservedouter cell evidence. Do not conclude all attention fails: selected
checkpoint/readout interaction, population shift and addition utility remain open. Stop the full
query grid; next cheap FCP question is control/fresh-v2 complementarity with disjoint calibration,
not a45-fit three-arm campaign. Data/tmp/fcp_quick_20261016_v1/report.json.

**Action turnaround measured:** task13805/chemistry13806/frozenexport13807/materialization13808/proof13809
succeeded in1.941/22.492/44.697/14.080/38.390lease seconds respectively (queue wait excluded).
Proof compiled nativeBF16 realB4/K9/R4/F128/P256; all recorded branch gradient norms finite/nonzero.
Firstfit13812 completed all8epochs/2048updates/1024identities in77.984lease seconds,71.202s synchronized
training compute. Epoch1=17.856s; subsequentepochs7.52–7.77s. Online identity-weighted CE1.87118→1.27205;
this is learning/throughput evidence, not convergence or test improvement. Test labels remain unused
for selection. Final report13819 waits for allthree finalscores and separately reports64test/64dev;
source718a828f… independently reviewed,7additional model-free tests passed in selective clean checkout.

**Complete first mechanism cycle:**13812–17 and report13819 allSUCCEEDED. Training synchronizedcompute
relational71.202s/no-bias70.774s/broken66.218s; fit leases77.984/76.343/72.582s. Scores23.499/10.183/11.691s;
finalreport2.543s. Including smalltask/chemistry/export/materialization/proof, total396.425lease seconds,
excluding queuewait, engineering and original24k parent/normalization preparation. All1024 identities
remain eligible with0skipped and2048updates perarm.

Primarytest64 RR25 relational=.17194319/no-pairwise-bias=.15904173/broken=.11344604; top1=5/64,3/64,2/64.
Relational−broken +.05849716 (29rankimprovements/21degradations,6entered/6exitedtop25),
relational−no-bias +.01290146 (18/22,2entered/1exited). Dev64 .17513376/.18511289/.10234725 reverses
bias contrast. Correctbinding helps relative tobroken; neither bias superiority nor convergence follows.
No-bias retains denseattention and relation summaries; only additivepairwisebias is removed.

**Incumbent comparison is decisive for scope:** independently verified frozen stage1 same-formula
 top32 order scores test64=.62165719/dev64=.57185855, top1=.53125/.46875. Relational is−.449714test/
−.396725dev versus this baseline, with4test rankimprovements/45degradations. All53truths present in
EACH64queryrole are action-supported; coverage does not explain the deficit. Existing source-bound
candidate order and4096small SQLite lookups reproduce the exact normalized pool without rereading
41M rankedrows. Receipt data/tmp/action_mechanism_20261016_v1/incumbent-baseline/receipt.json
SHA0be29853… and reproducer; independent score-table calculation agrees. This is not a full W1 rerun.
The broken-control gain is NOT the promised gain over an incumbent and does not justify scaling24k.

Next scientific framing: preserve an exact full-fragment forward LL baseline and learn zero-init
residual evidence; compare shared-peak interactions against retained local summaries before larger
training. Existing oldeval LL cannot be copied by canonicalkey:173action evalmetric joins and1735exact
SMILES joins are missing. Fresh canonical scoring on39527candidate-acquisitions is needed; same12,691
MolStore is already prepared. Baseline anchoring requires only per-acquisition LL/support, not a new
wide density bundle. No next-step GPU jobs or performance claim yet.

Panel evidence refinement:17/48triples were reused oldprefix (U2/A4/F2),31newtriples U4/A5/F2.
Do not add48+161 or present48 as independent replication. All current fastmodel jobs completed;
B1,444shards and allfive existing holds remain unchanged. Current source checks comprise79+7clean
model-free passes and1optional local-artifact skip, plus realBF16 proof and allthree completefits.

