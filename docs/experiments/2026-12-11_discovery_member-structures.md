---
date: 2026-12-11
line: discovery
arm: member-structures
status: completed
result: "574 within 10 ppm. Same-formula rank debit .10901 Direct and .14542 v13. Direct has 24/93 exact endpoint moves, 11/91 identical Morgan bits. Of 49 complete close pairs 45 lack any exclusive strong peak, 41 of those retain shared path differences."
topics: dev-panels, retrieval-recall, forward-model, eval-protocol
code: scripts/discovery/member_structures.py
scratch: data/tmp/discovery_member_structures_20261211/
---

## 2026-12-11 · Which member structures beat the answer?

The [loss atlas](2026-12-11_board_loss-atlas.md) left .13562 of the
weighted .21279 Direct residual in same-formula competition. Its marginal
attribution uses every competing key. Here isolate the actual top answer
for each of the 607 historical catalogue owners and inspect its literal
structure against the labelled drawing. The [precursor read](2026-12-11_discovery_precursor-rescue.md)
identifies a distinct 33-owner mass-error cell. Report those separately.
[Expert motifs](2026-11-28_ideate-chem_diagnostic-pairs.md) rarely separated
an earlier roster. [Positional variants](2026-11-28_ideate-chem_quinic-ester-position.md)
and [the isomer assay](2026-11-22_omnirow_isomer-discriminator.md) motivate
testing exact attachment changes and local motif equality independently.

Before inspecting the drawings, predict over half of the Direct member
RR@25 loss among the 574 within ten ppm comes from ranking wrong keys of
the same elemental formula. Expect at least one third of that cost within
Morgan radius 2 Tanimoto ≥ .50 and over one quarter to permit relocating
one group by moving one endpoint of a single acyclic bond. Expect fewer
than 10% of the latter to differ in the one-cut formula set and less than
half to have a strong observed fragment supported by the truth alone
when permitting all v10 channels. Predict frequent literal differences
on correctly issued keys. These are exposed development diagnostics.

Compare Direct reconstructed from the signed choice tape and the fitted
v13 raw-window approximation, including empty issues and unsupported
targets. Bind v13 top keys to its issued lists and match literal rows
under score and slot tie order. Report key equality independently of
SMILES, formula, degree, charge, local neighbourhoods, exact bridge
moves and skeleton. Assign each query's entire residual to one top
answer only when the target is present, otherwise to missing support.
Also measure one-sided RR recovery in both directions. Classes describe
errors and carry no claim that removing one rival would recover the full
residual. No new fits, no additional holdout, no grade for masked owners.

Use cached drawn graphs, Morgan and MolStore records. On equal-formula
rank failures contrast equality of fragment sets after one through three
cuts against actual measured peaks. Match all singly charged scans below
the precursor, at least 2% of the base peak, to either drawing's v10
support. Include a +1.37 Da shifted-peak control for accidental matches.
Varying path counts and intensities can still separate shared mass sets.
A peak unique to one of two enumerations is an opportunity for a model,
not proof of identity. Account for incomplete or missing cached coverage.

Run python -m scripts.discovery.member_structures via cpujob, 2 CPUs,
4G cap, 68s. Minimum one projected pass through the archived choices,
v13 slots and raw tape, sparse lookups for up to 1,821 distinct drawings,
and matched pair analyses. Expect 9–30 CPU-s (.009 CPU-h), 1.5 GiB RSS
versus ~3 CPU-s, .5 GiB for imports and projections. Fixture tests 2 CPUs
3G cap 39s, estimate 4–12 CPU-s (.004 CPU-h), .8 GiB RSS versus ~2 CPU-s
and .4 GiB for imports. Zero GPU-s throughout.

### 2026-12-11 · Packing correction before interpretation

36604 reconstructed all 607 members and passed the key and RR checks
(8.82 CPU-s, 1.48 GiB peak RSS, .99 GiB anonymous). Direct showed 93
same-formula ranking errors among the 574, but the first cross-store
Morgan read was invalid. Eight pairs had identical depth-two local
multisets yet none shared a complete fingerprint. The CSR adapter set
bit 0 at the least significant position instead of using the shared
`chem.pack_morgan` MSB-first convention of the database store. Discard
all initial similarity results. Require byte agreement on every literal
covered by both stores, add a non-byte-aligned fixture and repeat with
the same budget. 36612 passed the first six fixtures in 4.58 s pytest,
.50 GiB anonymous. Summaries on the resulting small parquet via cpujob
2 CPUs 2G cap 20s, floor .05 CPU-s and .05 GiB, expect .3 CPU-s and
.12 GiB, .0001 CPU-h, zero GPU.

### 2026-12-11 · Corrected run and sensitivity checks

36621 passed the cross-store agreement guard with 1,427 of 1,431
drawings covered, 7.79 CPU-s and 1.57 GiB RSS, .83 GiB anonymous.
36631 read the joint table at .105 CPU-s and .092 GiB RSS. Of the
93 mass-consistent Direct same-formula errors, 61/91 available were
close, 11 had equal Morgan bits, 45/49 complete close comparisons had
no strong exclusive support, and six correct offered keys used a
different graph drawing from the label. Check whether that choice of
drawing matters. Repeat the frozen comparison, keeping all prior
measurements. Add offered-truth sensitivity where it differs,
decompose broad connectivity errors by the largest exactly matched
H-capped piece under one bridge or two ring cuts, inspect C≥30, O≥6
and P≥1 composition to localise long-chain collisions and check the
weaker [0.2%, 2%) intensity band with the same shifted control. Expect
more exclusive peaks in the weak band but both directions, and most
Morgan collisions to concentrate on large phosphorus-containing
molecules. Compute floor the prior projections plus 200 pair graph
cuts and weak peaks. Same 4G cap and 68s, estimate 11–25 CPU-s, .007
CPU-h and 1.7 GiB RSS. Repeat synthetic tests and summary under their
same caps and budgets above, 0 GPU-s.

### 2026-12-11 · Top structures and the remaining member debit

36643 completed the joint read in 7.82 CPU-s, 1.54 GiB peak RSS and
1.05 GiB anonymous. 36644 passed all 7 fixtures in 3.36 s pytest,
.56 GiB anonymous. 36648 and 36656 read the resulting table in .19
CPU-s combined, .10 GiB maximum RSS. No GPU. [Owner pairs](../../data/tmp/discovery_member_structures_20261211/pairs.parquet)
(150,980 B, SHA-256 ea3c4973b0dc32ea108639a11b21e21581791644165639d5e1c4bdf5ddb64f3a)
and [summary](../../data/tmp/discovery_member_structures_20261211/report.json)
(70,652 B) retain both arms, literal strings, ranks, chemistry,
intensities and the one-sided differences. Reproduce under cpujob with
`python -m scripts.discovery.member_structures`. The graph signatures
and common-piece test reuse [the NP helpers](../../scripts/discovery/np_structures_chem.py).
All 1,431 distinct graphs and all 473 requested MolStore spellings were
already stored. Four fingerprints lacked a stored spelling. No store
writes. The historical Direct and v13 orders reproduce RR@25 for every
member. Direct breaks ties by canonical key, v13 by ik14 before taking
the first of each canonical key. Every archived v13 top-25 list matched.
The v13 raw window retains oracle-era features and cannot produce new
alternatives. Both runs are exposed, retrospective controls.

| Cohort | Direct RR | v13 RR | Direct top 1 | v13 top 1 |
|---|---:|---:|---:|---:|
| All 607 members | .81740 | .79792 | 462 | 452 |
| 574 within 10 ppm | .84938 | .84380 | 454 | 452 |
| 33 above 10 ppm | .26114 | .00000 | 8 | 0 |

The 33 high-error v13 cases include 25 empty issues and 8 absent
targets. Direct misses 19 targets on those 33. Keep this input effect
separate. The following tables use all 574 mass-consistent owners.
Each arm loses 1 − RR when it misses. Charge the whole loss to the
winner's class only if the answer reached the scored list. Gross is the
positive part of the other arm's RR advantage, divided by 574. Thus
each table entry is a share of member RR on this cohort. Conditional
assignment to the winner does not simulate deleting that winner.

| Owner class | Direct n | Loss | Gross v13 recovery | v13 n | Loss | Gross Direct recovery |
|---|---:|---:|---:|---:|---:|---:|
| All | 574 | .15062 | .04702 | 574 | .15620 | .05260 |
| Unsupported | 17 | .02962 | .00539 | 1 | .00174 | .00174 |
| Wrong top formula, supported | 10 | .01200 | .00633 | 6 | .00904 | .00120 |
| Same formula, supported | 93 | .10901 | .03530 | 115 | .14542 | .04965 |
| ↳ Morgan ≥ .50 | 61 | .06752 | .02444 | 69 | .08114 | .03334 |
| ↳ Morgan ≥ .70 | 32 | .03560 | .01032 | 40 | .04617 | .01968 |
| ↳ Morgan = 1 | 11 | .01394 | .00437 | 11 | .01373 | .00502 |

Subrows overlap. The two uncovered Direct same-formula pairs, qids
1002 and 1253, could raise the .50 share to at most .07032. Of the 93
Direct errors, 78 had a catalogue winner and 15 a generated one
(.09089 and .01812). Forty answers ranked second and 69 were in the
first five. v13 put 29 first. In reverse, 89/115 v13 winners were
catalogue, 26 generated, 40 targets second, 70 in the first five and
37 first under Direct. The catalogue flag follows each issuer's own
source semantics. Both chose the same wrong key in 30 of Direct's 93.

### 2026-12-11 · Connectivity and drawing

All 93 and all 115 same-formula errors also have identical elemental
inventory and net charge under the drawn graphs. Compare atoms labelled
by element, H count, charge and aromatic flag with bond order, ignoring
stereo. For single-end moves erase an acyclic single bond, H-cap both
ends and mark one root. Matching exact disconnected graph certificates
under that marking proves that the same group can attach at another
site. Pick the smallest moved group among valid witnesses.

| Mutually exclusive graph change | Direct | v13 |
|---|---:|---:|
| Identical element skeleton, differing bond or atom labels | 10 | 10 |
| Move one endpoint of a single bond | 24 | 27 |
| Different independent cycle count | 16 | 28 |
| Other connectivity | 43 | 50 |

One-end changes include Direct's 4 methyl, 3 hydroxyl, 2 F, 1 Br and
1 Cl relocations. Twelve of 24 join aromatic sites on both sides.
Only 17/43 other connectivity changes retain even one identical
H-capped piece with ≥50% of atoms after removing one bridge or two ring
bonds, versus 24/24 one-end moves. Within all 93, 35 retain ≥75%. In
v13 those counts are 13/50, 27/27 and 31/115. Single-end moves explain
.02487 of Direct member loss, 22.8% of the same-formula cost, below
the prediction. They are a specific part of a broader error.

Exact multisets of (element, degree, H, charge, aromatic flag) match on
44/93. After attaching each neighbour's label and bond type they still
match on 12, and after two iterations on 8. v13 gives 57, 18 and 11 of
115. Morgan bitsets collide on 11 pairs per arm. Ten per arm have at
least 40 carbons. Only three Direct and two v13 collisions contain P,
contrary to the phosphorus prediction. Seven Direct collisions are
C52–63, H94–118, O6 compounds. Local counts or a wider neighbourhood
can distinguish some collisions, chain lengths and double-bond
positions can require information over many bonds.

Direct's 454 correct tops include only 6 identical label strings,
425 other spellings of the same labelled stereo-free graph, and
23 different drawings of the credited key. For v13 these counts are
3, 427 and 22. Among wrong tops of the same formula, the offered
truth differs in graph from the label 6 times in each arm. Comparing
the offered drawing moves qid 138 into the one-end class and qid 619
out for Direct. No v13 class changes. The direction of exclusive
strong support on the five measurable pairs in each arm is unchanged,
although absolute match counts can differ.

### 2026-12-11 · Evidence present in the measurements

Compare cached formula sets from up to k bond cuts, including the
uncut parent. At k=1, 26/93 Direct pairs have identical sets, including
16/24 moved pairs. The moved-pair difference rate of 8/24 exceeds
the predicted 10%. At k=2, only 2/93 sets match, and none retain
identical multiplicities. At k=3 all 81 complete sets differ. v13
gives 36/115, 2/115 and 0/99. Restrict the three-cut comparison to
complete records on both sides. Missing coverage concentrates on large
structures, including seven of the eleven Direct fingerprint collisions.

The query test uses all valid single-molecule singly charged scans,
raw peaks at least 1.5 Da below precursor and ≥2% of scan base intensity,
and [the existing v10 emission matcher](../../scripts/v33/ion_teacher_features.py)
(30 ppm, .003 Da floor). Each owner contributes at most one vote for
each side. A truth-only owner has at least one peak matched exclusively
by the truth and none exclusively by the rival. Exclude owners with
no qualifying peak from this table.

| Observed support | Eligible | Truth only | Rival only | Both | Neither |
|---|---:|---:|---:|---:|---:|
| Direct, same formula | 80 | 8 | 6 | 6 | 60 |
| Direct, Morgan ≥ .50 | 49 | 1 | 2 | 1 | 45 |
| Direct, one end | 22 | 1 | 0 | 1 | 20 |
| v13, same formula | 96 | 5 | 11 | 9 | 71 |
| v13, Morgan ≥ .50 | 53 | 2 | 3 | 3 | 45 |

Moving every qualifying peak +1.37 Da gives one exclusive rival and no
exclusive truth for Direct, three rival and one truth for v13. This
shift changes mass defect and provides a coarse sanity check only.
Among the 45 close Direct cases without exclusive strong evidence,
adding peaks at 0.2% to below 2% gives 3 truth-only, 4 rival-only,
4 both, 34 neither. The shifted weak control gives 1 rival-only.
For v13's 45 the corresponding counts are 5, 4, 2 and 34. Among
Direct's 45, 41 have differences in the path features of shared
strong peaks. The 45 carry .04742 member loss and .02022 gross
v13 recovery. Those numbers are conditional on actual Direct errors.

A useful next comparison would freeze each graph pair and measure
direction on independent acquisitions, separately for shared path
multiplicity, observed intensity and absolute fragment availability.
Any such model must also be tested where the current top is correct.
Some rankings may depend on chemistry outside this fragment menu.
No inference about spectral indistinguishability or leaderboard gain
follows from overlapping supports alone.

### 2026-12-11 · Literal examples from the retained table

* **774, both correct.** Label `CC(C)C(O)=NCC(O)=NCC(=O)O` and both
  winners `CC(C)C(=O)NCC(=O)NCC(=O)O` have Morgan .278. The
  amide and imidic drawings receive identical metric credit.
* **334, both rank 2.** Label `N#Cc1ccc(CNc2cccc(C(=O)N3CCSCC3)c2)cc1`
  versus `C1CSCCN1C(=O)C2=CC(=CC=C2)NCC3=CC(=CC=C3)C#N`.
  Nitrile placement changes. Both match all 36 strong peak occurrences.
  Formula sets first differ at three cuts. Three strong peaks have
  different shared path features. Neither side gains a weak exclusive.
* **482, Direct rank 3 and v13 rank 1.** Label
  `COCCN(Cc1cccnc1)C(=O)c1cc(F)c(C)cc1F` versus Direct
  `COCCN(Cc1cccnc1)C(=O)c1ccc(C)c(F)c1F`. One F relocates. Neither
  drawing has an exclusive strong peak.
* **368, Direct rank 1 and v13 rank 6.** Label
  `OC1(CNCc2cc(Cl)cc(Cl)c2)CCOCC1` versus v13
  `C1COCCC1(CNCC2=C(C(=CC=C2)Cl)Cl)O`. One Cl relocates. Neither
  drawing has an exclusive strong peak.
* **2716, Direct rank 6 and v13 rank 2.** Label
  `CCCCCCC=CCCCCCCCCCC(=O)OC(COC(=O)CCCCCCCC=CCCCCCCCC)COP(=O)(O)OCCN`
  versus the common winner
  `CCCCCCCCC=CCCCCCCCC(=O)OCC(COP(=O)(O)OCCN)OC(=O)CCCCCCCC=CCCCCCCCC`.
  The location of unsaturation changes. Both Morgan fingerprints and
  depth-two local counts agree. One-cut sets differ but both support
  all seven strong peak occurrences.
* **1110, Direct rank 3 and v13 rank 2.** Label
  `CCCCCCCCCCCCCc1ccco1` versus Direct `C1CCCC=CCCCCCCCC(=O)CCC1`
  and v13 `CCCCC/C=C\C/C=C\CCCCCCC=O`. The furan and macrocyclic
  ketone have the same formula and Morgan .051. Against Direct,
  eleven strong peak occurrences support the label alone, including
  116.0237 at 24.4%, and none support only the top rival. Against v13
  the counts are nine and one.
