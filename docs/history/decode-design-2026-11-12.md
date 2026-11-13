# Decode design: reaching truths with no public series (2026-11-12, architect-decode)

Scope: the hidden-set weight in truths that are in no database and have no public series member, what
reaching them is worth, and a design for writing them. Work files: `data/tmp/decode_20261112/`
(`predictions.md` written before each run, `scripts/`, `out/`). Hidden-set statements rest on the public
leaderboard (about 133 molecules; paired SD about .013) and are inferences unless marked measured.
`data/raw/competition/test.parquet` is a training-data placeholder and is not used for any hidden-set claim.

## Summary

- About .38 of the hidden set has its truth outside W1's 25 (range .34-.45), and about .2-.33 is a truth absent
  from W1's pool, which on timsTOF means in no database and not made by W1's generator. Inferred from the LB
  probes with offline ranking shapes; P-A does not separate this from "ranking uniformly worse" (section 1.2).
- Non-database truths split three ways, measured only on post-2017 natural products (M4, n 185, loose /
  strict rollback): one exchange from a public structure .71 / .59; a public core of at least half the truth
  under 2-3 cuts (multi-site small edits: methyls, halogens, OH/OMe) .13 / .19; neither, i.e. truly no public
  series, .16 / .22. Hidden weight, after W1's reach: truly no-series about .05-.07; multi-site series about .05;
  one-exchange series still unreached after the current generator about .09. All rest on hidden non-database
  truths resembling newly reported natural products.
- Design tested: write in the units a spectrum determines (a core and up to three pieces with exact formulas,
  read from the loss ladder and core ion, each from a public parts memory keyed by formula). F1 (parts exist):
  passes only through the multi-site class, whose "pieces" are small non-labile substituents; restricted to
  labile cuts (C-O, C-N, C-S) the held share falls to .15, under F1's own kill line .25. F2 (the spectrum shows
  the decomposition): KILL, core ion .16-.21 against a per-shift control of .04-.10 and under the .35 line;
  the same lookup finds the aglycone ion of library O-glycosides .64 vs .23-.26, so the apparatus works. The
  decompositions the memory holds are the ones a spectrum cannot show, and the ones it can show are almost
  never held.
- Recommendation: build no decoder for truly no-series truths and close `casmi.e2s.decode` as a de novo writer
  in the E2S design (atom-level writers measured 1-12 % reach on novel truths here; expected value under
  .003). Move the multi-site class (about .05) to the generator: with the holder found, the precursor formula
  fixes the formula difference and k-site small edits are about 10^3-10^4 products; the bottleneck is finding
  the holder (median one world structure, library for half, among the truth's 1,000 analogs for about .2 of
  library holders). That is seed retrieval in e2s-reach's generator.

## 1. Analysis

### 1.1 Measured

| quantity | value | source |
| --- | --- | --- |
| W1 public LB | .484 | |
| P-A, W1 top-1 only | .417; top1/MRR .862 (offline .856) | ABLATIONS "Probes P-A/P-B" |
| P-B, W1 ranks 26-50 at 1-25 | .012 (about 1.6 molecules at rank 1) | same |
| known-first (generated below all database rows) | .474 | ABLATIONS "known-first" |
| W0 novel-first (generated first) | .074 | ABLATIONS "W0" |
| pconly-last | .426 (PubChem-only share about .09) | ABLATIONS "pconly-last" |
| offline RR given in W1's 25: C2 cells | .76-.88; top-1 given listed .68-.81 | `reach_20261111/zero_table.parquet` |
| offline RR given listed: C3 cells | .50-.54; top-1 given listed .30-.53 | same |
| offline ranks >50 / ranks 26-50 | C2 1.3-2.7; C3 1.7-4 | same |
| M4 novel NPs one exchange from a public structure (`one_any > 0`), none / loose / strict | .876 / .708 / .595 | `causes/match.parquet`, recomputed here |
| M4: one-exchange generator makes the truth, one-exchange vs not (loose) | .50 vs .02 | same |
| M4 not-one-exchange truths with a held core >= 1/2 under <= 3 cuts (loose / strict) | .46 / .48 of them | F1, section 6 |
| e180-absent, series removed (PubChem-out arm), reach @300 | .062 (main arm .771) | ABLATIONS "PubChem-out arm" |

### 1.2 Inference chain (each step names its assumption)

1. Truth in W1's 25. If the hidden listed truths rank like offline listed truths (database-like RR given listed
   .76-.88), MRR .484 gives hit@25 .55-.66: unlisted .34-.45, central .38. The generated share of listed truths
   is bounded by known-first (under about .11), not by P-A. P-A does not distinguish this reading from "hidden
   ranking uniformly 20-30 % worse with a smaller absent share": a uniform scale keeps top1/MRR fixed, and that
   fit predicts P-A about .42 at W1's level (`probe_pred.py`, recomputed by the red-team). The earlier
   pre-registration that it predicts under .33 was wrong. So "the loss is mostly absent truths" rests on the
   mixture fit and offline shapes, not on P-A.
2. Unlisted split. P-B .012 (1.6 molecules) puts .03-.06 at ranks 26-50; the offline ratio of ranks >50 to
   26-50 (1.3-4) puts .04-.2 beyond 50. Absent from the pool: about .2-.33. Offline timsTOF formula/window
   misses are 0 of 1,250, so absent means in no database and not made by W1, unless the hidden set has more
   queries without [M+H]+ / [M-H]- (2-15 % of offline pools).
3. Non-database truths W1 reaches: about .05 (W0 .074 implies .04-.07; known-first puts W1's MRR on generated
   truths at .01-.035). Non-database share: about .25-.38.
4. Classes of non-database truths, from M4 (loose; strict in brackets): one exchange .71 (.59); multi-site with a
   held core >= 1/2, .13 (.19); truly no series .16 (.22). W1's reach on non-database truths (.05 / .3 = .15)
   falls on the one-exchange class (about .2 there). Among the unreached: one exchange .71 x .8 = .57, multi-site
   .13, none .16 (sum .86): shares .66 / .16 / .18 (strict .54 / .22 / .24). Weights at .25 unreached: one
   exchange about .14-.17, multi-site about .04-.06, truly no-series about .05-.06 (ranges over .2-.33 unreached: .04-.08 each).
5. After the current generator (wide_cond_lift; M4 loose made-given-one-exchange about .5), the one-exchange
   truths still unreached are about .15 x .6 = .09.

Assumption carrying most of the weight: hidden non-database truths resemble post-2017 natural products. If they
are unregistered synthetic compounds (e180-like), their series is usually registered when the compound is
(e180-absent series share .997), but the PubChem-out arm says the generator reaches .06 when it is not. The
public set's 133 molecules cannot tell these apart; no probe built so far separates them.

### 1.3 What reaching them is worth

value = weight x P(listed | writer) x E[RR | listed]

- Ceiling (every truly no-series truth first): .05-.07; with the multi-site class, .10-.12.
- E[RR | listed] for a generated truth: W1 C3 cells .50-.54 given listed; a writer that adds thousands of
  near-isomeric assemblies per query makes the rival set denser, so .3-.5 is used.
- P(listed): what a writer reaches. Truly no-series at the reach atom-level writers measured on novel truths
  (v13 1/77 @100, 9/77 @1000, section 2): .06 x .01-.12 x .4 = .0002-.003. Multi-site class if the holder is
  retrieved for a share h and the k-site edit of it is listed: .05 x h x .4, e.g. .006 at h .3.
- Comparison: the leaderboard top is about .54 against W1's .484.

## 2. Earlier de novo work: what it achieved, why it stalled

- v13 (`src/casmi/denovo/`, `docs/history/v13-generator-plan.md`): an encoder-decoder writing SMILES, conditioned
  on the formula, the inverse model's 512-d embedding of the spectrum and up to 4 retrieved relatives.
  - Novelty-capped C3 panel (n 77, nearest allowed structure < .65 Tanimoto), oracle formula: 1 hit @100,
    9 @1000; the edit generators 22-23 / 14-16 on the same panel (ABLATIONS 2026-11-08 "C3 de novo
    comparison"). v13 found 5 truths no edit arm reached. Cost 21.8 GPU-s per query for 4,096 draws + beam.
  - Measured against clean conditioning: 8 vs 30 hits @128 on 83 development identities (research.md, "Measured
    vs clean conditioning"). The decoder could write the truth when given the truth's own embedding; the
    spectrum's embedding does not carry what it needs. Alignment training (A/F arms) closed part of the latent
    gap (mean 1-cos .29 -> .10) and moved decoded hits 15 -> 25 of 161, still far below edits.
  - It stalled on process (contracts, certificates, frozen packets) and on a measured result: below edits at
    every budget, and the common-scorer MRR was never run.
- DiffMS (released): 5 of 15 hits, all truths in its training set; 0 of 26 W1-absent pub truths. Not adopted.
- E2S region decoding (`casmi.e2s.decode`): exact best-first decoding of a masked region of a seed under
  valence and formula constraints. Built and tested for correctness; the model-free study predicted reach .14
  at about 5e4 products a query; the flow model that would supply logits (t1) scored .021 as a ranker and was
  dropped. Never measured end to end.
- Reading: all three write atoms or bonds and rely on a learned map from the spectrum to atom-level choices.
  What the spectrum determines is at the level of fragment formulas (section 3). A writer whose units are
  fragments can use the spectrum's exact facts directly; v13's single embedding discards them (the 8 vs 30
  gap). Reused: `casmi.e2s.decode` (for frame-level completion, a later arm), `casmi.generate.cuts`
  (coupling, standardisation), the substituent vocabulary. Discarded: v13 and its alignment stack.

## 3. What a spectrum determines about an unknown structure

Facts from this repository unless marked general chemistry.
1. Precursor formula: W1's top formula is right for .97-.99 of queries.
2. Every annotated peak's subformula; at timsTOF accuracy unique for small fragments. Which fragments form
   carries most of the ranking information (peak presence alone .78-.81 among near rivals vs .85 with
   intensities).
3. Neutral losses of detachable groups (glycosides, esters, acyl, prenyl; general chemistry) appear as
   precursor-to-peak differences, and the ion left after losing them is the core. Complementary pairs decide
   .28 of near pairs (E1). Measured here for the decomposition the writer needs: F2.
4. Energies are separate evidence (20 vs 60 eV cosine .01-.23): low energy shows losses, high energy the
   core's own fragments.
5. Positions are weakly determined: near rivals at Tanimoto .7-.85 beat the truth's replicate .10-.20 of the
   time.

So the spectrum fixes a structure's partition into a core and detached pieces by formula, and constrains the
core by its own fragments; it leaves positions to a few alternatives. A writer should choose formulas and parts,
which the spectrum states, and leave positions to the scorer, which has to rank them anyway.

## 4. Design tested: assembly from spectrum-read parts (killed by F2)

Kept as specified so the kill can be checked against it.

### Memory
- Pieces: the substituent vocabulary already counted over the seed universe (4.74M distinct single-mark
  substituents; formula-keyed).
- Cores: every core with 1-3 marks of every public structure (natural-product world, library; PubChem as a
  measured extension), at least a quarter of its molecule, keyed by (formula, marks). A core is a structure
  with its substituents cut at acyclic single bonds; one exchange is the case of one mark and a core of at least
  half. Built once on graphs (bond subsets by union-find in numba, a canonical core hash); RDKit only for the
  distinct cores. Size measured by F3 on a 5 % sample before the full build.

### Read (per formula hypothesis F of the query)
- Peak subformulas (shared with the scorer).
- Partition hypotheses (Fc; F1..Fk), k <= 3, Fc + sum Fi = F up to mark hydrogens, each Fi a piece formula
  and each supported by a loss peak (F - Fi up to H) or by the core ion (Fc plus mark hydrogens). Enumerated
  exactly from the observed losses; k = 0 (the whole) always kept. Ranked by a head on the network's peak
  states (trained, section "Training").

### Write
- Core retrieval: exact lookup (Fc, k). Each core is scored by the same network on the peaks a core can
  explain (fragments inside the core, from the fragment enumeration the scorer already does).
- Pieces: lookup by Fi, ordered by vocabulary count (the prior the exchange generator uses).
- Placement: a retrieved core carries its marks, so placement is the assignment of pieces to marks (at most
  3! = 6) times the piece choices. Best-first over (partition score + core score + piece prior) to a budget of
  assembled structures (about 300-3,000 a query, set by F5).
- Assemblies are scored by the full model on the same scale as database rows and exchange products, and
  enter the one softmax.
- Later arm, only if F1 shows frame-only truths are a material share and F1's core test fails them: a public
  frame with its differing region completed by `casmi.e2s.decode`.

### One network
The fragment-kinetics scorer already enumerates a candidate's fragments (<= 3 cuts) and predicts which peaks
they make. A core is scored by the subset of those fragments that lie inside it, so partial and complete
structures are judged by one set of weights. The partition head reads the same peak states. Writing is a
search over memory items under those scores; the network learns nothing separate for it except the partition
head.

### Training (uses only allowed data: library spectra of allowed sources, PubChem/COCONUT/LOTUS structures)
- Rows: the serving writer run on each training molecule with its own series deleted from memory (every core
  of at least half the truth that a public structure holds is removed with that structure), so the truth is
  present only if assembly reaches it. This is the E2S truth-deletion rule applied to the core memory.
- Partition head: cross-entropy over the enumerated partitions, the truth's partitions (those whose core the
  memory holds) as targets.
- Scorer: the E2S whole-set softmax, with assemblies as a third row source next to database rows and exchange
  products; the spectrum-swap control applies unchanged.

### Cost against the hardware bound
| step | per query | 400 queries on the T4 kernel (4 vCPU, 2 x T4) | bound and where waste would be |
| --- | --- | --- | --- |
| partition enumeration | ~1e3 formula lookups | < 1 s | hash lookups; none |
| core lookup | ~20 hypotheses x up to ~1e3 cores | memory read | index size (F3) |
| core scoring | up to 2e4 core passes | 8e6 passes, about 4 min at 2 x 17k/s; dedup across queries cuts it | cores are memory items: cached latents make this a dot product, as for database rows |
| assembly | 300-3,000 couplings | RDKit SMILES coupling ~1 ms: 2-20 min CPU | graph-level coupling in arrays (~10-50 us) and the metric key only for scored survivors: the 20-100x to remove before serving |
| assembly scoring | 300-3,000 tower passes | 0.1-1.2M passes, 6-70 s | as database rows |
| training rows | target <= 0.5 CPU-s a molecule (the reach build's .44) | 274k molecules: about 40 CPU-h, 2 h on 24 cores | the writer at serving cost; the core index is built once |

## 5. Falsifiers, run before the build

| id | question | how (cost) | kill line |
| --- | --- | --- | --- |
| F1 | Do no-series novel NPs decompose into parts the public world holds? | `parts_oracle.py`, M4 (185) and M1 targets (1,000), CPU 1-2 h | held core >= 1/3 with all pieces public for under .25 of no-series M4 loose truths: assembly cannot reach them; stop |
| F2 | Does the truth's own spectrum show its core ion? | `core_ions.py`, M4 spectra, CPU minutes | core ion seen under .35 of no-series truths with a held core, or within .10 of the +-CH2 control: the partition cannot be read from the spectrum; stop |
| F3 | How many assemblies does an oracle partition admit, and where does the truth rank among them? | core index on a 5 % universe sample (about 1 CPU-h) for counts; truth's rank among its oracle-partition assemblies under fwd_readout (CPU or < 0.2 GPU-h) | median assemblies over 1e5, or truth RR@25 among them under .25 |
| F4 | Is the true partition among the top partition hypotheses read from the spectrum, with no learning? | enumeration with an evidence count, M4 spectra, CPU minutes | true partition outside the top 20 for over half of the truths F1 and F2 pass |
| F5 | End to end without learning | F1-F4 combined on M4 loose, budget 300 / 3,000 | reach of no-series truths under .10 at 3,000 |

F1 and F2 were run for this document. F3-F5 were not: F2 removes their premise.

## 6. Results of F1 and F2 (predictions and outcomes in `data/tmp/decode_20261112/predictions.md`)

Jobs 19789 (pattern fingerprints, 638,974 world structures) and 19791 (1,185 targets, 8 workers, about 2 h wall,
about 8 GB PSS); F2 and the holder count run directly (seconds to minutes, under 1 GB). World = the seed universe
of `causes.py` (natural-product world and library) under each rollback; no-series = causes `one_any == 0`.

F1, parts present (`out/parts.parquet`):

| M4 no-series truths | n | held core >= 1/3 | >= 1/2 | and every piece a public substituent |
| --- | --- | --- | --- | --- |
| loose | 54 | .48 | .46 | .41 |
| strict | 75 | .51 | .48 | .41 |

Held cores are mostly at least half the truth with 2-3 marks (loose: k 2 for 10, k 3 for 15), typically
.9 or more of the truth, and the pieces are mostly trivial (methyl, Br, I, Cl, OH, OMe, NMe2; e.g. m4:36263 is two
methyls, m4:126883 three, m4:154254 I, Br and OH): a public structure with two or three small substituents
changed at once. So "every piece public" is nearly automatic. Predicted .45 / .20 / .5 of those: the first held,
the other two were high. My k <= 1 series flag reads .07-.12 below `one_any` (skipped when a larger multi-mark
core is found first), so tables use `one_any`; the M1 rows depend on the flag and are not read.
Labile cuts only (C-O, C-N, C-S acyclic bonds; red-team rerun, `/var/tmp/redteam_decode/labile.py`): held core
>= 1/3 for .15 (8/54 loose, 11/75 strict), under F1's kill line .25.

F2, the decomposition in the truth's own spectra (`scripts/core_ions2.py`, `out/core_ions2.parquet`; [M+H]+ and
[M-H]- library spectra, high-resolution when present; tolerance max(10 ppm, .002 Da); control = the same
lookups shifted by +CH2 or -CH2):

| truths with a held core (k >= 1) | n | core ion | control (union of 2 shifts) | partial ion | control | piece loss | control |
| --- | --- | --- | --- | --- | --- | --- | --- |
| no-series, loose | 25 | .16 | .08 | .28 | .32 | .28 | .32 |
| no-series, strict | 36 | .11 | .08 | .31 | .36 | .31 | .36 |
| one exchange, loose | 52 | .33 | .25 | .08 | .08 | .38 | .31 |

Red-team corrections (verified by running, `/var/tmp/redteam_decode/f2_recheck.py`, `f2_lowres.py`,
`glyco_pos.py`): the control is a union of two lookups (per shift, loose core control .04 / .08); for methyl
pieces the loss and partial controls hit the precursor ion (excluding it, loose loss control .20 against .28);
6 of 25 loose rows are low-resolution spectra that cannot match at .002 Da (rechecked at .3 Da: 1/6 against a
control of 3/6). High-resolution only: core ion .21 against .105 (loose), .13 against .10 (strict). Apparatus
check: on 300 library O-glycosides cut at the glycosidic bond, the aglycone ion is seen .64 against .23 / .26
([M+H]+ only .70 against .27 / .29). The absolute kill line (core ion under .35) fires after every correction;
labile-cut cores (the ones a spectrum shows) are held for .15 and seen in 2/3 and 1/7 of the few high-resolution
cases. The first F2 version counted the whole truth as a k = 0 core, whose "core ion" is the precursor; it is
superseded.

Holders (`scripts/holders.py`, `out/holders.parquet`), no-series truths with a held core: one world structure
holds the core (median); it is a library structure for .47-.54; it is among the truth's own 1,000 spectral
analogs for .08-.12 of all such truths, about .2 of those whose holder is a library structure (within 50:
.04-.08 of all); its Morgan Tanimoto to the truth is .43 (median; small substituent changes move the
fingerprint a lot).

Reading. The parts route fails for a structural reason: the decompositions the public memory holds differ from
the truth by small non-labile substituents, which a spectrum does not show as losses or core ions; the
decompositions a spectrum does show (labile groups) are rarely held. What remains reachable is the multi-site
class as a generator problem: given its holder, the precursor formula fixes the formula difference and k-site
small edits number about C(sites, k), 10^3-10^4 for k 3 (reasoned), within a serving budget if ordered by the
scorer. The bottleneck is retrieving the holder. A shift-aware spectral key does not add it: `casmi.analogs`
already searches fragments plus shifted neutral losses (red-team check).

## 7. Not built, with the reason

- Atom-level de novo decoders (SMILES, graph diffusion, flow): v13 9/77 @1000 on novel truths, DiffMS
  memorised, region decoding predicted .14 at 5e4 products; the spectrum constrains fragments, not atoms.
  Expected value on the truly no-series class (.05-.07): under .003.
- The parts assembly of section 4: killed by F2 and by the labile-cut F1.
- The query set as memory (other hidden queries' confident answers as seeds, for co-isolated series): M4's
  none vs loose gap (+.15 reach) is what co-reported compounds supply as seeds, but whether hidden queries
  contain co-isolated relatives is unmeasured and not measurable offline. A serving-only arm (second pass),
  testable on the LB once E2S serves generation.

## 8. Decisions for the lead

1. Close the de novo decoder (`casmi.e2s.decode` as a writer of new structures) in the E2S design: no build for
   truly no-series truths. State about .05-.07 of hidden weight as unreached in the loss budget.
2. Give e2s-reach the multi-site class (about .04-.06): k-site small edits (k 2-3) of a seed under the
   formula difference, ordered by the scorer, plus holder retrieval beyond spectral analogs (half the holders
   are store structures, not library). Total generator target then about .14 (.09 one exchange missed + .05
   multi-site). First number to get, cheap on CPU: on M4 loose, reach of k-site edits from the truth's 1,000
   analogs and from the store, at budgets 300 / 3,000.
3. The analysis's key assumption (hidden non-database truths resemble newly reported natural products) and the
   absent-vs-ranked split are not pinned by the probes: P-A does not separate them (section 1.2). No probe I
   know of does cheaply; flagging it, not proposing one.
4. Optional, serving-only: other hidden queries' confident answers as seeds (section 7).
