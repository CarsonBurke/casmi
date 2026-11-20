# Critique of our scorers against the spectrum-structure literature (2026-11-19)

Author: lit-spec. Scope: forward (structure -> spectrum) models, inverse (spectrum -> fingerprint/embedding)
retrieval, and joint scorers/rerankers, read against `docs/one.md` (F, q, prior/tilt), the scorer audit
(`data/tmp/audit_20261119/scorers.md`, `SYNTHESIS.md`) and ABLATIONS `toy-observe`, `toy-prior`, `toy-synth`.
De novo generation is lit-denovo's (`denovo-2026-11.md` on branch `lit-denovo`). Paper numbers are copied from
the notes in this directory, which cite table ids; every "for us" statement is an inference unless it cites one of
our measurements.

Our facts this is weighed against:
- F (one model) on np-ex: RR .35 over full DB same-formula windows; it loses .54 to rivals that replicate spectra
  separate, with 82 far rivals (replicate confusion .0007 per pair) above the truth per query (toy-observe).
  The .54 is one-sided headroom (an upper bound if every separable rival were fixed and nothing else moved) and
  .0007 is a measured pairwise replicate rate; they describe the same loss from two sides, are not independently
  achievable, and are never added or chained below.
- No scorer is trained against the rivals it meets at serving; 75% of serving rivals are generated (audit V2).
- Evidence is truncated: c2 reads the first CE and ~68% of sqrt-intensity weight (V4); fwd_ll's learned noise
  share hides predicted-but-absent ions (V3: fixing g at .99 takes fwd-v2 np RR .219 -> .306).
- Near positional/substituent isomers are not separable even by replicates; toy-prior finds no popularity-free
  prior that breaks NP-vs-NP ties.
- The hidden instrument is Bruker timsTOF (the Enveda-180 condition).
- F checkpoints 18k steps apart disagree on .07-.12 of rivals at Tanimoto >= .45 (toy-synth R1b).

## 1. State of the art (verdict)

**Forward models: GLACIER is still the best published forward model, and nothing newer beats it on a comparable
protocol.**

| Protocol | Best | Runner-up | Source |
|---|---|---|---|
| MassSpecGym full test, formula known, data-safe retrains, Hit@1 | GLACIER 39.47 | ICEBERG 36.18 (imputed CE; the repo's `msg_all` imputer picks each missing CE by fitting the true structure and writes it into the test tables, so this may be truth-informed: [ms-pred-code](ms-pred-code-2026-11.md) 1.8) | Wild v2 Table 3 ([massspecgym-wild](massspecgym-wild.md), branch lit-denovo) |
| MassSpecGym simulation subset ([M+H]+, CE annotated), <=256 same formula, R@1 | GLACIER + CF 49.88 (48.49 without CF) | ICEBERG 2.0 44.35 | [glacier](glacier.md) Table 1 |
| NIST'20 scaffold split, PubChem isomers, top-1 (forbidden data) | GLACIER + CF .460 | ICEBERG 2.0 .316 | [glacier](glacier.md) Table 2 |

- Papers since GLACIER that claim forward wins do not use a comparable protocol:
  - [FERA-MS](fera-ms.md): NIST20, 49 Morgan-nearest decoys, 28.9 / 28.5 top-1 vs FraGNNet-D3 19.4 / 20.0. Its
    FraGNNet and ICEBERG baselines fall below NEIMS, which reverses their own papers. No ICEBERG 2.0, GLACIER or
    MassSpecGym run.
  - [DeepMS2Reasoner (AIMe)](deepms2reasoner.md): NIST20-trained; 36.1 vs FraGNNet 30.8 (<=50 decoys). On its own
    50-candidate MassSpecGym protocol it gets 43.0 vs FraGNNet 39.5. The method supplement is not posted.
  - [FlexMS](flexms.md): a binned-head benchmark that never runs ICEBERG, GLACIER or FraGNNet.
  - [GIF](gif.md): LLM-proposed fragments, cosine .35 vs FraGNNet .52. A negative result.
- Inverse and forward now tie. With formula known on the full MassSpecGym test, data-safe MIST trained with 78M
  GLACIER-simulated pairs (MIST 4M-aug) gets 40.31 Hit@1 against GLACIER's 39.47. GLACIER is better at Hit@5/20
  (63.50 vs 58.87, 80.46 vs 73.02). The v1 53.76 "vFRIGID" row is withdrawn as test-informed (FRIGID v3, Wild v2).
- **Caveats:**
  - GLACIER, ICEBERG 2.0, MARASON and the Wild audit all come from the Coley group, with no independent
    reproduction.
  - MassSpecGym is Orbitrap/QTOF small molecules. No paper reports timsTOF, NP-only candidate sets, or generated
    near-isomer candidates. "SOTA" therefore means SOTA on database same-formula isomers of MassSpecGym chemistry.

**Inverse retrieval: the clean leader is augmentation, not architecture.**
- Clean formula-track Hit@1, without auxiliary data (Wild v2 Table 3): FLARE 22.66, MVP 13.96, JESTR 11.82, MIST 9.57.
- Newer claims:
  - [Separability-alignability](separability-alignability.md): R@1 .425 on the MCES mass track from simulated
    pretraining, MaxSim and candidate negatives. A spectrum-blind control recovers 52-66% of its candidate-training
    gain.
  - [MSAlign](msalign.md): R@1 30.8 on the MCES mass track. It is a 7-scorer fusion, 3 of the scorers are ppm-gap
    terms, and 53.7% of test precursors sit within 0.1 ppm of theory, so this is a partial formula leak.
  - [MS-CHER](ms-cher.md): 23.47 on the formula track, a tie with FLARE.
  - [UncertFP](uncertfp.md): baselines are not reproducible, so only its relative gains can be used.
  - [Iona](iona.md): 21.4 on formula candidates, with an undescribed molecule-side scorer.
- None trains against near-isomer rivals like ours.

**Joint scorers and rerankers:**
- Nothing published learns a joint p(S | G) and q(G | S) the way `one.md` does.
- The closest designs:
  - ESP: a rank-trained gate over two forward models, which loses on NPLIB1.
  - MS-CHER: a listwise reranker over 2-cut fragment matches, +8.5 on the formula track.
  - ActiveMS: corrects the forward score with candidate-candidate predicted-spectrum similarity, on simulated
    feedback only.
  - MARASON: retrieval-augmented ICEBERG, which trails ICEBERG 2.0 on the formula track (34.03 vs 44.35).

## 2. ICEBERG 2.0 and GLACIER, read against their code

Code: https://github.com/coleygroup/ms-pred at commit e2fc3a9 (2026-11-02), read 2026-11-19. The notes [glacier](glacier.md) and [iceberg2](iceberg2.md) carry
the details. The facts that change our reading:

1. **Both models already attend across fragments.**
   - ICEBERG Score has `frag-set-layers: 3`, a set transformer over its top-100 DAG fragments, in every config.
   - GLACIER mixes fragments in 7 layers: a 4-layer intensity decoder whose cross-attention is masked to each
     fragment's own atoms but whose self-attention runs across fragments, then 3 encoder layers (corrected
     2026-11-19, [ms-pred-code-2026-11](ms-pred-code-2026-11.md) 1.3).
   - So the October hypothesis "GLACIER's edge is cross-fragment attention" is wrong as stated. The two models
     differ in:
     - backbone: Graphormer, 5 x 256, vs ICEBERG's GGNN;
     - fragment-to-own-atom cross-attention;
     - support: <=200 learned breakpoint slots, deduplicated, vs a 100-node beam DAG;
     - training: one end-to-end pass, with MAGMa teacher forcing decayed after 2,500 steps. ICEBERG Score is
       also trained on its own generated top-100 support, so "trained on predicted support" is shared; no
       intensity gradient reaches GLACIER's breakpoint choice.
   - What both have and our F lacks is any interaction between fragments before intensities are assigned.
2. **The loss is binned cosine, not entropy, on MassSpecGym.**
   - Every MassSpecGym ICEBERG config uses `loss-fn: cosine` (trained at 0.1 Da, retrieved at 0.01 Da); only the
     NIST20 configs use `entropy`. GLACIER uses cosine at 0.01 Da (150,000 bins, max-pooled per bin in training,
     add-pooled at retrieval). All of them rank by entropy similarity.
   - The "+7.4 points from the entropy loss" ablation is therefore NIST-only and did not become the authors'
     MassSpecGym default. It is not a robust lever.
3. **The ion vocabulary is wide but bounded by hydrogen availability, not broken bonds.**
   - GLACIER emits 13 H shifts (-6..+6) x 2 base masses: charge retention (+adduct mass) or migration (-electron
     mass).
   - Removal is capped at min(fragment H, 6) and addition at min(H outside the fragment, 6). Outputs are
     independent sigmoids, max-pooled per bin in training and summed at retrieval.
   - In GLACIER the number of broken bonds enters only as a one-hot feature. ICEBERG Score at this commit bounds
     the shift by the summed broken bond order; the MAGMa labels cap it by H availability and tree depth
     (corrected 2026-11-19).
   - For [M+H]+ CRF shift s and CMF shift s+1 have the same mass, so the 26 outputs are 14 distinct m/z.
4. **Contrastive finetuning (CF), exactly.**
   - Each training item regenerates its decoys: 10 same-formula PubChem picks (uniform, with replacement) and 10
     `mutate()` products, deduplicated, then 5 sampled (corrected 2026-11-19: not a fixed pool). `mutate()` is
     formula-preserving: down/up bond-order pairs, ring break/make, and cut-and-paste at p .6. It rejects any
     product with a ring larger than 6, so a macrocycle's only mutants are ring-opened ones (easy decoys).
   - Ranking: the target's and decoys' sparse JS-type entropy distances (`contr-loss-fn: entropy`) are compared
     with the sorted distances through a Sinkhorn soft permutation at tau .05 (App. E of the paper says .5).
     P(target is rank 1) is the [0,0] entry, and the loss is relu(-log(P + .4)). It saturates once P >= .6, and
     the cosine fit loss stays on. ICEBERG's finetune is the same construction with 3 of 10 pre-generated decoys
     per item, the ranking distance hard-coded to entropy whatever the fit loss (`iceberg/inten_model.py:754`,
     corrected 2026-11-19), and a .5 offset (784).
   - GLACIER: validation decoys are cached per worker and validation also uses Sinkhorn (`use_hun` is a no-op
     there); the fragment loss stays on only for the target, and the finetune restarts MAGMa teacher forcing for
     2,500 steps. ICEBERG: validation re-samples decoys per item and uses Hungarian matching.
5. **Conditioning.**
   - CE is a sinusoidal embedding concatenated to every atom. A missing CE becomes a fixed zero "merged" embedding.
   - The instrument is a one-hot (Orbitrap, QTOF), and the MassSpecGym configs are [M+H]+ only. GLACIER's
     MassSpecGym dataset is the 119,029-spectrum simulation subset (observed, integer-floored CEs). Conditions are
     concatenated onto atom features only.
   - No timsTOF; no library or lab term.
6. **Failure modes.**
   - Authors' own:
     - no heavy-atom rearrangements;
     - MAGMa-supervised support cannot exceed MAGMa's reach;
     - implausible breakpoints are left to the intensity head to suppress.
   - Ours (inferred):
     - Binned cosine has no likelihood of unexplained peaks and no noise model. A candidate is never penalised for
       a peak nobody predicted except through the norm.
     - CF ranks by a binned distance (JS-type entropy for GLACIER), not a likelihood. Its effect on MassSpecGym
       is +1.4 (inside the CIs), against +13.5 on NIST random.
     - Decoys are PubChem plus single mutations, never the candidate lists the model ranks.

## 3. Our components against the literature

Each item gives what we do, what the best published alternative does differently, what the evidence says for our
setting, and how to go beyond it.

### 3.1 F is trained on positives only (the largest gap)

- **What we do.** F maximises sum_p w_p log density_p for the truth only. `one.md` withdrew the discriminative arm
  ("F gets no discriminative term"; E3: contrasts over sampled rivals learned p_pos/p_neg).
- **Literature.** Every paper that trains against candidates reports gains, and the size depends on how close the
  negatives are to the evaluation candidates:

  | Paper | Change | Gain |
  |---|---|---|
  | [glacier](glacier.md) | CF | +13.5 NIST random, +7.6 scaffold, +1.4 MassSpecGym formula |
  | [iceberg2](iceberg2.md) | CF | +0.6 |
  | [msalign](msalign.md) Table 5 | in-batch -> candidate-set negatives, architecture fixed | 19.5 -> 47.5 R@1; even 1 candidate negative beats 16k in-batch |
  | [ms-cher](ms-cher.md) | listwise reranker over the served lists | +8.5 formula track |
  | [csu-ms2](csu-ms2.md) | same-formula batches | about +6 R@1 |

- **Counter-evidence.** [separability-alignability](separability-alignability.md) finds a spectrum-blind scorer
  recovers 52-66% of the candidate-training gain: candidate negatives teach "library structure vs decoy". Our E3
  failure is the same effect.
- **Disagreement with `one.md`.** The withdrawal rests on E3. But toy-observe locates F's deficit at far rivals
  (Tanimoto < .3), where spectra are decisive (.0007 confusion per pair). A positives-only MLE never constrains
  its density on structures unlike the truth, and V3 shows that is exactly where it leaks.
  - q's pmi cannot repair it. In log F + beta pmi with beta about .1, an F error of several nats outweighs pmi.
  - So "the isomer channel is q's" answers near rivals, not the measured far-rival loss.
- **How to go beyond, without E3's shortcut.**
  1. **Symmetric measured-rival contrast.**
     - Take same-formula groups in which several structures each have their own spectra (toy-observe's 1.19M
       truth-vs-rival margins come from such groups).
     - For each spectrum, apply a softmax over the group's structures of the summed log-likelihood itself,
       sum_p w_p log density_p. That is exactly the serving decision rule.
     - Every structure is positive for its own spectra and negative for the others'. This balances graph
       frequency, so the best *graph-only* classifier is uniform. It does **not** stop a spectrum-dependent model
       from profiting from an additive per-graph offset: in a two-structure group with truths A and B, if the
       A-minus-B logit is +2 under A's spectrum and +1 under B's, mean CE is .720; subtracting 1.5 from A under
       both spectra gives .474. So F can still learn per-graph biases that act as a prior at serving. Balancing
       is not a removal by construction; the bias has to be measured.
     - Required protocol: one weight per molecule (not per spectrum, so many-spectrum molecules do not dominate);
       report the crossed assignment and both individual decisions (each spectrum's own ranking), not only the
       mean CE; run the same metric on shuffled bags (spectra reassigned across groups), where any remaining gain
       is graph bias; and count missed truths on real serving lists, not only on measured groups.
     - Keep the MLE term, as GLACIER and ICEBERG do. Use a saturating form, relu(-log(P_top1 + delta)), or a
       listwise softmax at a temperature, so the gradient switches off once the truth leads. This limits the
       likelihood-vs-ranking conflict that sank joint-rank-mined.
  2. **Then add the served rivals** (DB window from cached latents, writer outputs, edit isomers) as a second term.
     - Required control: score each query's list with a same-formula *swapped* spectrum. The lift must vanish
       there; this is Separability's spectrum-blind control in our setting.
     - F can learn "decoy-looking -> diffuse prediction", which lowers the likelihood under any spectrum. The
       swapped control detects it.
  3. **Select checkpoints on window RR**, not on val_ll. FlexMS (GCN ranks better than its cosine predicts),
     FraGNNet and GLACIER (CF lowers cosine and raises top-1) all show fit and ranking diverge.
- **Evidence it helps here.** Indirect but consistent across forward and inverse papers. Our own negative (E3,
  joint-rank-mined) used asymmetric sampled negatives on a shared head; the symmetric form has not been tried.
- **Expected gain:** plausibly the largest of any item, because it targets the separable loss (bounded above by
  the .54 one-sided headroom; the realisable share is unknown). Unmeasured; a read on the np-ex window under the
  protocol above decides it.

### 3.2 The scoring statistic and the missing-ion term

- **What we do.** Per-peak mixture density with a learned noise gate. Predicted ions with no observed peak affect
  the score only through normalisation (V3).
- **Literature.**
  - ICEBERG and GLACIER: binned cosine. Its denominator penalises predicted mass on absent peaks symmetrically.
  - ICEBERG 2.0 (NIST): JS-type entropy distance.
  - [deepms2reasoner](deepms2reasoner.md): KL with one shared "other" bin that collects both unexplained observed
    peaks and predicted mass matching no peak.
  - [fera-ms](fera-ms.md): an out-of-support bucket. A pairwise "push predicted-absent ions down" loss exists in
    its code but is switched off.
  - None models detection.
- **Our evidence.** g = .99 lifts fwd-v2 np RR from .219 to .306 (V3). F inherits the same gated sum with g
  initialised near .23.
- **Beyond.** Add an explicit detection likelihood, with the detection curve *estimated for the competition
  spectra*, not assumed.
  - There is no known floor to borrow. The ~1%-of-base cut in our Enveda-180 release is a property of that
    released table ([enveda-180](enveda-180.md)). The visible e180 rehearsal placeholder (`test.parquet`, 1,213
    scans; not the hidden rerun) is not cut: 92.6% of 400,707 positive peaks are below 1% of base (90.6% after
    our top-512 preprocessing), 1,165 scans on 391 of 400 molecules have such peaks, and the median scan minimum
    is about .006% of base (`data/tmp/toys_20261119/astra/challenge_blockers/floor.json`). So the threshold
    depends on the pipeline or release product within Enveda data. For the hidden set neither "floored" nor
    "low peaks retained" is established, and the design must hold under both: the curve is a fitted, per-scan
    quantity, never a constant.
  - Model: for each item i with predicted relative intensity r_i, p_det(i) = sigmoid(a (log r_i - log c) + b),
    where c, a and b are fitted, per acquisition or per scan (local censoring: c can depend on the scan's own
    intensity distribution, peak count and the top-512 cut).
  - Fit the curve from evidence that does not presuppose the floor: persistence of an ion across independent
    replicate scans of the same compound and CE, or high-confidence matched ions of training truths, counted
    only in m/z regions where a peak could have been observed (inside the scan range, not masked by the
    preprocessing cap).
  - Add sum over unmatched observable items of log(1 - p_det(i)), and sum over matched items of log p_det(i),
    to the peak likelihood. This is a Bernoulli-detection x mixture model rather than a heuristic floor. It is the
    "absence of ions a candidate should give" channel the audit names, and it keeps the candidate-independent
    noise model that F's PeakNoise already has.
  - Unmeasured: whether peaks far below 1% carry structural signal or are mostly noise. With 90% of peaks there,
    the answer sets how steep the fitted curve is and how much the absence term can say. It also bears on
    sqrt-weighting (which already down-weights them) and on the top-512 cap.
- **Test.** First rescoring only (CPU, on F's dumps): the g-sweep the audit proposed, and then the detection term
  fitted on held-out truths. Retrain only if the rescoring moves window RR.
- **Expected gain:** high and cheap. It is the one change already measured to move a sibling model by about .09
  RR offline.

### 3.3 Fragment interactions in F's emission

- **What we do.** Each fragment state, FiLM-modulated by the acquisition, emits logits over 42 items
  independently. Items log-sum-exp per formula, and the normalisation is the only coupling between fragments.
- **Literature.** ICEBERG Score (3 set layers over 100 fragments) and GLACIER (7 fragment-mixing layers over <=200
  fragments: 4 atom-masked decoder layers with cross-fragment self-attention, then 3 encoder layers) both let fragments compete before intensities are assigned. Neither
  ablates it. GLACIER's encoder ablation (GNN .433, Graphormer .418 test loss) is small.
- **For us.** Mid-Tanimoto rivals share fragment formulas (decoys reach .772 of the truth's .781 sqrt weight), so
  what separates them is the relative intensity of shared ions. That is a competition effect: which bond breaks
  depends on what else can break.
- **Beyond.** Add 2-3 attention layers over the per-structure *formula-pooled item states* (hundreds per
  structure), not over the up-to-8192 raw fragments.
  - This is cheaper than either published model and keeps F's cacheable T(G).
  - Condition the attention on the acquisition, so CE-dependent competition (breakdown curves) is representable.
- **Expected gain:** moderate. Unmeasured; no published isolation.

### 3.4 Fragment support: enumerated vs learned

- **What we do.** <=3-cut bond enumeration, cap 8192, 42 items.
- **Literature.**
  - GLACIER learns breakpoints, MAGMa-supervised, with no reach beyond MAGMa.
  - DeepMS2Reasoner uses symbolic actions with H transfer, ring opening and internal excision.
  - FERA-MS measures coverage: depth-3 cuts 47% of intensity, with H shifts 92%, with neutral losses 96%.
- **Our evidence.** F's chance-corrected coverage equals the sub-formula ceiling (S1 .70 vs .68; K1 .72 vs .72;
  forward-one coverage study).
- **Verdict:** keep enumeration. A learned detector buys speed (GLACIER 1.3 vs 10.8 ms/spectrum), not support, and
  our cost is dominated by window size, which cached T(G) already addresses.
  - CO / CO2 / NH3 loss channels add no support beyond sub-formulas.
  - They may still help as *structural attributions* (which fragment explains an ion). That is a low priority.
  - The only measured coverage gaps, above 50 eV and on F's misses, are better served by the sub-formula
    component already proposed in `one.md`.

### 3.5 Collision energy and stepped spectra

- **What we do.** F treats each CE as its own spectrum, with CE in the acquisition FiLM. c2 reads the first CE only
  (V4). The inverse model reads CE summaries.
- **Literature.**
  - ICEBERG 2.0 predicts per CE in eV (NCE -> eV = NCE x precursor m/z / 500) and sums per-CE predictions for
    stepped acquisitions. CE adds +1.1 top-1 and +4.4 top-10.
  - DeepMS2Reasoner gains 6-12 top-1 points by combining a compound's spectra across energies.
  - Enveda-180 acquires 20/40/60 eV; the full ladder exists for 78.3% of groups.
  - np-ex queries also carry 20/50 and 20/40/60/80 ladders (V4).
- **Beyond.**
  - Serve a stepped spectrum as the mixture of per-CE predictions (sum_e pi_e(i)), not as a "CE 20" spectrum or a
    CE summary. F can compute this exactly, because its emission is per acquisition.
  - Check F's per-rung RR on CEs absent from Enveda-180 (50, 80 eV) before trusting interpolation.
  - For q and the inverse model, fix V4 (all peaks, all energies).
- **Expected gain:** moderate on q and the inverse model, where evidence is dropped today; small on F.

### 3.6 Instrument and acquisition conditioning

- **What we do.** F: FiLM on library, domain, adduct, CE, precursor and polarity. The inverse model conditions
  test spectra as enveda-180 through the domain row (V1).
- **Literature:**
  - GLACIER and ICEBERG: one-hot Orbitrap/QTOF.
  - [ms2deepscore2](ms2deepscore2.md): an instrument one-hot adds nothing (Supp. Fig. 5), but its target is
    instrument-invariant.
  - [iona](iona.md): relative-mass attention is robust to ppm drift.
  - [cross-instrument-dg](cross-instrument-dg.md): claims cross-instrument generalisation but never tests it.
  - [sparc](sparc.md): reference-guided test-time specialisation lifts cosine under domain shift, with no ranking
    evaluation.
- **Verdict.** No paper evaluates timsTOF or measures a ranking gain from instrument conditioning. Our own
  evidence (toy-observe: cross-acquisition references lose even far rivals) says the condition matters more than
  the literature can show. The competition file already holds 816k Enveda-180 timsTOF spectra.
- **The levers are ours:**
  - select every scorer under the served condition (library "unknown", domain timsTOF, np-ex);
  - fix V1;
  - decide whether F's library row for np-ex queries should be the e180 row (same instrument) rather than an
    untrained one (S4).

### 3.7 The inverse / pmi channel (q and v3_frag)

- **What we do.**
  - v3_frag: in-batch retrieval CE plus a 16-way cross CE over random same-formula DB decoys (saturated at train
    accuracy .92-.95; np within-formula MRR .14).
  - c2/q: maximum likelihood of the structure string or graph; pmi = log q(G|S) - log q(G|f).
- **Literature.**
  - Candidate-set negatives (MSAlign, MS-CHER, CSU-MS2; 3.1).
  - Fine-grained peak-to-structure evidence: MaxSim over peak and atom tokens (Separability .369 -> .463 MRR); the
    FLARE peak-atom cross head; MS-CHER's fragment-match reranker.
  - Explicit neutral-loss and peak-difference views (UncertFP).
  - Calibrated per-bit evidence.
- **For us.** q's pmi is already a fine-grained conditional likelihood, so it does not need MaxSim. Its weakness is
  *what it sees*: truncated peaks and the first CE (V4), plus a catalogue-weighted prior.
- **Beyond.**
  1. Feed q every peak and every CE.
  2. Give q's spectrum encoder pairwise mass-difference attention biases. This is Iona's relative-mass bias, added
     to absolute m/z and a precursor token. Neutral losses become first-class without a hand-built "loss view".
  3. Simulated-pair augmentation (3.8).
- The v3_frag cross head is a legacy component. Do not tune it.

### 3.8 Simulated-spectrum augmentation for q

- **Literature (strongest documented lever in inverse work):**
  - MIST 9.57 -> 40.31 Hit@1 with GLACIER spectra of 3.9M molecules (78M pairs), data-safe (Wild v2 Table 1).
  - Separability: .232 -> .463 MRR from 98M GLACIER/FraGNNet spectra at 8 CEs. It needed fixes for the gap to real
    spectra: squared intensities, a 6.1e-4 floor, mass reweighting, m/z blur.
  - CSU-MS2: isomer-batched simulated pretraining adds about +6.
- **Ours.** fwd-v2-simulated augmentation gave the inverse model np +.011, under the gate. c2 already uses fwd-v2
  spectra for prior rows (synth2).
- **Why it may still pay.** The published gains come at about 10x our earlier scale, from a better simulator, with
  an inverse model that had little real data (MassSpecGym 194k spectra vs our 2.18M). Our larger real corpus
  shrinks the expected gain.
  - Where it should still matter is q's *novel reach and pmi on structures nobody measured*. That is the
    never-listed weight, which real data cannot cover.
- **Beyond.**
  - Synthesise with F in the timsTOF condition at the hidden ladder's energies, with replicate noise from the
    F-world (toy-synth), over the catalogue NPs and the edit neighbourhoods of retrieved candidates. The pool is
    chosen without truths, so it is not test-informed (the Wild v2 rule).
  - Separability's warning applies: give synthetic spectra to positives and rivals alike, or q learns
    "synthetic vs real" as a decoy prior.
- **Expected gain:** moderate, concentrated on the novel term. Cost is GPU synthesis, bounded by F's throughput.

### 3.9 Arbitration between F and pmi, and calibration

- **What we do.** A fixed beta. An oracle arbiter would add +.07 top-1 (`one.md`).
- **Literature.**
  - [selective-retrieval](selective-retrieval.md): the entropy of the softmax over candidates and the max
    probability are the best correctness signals. The score gap is worse, and fingerprint uncertainty is near
    random.
  - [conformal-retrieval](conformal-retrieval.md): max-p is the best variable for group-wise calibration, and
    conformal sets are too large for novel structures to serve as filters.
- **Beyond.** Make beta a function of per-query features:
  - each scorer's window entropy and max-p. A temperature fitted to MRR is unidentified for a single score
    (any positive temperature preserves rank), so fit each scorer's temperature by NLL of the truth on separate
    folds first, then test the arbiter on the cases where F and pmi disagree;
  - whether the two scorers' top-1 picks agree;
  - log window size;
  - the catalogue-distance signal toy-prior asks for.

  Fit it cross-fitted on series-held-out rows. This is cheap and needs no retraining. Expected gain: small to
  moderate, a fraction of the +.07 oracle.

### 3.10 Checkpoint variance at close rivals

- toy-synth: two F checkpoints disagree on 7-12% of rivals at Tanimoto >= .45.
- No paper ensembles forward models for ranking, except ESP's two-model gate.
- **Beyond.** Score with the mean log-likelihood over K EMA snapshots or seeds, and use the disagreement as a
  confidence feature for 3.9. Cost is K times F inference over the window, which cached T(G) makes affordable
  for K = 2-3.
- Expected gain: small to moderate at close rivals.

### 3.11 Reference and analog channel

- **Literature.**
  - MARASON: retrieval-augmented forward, +7.6 on NIST but -10 vs ICEBERG 2.0 on the MassSpecGym formula track.
  - SPARC: improves cosine under shift; no ranking evaluation.
  - [activems](activems.md): its whole gain comes from candidate-candidate predicted-spectrum similarity, a
    useful structural idea.
  - [ms2deepscore2](ms2deepscore2.md): analog top-1 of 3.9% for the single best analog, with the largest error in
    the Tanimoto .9-1.0 bin.
  - [spectraverse](spectraverse.md): matched-precursor cosine separates same from different compounds at AUROC
    about .75.
- **Verdict.** There is no evidence that a reference channel separates same-formula near-isomers. Its value for us
  is class detection (library-present vs not) feeding the class-conditional tilt and 3.9, as `one.md` already
  frames it. Do not build a MARASON-style forward.

### 3.12 Evaluation hygiene the literature now demands

- **Spectrum-blind and swapped-spectrum controls** for every trained-against-candidates scorer (Separability;
  Wild: PubChem order alone reaches 49.98 Hit@1).
- **Select on ranking, not fit** (FlexMS, GLACIER Table 4, FraGNNet).
- **Leakage:**
  - augmentation pools must not be chosen with truths (FRIGID v2 -> v3: 18.29 -> 9.05 de novo);
  - pretrained encoders can carry test spectra (DreaMS contrastive stage and MoNA, per Separability);
  - near-duplicate spectra are about 1/3 of MassSpecGym (Spectraverse).
  - Our eval sets need the same near-duplicate check across the train/eval boundary.

## 4. Ranked replacements and extensions (expected hidden gain for us)

Expected gains are judgement, not measurement. Each item names the read that decides it.

| # | Change | Replaces / extends | Evidence | Decisive read | Cost |
|---|---|---|---|---|---|
| 1 | Symmetric measured-rival listwise term on F's own log-likelihood, plus a served-rival term with a swapped-spectrum control; select on window RR | F positives-only MLE; reverses `one.md` "no discriminative term" | GLACIER/ICEBERG CF, MSAlign, MS-CHER, CSU-MS2; risk from Separability/E3 | np-ex window RR (.35 baseline) and far-rival count (82/query); per-molecule weights, both individual decisions, shuffled-bag and swapped-spectrum controls (graph bias is not removed by balancing); missed truths on serving lists | GPU finetune; rivals' cached latents |
| 2 | Detection (missing-ion) likelihood with a detection curve estimated on competition spectra (replicate persistence / matched ions, local censoring); rescoring first | F's gated sum (V3) | V3 g-sweep +.087 RR on fwd-v2; deepms2reasoner "other" bin; FERA-MS OOS | CPU rescoring of F dumps on np-ex windows | CPU, then a small retrain |
| 3 | Attention across formula-pooled item states, acquisition-conditioned | F's independent per-fragment emission | ICEBERG (3 set layers) and GLACIER (7 mixing layers) both have it; no isolation; fwd-v3 tied; code reading lowers it (ms-pred-code 2.4) | mid-Tanimoto (.45-.85) rival RR | small model change |
| 4 | q sees every peak and every CE; relative-mass attention bias; stepped spectra as per-CE mixtures in F | c2/q truncation (V4); CE summaries | CSU-MS2 (dropping <5% peaks costs ~11 R@1); ICEBERG 2.0 CE; DeepMS2Reasoner +6-12 | q pmi on clean z and np-ex with full input | retrain q |
| 5 | Synthetic timsTOF pairs from F for q, over catalogue NPs and edit neighbourhoods, given to positives and rivals alike | q trained on real pairs plus prior rows | MIST 9.57 -> 40.31; Separability .232 -> .463 | novel_z reach@25 and pmi | GPU synthesis |
| 6 | Per-query beta from window entropy, max-p (temperatures fitted by NLL on separate folds), agreement and catalogue distance; tested on disagreement cases | fixed beta | selective/conformal retrieval | cross-fitted K1 rows; oracle +.07 bound | CPU |
| 7 | F checkpoint ensemble, disagreement as a feature | single F | toy-synth R1b | close-rival RR | 2-3x F inference |
| - | Not recommended: learned fragment detector (GLACIER) for accuracy; ±6 H vocabulary; entropy loss by itself; MARASON-style retrieval-augmented forward; LLM fragmentation (GIF); binned heads (FlexMS) | | | | |

Interactions:
- Items 1 and 2 both target F's far-rival leak. Do 2 first, because it is a rescoring; item 1's gain should then be
  read on top of it.
- Item 6 depends on F being clean (item 1 or 2), as `one.md` notes.
- None of these addresses the never-listed weight except item 5 (q's reach). The literature has nothing for
  near-isomer NP-vs-NP ties that are not separable by spectra (toy-prior).

## 5. What the literature cannot settle

- **timsTOF.** No forward or inverse model reports timsTOF or Enveda-180 results, or cross-instrument ranking.
- **Generated near-isomer candidates.** No benchmark uses them. GLACIER and ICEBERG train against single mutants
  but never evaluate on them.
- **Natural products at scale.** NPLIB1 is NIST-derived, and no NP-specific forward benchmark exists since ICEBERG
  v1 (.290 top-1, NPLIB1).
- **Joint generative scoring.** No paper scores with both p(S|G) and q(G|S) from one joint, so our K1 result
  (F +.169, pmi +.08 on series-held-out z) has no published comparison.
- **Independent reproduction of GLACIER.** It does not exist.

## New notes added 2026-11-19

Forward: [flexms](flexms.md), [fera-ms](fera-ms.md), [deepms2reasoner](deepms2reasoner.md), [gif](gif.md),
[activems](activems.md). Inverse and reranking: [msalign](msalign.md),
[separability-alignability](separability-alignability.md), [cross-instrument-dg](cross-instrument-dg.md),
[csu-ms2](csu-ms2.md), [ms-cher](ms-cher.md), [uncertfp](uncertfp.md), [ms2metgan](ms2metgan.md),
[bin-or-not](bin-or-not.md). Encoders and similarity: [lsm-ms2](lsm-ms2.md), [iona](iona.md),
[ms2deepscore2](ms2deepscore2.md). Data and calibration: [enveda-180](enveda-180.md),
[spectraverse](spectraverse.md), [selective-retrieval](selective-retrieval.md),
[conformal-retrieval](conformal-retrieval.md). Updated with code-verified details: [glacier](glacier.md),
[iceberg2](iceberg2.md).
