# LLM + tools: LLMs Depend on Specialist Tools for Out-of-Distribution Generalization in MS/MS Structural Elucidation

| | |
|---|---|
| Authors, venue, year | Devesh Shah, Gabriel Asher, Cailum M. K. Stienstra, Tomo Oga, Antonio H. de O. Fonseca, Niall O'Connor, Michael Widrich (Matterworks, Inc.; all authors are employees and shareholders); arXiv 2611.03308v1, 2 Nov 2026. Accepted at the NeurIPS 2026 Workshop on Agentic Systems for Molecular Sciences (as "LLMs Depend on Specialist Tools ...", OpenReview yU65nxzASO) and at the ICBINB Failure Modes of AI in Biology workshop (as "LLM's Cannot Elucidate Structure on Out-of-Distribution MS/MS Spectra", OpenReview y6BxYGHpXb). Same study, same headline numbers |
| Links | arXiv 2611.03308 (https://arxiv.org/abs/2611.03308); the text says code and tool schemas are released, no URL in the paper |
| Full text | [full/llm-tools-msms.md](full/llm-tools-msms.md) |
| Task | benchmark of an LLM agent (Claude Opus 5) for de novo MS/MS elucidation, with a tool-ablation ladder |
| Input → output | MS/MS peaks + precursor m/z + **true neutral formula** → 5 ranked SMILES |

## Claim in one paragraph

On 100 MassSpecGym v1.5 test spectra, split 50/50 by literature footprint (PubMed records linked in PubChem), a tool-less frontier LLM gets 52% top-1 on well-documented analytes and 2% on undocumented ones. The gap is recall, not reasoning. Subformula annotation and a forward model (GLACIER) raise only the documented arm. A de novo generator as a tool raises the undocumented arm to 12% (FRIGID), 26% (MS-GPT) or 38% (in-house LSM-Gen) top-1. On that arm the agent is a re-ranker of the generator's pool: it ranks the truth first in 67-95% of the cases where the pool holds it, and it almost never proposes a correct structure the pool lacks. On the undocumented arm the agent's top-1 ends at or below the generator's pool coverage (26% vs 36% for MS-GPT, 38% vs 40% for LSM-Gen). Their conclusion is that proposal (generation), not ranking, is the bottleneck out of distribution.

## Method

- Agent: Claude Opus 5 at high reasoning effort, 64k output tokens, at most 20 tool calls, fresh context per spectrum, one system prompt for every tool run (Sec. 2, App. C). The task supplies the true neutral formula. Tool outputs were screened for ground-truth leaks. Spectra are re-run until each experiment has 100 usable answers.
- Cumulative ladder: L0 no tools; L1 + subformula annotation (MIST-CF script); L2 + forward prediction (GLACIER); L3 + one de novo generator, whose candidates are added to the agent's candidate set. The generators are also run alone as non-agentic baselines.
- Generators. FRIGID at 400 draws; MS-GPT at 2,000 draws; LSM-Gen (in-house, architecture undisclosed, retrained for the paper) at 2,000 draws. All three condition on the same MIST vFRIGID encoder training data: FRIGID and MS-GPT share one checkpoint, and LSM-Gen "uses the same dataset for comparability" (App. F). That dataset is ICEBERG-simulated spectra of 457,818 PubChem structures, with ICEBERG trained on the MassSpecGym train fold only.
- Decoder provenance (App. E):
  - FRIGID and MS-GPT pretrain on SAFE-GPT with test structures removed by exact 2D InChIKey only.
  - FRIGID keeps 17% of SAFE-GPT strings that do not parse, so they fall outside the exclusion list.
  - MS-GPT warm-starts from the public datamol-io/safe-gpt checkpoint, trained on the uncurated collection, so the exclusion applies only to its second stage.
  - LSM-Gen is trained from scratch on MassSpecGym v1.5's 50M leakage-reduced set, which drops molecules at ECFP4 Tanimoto >= 0.7 to any test structure.
- Metrics: top-1/top-5 exact match on InChIKey-14, Tanimoto@1 (ECFP4 2048), MCES@1. McNemar and Wilcoxon tests against L0, unadjusted.

## Data

- **The split** (Sec. 2, App. B Table 2):
  - Source: the MassSpecGym v1.5 test fold, 17,556 spectra, 2,992 standardized analytes (Gupta et al. pipeline).
  - Spectra with three or fewer fragment peaks are removed first. Each analyte keeps one spectrum, the one with the median peak count.
  - "Textually OOD": zero PubMed records linked in PubChem, no MeSH entry, and a systematic IUPAC-style title. 1,166 eligible analytes.
  - "Textually ID": at least 100 PubMed records, a MeSH entry and a common-name title. 215 eligible.
  - 50 OOD analytes are drawn at random. Each is paired with the nearest unused ID analyte by precursor m/z and peak count, and where possible by adduct (48/50 pairs) and instrument (41/50).
  - "OOD" here is textual only, not chemical novelty. Every analyte is in PubChem and sits in MassSpecGym's MCES-held-out test fold.
- Forbidden-data flags:
  - The encoder corpus is ICEBERG-simulated from the MassSpecGym train fold. MassSpecGym includes GNPS-NIST14-MATCHES and HMDB-derived spectra (see [massspecgym](massspecgym.md)).
  - The SAFE-GPT/UniChem decoder corpora include HMDB (cluster_denovo).
  - The LLM's own pretraining is unknown. App. G shows PubChem pages list MS/MS peaks from MoNA, MassBank, HMDB and NIST for 31 of the 100 analytes.
  - Nothing here is a checkpoint we could use. The benchmark design is the reusable part.

## Results

Table 1 (100 analytes, 50 ID + 50 OOD; formula given; percentages; stars are significance against L0, stars in parentheses mean significantly worse than L0):

| | Model | Top-1 ID | Top-1 OOD | Top-1 All | Top-5 ID | Top-5 OOD | Top-5 All | Tani@1 ID | Tani@1 OOD | Tani@1 All | MCES@1 ID | MCES@1 OOD | MCES@1 All |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Non-agentic | FRIGID | 24(*) | 6 | 15 | 30(*) | 12 | 21 | 0.51 | 0.38 | 0.44 | 9.4(*) | 11.6 | 10.5 |
| Non-agentic | MS-GPT | 48 | 18* | 33 | 54 | 30*** | 42* | 0.69 | 0.50*** | 0.60** | 6.2 | 9.8*** | 8.0 |
| Non-agentic | LSM-Gen (in-house) | 60 | 32*** | 46** | 64 | 36*** | 50** | 0.73 | 0.58*** | 0.66*** | 4.9 | 8.0*** | 6.5** |
| L0 | LLM only | 52 | 2 | 27 | 54 | 2 | 28 | 0.66 | 0.31 | 0.48 | 6.0 | 13.3 | 9.6 |
| L1 | + subformula annotation | 62 | 2 | 32 | 64 | 2 | 33 | 0.74 | 0.28 | 0.51 | 4.6 | 13.6 | 9.1 |
| L2 | + forward prediction (GLACIER) | 56 | 2 | 29 | 62 | 2 | 32 | 0.69 | 0.30 | 0.49 | 5.5 | 12.9 | 9.2 |
| L3 | + FRIGID | 68 | 12 | 40* | 70 | 20* | 45*** | 0.79* | 0.45** | 0.62*** | 3.9 | 10.0*** | 7.0*** |
| L3 | + MS-GPT | 86*** | 26*** | 56*** | 90*** | 34*** | 62*** | 0.90*** | 0.51*** | 0.70*** | 1.9*** | 9.0*** | 5.5*** |
| L3 | + LSM-Gen (in-house tools) | 80** | 38*** | 59*** | 82** | 42*** | 62*** | 0.84* | 0.57*** | 0.71*** | 2.9* | 8.0*** | 5.5*** |

The 38% in the abstract is the L3 + LSM-Gen agent on the OOD arm (in-house subformula tool, GLACIER, in-house generator). LSM-Gen alone gets 32% there.

Pool coverage vs agent (Sec. 3, Fig. 2; coverage = truth anywhere in the generator's pool):

| Generator | ID coverage | ID agent top-1 | OOD coverage | OOD agent top-1 |
|---|---|---|---|---|
| FRIGID | 30% | 68% | 12% | 12% |
| MS-GPT | 58% | 86% | 36% | 26% |
| LSM-Gen | 64% | 80% | 40% | 38% |

- When the pool holds the truth, the agent ranks it first for 93-97% of ID and 67-95% of OOD analytes.
- On ID the agent returns 20 / 15 / 9 correct structures the pool never held (recall). On OOD it gains almost none: with FRIGID, 2 gained out of pool were offset by 2 in-pool losses.
- Across experiments at most 14% of errors are "had the truth, ranked it below first". Nearly all the rest are "never proposed" (Fig. 6).
- Without a generator the agent often never commits within its token budget (54% of OOD spectra at L0, down to 6% with LSM-Gen).

Encoder training density (App. F, Fig. 4): the maximum ECFP4 Tanimoto of each benchmark molecule to the MIST vFRIGID training structures has median 0.903 on ID and 0.817 on OOD. 54% of ID vs 22% of OOD are within 0.9, and only OOD has a tail below 0.7 (down to 0.30). The generators' own ID/OOD gap (24→6, 48→18, 60→32) plausibly comes from this density.

PubChem MS/MS exposure (App. G, Fig. 5): the tool-less LLM gets 61% on the 31 analytes whose PubChem page lists MS/MS peaks and 12% on the other 69 (odds ratio 12.1). The generators show no difference (FRIGID 16 vs 14, LSM-Gen 45 vs 46, MS-GPT 29 vs 35).

Cost (App. D, Table 3): generator alone about 0.04-0.05 USD per spectrum (31.6-40.5 GPU-s of service time, priced at the g5.16xlarge on-demand rate; the GPU model is not named). The agent costs 1.15-1.58 USD per spectrum, about 20x per correct answer, for +13 to +25 points of top-1.

## Limitations and caveats

- n = 50 per arm, so one analyte is 2 points. Confidence intervals on 26% vs 38% overlap heavily. Tests are unadjusted. One model, one date.
- The task gives the true formula, and the test fold is MassSpecGym's, where FRIGID/MS-GPT/LSM-Gen were developed. The textual OOD arm is still MCES-held-out from training, so it is the honest split for the generators. The paper itself shows the encoder corpus holds close analogs (median Tanimoto 0.82 on OOD).
- The MS-GPT and LSM-Gen draw counts are large (2,000). Pool coverage at 2,000 draws is not comparable to published top-10 numbers.
- LSM-Gen is proprietary and undisclosed. Its 32% OOD top-1 alone on MCES-held-out MassSpecGym spectra, with a Tanimoto-0.7-decontaminated decoder, would be the strongest de novo number we have seen. It cannot be checked. The full test fold is not reported.
- Selection bias in the pool: the ID arm requires at least 100 PubMed records, so it is the most popular corner of MassSpecGym. The OOD arm is systematically named catalogue compounds. Neither arm resembles "absent from every database". All 100 are in PubChem.
- Note that the MS-GPT row here (48 ID / 18 OOD / 33 overall top-1 at 2,000 draws on 100 hand-picked spectra) is not comparable with MS-GPT's own full-test numbers. See [ms-gpt](ms-gpt.md) for its v2 correction.

## Relevance to CASMI

- **Hardest honest split here:** the textual-OOD arm. It is MCES-held-out, low-popularity, catalogue compounds with the formula given. Public de novo gets 6% (FRIGID) and 18% (MS-GPT) top-1; the undisclosed LSM-Gen gets 32%. An LLM on top adds about 6 points with LSM-Gen and 8 with MS-GPT, all inside the generator's pool. This is the closest public analogue to our "low-popularity hidden truth", but these truths are still in PubChem. A DB-retrieval pipeline would have them in its candidate set, so the result does not measure our absent-from-every-DB 0.30.
- **Reach vs verification:** this is direct, if small, evidence that out of distribution the loss is reach, not ranking. With formula-given candidates from a strong generator, a capable verifier puts the truth first in 67-95% of the cases where it is present, and everything else is "never proposed". This matches toy-synth (RR if found .917 vs .388 overall under an exact verifier). The verifier here is an LLM reading GLACIER outputs and peak annotations, not an exact one, so the agreement is qualitative.
- **Our losses:** an LLM agent is not a writing mechanism. It adds only recall where literature exists, and hidden novel truths have none. The cost (about 1.2 USD and minutes per spectrum) is also impossible at Kaggle inference. The one reusable lesson is the textual-footprint split: PubMed count as a popularity covariate. Stratifying our eval by PubChem literature count would expose how much any learned prior is recall. Our np-ex truths are popularity-biased (docs/toys.md), so this is the same concern seen from the other side.
- **Encoder-density effect:** the 3x-4x ID/OOD gap inside every generator, tied to nearest-neighbour Tanimoto in the encoder's simulated corpus, is a measured instance of what toy-prior found (the prior inverts below about .5 catalogue similarity). Expect any fingerprint-conditioned writer trained on a PubChem-sampled corpus to degrade on structurally isolated truths.
- Nothing here is worth a toy by itself.
