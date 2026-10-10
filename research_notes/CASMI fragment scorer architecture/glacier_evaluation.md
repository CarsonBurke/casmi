# GLACIER matched evaluation: provenance decision and pending protocol

2026-10-09. **Stopped before downloading/loading any weights or scoring. No eligible released
GLACIER checkpoint was established.** This is a provenance outcome, not an accuracy result.
The user authorized an eligible-checkpoint comparison; the repository prohibits NIST, NPAtlas,
NPASS and HMDB, including features, priors and validation.

## Verified provenance

- The [official MassSpecGym NeurIPS supplement](https://proceedings.neurips.cc/paper_files/paper/2024/file/c6c31413d5c53b7d1c343c1498734b0f-Supplemental-Datasets_and_Benchmarks_Track.pdf),
  §2.2, printed pages 5–6, lists both `GNPS-NIST14-MATCHES.mgf` and `HMDB.mgf` among
  downloaded GNPS source libraries. This establishes upstream ingestion, not a surviving-record count.
- The same supplement, §2.3, printed page 7, documents NIST20-based quality filtering:
  spectra are rejected based on shared peaks and cosine similarity against NIST spectra of the
  same molecule. Its Table 2, printed page 8, records these filtering stages. Thus NIST supplied
  curation information even if directly distributed spectra are described as public-library spectra.
- [MassSpecGym v1.5 dataset card](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/blob/main/README.md)
  says v1.5 main-data content is nearly identical to v1, apart from SMILES restandardization.
  It does not document removal of these source libraries or reversal of NIST-based selection.
  Its optional 2.5M molecular-pretraining set additionally includes HMDB. There is **no evidence
  in the inspected GLACIER training configuration that this optional molecular set is used**;
  it is a separate hazard, not the basis for attributing HMDB molecular pretraining to GLACIER.
- [Official GLACIER release](https://github.com/coleygroup/ms-pred#glacier) supplies a
  MassSpecGym-trained checkpoint, but no checkpoint-specific clean acquisition manifest was found.
  Inspected source commit: `708148c2a8eb0c32120644436fefd2fe90cd2214`.
  [Initial-training config](https://github.com/coleygroup/ms-pred/blob/708148c2a8eb0c32120644436fefd2fe90cd2214/configs/glacier/joint_train_msg.yaml)
  uses `dataset-name: msg`, `labels.tsv`, and `magma_outputs`; it declares no prohibited-source
  exclusion. The Graphormer is constructed with ordinary initialization in `joint_model.py`,
  rather than a declared external pretrained backbone.
  [Fine-tuning config](https://github.com/coleygroup/ms-pred/blob/708148c2a8eb0c32120644436fefd2fe90cd2214/configs/glacier/joint_contr_finetune_msg.yaml)
  initializes from that MSG checkpoint and uses a PubChem mapping for decoys.
  Neither configuration binds the released Dropbox file to exact training IDs or dataset version.

**Decision:** do not use the released MSG weights under current project rules. Merely dropping
forbidden test queries would leave inherited training/selection information in the weights.
We have not established how many HMDB/NIST-derived records survive in any particular checkpoint;
the specific surviving count remains unknown. Absence of checkpoint-specific clearance is sufficient
to stop this authorized eligible-checkpoint experiment.

This corrects the historical external-source audit's statement “NIST was not used” and its
“OK-ish” MSG-weight verdict. The main paper's statement that commercial NIST libraries are unavailable
for ML does not supersede its supplement's actual construction procedure. License availability and
project data eligibility are different questions.

## W1 comparison protocol, conditional on eligible weights

No model-quality prediction was pre-registered before this audit; the comparative ordering is unknown.
The mechanism hypothesis is that learned breakpoint selection and fragment interactions may add
spectral evidence beyond W1. An architecture advantage is separate from a pretrained-data advantage.

1. Bind the exact checkpoint file hash to training/validation/acquisition IDs, source exclusions,
   any initializers, MAGMa labels, and fine-tuning decoy sources. Audit query metric-equivalent
   identities and mirrored acquisitions. External exposure of local C2/C3 truths invalidates a
   clean holdout claim, even when weights are data-rule eligible.
2. Preserve W1 pools and acquisition preprocessing. Identified artifacts:
   `data/eval_v2g/pool.parquet`, `shortlist_v3_frag_nosid_f.parquet` (1,371,319 rows),
   `ranked_v3_frag_hn_nosid.parquet`, `ranked_v3frag_g_s2.parquet`,
   `data/splits/queries.parquet` (2,750 rows), and `data/tmp/v10_g/fit.sh`.
   The overlay selects inverse v3_frag, forward v2, `ranker_v3frag_g_s2`, and
   `readout_fwd_v2_g.pt`. Hashes of the overlay, fit recipe, readout, and five stage-2 boosters are
   in [audit_manifest.json](glacier_eval/audit_manifest.json). Pool contents, individual query IDs,
   truth labels and acquisitions are **not yet frozen by content hashes**; do this before compute.
3. Score every justified query/candidate in the unchanged shortlist, with explicit adduct,
   collision-energy and instrument mappings. Match GLACIER spectral preprocessing/resolution to
   its checkpoint; record both native cosine and entropy scores without choosing one on outer data.
   Record missing metadata, unsupported chemistry, failures and computational cost. No truth insertion.
4. Compare top-1, full MRR and CASMI RR@25 against `fwd_v2_pk.parquet` and
   `fwd_v2_readout.parquet`, stratified by NP/PUB and C2/C3. Include all-query and
   present-truth conditional metrics; common-supported-only comparisons are diagnostic.
5. Evaluate marginal W1 contribution using paired outer folds and the W1 training recipe:
   NP=1/PUB=1 fitting pools, non-NP share 0.22, 500 hard negatives by `joint_mean`.
   Preserve query grouping and non-NP counterfactual augmentation. Nest any trained spectral
   calibration/readout in those folds. Existing W1 readout/pool dependencies must be audited;
   the documented stage-1/guided-pool residual remains a limitation, not erased by adding a feature.
   Compare refitted control and treatment under identical folds, mixtures and selection rules;
   a z-score insertion is only a diagnostic. Report paired query-resampling uncertainty,
   complementarity/rescue matrices and mixture sensitivity. Require coherent positive marginal
   evidence and acceptable C2/C3 regressions/cost before adoption; do not adopt on standalone ranking.
6. All GPU and substantial CPU work goes through `mlq`. At audit time the effective concurrent
   lease limit was one, occupied by job 12451; no job was submitted or interrupted.

## Feasible clean route

Train the architecture from fresh initialization on the explicitly permitted competition training
file, reusing the project's exclusion identities and acquisition-mirror controls. Recompute MAGMa
supervision from those acquisitions rather than reusing MSG auxiliary labels or NIST-curated data.
Use PubChem decoys, retain the same eligible held-out selection policy, and audit any backbone
initializers before use. This needs full preprocessing and a justified training budget; neither
runtime nor expected quality has been measured here. No large training was authorized or launched.
It answers architecture transfer better than an unmatched external checkpoint would, but it will
not reproduce the published MSG number by construction.

## Existing corpus mapping, read-only

`src/casmi/data/corpus.py` builds from `data/raw/competition/train.parquet`.
No MassSpecGym ingestion code was found in `src/` or `scripts/`; the external download script retrieves
PubChem, COCONUT and LOTUS structures. The current 2,184,776-row corpus's library labels are:
enveda-180 822,361; pluskal_ms2 527,576; riken 334,033; gnps 214,232; massbank 101,462;
mona 91,618; spectraverse 50,933; msdial 38,188; drug_plus 2,537;
enveda-np-examples 1,184; masaryk 652. There is no MassSpecGym label.
Aggregate labels cannot prove source-record absence, but the competition data is expressly allowed;
this mapping found no concrete existing external MSG-ingestion violation. No corpus edits were made.
