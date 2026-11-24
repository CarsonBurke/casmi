---
date: 2026-11-08
line: legacy
arm: dreams-embeddings-as-poe-evidence
status: completed
result: DreaMS embedding PoE columns do not transfer (negative): all four LB-mix -0.0034 [-0.0107,+0.0031], e180/C2 +0.0032 [-0.0016,+0.0079]; dre_ana duplicates ana_max (Spearman .79)
topics: library-matching, analogs, neural-ranker
moved_from: ABLATIONS.md line 8915 at b2b89c7b
---
## 2026-11-08: DreaMS embeddings as PoE evidence (completed, negative)

DreaMS (MassSpecGym checkpoint, re-implemented in PyTorch, BF16; FP32 matches the official export, cos >= 0.99996)
embedded all 2.08M high-res spectra. Four Stage-2 columns from best same-polarity cosine over the eval analog
index's library (268k structures; C1 query spectra masked, C2/C3 truth mol_id excluded per query): dre_self,
dre_nbr (Tanimoto >= 0.7), dre_kern (Tanimoto-kernel mean), dre_ana (expected Tanimoto under a label-free softmax).
PoE arm minus matched reference (`full_lme_dppm` recipe + `--extra`): all four LB-mix -0.0034 [-0.0107, +0.0031],
e180/C2 +0.0032 [-0.0016, +0.0079]; transfer-only (kern + ana) -0.0051 [-0.0124, +0.0014]. dre_ana duplicates
ana_max (Spearman 0.79) and ranks truths worse; in-fold loss gains (~0.025/fold) do not transfer. Not served (would
need ~4 GB of library embeddings plus FP16 T4 inference). Untested follow-ups: DreaMS inside analog retrieval,
positive mode only, the label-free SSL checkpoint. Outputs `data/tmp/dreams_20261108/`; scripts `scripts/dreams/`.

