---
date: 2026-11-09
line: legacy
arm: enveda-180-zenodo-release-against-train-and-the-local-test
status: completed
result: Zenodo e180 release has 3,717 molecules (14,341 spectra) absent from train, .75 without PubChem CID; local test.parquet is a placeholder cut from train (all 400 molecules have a train spectrum at cos>=.95)
topics: data-sources, eval-protocol, e180
moved_from: ABLATIONS.md line 9583 at b2b89c7b
---
## 2026-11-09: Enveda-180 Zenodo release against train and the local test file (completed, CPU only)

Data: `data/raw/enveda180_zenodo/enveda-180-filtered.parquet` (Zenodo 21346580, CC BY 4.0, host-approved; 1,175,202 spectra, 184,088 molecules by InChIKey14, with RT, CCS, Enamine catalogue id, PubChem CID). Scripts: `data/tmp/lead_20261109/zenodo/{match,match_train}.py` (job 19217).

- 3,717 Zenodo molecules (14,341 spectra) are absent from competition train; .75 of them carry no PubChem CID (.016 over the whole release). Their spectra are mostly loss ions: [M-H2O+H]+ 2,821, [M+H]+ 1,380, [M-NH3+H]+ 1,115. Not yet in our corpus or library.
- **The local `data/raw/competition/test.parquet` is a placeholder cut from train**: every one of its 400 molecules has an enveda-180 train spectrum with the same adduct at binned cosine >= .95. Nothing measured on that file says anything about the hidden set. The test has no RT or CCS columns.
- 11 placeholder molecules match (cosine >= .8) a Zenodo ion filed under a different adduct of an absent-from-train molecule ([M-O+H]+, [M+H2+H]+, [M-H2O+H]+). I first read this as a route to hidden truths; with the placeholder finding it only shows that Zenodo's odd-adduct rows include ions of other measured molecules.
- Two earlier attempts at `match_train.py` were killed by systemd-oomd (a 1,213 x 2.4M `join_where` materialised the cross product; 14.7 GiB swap). Replaced by a sorted window search and run through mlq.

