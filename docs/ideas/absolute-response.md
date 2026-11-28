---
idea: absolute-response
title: Absolute response (MS2 base peak) as evidence
status: open
since: 2026-11-23
pitch: the absolute MS2 response of a scan carries structure information beyond its normalised peaks
topics: spectrum-density
---

# Absolute response (MS2 base peak) as evidence

## Claim

Every reader normalises a spectrum to its base peak and throws the absolute response away; `base_peak_intensity` is
read by no scorer (only `bench/build.py` carries it). But how strongly a molecule ionises and fragments is a
property of its structure: proton affinity, surface activity, the lability of its weakest bond. Across a bag, the
absolute response in each polarity and adduct, relative to the other views of the same sample, is evidence that
normalised peaks cannot carry. It separates rivals whose fragments coincide but whose ionisation efficiency does not.

## Attempts

### 2026-11-23: red team (F2), from the data's spread

[Record](../experiments/2026-11-23_ideate_selection-and-ionisation-falsifiers.md). The MS2 base peak's
positive/negative correlation is .17, with log-ratio variance 1.1 (about one decade of spread), far above any
same-formula rival difference the red team expected. This is a dispersion statistic of the raw response, not a test
of a model. Concentration, injection and source conditions vary per sample and would have to be modelled out (a
per-sample latent scale, the response read as a ratio between a bag's views), and that was not tried.

Failure locus: data
