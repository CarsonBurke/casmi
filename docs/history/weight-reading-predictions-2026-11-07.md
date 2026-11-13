# Frozen weight-first hypotheses

Recorded 2026-11-07 after direct tensor inspection; before receiving code-review
conclusions or opening prior weight-space analyses. The lead has read project overview
documentation. Independent weight-only reader observations have been received.

1. Repeated peaks in four 64-column input-energy profiles and two conditioning
   profiles suggest frequency-selective mass encoding, not copied directions.
   Prediction: the schema maps these to matching frequency banks; the strongest
   index may expose a chemically meaningful mass period. No resolution/alias defect
   has been demonstrated. Alternative: initialization or correlated encoding scales.
2. Annotation column 69 is a specific high-gain channel (norm 9.349; 21.04% of
   projection weight energy). Prediction: schema reveals a scalar quality/mass/error
   field worth testing independently of chemical annotations. Its activation scale
   could fully explain the magnitude. No harmful shortcut is established.
3. Ten exact-zero fragment-code rows (31–40) make that lookup contribution identical
   across those codes. Prediction: reserved/unseen or unsupported code range, possibly
   higher cut complexity. Other paths may distinguish them. This is not a dead module.
4. The fragment-code embedding is strongly low dimensional (stable rank 1.708,
   energy-entropy effective rank 3.476). Prediction: its main use is an ordinal
   support/penalty axis, with secondary distinctions, rather than many independent
   chemistry-specific code representations. Code occurrence and activations unknown.
5. Forward output rows share a large common component. Prediction: the common
   component is either an unidentifiable within-set shift or a fragment-propensity
   channel if normalization spans fragments; it must not be called output collapse.
6. Forward formula-map paired columns show both opposing and shared directions.
   Prediction: paired composition fields carry relative allocation plus overall
   composition, rather than treating fragment and complement identically.
7. Forward calibration rows 4–7 are exactly tied at zero offsets and log(4) widths.
   Prediction: absent/frozen/default domains. Verify physical transform and reachability;
   do not assume these are competition domains or observed failures.
8. The forward per-peak readout's middle maps are low rank and visibly split into
   opposed row directions aligned with final score signs. Prediction: a large part
   of the learned readout is a scalar evidence axis expanded into signed nonlinear
   units. Nonlinearity and residual scalar path may still make it useful/calibrated.
9. No obvious massive MLP-neuron or attention-head norm imbalance in the inverse;
   pooling queries remain distinct; all floating tensors finite. There is no specific
   broken neuron or justified surgical weight edit from these observations.
10. Fingerprint path holds about half the inverse parameters; low-energy branches
    and anisotropic output maps motivate efficiency/capacity tests, not a performance
    bottleneck verdict. Checkpoint deltas cannot be called training updates without
    lineage. No molecule-class failure or missed candidate is inferable here.
