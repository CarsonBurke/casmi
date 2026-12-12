"""Omni: the one model, built whole (`docs/history/omni-model-2026-11-15.md`; what it computes:
`docs/history/e2s-target-design-2026-11-15.md`).

README
------
One network in one package, trained in one run, every part behind a switch (`model.OmniConfig`); every switch off is
rung 1's network (`casmi.e2s.ktrain.KNet`), asserted by `tests/models/test_omni.py`.

  file            content                                                   owner
  contracts.py    batch layout (`OmniShape`) and every cross-part output    integration lead (shared)
  model.py        `OmniConfig`, `OmniModel`, the step modules, reduction    integration lead (shared)
  objective.py    NLL, list / donor-centred matching, prior CE, edit CE     integration lead (shared)
  structure.py    S: fwd-v2's fragment encoder, formula and lattice rows    S builder
  lattice.py      the host lattice-row enumeration (numba, torch-free)      S builder
  query.py        Q: query latent, u offsets, rho, per-peak gate and q_p    Q builder
  emission.py     E: the kinetics form, lattice item rows, the edge export  emission builder (rung 2's author)
                  (and fwd-v2's pair head, the control path)
  readout.py      R: (row, peak) edge readout                               R builder
  edit.py         G: interface only (H1 failed; not built in build 1)       none
  prior.py        rung 1's prior head, the scalar prior, decision rule      prior builder
  data.py         compact pack, collator, streams, mining rounds            data builder
  train.py        `OmniStep`, streams A/B/C, gates, CUDA graphs, NorMuon    trainer builder
  search.py, evaluate.py  whole-window inference, reads against W1, the     search/evaluate builder
                  own-reference term (no training-time part)

The one rule: only `contracts.py`, `model.py` and `objective.py` are shared, and they and the integration (keeping
`tests/models/test_omni.py` green) are the integration lead's. A part's file is its builder's; it may change anything
behind its interface, nothing in front of it. A change to a contract (a field, a shape, a dtype, an output, a
signature `model.py` calls) is a request to the integration lead, who decides, changes the shared files and the
callers together and reruns the reduction test; design-level changes go on to the lead.
"""
