"""Reference reader: scores same-formula candidates by how a query bag reads against each candidate's measured
reference spectra, listwise with an explicit "no referenced candidate" outcome (design:
data/tmp/libmatch_20261120/DESIGN.md).

  store    per-spectrum arrays of the reference library (top peaks, precision, acquisition codes), built once
  lists    query bags with their candidates' reference rows: training lists from the library, eval lists from
           bench v3 dev and the series panels
  model    the network (reference pooling, axial attention over candidates x query peaks, bag pooling)
  train    the training loop; read: scoring lists
"""
