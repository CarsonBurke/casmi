#!/usr/bin/env bash
# Download open external structure databases used for candidate retrieval and priors.
# Licenses and provenance: docs/history/external_data_sources.md
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)/data/raw"
fetch() { # url dest
  if [[ -s "$2" ]]; then echo "have $2"; return; fi
  curl -fL --retry 5 --retry-delay 10 -C - -o "$2.part" "$1" && mv "$2.part" "$2"
}
pc=https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras
for f in CID-Mass.gz CID-SMILES.gz CID-InChI-Key.gz CID-Synonym-filtered.gz CID-Patent.gz; do
  fetch "$pc/$f" "$root/pubchem/$f" &
done
fetch https://ftp.ncbi.nlm.nih.gov/pubchem/Literature/cid_literature.tsv.gz "$root/pubchem/cid_literature.tsv.gz" &
fetch https://coconut.s3.uni-jena.de/prod/downloads/2026-10/coconut_csv-10-2026.zip "$root/coconut/coconut_csv-10-2026.zip" &
fetch https://zenodo.org/records/19360665/files/260413_frozen_metadata.csv.gz "$root/lotus/260413_frozen_metadata.csv.gz" &
wait
echo done
