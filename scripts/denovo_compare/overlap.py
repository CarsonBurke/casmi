"""Training exposure of panel truths (project venv, CPU, < 1 min): ik14 membership in the DiffMS
MSG / NPLIB1 label tables (spectra seen in fine-tuning) and in COCONUT/LOTUS/PubChem rows of the
structure DB (COCONUT 2025-03 is in DiffMS's fp2mol decoder pretraining). Reads label TSVs as data only."""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/tmp/denovo_compare_20261108'
CW = ROOT / 'data/tmp/diffms_compare_20261024/constants_work'


def main():
    panel = pl.read_parquet(OUT / 'panel.parquet')
    from rdkit import Chem
    ik = [Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in panel['truth_smiles']]
    panel = panel.with_columns(ik14=pl.Series(ik))
    msg = (pl.read_csv(CW / 'msg/extracted/msg/labels.tsv', separator='\t', columns=['spec', 'inchikey'])
           .join(pl.read_csv(CW / 'msg/extracted/msg/split.tsv', separator='\t').rename({'name': 'spec'}), on='spec')
           .with_columns(ik14=pl.col('inchikey').str.slice(0, 14)).group_by('ik14').agg(msg_split=pl.col('split').unique()))
    can = (pl.read_csv(CW / 'canopus/extracted/canopus_train_export/labels.tsv', separator='\t', columns=['inchikey'])
           .select(ik14=pl.col('inchikey').str.slice(0, 14)).unique().with_columns(in_nplib1=pl.lit(True)))
    db = (pl.scan_parquet(ROOT / 'data/db/structures.parquet').filter(pl.col('ik14').is_in(ik))
          .group_by('ik14').agg(pl.col('in_coconut').any(), pl.col('in_lotus').any(), pl.col('in_pubchem').any()).collect())
    out = (panel.select('qid', 'pool', 'in_a', 'in_b', 'ik14').join(msg, on='ik14', how='left')
           .join(can, on='ik14', how='left').join(db, on='ik14', how='left')
           .with_columns(in_msg=pl.col('msg_split').is_not_null(), in_nplib1=pl.col('in_nplib1').fill_null(False)))
    out.write_parquet(OUT / 'overlap.parquet')
    s = {}
    for name, col in (('A', 'in_a'), ('B', 'in_b')):
        g = out.filter(pl.col(col))
        s[name] = {'n': g.height, 'truth_in_msg_labels': int(g['in_msg'].sum()),
                   'truth_in_msg_train': int(g['msg_split'].list.contains('train').fill_null(False).sum()),
                   'truth_in_nplib1': int(g['in_nplib1'].sum()),
                   'truth_in_coconut': int(g['in_coconut'].fill_null(False).sum()),
                   'truth_in_lotus': int(g['in_lotus'].fill_null(False).sum())}
    (OUT / 'overlap.json').write_text(json.dumps(s, indent=1) + '\n')
    print(json.dumps(s, indent=1))


if __name__ == '__main__':
    main()
