"""Grade frozen owner axes and rankings. No answer access at inference."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl

from casmi import chem, metric, usage
from casmi.compile_cache import grant
from casmi.e2s.isomers import formula_keys
from casmi.eval.replay import roster
from casmi.structure.digests import skeletons
from scripts.discovery import observed_issue as issue
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import refit_catalogue_build as catalogue
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade, system_grade
from scripts.discovery.refit_model_data import require
from scripts.v33 import masked_policy

RAW_KEY="d9d07a5bb8f6f3d26c253647f7ab7405618e12509df278008e81fbf2d8568741"
GRADE=("history","prospective")
PAIRS=tuple(combinations(("evidence","conditional","native","within"),2))
DATA=Path("data")


@dataclass(frozen=True,slots=True,eq=False)
class Labels:
    family: np.ndarray
    cells: dict
    truth_key: np.ndarray
    known: np.ndarray
    indexed: np.ndarray
    visible: np.ndarray
    offered: tuple
    positions: tuple
    groups: tuple
    states: dict


def inventory(smiles, truth, banned):
    """Search the entire key space after issuance, including other charge states."""
    path=catalogue.ISO/"ik14.npy"
    require(catalogue.sha(path)==RAW_KEY,"changed identity index")
    for name,sha in rank.KEY_TABLES.items():
        require(catalogue.sha(catalogue.ISO/f"{name}.npy")==sha,"changed collision table")
    direct=masked_policy.hits(catalogue._read("ik14"),set(truth))
    wanted=skeletons(smiles,workers=grant(),extend=False)
    near=masked_policy.skeleton_candidates(catalogue._read("skel"),wanted)
    rows=np.union1d(near,direct)
    words=rank.witnesses(rows)
    exact=np.isin(words,truth)
    off=catalogue._read("group_off")
    group=np.searchsorted(off,rows,side="right")-1
    rep=rows<off[group]+catalogue._read("group_rep")[group]
    allow=rep & ~np.isin(rows,banned)
    seen=set(words[exact])
    require(seen==set(words[exact & rep]),"unrepresented canonical key")
    visible=defaultdict(list)
    for key,r,g in zip(words[allow & exact],rows[allow & exact],group[allow & exact],strict=True):
        visible[key].append((int(r),int(g)))
    return np.isin(truth,list(seen)),[visible[k] for k in truth],dict(
        literal=len(direct),certificate=len(near),union=len(rows),direct_only=len(np.setdiff1d(direct,near)),
        target_rows=int(exact.sum()),representatives=int((exact & rep).sum()),visible=int((exact & allow).sum()),
    )


def addresses(bank,layout,visible):
    """Recover score addresses through the issued inventory only. Never supply a missing inventory."""
    offering=[]
    positions=[]
    groups=[]
    for i,targets in enumerate(visible):
        seen=[]
        pos=[]
        found=[]
        start,end=layout.route_off[i:i+2]
        grid=bank.search.routes.group[layout.routes[start:end]]
        for sid,g in targets:
            at=np.searchsorted(grid,g)
            if at==len(grid) or grid[at]!=g:
                continue
            j=start+at
            a,b=layout.starts[j],layout.ends[j]
            slot=a+np.searchsorted(bank.sid[a:b],sid)
            require(slot<b and bank.sid[slot]==sid,"an admitted key vanished")
            seen.append(sid)
            pos.append(layout.slot[j]+slot-a)
            found.append(g)
        require(len(set(found))==len(found),"two representatives of one key in one inventory")
        offering.append(np.array(seen,np.int32))
        positions.append(np.array(pos,np.int64))
        groups.append(np.array(found,np.int32))
    return tuple(offering),tuple(positions),tuple(groups)


def history(projection):
    from scripts.discovery import inverse_live_crossings as contacts
    from scripts.discovery import observed_search_grade
    from scripts.posterior import domains

    pop=masked_policy.population(DATA).sort("uid")
    panel,masks=roster(DATA)
    exact=masks["v13_C1C2"]|masks["c3"]
    frame,qids=domains._design(DATA,panel,masks)
    family=frame[qids]["family"].to_numpy()
    require(
        pop["uid"].equals(panel["uid"].filter(exact))
        and len(np.unique(family))==581
        and set(pop["id"])==set(projection.ids)
        and len(pop)==len(projection.ids)==845,"wrong historical axis",
    )
    outside=contacts.untouched(pop,family)
    lookup={k:i for i,k in enumerate(pop["id"])}
    order=np.array([lookup[k] for k in projection.ids])
    known,source=observed_search_grade.targets(projection)
    truth=pop[order]
    require(np.array_equal(truth["masked_c3"].to_numpy(),source["masked"]),"wrong mask role")
    cells={k:v[exact][order] for k,v in masks.items()}
    cells.update(source)
    cells["outside"]=outside[order]
    return family[order],cells,truth["truth_key"].to_list(),truth["smiles"].to_list(),known


def formula_group(names):
    """Represent compositions absent from the physical index, including unsupported elements, as -1."""
    rows=[]
    for name in names:
        counts=chem.parse_formula(name)
        rows.append(chem.formula_vector(counts if counts.keys()<=chem.ELEMENT_INDEX.keys() else {}))
    v=np.stack(rows)
    key=catalogue._read("formula_key")
    groups=catalogue._read("formula_group")
    ix=np.minimum(np.searchsorted(key,formula_keys(v)),len(key)-1)
    g=groups[ix].astype(np.int64)
    return np.where((catalogue._read("group_formula")[g]==v).all(1),g,-1)
