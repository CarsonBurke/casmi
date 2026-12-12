"""Post-grade attribution of exact nearest-rival margins on frozen TRAIN pairs."""
from __future__ import annotations

import argparse
import json
import mmap
from pathlib import Path

import numpy as np
import torch

from casmi import metric,usage
from casmi.inverse import isomer,refit
from scripts.discovery import isomer_grade as judge
from scripts.discovery import isomer_grade_control as prior
from scripts.discovery import isomer_grade_issue as issue
from scripts.discovery import panel_nested,refit_spectra
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_catalogue_grade as old
from scripts.discovery import refit_model_data as data
from scripts.discovery import refit_model_grade as frozen
from scripts.discovery.refit_model_data import require


def selection(c):
    e=c.edges
    take=e.value==e.best[e.owner]
    source=e.owner[take]
    owner,query=np.unique(source,return_inverse=True)
    left=c.layout.scores[source]+c.answers[source]-c.layout.starts[source]
    right=e.slot[take]
    axis=np.column_stack((left,right))
    addresses=axis-c.layout.scores[source,None]+c.layout.starts[source,None]
    require((addresses[:,0]==c.answers[source]).all() and (addresses[:,1]!=addresses[:,0]).all(),
            "wrong closest rivals")
    physical,slots=np.unique(addresses.ravel(),return_inverse=True)
    return owner,query,axis,physical,slots.reshape(-1,2)


def reweight(y,channel,head,widths=isomer.CHANNELS):
    """Intervene on precision alone. Keep every unit feature direction unchanged."""
    c=channel.shape[1]
    h=head.shape[1]
    widths=(*widths,*([(y.shape[-1]-sum(widths))//h]*h))
    contributions=torch.stack([a.sum(-1) for a in y.split(widths,dim=2)],dim=2)
    bits,latent=contributions.split((c,h),dim=2)
    # Decompose y=q*x, then replace a softmax p by 1/n per direction.
    bit_shift=(bits*(1/(c*channel[:,None,:])-1)).sum(-1)
    latent_shift=(latent*(1/(h*head[:,None,:])-1)).sum(-1)
    return dict(uniform_bits=bit_shift,uniform_heads=latent_shift,uniform_both=bit_shift+latent_shift)


def components(q,x,width,weights=None):
    y=q[:,None,:]*x
    shared=(x[:,0,:width]!=0) & (x[:,1,:width]!=0)
    bit=y[:,:,:width].sum(2)
    nuisance=(y[:,:,:width]*shared[:,None,:]).sum(2)
    latent=y[:,:,width:].sum(2)
    out=dict(replay=bit+latent,bits=-latent,latent=-bit,without_shared=-nuisance)
    if weights is not None:
        out.update(reweight(y,*weights))
    return out


def win(s):
    higher,tied=metric.place(s[:,1],s[:,0])
    return 1.-higher-.5*tied


def average(x,query):
    return np.bincount(query,weights=x)/np.bincount(query)


def drawings(c):
    from scripts.discovery import panel_targets,refit_structure
    labels=panel_targets.load()
    loc=labels.indices(c.bank.owners)
    support=refit_structure.load()
    require(np.array_equal(support.owners[loc],c.bank.owners),"changed drawings")
    use=c.answers>=0
    c.bank.bits._mmap.madvise(mmap.MADV_RANDOM)
    changed=c.bank.bits[c.answers[use]]!=support.bits[loc[use]]
    kind=np.full(len(c.answers),-1,int)
    kind[use]=changed.any(1).astype(int)+changed[:,:1024].any(1)
    old_grade=prior.entry(prior.stream.ROOT/"grade.json",prior.GRADE)
    require(data.sha(kind)==old_grade["drawing"],"wrong target drift")
    return kind
