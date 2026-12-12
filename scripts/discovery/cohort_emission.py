"""Issue separated, normalized acquisition predictions before scoring prior changes."""

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from casmi import usage
from scripts.discovery import atom_challenge_issue as challenge
from scripts.discovery import atom_nested, atom_prism, atom_reciprocal
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_cohort_emission_20261212")
PINS = {
    "prism": "f7b21f0f907f98a7eab9407643d47a3ad286f94c2fcea6b9cbfc07a35a3d455f",
    "nested": "439d45e2ef8c7f4b159e655b8d43b4a5e36c68f03bb29e304abe429903c75d5f",
}
base = atom_prism.base
io = challenge.archive


def binding():
    return dict(
        code=digest(__file__),
        models=PINS,
        blocks=digest(atom_reciprocal.__file__),
        source=digest(challenge.__file__),
        layout=digest(challenge.layout.data.__file__),
        spectral=base.scans.PINS,
        graph=base.graphs.PINS,
    )


def load_model(recipe):
    folder = challenge.directory(recipe)
    record = read_receipt(folder / "fit.json", PINS[recipe.NAME])
    path = folder / "model.pt"
    require(
        record["binding"] == challenge.atom_lab.binding(recipe, None) and digest(path) == record["model"],
        "changed model",
    )
    net = recipe.model()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval().requires_grad_(False).cuda()


def distinct_scans(raw, rows):
    scans, owners = [], []
    for index, row in enumerate(rows):
        seen = set()
        for s in range(raw.owner_offsets[row], raw.owner_offsets[row + 1]):
            interval = slice(raw.peak_off[s], raw.peak_off[s + 1])
            code = hashlib.sha256(raw.mz[interval].tobytes())
            code.update(raw.intensity[interval].tobytes())
            if code.digest() not in seen:
                seen.add(code.digest())
                owners.append(index)
                scans.append(s)
    return np.array(owners, dtype=np.int64), np.array(scans, dtype=np.int64)


def axes(role):
    if role == "fit":
        menu, labels = base.menus.fit()
        live = torch.as_tensor(np.flatnonzero(labels.validation))
        slots = torch.arange(len(menu.owners)) * menu.valid.shape[1] + torch.as_tensor(labels.target)
        group = torch.as_tensor(menu.groups.ravel())[slots.clamp_min(0)]
        rows, positions, _ = atom_reciprocal.blocks(live, group, slots)
        require(len(rows) == 1804, "held block roster")
        return menu, rows.numpy(), positions.numpy(), None
    require(role == "w1", "outside exposure")
    menu = base.menus.w1()
    positions, scores = challenge.layout.data.axes(menu)
    anchor = np.where(positions >= 0, scores.ravel()[positions], 0.0)
    return menu, np.arange(len(menu.owners)), positions, anchor


def isolated(raw, scans):
    counts = raw.peak_off[scans + 1] - raw.peak_off[scans]
    off = np.r_[np.int32(0), counts.cumsum(dtype=np.int32)]
    peak = np.arange(off[-1], dtype=np.int32) + np.repeat(raw.peak_off[scans] - off[:-1], counts)
    return replace(
        raw,
        owners=raw.scan[scans],
        owner_offsets=np.arange(len(scans) + 1, dtype=np.int32),
        peak_off=off,
        mz=raw.mz[peak],
        intensity=raw.intensity[peak],
        sha256="",
        **{k: getattr(raw, k)[scans] for k in ("scan", "pmz", "charge", "adduct", "ce")},
    )


def readings(raw, scans):
    q = base.quadrature
    x = isolated(raw, scans)
    points = q.addresses(x.owner_offsets, x.peak_off, x.mz, x.intensity, x.pmz, x.charge, views=1)
    require(
        np.array_equal(
            points[:, 0, :, 1], np.broadcast_to(np.arange(len(scans))[:, None], (len(scans), q.POINTS))
        ),
        "crossed scan boundary",
    )
    return q.select(x.device(), torch.as_tensor(points[:, 0], device="cuda"))


def predict(role, emission, prior):
    menu, rows, pos, anchor = axes(role)
    raw = base.scans.load("history" if role == "w1" else "fit")
    require(np.array_equal(raw.owners, menu.owners), "acquisition axis")
    owner, scans = distinct_scans(raw, rows)
    view = emission.observe(readings(raw, scans))
    table = base.graphs.load(role, base.graphs.PINS[role], menu)
    valid = pos >= 0
    # Only unique molecular embeddings are needed, even on reciprocal blocks.
    slots, inverse = np.unique(pos[valid], return_inverse=True)
    loc = torch.as_tensor(slots, device="cuda")
    widths = torch.tensor((*base.BUCKETS, 128), device="cuda")
    buckets = torch.bucketize(table.lengths(loc), widths)
    unique = torch.zeros(len(loc), device="cuda")
    address = np.zeros(pos.shape, dtype=np.int64)
    address[valid] = inverse
    scan, slot = np.nonzero(valid[owner])
    which = torch.as_tensor(address[owner[scan], slot], device="cuda")
    scan_gpu = torch.as_tensor(scan, device="cuda")
    result = torch.empty((len(which), base.quadrature.POINTS), device="cuda")
    for i, width in enumerate(widths.tolist()):
        take = torch.nonzero(buckets == i).flatten()
        if not len(take):
            continue
        select = torch.nonzero(buckets[which] == i).flatten()
        local = torch.searchsorted(take, which[select])
        vectors = []
        for batch in take.split(32768 // width):
            g = table.gather(loc[batch], width)
            unique[batch] = prior.core.molecules(g).prior
            vectors.append(emission.molecules(((g, None, None), unique[batch])))
        z = type(vectors[0])(*(torch.cat(items) for items in zip(*vectors, strict=True)))
        for idx, key in zip(select.split(768), local.split(768), strict=True):
            x = type(view)(*(a.index_select(0, scan_gpu[idx]) for a in view))
            graph = type(z)(*(a.index_select(0, key) for a in z))
            result[idx] = emission.emit(graph, x).joint()
    value = result.cpu().numpy()
    require(
        np.isfinite(value).all() and (value <= 1e-5).all() and buckets.max() < len(widths), "invalid density"
    )
    density = np.zeros((len(scans), pos.shape[1], base.quadrature.POINTS), np.float32)
    density[scan, slot] = value
    graph = np.zeros(pos.shape, np.float32)
    graph[valid] = unique.cpu().numpy()[inverse]
    pin = io.save(
        ROOT / (role + ".npz"),
        pos=pos,
        rows=rows,
        owner=owner,
        scan=raw.scan[scans],
        density=density,
        graph=graph,
    )
    summary = dict(
        pin=pin,
        menu=menu.identity(),
        scans=len(scans),
        rows=sha(rows),
        multi=int((np.bincount(owner, minlength=len(rows)) > 1).sum()),
        scheduled=None if anchor is None else challenge.panel_identity(pos, anchor),
    )
    print(role, summary, flush=True)
    return summary


@torch.inference_mode()
def run():
    base.refit_model.configure()
    spec = binding()
    ROOT.mkdir(exist_ok=False)
    with usage.Scope() as scope:
        emission, prior = load_model(atom_prism), load_model(atom_nested)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            panels = {r: predict(r, emission, prior) for r in ("fit", "w1")}
    require(spec == binding(), "changed code")
    io.publish(
        ROOT / "issue.json",
        scope,
        binding=spec,
        panels=panels,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    run()
