"""One pass over unlabeled geometry for complete and incumbent-selected contests."""

import sys

import torch

from casmi import usage
from scripts.discovery import atom_challenge_issue as challenge
from scripts.discovery import atom_council_issue as full
from scripts.discovery import atom_menu_issue as issue
from scripts.discovery import atom_transport as train
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = train.ROOT
CONTROLS = dict(atom="pre_update", ion="no_relative_phase", joint="self_edges")


def binding(pin):
    spec = challenge.binding(train, pin)
    spec.update(spec=train.binding(), combined=digest(__file__), controls=CONTROLS)
    return spec


@torch.inference_mode()
def run(pin, scope):
    full.base.refit_model.configure()
    spec = binding(pin)
    fit = read_receipt(ROOT / "fit.json", pin)
    path = ROOT / "model.pt"
    require(fit["binding"] == spec["spec"] and fit["model"] == digest(path), "wrong transport fit")
    net = train.model()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.eval().requires_grad_(False).cuda()
    menus, primary, controls, panels, arrays = {}, {}, {}, {}, {}
    for role, menu, views, table, pos, anchor in challenge.panels(net):
        require(role in challenge.PANELS and role not in arrays, "unexpected role")
        if role in issue.inputs.ROLES:
            data = full.predict(net, menu, views, table)
            menus[role] = menu
            primary[role] = dict(zip(issue.ARMS, data[:3], strict=True))
            controls[role] = dict(zip(issue.ARMS, data[3:], strict=True))
        panels[role] = challenge.panel_identity(pos, anchor)
        arrays[role] = challenge.predict(train, net, menu, views, table, pos, anchor)
        print(role, panels[role], flush=True)
        del table, views
    require(set(arrays) == set(challenge.PANELS) and binding(pin) == spec, "incomplete or drift")
    main = issue.publish(train.NAME, menus, primary, spec)
    other = issue.publish(train.NAME + "_controls", menus, controls, dict(spec, main=main))
    challenge.archive.publish(
        ROOT / "issue.json",
        scope,
        binding=spec,
        panels=panels,
        main=main,
        controls=other,
        sha256=challenge.archive.save(ROOT / "prices.npz", **arrays),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(sys.argv[1], scope)
