"""Descriptive replay on three exposed development panels for the production fit."""

import sys
from itertools import islice

import torch
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_challenge_grade as grade
from scripts.discovery import atom_response as recipe
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

amp = recipe.amp
issue = amp.issue
ROOT = issue.directory(recipe)


def binding(pin):
    return dict(
        fit=pin,
        trainer=recipe.atom_lab.binding(recipe, None),
        issue=digest(issue.__file__),
        code=digest(__file__),
    )


@torch.inference_mode()
def emit(pin, scope):
    recipe.base.refit_model.configure()
    spec = binding(pin)
    fit = read_receipt(ROOT / "fit.json", pin)
    path = ROOT / "model.pt"
    require(
        fit["deployment_only"]
        and not fit["allow_evaluation"]
        and not fit["allow_promotion"]
        and fit["binding"] == spec["trainer"]
        and digest(path) == fit["model"],
        "invalid release",
    )
    net = recipe.model()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.eval().requires_grad_(False).cuda()
    panels, arrays = {}, {}
    for role, menu, views, table, pos, anchor in islice(amp.panels(net), 3):
        panels[role] = issue.panel_identity(pos, anchor)
        arrays[role] = issue.predict(recipe, net, menu, views, table, pos, anchor)
        del table, views
    require(set(panels) == {"history", "prospective", "w1"} and spec == binding(pin), "invalid panels")
    payload = issue.archive.save(ROOT / "prices.npz", **arrays)
    issue.archive.publish(
        ROOT / "issue.json",
        scope,
        binding=spec,
        panels=panels,
        sha256=payload,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        deployment_only=True,
        allow_evaluation=False,
        allow_promotion=False,
    )


def read(pin, scope):
    receipt = read_receipt(ROOT / "issue.json", pin)
    require(
        receipt["binding"] == binding(receipt["binding"]["fit"])
        and receipt["deployment_only"]
        and not receipt["allow_evaluation"]
        and not receipt["allow_promotion"],
        "invalid issue",
    )
    arrays = vars(issue.archive.load(ROOT / "prices.npz", receipt["sha256"]))
    axes = issue.axes()
    require(set(axes) == set(arrays) == set(receipt["panels"]), "wrong axes")
    reports = {}
    for role, menu in axes.items():
        pos, _ = issue.layout.data.axes(menu)
        result = grade.contest.products(role, menu, pos)
        require(receipt["panels"][role] == issue.panel_identity(pos, result[-2]), "different axis")
        reports[role] = grade.measure(recipe, role, arrays[role], pos, *result)
        print(role, reports[role]["ci"]["joint - base"], flush=True)
    issue.archive.publish(
        ROOT / "grade.json",
        scope,
        pin=pin,
        reports=reports,
        grader=digest(grade.__file__),
        deployment_only=True,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        {"issue": emit, "grade": read}[sys.argv[1]](sys.argv[2], scope)
