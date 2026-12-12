import numpy as np
import pytest

from scripts.discovery import valence_assembly_graph as producer
from scripts.discovery import valence_assembly_proof as proof


def sample():
    # C-C-C* with one open valence and *C**H with three.
    a = producer.METHYL
    b = a - 8192
    key = np.array([3, a, b, b + 1048576, 9, 41, 1, b - 8192 + 3 * 1048576], np.int32)
    off = np.array([0, 6, 8])
    inventory = np.zeros((2, 17), np.int16)
    inventory[:, :2] = [[3, 7], [1, 1]]
    market = dict(
        keys=np.arange(2), counts=np.array([[1, 1], [0, 0]]), arity=np.array([1, 3]), inventory=inventory
    )
    formula = np.zeros((2, 16), np.int16)
    formula[:, :2] = [[6, 14], [10, 22]]
    recipes = np.array([[-1, 0, 0, -1], [1, 0, 0, 0]], np.int32)
    drawings = [producer.exact(*producer.assemble(key, off, r)) for r in recipes]
    refs = np.full((2, 2, 3), -1, np.int32)
    refs[0, 0, 0], refs[1, 1, 0] = 0, 1
    who = np.arange(2)
    tape = dict(
        who=who,
        recipe=recipes,
        maker=np.array([[0, 0], [0, 1]], np.uint8),
        refs=refs,
        price=np.where(refs >= 0, 1.0, -np.inf).astype(np.float32),
        data=np.concatenate(drawings),
        off=np.array([0, len(drawings[0]), sum(map(len, drawings))]),
    )
    archive = dict(route=np.array([0, 0]), formula=formula, off=off, data=key)
    return tape, who, archive, market


@pytest.mark.slow(reason="compiles independent certificate recovery")
def test_reassemble_and_reject_incorrect_drawing():
    tape, who, archive, market = sample()
    assert proof.authenticate(tape, who, archive, market, 3)["degrees"] == [0, 1, 0, 1]
    digests = proof.project_all(tape, archive)
    assert len(np.unique(digests)) == 4
    tape["data"][-1] += 1
    with pytest.raises(ValueError, match="certificate"):
        proof.project_all(tape, archive)


@pytest.mark.parametrize(
    "problem", ("charge", "arity", "donor", "price", "padding", "origin", "formula", "small")
)
def test_inadmissible_recipe(problem):
    tape, who, archive, market = sample()
    if problem == "charge":
        market["inventory"][0, -1] = 1
    if problem == "arity":
        market["arity"][1] = 2
    if problem == "donor":
        market["counts"][0, 0] = 0
    if problem == "price":
        tape["price"][1, 0, 2] = 0
    if problem == "padding":
        tape["price"][1, 0, 1] = 1.0
        tape["refs"][1, 0, 1] = 0
    if problem == "origin":
        tape["maker"][1, 1] = 0
    if problem == "formula":
        archive["formula"][0, 0] += 1
    if problem == "small":
        archive["data"][0] -= 1
    with pytest.raises(ValueError):
        proof.authenticate(tape, who, archive, market, 3)


def test_same_graph_crossing_different_owners():
    owner = np.array([[9, 4, 0], [6, 7, 9]])
    query = np.array([[9, 6, 4], [9, 9, 0]])
    valid = np.array([[True, True, True], [True, False, True]])
    assert proof.positions(owner, query, valid).tolist() == [[0, -1, 1], [2, -1, -1]]
