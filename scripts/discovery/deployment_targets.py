"""Authenticated supervision for the single pre-issued production menu."""

from scripts.discovery import deployment_answers

SHA = "b143c1223e6e217a28cec086bf37caf85cc748e160a88e736b658747cae40be1"
RECEIPT_SHA = SHA
MEASUREMENTS = "be6359094405c27af3418b9dc54881430590cbd4d17a34b97422ad6c486497a3"
MENU = "aa8197f345cb8ff3d6c4d142c5d3a51ba0090b3d161f625d1cf1996498b231fe"


def load():
    return deployment_answers._open(deployment_answers.ROOT, SHA, MEASUREMENTS, MENU)
