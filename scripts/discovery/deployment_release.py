"""Anonymous, authenticated B4 observations for production only."""

from scripts.discovery import deployment_inputs

SHA = "be6359094405c27af3418b9dc54881430590cbd4d17a34b97422ad6c486497a3"
RECEIPT_SHA = SHA


def load():
    return deployment_inputs._open(deployment_inputs.ROOT, SHA)
