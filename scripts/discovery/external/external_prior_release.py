"""Fixed independent training observations. No access to original measurements."""

from scripts.discovery import external_prior_inputs as reader

SHA = "cd732e56a239745d73b9da68faa01a9770e2eead4478e93aaf353791c790e483"


def load():
    return reader._open(reader.ROOT, SHA)
