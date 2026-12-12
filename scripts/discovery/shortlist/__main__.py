import importlib.util

_spec = importlib.util.find_spec(__package__)
__file__ = _spec.origin
exec(_spec.loader.get_code(__package__), globals())
