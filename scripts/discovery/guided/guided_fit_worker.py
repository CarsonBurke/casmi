"""Lightweight chemistry pool launcher, avoiding repeated imports in workers."""

if __name__ == "__main__":
    import sys

    from casmi import usage
    from scripts.discovery import guided_fit_materialize as source

    with usage.Scope() as scope:
        jobs = dict(spell=source.spell, public=source.public, alias=source.aliases, physical=source.topology)
        jobs[sys.argv[1]](scope, *sys.argv[2:])
