from __future__ import annotations

import ast
import textwrap
from collections.abc import Iterable

_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _inert(statement: ast.stmt) -> bool:
    if isinstance(statement, ast.Pass):
        return True
    return (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Constant)
        and (isinstance(statement.value.value, str) or statement.value.value is ...)
    )


def _bare(node: ast.AST) -> str:
    for child in ast.walk(node):
        body = getattr(child, "body", None)
        if isinstance(body, list):
            body[:] = [s for s in body if not _inert(s)]
    return ast.dump(node)


def _parse(source: str) -> ast.Module:
    return ast.parse(textwrap.dedent(source))


def _find(tree: ast.Module, qualname: str) -> ast.AST | None:
    scope, node = tree.body, None
    for part in qualname.split("."):
        node = next((n for n in scope if isinstance(n, _DEFINITIONS) and n.name == part), None)
        if node is None:
            return None
        scope = node.body
    return node


def same(a: str, b: str, *, ignore: Iterable[str] = ()) -> bool:
    ignore = frozenset(ignore)
    trees = [_parse(a), _parse(b)]
    for tree in trees:
        tree.body = [s for s in tree.body if not (isinstance(s, _DEFINITIONS) and s.name in ignore)]
    return _bare(trees[0]) == _bare(trees[1])


def defines(source: str, qualname: str, code: str) -> bool:
    node = _find(_parse(source), qualname)
    other = _parse(code).body
    return node is not None and len(other) == 1 and _bare(node) == _bare(other[0])
