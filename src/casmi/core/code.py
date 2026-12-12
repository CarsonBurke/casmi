from __future__ import annotations

import ast
import textwrap


def _bare(source: str) -> str:
    tree = ast.parse(textwrap.dedent(source))
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list):
            kept = [
                s for s in body
                if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)
                        and (isinstance(s.value.value, str) or s.value.value is ...))
                and not isinstance(s, ast.Pass)
            ]
            body[:] = kept
    return ast.dump(tree)


def same(a: str, b: str) -> bool:
    return _bare(a) == _bare(b)


def defines(source: str, name: str, code: str) -> bool:
    tree = ast.parse(source)
    path = name.split(".")
    scope = tree.body
    node = None
    for part in path:
        node = next((n for n in scope if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                     and n.name == part), None)
        if node is None:
            return False
        scope = node.body
    return same(ast.get_source_segment(source, node, padded=True) or "", code)
