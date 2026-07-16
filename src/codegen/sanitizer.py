import ast


BLOCKED_IMPORTS = {"os", "sys", "subprocess", "socket", "pathlib", "shutil", "requests"}
BLOCKED_CALLS = {"open", "eval", "exec", "compile", "__import__"}


class UnsafeCodeError(ValueError):
    pass


class SafetyVisitor(ast.NodeVisitor):
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".", 1)[0]
            if root in BLOCKED_IMPORTS:
                raise UnsafeCodeError(f"Blocked import: {alias.name}")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        root = (node.module or "").split(".", 1)[0]
        if root in BLOCKED_IMPORTS:
            raise UnsafeCodeError(f"Blocked import: {node.module}")

    def visit_Call(self, node: ast.Call) -> None:
        name = ""
        if isinstance(node.func, ast.Name):
            name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            name = node.func.attr
        if name in BLOCKED_CALLS:
            raise UnsafeCodeError(f"Blocked call: {name}")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("__"):
            raise UnsafeCodeError(f"Blocked dunder attribute: {node.attr}")
        self.generic_visit(node)


def check_code_safety(code: str) -> ast.Module:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise UnsafeCodeError(f"Syntax error: {exc}") from exc
    SafetyVisitor().visit(tree)
    return tree

