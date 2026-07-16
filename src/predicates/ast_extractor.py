import ast
from typing import Iterable

from .predicate import Predicate


BIN_OPS = {
    ast.Add: "add",
    ast.Sub: "subtract",
    ast.Mult: "multiply",
    ast.Div: "divide",
    ast.FloorDiv: "floor_divide",
    ast.Mod: "mod",
    ast.Pow: "power",
}
CMP_OPS = {
    ast.Eq: "eq",
    ast.NotEq: "not_eq",
    ast.Gt: "gt",
    ast.GtE: "gte",
    ast.Lt: "lt",
    ast.LtE: "lte",
    ast.Is: "is",
    ast.IsNot: "is_not",
    ast.In: "in",
    ast.NotIn: "not_in",
}


def expr_to_str(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return node.__class__.__name__


def variables_in(node: ast.AST) -> list[str]:
    return sorted({child.id for child in ast.walk(node) if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)})


def target_names(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        names: list[str] = []
        for elt in target.elts:
            names.extend(target_names(elt))
        return names
    return [expr_to_str(target)]


class ASTPredicateExtractor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.predicates: list[Predicate] = []
        self._counter = 0

    def extract(self, code: str) -> list[Predicate]:
        self.predicates = []
        self._counter = 0
        tree = ast.parse(code)
        self.visit(tree)
        return self.predicates

    def _add(
        self,
        pred_type: str,
        content: str,
        node: ast.AST,
        variables: Iterable[str] | None = None,
        depends_on: Iterable[str] | None = None,
        metadata: dict | None = None,
    ) -> Predicate:
        self._counter += 1
        predicate = Predicate(
            id=f"p{self._counter:04d}",
            type=pred_type,
            content=content,
            source="ast",
            line_no=getattr(node, "lineno", None),
            variables=list(variables or []),
            depends_on=list(depends_on or []),
            metadata=metadata or {},
        )
        self.predicates.append(predicate)
        return predicate

    def visit_Assign(self, node: ast.Assign) -> None:
        rhs = expr_to_str(node.value)
        deps = variables_in(node.value)
        for target in node.targets:
            for name in target_names(target):
                self._emit_value_predicates(name, node.value, node)
                self._add("assign", f"assign({name}, {rhs})", node, [name], deps, {"target": name})
                for dep in deps:
                    self._add("dependency", f"dependency({name}, {dep})", node, [name, dep], [dep], {"target": name})
                if name == "answer":
                    self._add("answer", f"answer({rhs})", node, ["answer"], deps, {"target": "answer"})
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.target, ast.Name):
            target = node.target.id
            op = BIN_OPS.get(type(node.op), node.op.__class__.__name__.lower())
            rhs = expr_to_str(node.value)
            deps = sorted(set([target] + variables_in(node.value)))
            self._add("operation", f"operation({op}, {target}, {rhs}, {target})", node, [target], deps, {"target": target})
            self._add("assign", f"assign({target}, {op}({target}, {rhs}))", node, [target], deps, {"target": target})
        self.generic_visit(node)

    def visit_If(self, node: ast.If) -> None:
        pred = self._emit_comparison_or_condition(node.test, node)
        self._add("condition", f"condition(if, {pred.id})", node, variables_in(node.test), [pred.id])
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        target = expr_to_str(node.target)
        iterable = expr_to_str(node.iter)
        deps = variables_in(node.iter)
        self._add("loop", f"loop(for, {target}, {iterable})", node, [target] + deps, deps, {"target": target})
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        name = expr_to_str(node.func).split(".")[-1]
        args = [expr_to_str(arg) for arg in node.args]
        self._add("function_call", f"function_call({name}, {', '.join(args)})", node, variables_in(node))
        self.generic_visit(node)

    def _emit_value_predicates(self, target: str, value: ast.AST, node: ast.AST) -> None:
        if isinstance(value, ast.Constant):
            self._add("constant", f"constant({target}, {value.value!r})", node, [target], metadata={"target": target})
        elif isinstance(value, ast.BinOp):
            op = BIN_OPS.get(type(value.op), value.op.__class__.__name__.lower())
            left = expr_to_str(value.left)
            right = expr_to_str(value.right)
            deps = variables_in(value)
            self._add("operation", f"operation({op}, {left}, {right}, {target})", node, [target] + deps, deps, {"target": target})
        elif isinstance(value, ast.BoolOp):
            op = value.op.__class__.__name__.lower()
            args = ", ".join(expr_to_str(v) for v in value.values)
            deps = variables_in(value)
            self._add("operation", f"operation({op}, {args}, {target})", node, [target] + deps, deps, {"target": target})
        elif isinstance(value, ast.IfExp):
            pred = self._emit_comparison_or_condition(value.test, node)
            self._add("condition", f"condition(ifexp, {pred.id})", node, variables_in(value.test), [pred.id])
        elif isinstance(value, ast.Call):
            name = expr_to_str(value.func).split(".")[-1]
            args = [expr_to_str(arg) for arg in value.args]
            self._add("function_call", f"function_call({name}, {', '.join(args)}, {target})", node, [target] + variables_in(value), variables_in(value), {"target": target})

    def _emit_comparison_or_condition(self, test: ast.AST, node: ast.AST) -> Predicate:
        if isinstance(test, ast.Compare) and test.ops:
            left = expr_to_str(test.left)
            right = expr_to_str(test.comparators[0])
            op = CMP_OPS.get(type(test.ops[0]), test.ops[0].__class__.__name__.lower())
            return self._add("comparison", f"comparison({op}, {left}, {right})", node, variables_in(test))
        return self._add("condition", f"condition(expr, {expr_to_str(test)})", node, variables_in(test))

