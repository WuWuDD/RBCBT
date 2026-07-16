import ast
from dataclasses import dataclass

from .ast_extractor import variables_in
from .predicate import Predicate


@dataclass
class TraceResult:
    dependency_graph: dict[str, list[str]]
    relevant_variables: list[str]
    relevant_predicate_ids: list[str]

    def to_dict(self) -> dict:
        return {
            "dependency_graph": self.dependency_graph,
            "relevant_variables": self.relevant_variables,
            "relevant_predicate_ids": self.relevant_predicate_ids,
        }


class TraceExtractor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.graph: dict[str, list[str]] = {}

    def extract(self, code: str, predicates: list[Predicate]) -> TraceResult:
        self.graph = {}
        tree = ast.parse(code)
        self.visit(tree)
        relevant = self._closure("answer")
        relevant_ids = []
        for pred in predicates:
            target = (pred.metadata or {}).get("target")
            pred_vars = set(pred.variables or [])
            if target in relevant or pred.type == "answer" or pred_vars.intersection(relevant):
                relevant_ids.append(pred.id)
        return TraceResult(self.graph, sorted(relevant), relevant_ids)

    def visit_Assign(self, node: ast.Assign) -> None:
        deps = variables_in(node.value)
        for target in node.targets:
            for name in self._target_names(target):
                self.graph[name] = sorted(set(deps))
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.target, ast.Name):
            deps = sorted(set([node.target.id] + variables_in(node.value)))
            self.graph[node.target.id] = deps
        self.generic_visit(node)

    def _target_names(self, target: ast.AST) -> list[str]:
        if isinstance(target, ast.Name):
            return [target.id]
        return []

    def _closure(self, root: str) -> set[str]:
        seen: set[str] = set()

        def visit(name: str) -> None:
            if name in seen:
                return
            seen.add(name)
            for dep in self.graph.get(name, []):
                visit(dep)

        visit(root)
        return seen

