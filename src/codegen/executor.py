import ast
import traceback
from dataclasses import asdict, dataclass
from typing import Any

from .sanitizer import UnsafeCodeError, check_code_safety
from src.utils.safe_exec import run_restricted


@dataclass
class ExecutionResult:
    success: bool
    answer: Any
    stdout: str
    stderr: str
    error: str | None
    trace: list[dict[str, Any]] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def execute_code(code: str, timeout_seconds: int = 3) -> ExecutionResult:
    trace: list[dict[str, Any]] = []
    try:
        tree = check_code_safety(code)
        instrumented = _TraceInstrumenter().visit(tree)
        ast.fix_missing_locations(instrumented)

        def __trace_state__(line_no: int, event: str, namespace: dict[str, Any]) -> None:
            trace.append({"event": event, "line_no": line_no, "variables": _snapshot_namespace(namespace)})

        code_obj = compile(instrumented, "<generated_reasoning>", "exec")
        namespace, stdout, stderr = run_restricted(
            code_obj,
            timeout_seconds=timeout_seconds,
            extra_globals={"__trace_state__": __trace_state__},
        )
        final_state = _snapshot_namespace(namespace)
        trace.append({"event": "final_state", "line_no": None, "variables": final_state})
        if "answer" not in namespace:
            return ExecutionResult(False, None, stdout, stderr, "Generated code did not define variable 'answer'.", trace)
        return ExecutionResult(True, namespace["answer"], stdout, stderr, None, trace)
    except UnsafeCodeError as exc:
        return ExecutionResult(False, None, "", "", str(exc), trace or None)
    except Exception as exc:
        return ExecutionResult(False, None, "", traceback.format_exc(), str(exc), trace or None)


class _TraceInstrumenter(ast.NodeTransformer):
    def visit_Module(self, node: ast.Module) -> ast.Module:
        node.body = self._instrument_block(node.body)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        node.args = self.visit(node.args)
        node.body = self._instrument_block(node.body)
        node.decorator_list = [self.visit(item) for item in node.decorator_list]
        node.returns = self.visit(node.returns) if node.returns else None
        return node

    def visit_If(self, node: ast.If) -> ast.If:
        node.test = self.visit(node.test)
        node.body = self._instrument_block(node.body)
        node.orelse = self._instrument_block(node.orelse)
        return node

    def visit_For(self, node: ast.For) -> ast.For:
        node.target = self.visit(node.target)
        node.iter = self.visit(node.iter)
        node.body = self._instrument_block(node.body)
        node.orelse = self._instrument_block(node.orelse)
        return node

    def visit_While(self, node: ast.While) -> ast.While:
        node.test = self.visit(node.test)
        node.body = self._instrument_block(node.body)
        node.orelse = self._instrument_block(node.orelse)
        return node

    def visit_With(self, node: ast.With) -> ast.With:
        node.items = [self.visit(item) for item in node.items]
        node.body = self._instrument_block(node.body)
        return node

    def visit_Try(self, node: ast.Try) -> ast.Try:
        node.body = self._instrument_block(node.body)
        node.orelse = self._instrument_block(node.orelse)
        node.finalbody = self._instrument_block(node.finalbody)
        for handler in node.handlers:
            handler.body = self._instrument_block(handler.body)
        return node

    def _instrument_block(self, statements: list[ast.stmt]) -> list[ast.stmt]:
        instrumented: list[ast.stmt] = []
        for stmt in statements:
            visited = self.visit(stmt)
            visited_items = visited if isinstance(visited, list) else [visited]
            for item in visited_items:
                instrumented.append(item)
                if self._should_trace(item):
                    instrumented.append(self._trace_call(item))
        return instrumented

    def _should_trace(self, stmt: ast.stmt) -> bool:
        return getattr(stmt, "lineno", None) is not None and not (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Name)
            and stmt.value.func.id == "__trace_state__"
        )

    def _trace_call(self, stmt: ast.stmt) -> ast.Expr:
        line_no = int(getattr(stmt, "lineno", -1) or -1)
        call = ast.Expr(
            value=ast.Call(
                func=ast.Name(id="__trace_state__", ctx=ast.Load()),
                args=[
                    ast.Constant(line_no),
                    ast.Constant("after_statement"),
                    ast.Call(func=ast.Name(id="locals", ctx=ast.Load()), args=[], keywords=[]),
                ],
                keywords=[],
            )
        )
        return ast.copy_location(call, stmt)


def _snapshot_namespace(namespace: dict[str, Any]) -> dict[str, Any]:
    snapshot: dict[str, Any] = {}
    for name, value in namespace.items():
        if name.startswith("__") or name == "__builtins__":
            continue
        if callable(value):
            continue
        snapshot[name] = _safe_value(value)
    return snapshot


def _safe_value(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_safe_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _safe_value(item) for key, item in value.items()}
    return repr(value)
