from typing import Any

from .predicate import Predicate

_MISSING = object()


def extract_execution_predicates(execution_trace: list[dict[str, Any]] | None, start_index: int = 0) -> list[Predicate]:
    predicates: list[Predicate] = []
    previous: dict[str, Any] = {}
    for event_index, event in enumerate(execution_trace or []):
        variables = event.get("variables")
        if not isinstance(variables, dict):
            continue
        for name, value in variables.items():
            if _skip_variable(name, value):
                continue
            if previous.get(name, _MISSING) == value:
                continue
            predicates.append(_runtime_predicate(start_index + len(predicates) + 1, name, value, event, event_index))
        previous = dict(variables)
    return predicates


def _runtime_predicate(index: int, name: str, value: Any, event: dict[str, Any], event_index: int) -> Predicate:
    pred_type = "answer" if name == "answer" else "runtime_value"
    content = f"answer_value({value!r})" if name == "answer" else f"runtime_value({name}, {value!r})"
    return Predicate(
        id=f"p{index:04d}",
        type=pred_type,
        content=content,
        source="execution",
        line_no=event.get("line_no") if isinstance(event.get("line_no"), int) else None,
        variables=[name],
        depends_on=[],
        metadata={
            "target": name,
            "value": value,
            "event": event.get("event"),
            "event_index": event_index,
        },
    )


def _skip_variable(name: str, value: Any) -> bool:
    if name.startswith("__") or name == "__builtins__":
        return True
    return callable(value)
