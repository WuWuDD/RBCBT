import json

from src.codegen.executor import execute_code
from src.predicates.ast_extractor import ASTPredicateExtractor
from src.predicates.distiller import distill_predicates
from src.predicates.predicate import Predicate
from src.predicates.runtime_extractor import extract_execution_predicates
from src.predicates.trace_extractor import TraceExtractor


def test_dependency_trace_from_answer() -> None:
    code = "unused = 99\na = 3\nb = 2\ntotal = a + b\nanswer = total\n"
    predicates = ASTPredicateExtractor().extract(code)
    trace = TraceExtractor().extract(code, predicates)
    assert set(trace.relevant_variables) == {"answer", "a", "b", "total"}


def test_distiller_removes_unused_assignment() -> None:
    code = "unused = 99\na = 3\nb = 2\ntotal = a + b\nanswer = total\n"
    result = execute_code(code)
    raw = ASTPredicateExtractor().extract(code)
    distilled = distill_predicates(raw, result, code=code)
    assert any(p.type == "answer" for p in distilled)
    assert not any("unused" in p.content for p in distilled)

class _SelectionLLM:
    def __init__(self, selected_ids: list[str]) -> None:
        self.selected_ids = selected_ids

    def generate(self, _prompt: str) -> str:
        return json.dumps({"selected_predicate_ids": self.selected_ids})


class _PromptStub:
    def format(self, _name: str, **_kwargs: object) -> str:
        return "predicate distillation prompt"


def _distill_selected(code: str, selected_ids: list[str]) -> tuple[list[Predicate], list[Predicate]]:
    execution = execute_code(code)
    assert execution.success
    ast_predicates = ASTPredicateExtractor().extract(code)
    runtime_predicates = extract_execution_predicates(execution.trace, start_index=len(ast_predicates))
    raw = ast_predicates + runtime_predicates
    distilled = distill_predicates(
        raw,
        execution,
        code=code,
        question="test question",
        llm=_SelectionLLM(selected_ids),
        prompts=_PromptStub(),
    )
    return raw, distilled


def test_distiller_merges_runtime_value_into_ast_derivation_metadata() -> None:
    code = "left = True\nright = True\nresult = left and right\nanswer = result\n"
    execution = execute_code(code)
    ast_predicates = ASTPredicateExtractor().extract(code)
    runtime_predicates = extract_execution_predicates(execution.trace, start_index=len(ast_predicates))
    ast_result = next(
        item for item in ast_predicates
        if item.type == "assign" and (item.metadata or {}).get("target") == "result"
    )
    runtime_result = next(
        item for item in runtime_predicates
        if (item.metadata or {}).get("target") == "result"
    )

    raw, distilled = _distill_selected(code, [ast_result.id, runtime_result.id])

    assert len(distilled) == 1
    merged = distilled[0]
    assert merged.id == ast_result.id
    assert merged.source == "ast"
    assert merged.depends_on == ["left", "right"]
    assert merged.metadata == {
        "target": "result",
        "execution_value": True,
        "execution_event": "after_statement",
        "execution_event_index": 2,
        "execution_predicate_id": runtime_result.id,
    }
    original = next(item for item in raw if item.id == ast_result.id)
    assert original.metadata == {"target": "result"}


def test_distiller_merges_executed_answer_without_losing_dependencies() -> None:
    code = "premise = True\nconclusion = premise\nanswer = conclusion\n"
    execution = execute_code(code)
    ast_predicates = ASTPredicateExtractor().extract(code)
    runtime_predicates = extract_execution_predicates(execution.trace, start_index=len(ast_predicates))
    ast_answer = next(item for item in ast_predicates if item.type == "answer")
    runtime_answer = next(
        item for item in runtime_predicates
        if (item.metadata or {}).get("target") == "answer"
    )

    _, distilled = _distill_selected(code, [ast_answer.id, runtime_answer.id])

    assert len(distilled) == 1
    assert distilled[0].type == "answer"
    assert distilled[0].depends_on == ["conclusion"]
    assert (distilled[0].metadata or {}).get("execution_value") is True
    assert (distilled[0].metadata or {}).get("execution_predicate_id") == runtime_answer.id


def test_distiller_does_not_merge_same_target_from_different_lines() -> None:
    ast_predicate = Predicate(
        id="p0001",
        type="assign",
        content="assign(value, premise)",
        source="ast",
        line_no=1,
        variables=["value"],
        depends_on=["premise"],
        metadata={"target": "value"},
    )
    runtime_predicate = Predicate(
        id="p0002",
        type="runtime_value",
        content="runtime_value(value, False)",
        source="execution",
        line_no=2,
        variables=["value"],
        depends_on=[],
        metadata={"target": "value", "value": False, "event": "after_statement", "event_index": 1},
    )
    execution = execute_code("answer = True\n")
    distilled = distill_predicates(
        [ast_predicate, runtime_predicate],
        execution,
        llm=_SelectionLLM([ast_predicate.id, runtime_predicate.id]),
        prompts=_PromptStub(),
    )

    assert [item.id for item in distilled] == [ast_predicate.id, runtime_predicate.id]
    assert "execution_value" not in (distilled[0].metadata or {})

