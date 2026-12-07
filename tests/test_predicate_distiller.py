import json

import pytest

from src.codegen.executor import execute_code
from src.predicates.ast_extractor import ASTPredicateExtractor
from src.predicates.distiller import (
    PredicateDistillationError,
    _merge_runtime_evidence,
    distill_predicates,
)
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

class _SemanticLLM:
    def __init__(self, response: dict | None = None) -> None:
        self.response = response

    def generate(self, prompt: str) -> str:
        if self.response is not None:
            return json.dumps(self.response)
        predicates = []
        for line in prompt.splitlines():
            if not line.strip().startswith("- id="):
                continue
            predicate_id = line.split(";", 1)[0].split("=", 1)[1]
            predicates.append(
                {
                    "claim": line.split("content=", 1)[-1],
                    "role": "answer" if "type=answer" in line else "bridge",
                    "source_ids": [predicate_id],
                    "depends_on_source_ids": [],
                }
            )
        return json.dumps({"semantic_predicates": predicates, "omitted_source_ids": []})


class _PromptStub:
    def format(self, _name: str, **kwargs: object) -> str:
        return str(kwargs.get("predicates") or "predicate distillation prompt")


def _distill(code: str) -> tuple[list[Predicate], list[Predicate]]:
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
    )
    return raw, distilled


def test_distiller_merges_runtime_value_into_ast_derivation_metadata() -> None:
    code = "left = True\nright = True\nresult = left and right\nanswer = result\n"
    execution = execute_code(code)
    ast_predicates = ASTPredicateExtractor().extract(code)
    runtime_predicates = extract_execution_predicates(execution.trace, start_index=len(ast_predicates))
    ast_result = next(
        item for item in ast_predicates
        if item.type == "operation" and (item.metadata or {}).get("target") == "result"
    )
    runtime_result = next(
        item for item in runtime_predicates
        if (item.metadata or {}).get("target") == "result"
    )

    raw, distilled = _distill(code)

    merged = next(item for item in distilled if ast_result.id in (item.metadata or {}).get("provenance_ids", []))
    assert merged.source == "distilled"
    assert (merged.metadata or {}).get("execution_value") is True
    assert (merged.metadata or {}).get("targets") == ["result"]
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

    _, distilled = _distill(code)

    answer = next(item for item in distilled if item.type == "answer")
    assert ast_answer.id in (answer.metadata or {}).get("provenance_ids", [])
    assert answer.depends_on
    assert (answer.metadata or {}).get("execution_value") is True
    assert (answer.metadata or {}).get("answer_distance") == 0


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
    distilled = _merge_runtime_evidence(
        [ast_predicate, runtime_predicate],
        [ast_predicate, runtime_predicate],
    )

    assert [item.id for item in distilled] == [ast_predicate.id, runtime_predicate.id]
    assert "execution_value" not in (distilled[0].metadata or {})


def test_semantic_distillation_returns_domain_graph_with_provenance() -> None:
    code = "premise = True\nconclusion = premise\nanswer = conclusion\n"
    execution = execute_code(code)
    ast_predicates = ASTPredicateExtractor().extract(code)
    runtime_predicates = extract_execution_predicates(execution.trace, start_index=len(ast_predicates))
    distilled = distill_predicates(
        ast_predicates + runtime_predicates,
        execution,
        code=code,
        question="What follows?",
        llm=_SemanticLLM(),
        prompts=_PromptStub(),
    )

    assert all(predicate.id.startswith("e") for predicate in distilled)
    assert all(predicate.source == "distilled" for predicate in distilled)
    assert all((predicate.metadata or {}).get("provenance_ids") for predicate in distilled)
    assert any(predicate.type == "answer" for predicate in distilled)


def test_semantic_distillation_has_no_rule_fallback_after_invalid_llm_response() -> None:
    code = "premise = True\nanswer = premise\n"
    execution = execute_code(code)
    raw = ASTPredicateExtractor().extract(code)

    with pytest.raises(PredicateDistillationError):
        distill_predicates(
            raw,
            execution,
            code=code,
            llm=_SemanticLLM({"selected_predicate_ids": [raw[0].id]}),
            prompts=_PromptStub(),
        )

class _RetrySemanticLLM:
    def __init__(self) -> None:
        self.calls = 0
        self.invalidated = []

    def generate(self, prompt: str) -> str:
        self.calls += 1
        if self.calls == 1:
            return json.dumps({"semantic_predicates": [], "omitted_source_ids": []})
        predicates = []
        for line in prompt.splitlines():
            if not line.strip().startswith("- id="):
                continue
            predicate_id = line.split(";", 1)[0].split("=", 1)[1]
            predicates.append(
                {
                    "claim": line.split("content=", 1)[-1],
                    "role": "answer" if "type=answer" in line else "bridge",
                    "source_ids": [predicate_id],
                    "depends_on_source_ids": [],
                }
            )
        return json.dumps({"semantic_predicates": predicates, "omitted_source_ids": []})

    def invalidate_cache(self, prompt: str) -> None:
        self.invalidated.append(prompt)


class _RetryPromptStub:
    def format(self, name: str, **kwargs: object) -> str:
        if name == "predicate_distillation":
            return str(kwargs["predicates"])
        return f"{kwargs['original_prompt']}\nValidation error: {kwargs['validation_error']}"


def test_semantic_distillation_retries_after_source_validation_failure() -> None:
    code = "premise = True\nanswer = premise\n"
    execution = execute_code(code)
    raw = ASTPredicateExtractor().extract(code)
    llm = _RetrySemanticLLM()

    distilled = distill_predicates(
        raw,
        execution,
        code=code,
        question="What follows?",
        llm=llm,
        prompts=_RetryPromptStub(),
        max_retries=1,
    )

    assert llm.calls == 2
    assert len(llm.invalidated) == 1
    assert any(predicate.type == "answer" for predicate in distilled)
