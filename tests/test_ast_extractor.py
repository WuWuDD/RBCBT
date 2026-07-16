from src.predicates.ast_extractor import ASTPredicateExtractor


def test_ast_extractor_assign_operation_and_answer() -> None:
    code = "a = 3\nb = 2\ntotal = a + b\nanswer = total\n"
    predicates = ASTPredicateExtractor().extract(code)
    contents = [p.content for p in predicates]
    types = [p.type for p in predicates]
    assert "operation(add, a, b, total)" in contents
    assert "answer(total)" in contents
    assert "dependency(total, a)" in contents
    assert "dependency(total, b)" in contents
    assert "assign" in types

def test_ast_extractor_control_flow() -> None:
    code = "numbers = [1, 2, 3]\ntotal = 0\nfor n in numbers:\n    if n > 1:\n        total = total + n\nanswer = total\n"
    predicates = ASTPredicateExtractor().extract(code)
    assert any(p.type == "loop" for p in predicates)
    assert any(p.type == "comparison" and "gt" in p.content for p in predicates)

