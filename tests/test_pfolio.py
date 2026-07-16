from src.datasets.formatting import format_pfolio_question, pfolio_gold_predicates


def test_pfolio_question_excludes_gold_proof() -> None:
    question = format_pfolio_question("A is a mammal.\nAll mammals are warm-blooded.", "A is warm-blooded.")
    assert "Premises:" in question
    assert "Claim: A is warm-blooded." in question
    assert "Derivation" not in question


def test_pfolio_gold_predicates_preserve_annotated_proof_graph() -> None:
    predicates = pfolio_gold_predicates(
        ["A is a mammal.", "All mammals are warm-blooded."],
        [
            {"id": "D1", "premises_used": ["1", "2"], "derivation": "A is warm-blooded.", "inference_rule": "modus ponens"},
            {"id": "D2", "premises_used": ["D1"], "derivation": "A has a warm-blooded property.", "inference_rule": "restatement"},
        ],
    )
    assert len(predicates) == 5
    assert predicates[0]["metadata"]["parent_kind"] == "original_premise"
    assert predicates[3]["metadata"]["parent_kind"] == "derived_step"
    assert predicates[-1]["metadata"]["inference_rule"] == "restatement"
