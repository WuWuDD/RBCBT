import copy

from src import main
from src.predicates.predicate import Predicate
from src.utils.io import read_jsonl, write_jsonl


def _row(row_id: str, *, eligible: bool) -> dict:
    return {
        "id": row_id,
        "dataset": "musique_4hop",
        "question": "Example question?",
        "generated_code": "answer = 1",
        "execution": {"success": True, "answer": 1},
        "raw_predicates": [
            {
                "id": "p1",
                "type": "answer",
                "content": "The answer is 1.",
                "source": "execution",
            }
        ],
        "essential_predicates": [{"id": "old"}],
        "predicate_distillation_artifacts": {"strategy": "one_shot"},
        "statistics_eligible": eligible,
        "skip_reason": None,
        "R_star": "existing R star",
        "R_star_artifacts": {"existing": True},
        "predicate_eval": {"existing": True},
        "explanation_eval": {"existing": True},
        "gold_coverage": {"existing": True},
        "ablation": {"existing": True},
    }


def test_pess_sync_updates_only_pess_fields_in_three_files(tmp_path, monkeypatch) -> None:
    eligible = _row("eligible", eligible=True)
    excluded = _row("excluded", eligible=False)
    original_rows = [copy.deepcopy(eligible), copy.deepcopy(excluded)]
    write_jsonl(tmp_path / "results.jsonl", original_rows)
    write_jsonl(tmp_path / "main_results.jsonl", copy.deepcopy(original_rows))
    write_jsonl(tmp_path / "Pess.jsonl", [{"id": "eligible", "dataset": "musique_4hop"}])
    (tmp_path / "paper_summary.json").write_text("unchanged", encoding="utf-8")

    def fake_distill(*args, artifacts, **kwargs):
        artifacts.update({"strategy": "set_level_best_of_k", "evaluator_repeats": 2})
        return [
            Predicate(
                id="new",
                type="answer",
                content="A new selected predicate.",
                source="execution",
            )
        ]

    monkeypatch.setattr(main, "distill_predicates", fake_distill)
    components = {"llm": object(), "prompts": object(), "predicate_prompts": object()}
    config = {
        "predicate_distillation": {
            "strategy": "set_level_best_of_k",
            "set_level": {"evaluator_repeats": 2},
        }
    }

    main._run_pess_sync_stage(tmp_path, original_rows, config, components)

    results = read_jsonl(tmp_path / "results.jsonl")
    main_results = read_jsonl(tmp_path / "main_results.jsonl")
    pess = read_jsonl(tmp_path / "Pess.jsonl")
    for written in (results[0], main_results[0]):
        assert written["essential_predicates"][0]["id"] == "new"
        assert written["predicate_distillation_artifacts"] == {
            "strategy": "set_level_best_of_k",
            "evaluator_repeats": 2,
        }
        for key in (
            "statistics_eligible",
            "skip_reason",
            "R_star",
            "R_star_artifacts",
            "predicate_eval",
            "explanation_eval",
            "gold_coverage",
            "ablation",
        ):
            assert written[key] == eligible[key]

    assert results[1] == excluded
    assert main_results[1] == excluded
    assert pess == [
        {
            "id": "eligible",
            "dataset": "musique_4hop",
            "essential_predicates": results[0]["essential_predicates"],
            "predicate_distillation_artifacts": results[0]["predicate_distillation_artifacts"],
        }
    ]
    assert (tmp_path / "paper_summary.json").read_text(encoding="utf-8") == "unchanged"


def test_pess_sync_does_not_write_partial_results_on_generation_failure(tmp_path, monkeypatch) -> None:
    rows = [_row("first", eligible=True), _row("second", eligible=True)]
    write_jsonl(tmp_path / "results.jsonl", copy.deepcopy(rows))
    write_jsonl(tmp_path / "main_results.jsonl", copy.deepcopy(rows))
    write_jsonl(tmp_path / "Pess.jsonl", [{"id": "old", "dataset": "musique_4hop"}])
    before = {
        name: (tmp_path / name).read_text(encoding="utf-8")
        for name in ("Pess.jsonl", "main_results.jsonl", "results.jsonl")
    }

    calls = 0

    def failing_distill(*args, artifacts, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated failure")
        artifacts["strategy"] = "set_level_best_of_k"
        return [Predicate(id="new", type="answer", content="new", source="execution")]

    monkeypatch.setattr(main, "distill_predicates", failing_distill)
    components = {"llm": object(), "prompts": object(), "predicate_prompts": object()}
    config = {"predicate_distillation": {"strategy": "set_level_best_of_k"}}

    try:
        main._run_pess_sync_stage(tmp_path, rows, config, components)
    except RuntimeError as exc:
        assert str(exc) == "simulated failure"
    else:
        raise AssertionError("Expected the simulated P_ess failure")

    after = {
        name: (tmp_path / name).read_text(encoding="utf-8")
        for name in ("Pess.jsonl", "main_results.jsonl", "results.jsonl")
    }
    assert after == before
