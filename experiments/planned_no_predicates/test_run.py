import json
from pathlib import Path

import pytest

from experiments.planned_no_predicates import run


def row():
    return {"id": "x", "question": "TASK", "runtime_answer": "PROGRAM_ANSWER",
            "R_A": "RA_TEXT", "R_B": "RB_TEXT", "R_C": "RC_TEXT",
            "existing_explanations": {key: f"old {key}" for key in run.EXISTING},
            "essential_predicates": "SECRET_PESS", "evidence_plan": "SECRET_OLD_PLAN",
            "gold_answer": "SECRET_GOLD", "generated_code": "SECRET_CODE"}


def plan():
    return {"global_strategy": "derive answer", "ordered_steps": [
        {"step_id": "s1", "claim": "bridge", "role": "core", "sources": ["Task", "R_B"],
         "depends_on_steps": []}], "conflicts": []}


def outline():
    return {"summary": "derive answer", "useful_points": [{"claim": "bridge"}]}


class FakeLLM:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.prompts = []
        self.invalidated = []

    def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        value = next(self.replies)
        if isinstance(value, Exception):
            raise value
        return value

    def invalidate_cache(self, prompt, **kwargs):
        self.invalidated.append(prompt)

    def set_request_context(self, **kwargs):
        pass


def settings():
    return {"llm": {"temperature": 0}, "parse_retries": 0,
            "judge": {"random_order_repeats": 3, "random_order_seed": 2026}}


def prompts(tmp_path):
    original = Path(run.__file__).with_name("prompts.yaml").read_text()
    (tmp_path / "generation_prompts.yaml").write_text(original)
    (tmp_path / "evaluation_prompt.json").write_text(json.dumps({"llm_judge": "{question}\n{explanations}"}))


@pytest.mark.parametrize("planning_output", [plan(), outline()])
def test_generation_never_sees_predicates_gold_or_old_plan(tmp_path, planning_output):
    prompts(tmp_path)
    llm = FakeLLM([json.dumps(planning_output), json.dumps({"final_explanation": "NEW_TEXT"})])
    run.generate(settings(), [row()], tmp_path, llm)
    assert len(llm.prompts) == 2
    for prompt in llm.prompts:
        assert all(secret not in prompt for secret in ("SECRET_PESS", "SECRET_OLD_PLAN", "SECRET_GOLD", "SECRET_CODE"))
        assert all(text in prompt for text in ("TASK", "PROGRAM_ANSWER", "RA_TEXT", "RB_TEXT", "RC_TEXT"))
    assert "bridge" in llm.prompts[1]
    saved = run.load_records(tmp_path / "generation.jsonl")["x"]
    assert saved["explanation"] == "NEW_TEXT"
    assert saved["evidence_plan"] == planning_output
    assert json.dumps(planning_output, ensure_ascii=False) in llm.prompts[1]
    run.generate(settings(), [row()], tmp_path, llm)
    assert len(llm.prompts) == 2


@pytest.mark.parametrize("planning_output", [plan(), outline()])
def test_resume_keeps_plan_after_final_failure(tmp_path, planning_output):
    prompts(tmp_path)
    llm = FakeLLM([json.dumps(planning_output), RuntimeError("transport failed")])
    run.generate(settings(), [row()], tmp_path, llm)
    assert run.load_records(tmp_path / "generation.jsonl")["x"]["status"] == "failed"
    retry = FakeLLM([json.dumps({"final_explanation": "retry final"})])
    run.generate(settings(), [row()], tmp_path, retry)
    assert len(retry.prompts) == 1
    assert json.dumps(planning_output, ensure_ascii=False) in retry.prompts[0]


def test_outline_does_not_fabricate_old_plan_fields():
    value = outline()
    assert run.parse_plan(value) is value
    assert set(value) == {"summary", "useful_points"}
    assert set(value["useful_points"][0]) == {"claim"}


@pytest.mark.parametrize("value", [
    {"summary": "", "useful_points": [{"claim": "fact"}]},
    {"summary": 1, "useful_points": [{"claim": "fact"}]},
    {"summary": "approach", "useful_points": []},
    {"summary": "approach", "useful_points": ["fact"]},
    {"summary": "approach", "useful_points": [{"claim": ""}]},
    {"summary": "approach", "useful_points": [{"claim": 1}]},
    {"summary": "approach", "useful_points": [{"claim": "fact"}], "ordered_steps": []},
])
def test_malformed_outline_is_rejected(value):
    with pytest.raises(ValueError):
        run.parse_plan(value)


@pytest.mark.parametrize("change", ["bad_dependency", "bad_source", "empty_claim"])
def test_plan_validation(change):
    value = plan()
    step = value["ordered_steps"][0]
    if change == "bad_dependency":
        step["depends_on_steps"] = ["s2"]
    elif change == "bad_source":
        step["sources"] = ["p0001"]
    else:
        step["claim"] = ""
    with pytest.raises(ValueError):
        run.parse_plan(value)


def judge_reply():
    return json.dumps({"scores": {f"Explanation {i}": {dim: 80 + j / 2 for j, dim in enumerate(run.DIMS)}
                                  for i in range(1, 3)}})


def test_joint_anonymous_judge_external_overall_and_resume(tmp_path):
    prompts(tmp_path)
    run.persist(tmp_path / "generation.jsonl", {"x": {"id": "x", "status": "complete", "explanation": "NEW_TEXT"}}, ["x"])
    llm = FakeLLM([judge_reply()] * 3)
    run.judge(settings(), [row()], tmp_path, llm)
    state = run.load_records(tmp_path / "joint_judge.jsonl")["x"]
    assert set(state["scores"]) == {"Rstar_complete", run.NEW}
    assert state["scores"][run.NEW]["overall"] == 80.75
    assert len(state["passes"]) == 3
    run.judge(settings(), [row()], tmp_path, llm)
    assert len(llm.prompts) == 3
    table = run.summarize([row()], tmp_path)
    assert run.NEW in table and "80.75" in table


def test_judge_anonymity_and_failed_pass_never_defaults(tmp_path):
    prompts(tmp_path)
    source = row()
    source["existing_explanations"] = {key: f"TEXT_{i}" for i, key in enumerate(run.EXISTING)}
    run.persist(tmp_path / "generation.jsonl", {"x": {"id": "x", "status": "complete", "explanation": "NEW_TEXT"}}, ["x"])
    llm = FakeLLM([judge_reply(), '{"scores": {}}'])
    run.judge(settings(), [source], tmp_path, llm)
    assert all(label not in prompt for prompt in llm.prompts for label in (*run.EXISTING, run.NEW))
    state = run.load_records(tmp_path / "joint_judge.jsonl")["x"]
    assert state["status"] == "failed" and "scores" not in state
    assert len(state["passes"]) == 1
    retry = FakeLLM([judge_reply()] * 2)
    run.judge(settings(), [source], tmp_path, retry)
    assert len(retry.prompts) == 2
    assert run.load_records(tmp_path / "joint_judge.jsonl")["x"]["status"] == "complete"


@pytest.mark.parametrize("score", [True, float("nan"), 101, "80"])
def test_bad_judge_scores_rejected(score):
    value = {"scores": {"Explanation 1": {dim: 80 for dim in run.DIMS}}}
    value["scores"]["Explanation 1"]["clarity"] = score
    with pytest.raises(ValueError):
        run.parse_scores(value, {"Explanation 1": "Full"})


def test_persist_shorter_limit_does_not_erase_later_rows(tmp_path):
    path = tmp_path / "rows.jsonl"
    run.persist(path, {"x": {"id": "x"}, "y": {"id": "y"}}, ["x"])
    assert set(run.load_records(path)) == {"x", "y"}


def test_duplicate_source_ids_rejected(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"id": "x"}\n{"id": "x"}\n')
    with pytest.raises(ValueError, match="Duplicate"):
        run.load_records(path)


def test_manifest_rejects_prompt_change_and_preserves_snapshots(tmp_path):
    root = Path(run.__file__).parent
    configuration = {**settings(), "source_results": str(tmp_path / "main.jsonl"),
                     "prompts": str(root / "prompts.yaml"),
                     "evaluation_prompts": str(tmp_path / "eval.yaml")}
    (tmp_path / "main.jsonl").write_text("original main")
    (tmp_path / "eval.yaml").write_text("llm_judge: '{question} {explanations}'")
    run.prepare(configuration, [row()], tmp_path)
    run.prepare(configuration, [row()], tmp_path)
    previous = (tmp_path / "evaluation_prompt.json").read_text()
    (tmp_path / "eval.yaml").write_text("llm_judge: 'changed {question} {explanations}'")
    with pytest.raises(ValueError, match="new --run-name"):
        run.prepare(configuration, [row()], tmp_path)
    assert (tmp_path / "evaluation_prompt.json").read_text() == previous


def test_source_uses_main_full_and_needs_no_ablation_file(tmp_path):
    path = tmp_path / "main.jsonl"
    value = {"id": "x", "statistics_eligible": True,
             "execution": {"success": True, "answer": "a"},
             **{key: key for key in ("question", "R_A", "R_B", "R_C", "R_star")}}
    path.write_text(json.dumps(value) + "\n")
    source = run.load_source({"source_results": str(path), "source_size": 1})
    assert source[0]["existing_explanations"] == {"Rstar_complete": "R_star"}


def test_judge_excludes_all_other_saved_conditions(tmp_path):
    prompts(tmp_path)
    source = row()
    source["existing_explanations"] = {"Rstar_complete": "FULL_TEXT", "minus_P_ess": "EXCLUDED_TEXT"}
    run.persist(tmp_path / "generation.jsonl", {"x": {"id": "x", "status": "complete", "explanation": "NEW_TEXT"}}, ["x"])
    llm = FakeLLM([judge_reply()] * 3)
    run.judge(settings(), [source], tmp_path, llm)
    assert all("EXCLUDED_TEXT" not in prompt for prompt in llm.prompts)
    saved = run.load_records(tmp_path / "joint_judge.jsonl")["x"]
    assert all(set(p["mapping"].values()) == {"Rstar_complete", run.NEW} for p in saved["passes"])
