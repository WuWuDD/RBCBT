import json
from collections import Counter

from scripts.build_datasets import build_math_level34

from src.datasets.formatting import (
    extract_math_boxed_answer,
    format_math_question,
    math_gold_predicates,
    math_solution_steps,
)
from src.datasets.gold_predicates import build_p_gold_from_raw
from src.main import load_dataset


def test_extract_math_boxed_answer_supports_nested_latex() -> None:
    solution = r"First $\boxed{1}$, but the final result is $\boxed{\frac{3}{x+1}}$."

    assert extract_math_boxed_answer(solution) == r"\frac{3}{x+1}"


def test_math_solution_steps_remove_only_presentation_markup() -> None:
    solution = (
        r"We calculate. \begin{align*} x+1&=3 \tag{1} \\ x&=2 \end{align*} "
        r"\begin{tabular}{c|c} value&result \\ \hline x&2 \end{tabular} "
        r"\vspace{0.1in} Therefore $\boxed{2}$. [asy]draw((0,0)--(1,1));[/asy]"
    )
    steps = math_solution_steps(solution)

    joined = " ".join(steps)
    assert "x+1&=3" in joined
    assert "x&=2" in joined
    assert r"\boxed{2}" in joined
    assert not any(token in joined for token in (r"\tag", r"\begin", r"\end", r"\hline", r"\vspace", "[asy]"))


def test_math_gold_predicates_mark_only_last_solution_unit_final() -> None:
    solution = r"Let $x+1=3$. Hence $x=2$, so the answer is $\boxed{2}$."
    predicates, reasoning = math_gold_predicates(solution, "2")
    canonical = build_p_gold_from_raw("math_level34", predicates, "2")

    assert reasoning[-1].endswith(r"$\boxed{2}$.")
    assert sum(item["metadata"]["is_final_answer"] for item in canonical) == 1
    assert canonical[-1]["metadata"]["answer"] == "2"


def test_math_question_hides_official_solution_and_answer() -> None:
    question = format_math_question("Solve $x+1=3$.")

    assert "Solve $x+1=3$." in question
    assert "official solution" not in question.lower()
    assert "boxed" not in question.lower()
    assert "answer is 2" not in question.lower()


def test_math_level34_and_hard100_are_valid_and_balanced() -> None:
    full = load_dataset("math_level34")
    hard = load_dataset("math_level34_hard")
    subject_counts = Counter(instance.metadata["subject"] for instance in hard)

    assert len(full) == 2345
    assert len(hard) == 100
    assert len({instance.id for instance in hard}) == 100
    assert Counter(instance.metadata["level"] for instance in hard) == {3: 50, 4: 50}
    assert len(subject_counts) == 7
    assert max(subject_counts.values()) - min(subject_counts.values()) <= 2
    assert sum(len(instance.gold_predicates) for instance in hard) / len(hard) >= 10
    assert all(instance.dataset == "math_level34_hard" for instance in hard)
    assert all(instance.metadata["boxed_answer_validated"] for instance in hard)
    assert all(
        sum(predicate["metadata"]["is_final_answer"] for predicate in instance.gold_predicates) == 1
        for instance in hard
    )
    assert all(
        not any(
            marker in predicate["content"]
            for marker in (r"\tag{", r"\begin{align", r"\end{align", r"\hline", r"\vspace")
        )
        for instance in hard
        for predicate in instance.gold_predicates
    )


def test_math_builder_reads_official_json_tree_and_filters_levels(tmp_path) -> None:
    raw_dir = tmp_path / "data" / "raw" / "math_source"
    subject_dir = raw_dir / "test" / "algebra"
    subject_dir.mkdir(parents=True)
    rows = [
        {
            "problem": "Solve x + 1 = 3.",
            "solution": r"Subtract 1 to obtain x=2, so $\\boxed{2}$.",
            "level": "Level 3",
            "type": "Algebra",
        },
        {
            "problem": "Compute 1 + 1.",
            "solution": r"The result is $\\boxed{2}$.",
            "level": "Level 1",
            "type": "Algebra",
        },
    ]
    for index, row in enumerate(rows):
        (subject_dir / f"{index}.json").write_text(json.dumps(row), encoding="utf-8")

    output = tmp_path / "data" / "raw" / "math_level34.jsonl"
    assert build_math_level34(raw_dir, output) == 1
    built = json.loads(output.read_text(encoding="utf-8").strip())
    assert built["metadata"]["level"] == 3
    assert built["gold_answer"] == "2"
