import json
from collections import Counter
from pathlib import Path

import pytest

from src.datasets.boardgameqa import BoardgameQADataset
from src.datasets.boardgameqa_builder import (
    boardgameqa_gold_predicates,
    parse_boardgameqa_proof,
    target_relevant_boardgameqa_steps,
)
from src.datasets.formatting import boardgameqa_query, format_boardgameqa_question
from src.datasets.gold_predicates import build_p_gold_from_raw


PROOF = (
    'We know the otter is blue, and according to Rule9 "if the otter is blue, then the otter sings", '
    'so we can conclude "the otter sings". '
    'We know the fox is red, and according to Rule1 "if the fox is red, then the fox moves", '
    'and for the conflicting and higher priority rule Rule8 we cannot prove the antecedent '
    '"the fox sleeps", so we can conclude "the fox moves". '
    'We know the fox moves, and according to Rule2 "if the fox moves, then the owl waits", '
    'so we can conclude "the owl waits". '
    'We know the owl waits, and according to Rule3 "if the owl waits, then the bear wins", '
    'so we can conclude "the bear wins". '
    'We know the bear wins, and according to Rule4 "if the bear wins, then the game ends", '
    'so we can conclude "the game ends". '
    'So the statement "the game ends" is proved and the answer is "yes".'
)


def test_boardgameqa_query_and_prompt_hide_gold_annotations() -> None:
    example = (
        "Facts and rules. Based on the game state and the rules and preferences, "
        "does the game end?"
    )
    query = boardgameqa_query(example)
    prompt = format_boardgameqa_question("The fox is red.", "Rule1: ...", "Rule2 is preferred over Rule1.", query)

    assert query == "does the game end?"
    assert "Facts:" in prompt
    assert "Rules:" in prompt
    assert "Rule preferences:" in prompt
    assert "Question:" in prompt
    assert "proved" not in prompt.lower()
    assert "gold" not in prompt.lower()


def test_boardgameqa_backtrace_excludes_unrelated_official_branch() -> None:
    steps, summary = parse_boardgameqa_proof(PROOF)
    relevant = target_relevant_boardgameqa_steps(steps)

    assert len(steps) == 5
    assert [step["source_index"] for step in relevant] == [2, 3, 4, 5]
    assert all("otter" not in step["text"] for step in relevant)
    assert summary == {
        "statement": "the game ends",
        "label": "proved",
        "answer": "yes",
        "text": 'So the statement "the game ends" is proved and the answer is "yes".',
    }

    raw = boardgameqa_gold_predicates(relevant, summary)
    canonical = build_p_gold_from_raw("boardgameqa_depth4_hard", raw, "yes")
    assert sum(item["metadata"]["is_final_answer"] for item in canonical) == 1
    assert any("Rule8" in item["content"] for item in raw)
    assert all("otter" not in item["content"] for item in raw)
    assert all("llm" not in item["metadata"]["derived_from"] for item in raw)


def test_boardgameqa_loader(tmp_path: Path) -> None:
    path = tmp_path / "boardgameqa.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "boardgameqa_depth4_example",
                "dataset": "boardgameqa_depth4_hard",
                "question": "Question",
                "gold_answer": "yes",
                "gold_reasoning": [],
                "gold_predicates": [],
                "metadata": {"depth": 4},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    rows = BoardgameQADataset(path).load()
    assert len(rows) == 1
    assert rows[0].dataset == "boardgameqa_depth4_hard"
    assert rows[0].metadata["depth"] == 4


def test_built_boardgameqa_hard100_invariants() -> None:
    path = Path("data/raw/boardgameqa_depth4_hard.jsonl")
    if not path.exists():
        pytest.skip("BoardgameQA hard-100 has not been built")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    assert len(rows) == 100
    assert len({row["id"] for row in rows}) == 100
    assert Counter(row["metadata"]["label"] for row in rows) == {"proved": 50, "disproved": 50}
    assert [row["metadata"]["label"] for row in rows[:10]] == ["proved", "disproved"] * 5
    assert all(row["metadata"]["depth"] == 4 for row in rows)
    assert all(row["metadata"]["target_type2_conflict_count"] >= 1 for row in rows)
    assert all(row["metadata"]["target_chain_step_count"] >= 4 for row in rows)
    assert all(row["metadata"]["canonical_p_gold_count"] >= 8 for row in rows)
    assert all("So the statement" not in row["question"] for row in rows)
