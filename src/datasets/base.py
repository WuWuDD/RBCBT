from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from src.utils.io import read_jsonl, write_jsonl


@dataclass
class DatasetInstance:
    id: str
    dataset: str
    question: str
    choices: list[str] | None = None
    gold_answer: str | None = None
    gold_reasoning: list[str] = field(default_factory=list)
    gold_predicates: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "DatasetInstance":
        return cls(
            id=str(row["id"]),
            dataset=str(row.get("dataset", "")),
            question=str(row["question"]),
            choices=row.get("choices"),
            gold_answer=None if row.get("gold_answer") is None else str(row.get("gold_answer")),
            gold_reasoning=list(row.get("gold_reasoning") or []),
            gold_predicates=list(row.get("gold_predicates") or []),
            metadata=dict(row.get("metadata") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "dataset": self.dataset,
            "question": self.question,
            "choices": self.choices,
            "gold_answer": self.gold_answer,
            "gold_reasoning": self.gold_reasoning,
            "gold_predicates": self.gold_predicates,
            "metadata": self.metadata,
        }


class BaseDataset:
    def __iter__(self) -> Iterator[DatasetInstance]:
        raise NotImplementedError

    def load(self, limit: int | None = None) -> list[DatasetInstance]:
        rows = list(self)
        return rows[:limit] if limit else rows


def load_jsonl(path: str | Path) -> list[DatasetInstance]:
    return [DatasetInstance.from_dict(row) for row in read_jsonl(path)]


def dump_jsonl(path: str | Path, instances: list[DatasetInstance]) -> None:
    write_jsonl(path, [instance.to_dict() for instance in instances])

