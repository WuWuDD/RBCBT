from pathlib import Path
from typing import Iterator

from .base import BaseDataset, DatasetInstance, load_jsonl


class PrOntoQADataset(BaseDataset):
    """Placeholder loader for normalized PrOntoQA JSONL.

    TODO: Map PrOntoQA chains and labels into question, gold_answer, and
    gold_predicates. Missing data files intentionally produce an empty dataset.
    """

    def __init__(self, path: str | Path = "data/raw/prontoqa.jsonl") -> None:
        self.path = Path(path)

    def __iter__(self) -> Iterator[DatasetInstance]:
        if not self.path.exists():
            return
        yield from load_jsonl(self.path)

