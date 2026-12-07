from pathlib import Path
from typing import Iterator

from .base import BaseDataset, DatasetInstance, load_jsonl


class FinQADataset(BaseDataset):
    """Loader for the normalized official FinQA hard subset."""

    def __init__(self, path: str | Path = "data/raw/finqa_hard.jsonl") -> None:
        self.path = Path(path)

    def __iter__(self) -> Iterator[DatasetInstance]:
        if not self.path.exists():
            return
        yield from load_jsonl(self.path)
