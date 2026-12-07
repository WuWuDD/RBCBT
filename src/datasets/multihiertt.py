from pathlib import Path
from typing import Iterator

from .base import BaseDataset, DatasetInstance, load_jsonl


class MultiHierttDataset(BaseDataset):
    """Loader for normalized MultiHiertt JSONL built from official annotations."""

    def __init__(self, path: str | Path = "data/raw/multihiertt.jsonl") -> None:
        self.path = Path(path)

    def __iter__(self) -> Iterator[DatasetInstance]:
        if not self.path.exists():
            return
        yield from load_jsonl(self.path)
