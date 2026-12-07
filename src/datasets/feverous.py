from pathlib import Path
from typing import Iterator

from .base import BaseDataset, DatasetInstance, load_jsonl


class FeverousDataset(BaseDataset):
    """Loader for the normalized FEVEROUS hybrid hard subset."""

    def __init__(self, path: str | Path = "data/raw/feverous_hybrid_hard.jsonl") -> None:
        self.path = Path(path)

    def __iter__(self) -> Iterator[DatasetInstance]:
        if not self.path.exists():
            return
        yield from load_jsonl(self.path)
