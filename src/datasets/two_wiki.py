from pathlib import Path
from typing import Iterator

from .base import BaseDataset, DatasetInstance, load_jsonl


class TwoWikiDataset(BaseDataset):
    """Loader for the normalized 2Wiki evidence-heavy subset."""

    def __init__(self, path: str | Path = "data/raw/2wiki_evidence_hard.jsonl") -> None:
        self.path = Path(path)

    def __iter__(self) -> Iterator[DatasetInstance]:
        if not self.path.exists():
            return
        yield from load_jsonl(self.path)
