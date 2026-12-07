from pathlib import Path
from typing import Iterator

from .base import BaseDataset, DatasetInstance, load_jsonl


class CLUTRRDataset(BaseDataset):
    """Loader for the normalized official CLUTRR 8-10-hop hard subset."""

    def __init__(self, path: str | Path = "data/raw/clutrr_8to10_hard.jsonl") -> None:
        self.path = Path(path)

    def __iter__(self) -> Iterator[DatasetInstance]:
        if not self.path.exists():
            return
        yield from load_jsonl(self.path)
