from pathlib import Path
from typing import Iterator

from .base import BaseDataset, DatasetInstance, load_jsonl


class MuSiQueDataset(BaseDataset):
    """Loader for normalized answerable MuSiQue 4-hop JSONL."""

    def __init__(self, path: str | Path = "data/raw/musique_4hop.jsonl") -> None:
        self.path = Path(path)

    def __iter__(self) -> Iterator[DatasetInstance]:
        if not self.path.exists():
            return
        yield from load_jsonl(self.path)
