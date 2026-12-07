from pathlib import Path
from typing import Iterator

from .base import BaseDataset, DatasetInstance, load_jsonl


class BoardgameQADataset(BaseDataset):
    """Loader for the normalized BoardgameQA depth-4 hard subset."""

    def __init__(self, path: str | Path = "data/raw/boardgameqa_depth4_hard.jsonl") -> None:
        self.path = Path(path)

    def __iter__(self) -> Iterator[DatasetInstance]:
        if not self.path.exists():
            return
        yield from load_jsonl(self.path)
