from pathlib import Path
from typing import Iterator

from .base import BaseDataset, DatasetInstance, load_jsonl


class MathDataset(BaseDataset):
    """Loader for normalized MATH Level-3/4 JSONL."""

    def __init__(self, path: str | Path = "data/raw/math_level34.jsonl") -> None:
        self.path = Path(path)

    def __iter__(self) -> Iterator[DatasetInstance]:
        if not self.path.exists():
            return
        yield from load_jsonl(self.path)
