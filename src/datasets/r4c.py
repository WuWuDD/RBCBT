from pathlib import Path
from typing import Iterator

from .base import BaseDataset, DatasetInstance, load_jsonl


class R4CDataset(BaseDataset):
    """Loader for the normalized proof-heavy R4C subset."""

    def __init__(self, path: str | Path = "data/raw/r4c_hard.jsonl") -> None:
        self.path = Path(path)

    def __iter__(self) -> Iterator[DatasetInstance]:
        if not self.path.exists():
            return
        yield from load_jsonl(self.path)
