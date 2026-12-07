from pathlib import Path
from typing import Iterator

from .base import BaseDataset, DatasetInstance, load_jsonl


class CLadderDataset(BaseDataset):
    """Loader for normalized CLadder q-hard Rung-3 JSONL."""

    def __init__(self, path: str | Path = "data/raw/cladder_rung3.jsonl") -> None:
        self.path = Path(path)

    def __iter__(self) -> Iterator[DatasetInstance]:
        if not self.path.exists():
            return
        yield from load_jsonl(self.path)
