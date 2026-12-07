from pathlib import Path
from typing import Iterator

from .base import BaseDataset, DatasetInstance, load_jsonl


class HoVerDataset(BaseDataset):
    """Loader for the normalized HoVer 4-hop hard subset."""

    def __init__(self, path: str | Path = "data/raw/hover_4hop_hard.jsonl") -> None:
        self.path = Path(path)

    def __iter__(self) -> Iterator[DatasetInstance]:
        if not self.path.exists():
            return
        yield from load_jsonl(self.path)
