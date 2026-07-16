from pathlib import Path
from typing import Iterator

from .base import BaseDataset, DatasetInstance, load_jsonl


class EntailmentBankDataset(BaseDataset):
    """Placeholder loader.

    TODO: Add conversion from official EntailmentBank fields into the unified JSONL
    schema used by this project. Expected input for now is already-normalized JSONL.
    """

    def __init__(self, path: str | Path = "data/raw/entailmentbank.jsonl") -> None:
        self.path = Path(path)

    def __iter__(self) -> Iterator[DatasetInstance]:
        if not self.path.exists():
            return
        yield from load_jsonl(self.path)

