from pathlib import Path
from typing import Iterator

from .base import BaseDataset, DatasetInstance, load_jsonl


class ProofWriterDataset(BaseDataset):
    """Placeholder loader for normalized ProofWriter JSONL.

    TODO: Implement parsing from official ProofWriter examples and proof trees.
    Missing data files intentionally produce an empty dataset.
    """

    def __init__(self, path: str | Path = "data/raw/proofwriter.jsonl") -> None:
        self.path = Path(path)

    def __iter__(self) -> Iterator[DatasetInstance]:
        if not self.path.exists():
            return
        yield from load_jsonl(self.path)

