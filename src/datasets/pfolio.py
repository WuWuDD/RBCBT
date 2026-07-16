from pathlib import Path
from typing import Iterator

from .base import BaseDataset, DatasetInstance, load_jsonl


class PFolioDataset(BaseDataset):
    """Loader for normalized P-FOLIO JSONL built from the official ACL CSV."""

    def __init__(self, path: str | Path = "data/raw/pfolio.jsonl") -> None:
        self.path = Path(path)

    def __iter__(self) -> Iterator[DatasetInstance]:
        if not self.path.exists():
            return
        yield from load_jsonl(self.path)
