from pathlib import Path
from typing import Any

from src.utils.io import read_yaml


class PromptLibrary:
    def __init__(self, path: str | Path = "configs/prompts.yaml") -> None:
        self.templates = read_yaml(path)

    def format(self, name: str, **kwargs: Any) -> str:
        if name not in self.templates:
            raise KeyError(f"Unknown prompt template: {name}")
        normalized = {key: ("" if value is None else value) for key, value in kwargs.items()}
        return str(self.templates[name]).format(**normalized)

