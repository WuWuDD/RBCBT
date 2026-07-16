from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class Predicate:
    id: str
    type: str
    content: str
    source: str
    line_no: int | None = None
    variables: list[str] | None = None
    depends_on: list[str] | None = None
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

