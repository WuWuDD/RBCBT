from typing import Any


def is_statistics_eligible(row: dict[str, Any]) -> bool:
    """Return whether a completed row may enter downstream evaluation."""
    execution = row.get("execution")
    if not isinstance(execution, dict) or execution.get("success") is not True:
        return False
    explicit = row.get("statistics_eligible")
    if explicit is not None:
        return bool(explicit)
    return True


def eligible_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if is_statistics_eligible(row)]
