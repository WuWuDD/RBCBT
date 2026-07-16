from .predicate import Predicate


def normalize_predicate_text(text: str) -> str:
    normalized = "".join(str(text).lower().split())
    normalized = normalized.replace("answer_value(", "answer(")
    normalized = normalized.replace("'", "").replace('\"', "")
    return normalized


def exact_predicate_match(extracted: Predicate, gold: dict) -> bool:
    return normalize_predicate_text(extracted.content) == normalize_predicate_text(gold.get("content", ""))

