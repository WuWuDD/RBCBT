import hashlib
import json
import random
import re
import sqlite3
import unicodedata
from pathlib import Path
from typing import Any

from src.datasets.formatting import (
    feverous_gold_predicates,
    format_feverous_question,
    format_hover_question,
    hover_gold_predicates,
)
from src.datasets.gold_predicates import build_p_gold_from_raw
from src.utils.io import write_jsonl


def build_hover_4hop_hard(
    raw_dir: Path,
    output: Path,
    limit: int = 500,
) -> int:
    """Build a proof-dense HoVer subset using only official 4-hop annotations."""
    annotation_sources = [
        ("train", raw_dir / "hover_train_release_v1.1.json"),
        ("dev", raw_dir / "hover_dev_release_v1.1.json"),
    ]
    retrieval_sources = [
        raw_dir / "train_tfidf_doc_retrieval_results.json",
        raw_dir / "dev_tfidf_doc_retrieval_results.json",
    ]
    database_path = raw_dir / "wiki_wo_links.db"
    sentence_cache_path = raw_dir / "hover_sentence_cache.json"
    for path in [
        *(path for _, path in annotation_sources),
        *retrieval_sources,
        database_path,
        sentence_cache_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Missing HoVer source file: {path}")

    retrieval_by_id: dict[str, list[str]] = {}
    for path in retrieval_sources:
        for row in json.loads(path.read_text(encoding="utf-8")):
            uid = str(row.get("id") or "")
            result_groups = row.get("doc_retrieval_results") or []
            titles = result_groups[0][0] if result_groups and result_groups[0] else []
            retrieval_by_id[uid] = [str(title) for title in titles]

    sentence_cache = json.loads(sentence_cache_path.read_text(encoding="utf-8"))
    candidates = []
    source_order = 0
    for split, path in annotation_sources:
        for raw in json.loads(path.read_text(encoding="utf-8")):
            source_order += 1
            if int(raw.get("num_hops") or 0) != 4:
                continue
            facts = _unique_hover_facts(raw.get("supporting_facts") or [])
            candidates.append(
                (
                    -len(facts),
                    source_order,
                    split,
                    raw,
                    facts,
                )
            )
    candidates.sort(key=lambda item: item[:2])
    unique_candidate_pool_size = len(
        {
            str(item[3].get("hpqa_id") or "")
            for item in candidates
            if item[3].get("hpqa_id")
        }
    )

    connection = sqlite3.connect(database_path)
    selected: list[dict[str, Any]] = []
    seen_hpqa_ids: set[str] = set()
    excluded = {"duplicate_source_question": 0, "unresolved_evidence": 0, "insufficient_context": 0}
    try:
        for _, _, split, raw, facts in candidates:
            hpqa_id = str(raw.get("hpqa_id") or "")
            if not hpqa_id or hpqa_id in seen_hpqa_ids:
                excluded["duplicate_source_question"] += 1
                continue
            try:
                resolved_facts = _resolve_hover_facts(facts, sentence_cache)
                support_titles = list(dict.fromkeys(fact["title"] for fact in resolved_facts))
                documents = _hover_documents(
                    connection,
                    support_titles,
                    retrieval_by_id.get(str(raw.get("uid") or ""), []),
                )
            except (KeyError, ValueError):
                excluded["unresolved_evidence"] += 1
                continue
            if len(documents) < len(support_titles):
                excluded["insufficient_context"] += 1
                continue

            claim = str(raw.get("claim") or "").strip()
            answer = _hover_answer(raw.get("label"))
            source_predicates, reasoning = hover_gold_predicates(resolved_facts, claim, answer)
            canonical = build_p_gold_from_raw("hover_4hop_hard", source_predicates, answer)
            if len(canonical) < 2 or sum(
                predicate["metadata"]["is_final_answer"] for predicate in canonical
            ) != 1:
                raise ValueError(f"Invalid canonical HoVer P_gold: {raw.get('uid')}")

            rng = random.Random(int(hashlib.sha256(str(raw["uid"]).encode()).hexdigest()[:16], 16))
            rng.shuffle(documents)
            rank = len(selected) + 1
            selected.append(
                {
                    "id": f"hover_{raw['uid']}",
                    "dataset": "hover_4hop_hard",
                    "question": format_hover_question(documents, claim),
                    "choices": ["Supported", "Not Supported"],
                    "gold_answer": answer,
                    "gold_reasoning": reasoning,
                    "gold_predicates": source_predicates,
                    "metadata": {
                        "source_dataset": "hover",
                        "source_split": split,
                        "source_file": f"hover_{split}_release_v1.1.json",
                        "source_id": raw["uid"],
                        "source_hotpotqa_id": hpqa_id,
                        "num_hops": 4,
                        "supporting_fact_count": len(resolved_facts),
                        "supporting_document_count": len(support_titles),
                        "context_document_count": len(documents),
                        "p_gold_source": "official_hover_supporting_facts_and_label",
                        "canonical_p_gold_count": len(canonical),
                        "predicate_eval_eligible": True,
                        "hard_selection": {
                            "required_num_hops": 4,
                            "deduplicated_by": "source_hotpotqa_id",
                            "ranked_by": "official_supporting_fact_count_then_source_order",
                            "rank": rank,
                            "candidate_pool_size": unique_candidate_pool_size,
                            "raw_four_hop_annotation_count": len(candidates),
                            "excluded_before_or_during_selection": dict(excluded),
                        },
                    },
                }
            )
            seen_hpqa_ids.add(hpqa_id)
            if len(selected) == limit:
                break
    finally:
        connection.close()

    if len(selected) != limit:
        raise ValueError(f"Only {len(selected)} valid HoVer 4-hop candidates; requested {limit}")
    for row in selected:
        row["metadata"]["hard_selection"]["excluded_before_or_during_selection"] = dict(excluded)
    write_jsonl(output, selected)
    return len(selected)


def build_feverous_hybrid_hard(
    raw_dir: Path,
    output: Path,
    limit: int = 500,
    minimum_evidence_units: int = 6,
) -> int:
    """Build a hard FEVEROUS subset requiring both sentence and table evidence."""
    annotations_path = raw_dir / "dev.jsonl"
    database_path = raw_dir / "feverous_wikiv1.db"
    for source_path in (annotations_path, database_path):
        if not source_path.exists():
            raise FileNotFoundError(f"Missing FEVEROUS source file: {source_path}")

    candidates = []
    with annotations_path.open(encoding="utf-8") as handle:
        for source_order, line in enumerate(handle):
            raw = json.loads(line)
            if raw.get("label") not in {"SUPPORTS", "REFUTES"}:
                continue
            evidence = _select_feverous_evidence_set(
                raw.get("evidence"),
                minimum_evidence_units,
            )
            if evidence is None:
                continue
            challenge_priority = {
                "Combining Tables and Text": 0,
                "Multi-hop Reasoning": 1,
                "Numerical Reasoning": 2,
            }.get(str(raw.get("challenge") or ""), 3)
            candidates.append((source_order, challenge_priority, raw, evidence))

    database = _FeverousDatabase(database_path)
    ranked_rows: list[tuple[tuple[int, ...], dict[str, Any]]] = []
    excluded_unresolvable = 0
    try:
        for source_order, challenge_priority, raw, evidence in candidates:
            try:
                evidence_units = _resolve_feverous_evidence(database, evidence)
                context_blocks = _feverous_context_blocks(database, evidence_units)
            except (KeyError, TypeError, ValueError):
                excluded_unresolvable += 1
                continue
            claim = str(raw.get("claim") or "").strip()
            answer = "Supports" if raw["label"] == "SUPPORTS" else "Refutes"
            source_predicates, reasoning = feverous_gold_predicates(
                evidence_units,
                claim,
                answer,
            )
            canonical = build_p_gold_from_raw(
                "feverous_hybrid_hard",
                source_predicates,
                answer,
            )
            if len(canonical) < 2 or sum(
                predicate["metadata"]["is_final_answer"] for predicate in canonical
            ) != 1:
                raise ValueError(f"Invalid canonical FEVEROUS P_gold: {raw.get('id')}")
            page_count = len({unit["title"] for unit in evidence_units})
            row = {
                "id": f"feverous_{raw['id']}",
                "dataset": "feverous_hybrid_hard",
                "question": format_feverous_question(context_blocks, claim),
                "choices": ["Supports", "Refutes"],
                "gold_answer": answer,
                "gold_reasoning": reasoning,
                "gold_predicates": source_predicates,
                "metadata": {
                    "source_dataset": "feverous",
                    "source_split": "dev",
                    "source_file": "dev.jsonl",
                    "source_id": raw["id"],
                    "official_evidence_set_index": list(raw.get("evidence") or []).index(evidence),
                    "challenge": raw.get("challenge"),
                    "evidence_unit_count": len(evidence_units),
                    "evidence_sentence_count": sum(
                        unit["evidence_type"] == "sentence" for unit in evidence_units
                    ),
                    "evidence_cell_count": sum(
                        unit["evidence_type"] in {"cell", "header_cell"}
                        for unit in evidence_units
                    ),
                    "evidence_page_count": page_count,
                    "p_gold_source": "one_official_feverous_hybrid_evidence_set_and_label",
                    "canonical_p_gold_count": len(canonical),
                    "predicate_eval_eligible": True,
                },
            }
            rank_key = (
                -len(canonical),
                -len(evidence_units),
                -page_count,
                challenge_priority,
                source_order,
            )
            ranked_rows.append((rank_key, row))
    finally:
        database.close()

    ranked_rows.sort(key=lambda item: item[0])
    if len(ranked_rows) < limit:
        raise ValueError(
            f"Only {len(ranked_rows)} valid FEVEROUS hybrid candidates; requested {limit}"
        )
    selected = []
    for rank, (_, row) in enumerate(ranked_rows[:limit], start=1):
        row["metadata"]["hard_selection"] = {
            "required_evidence_types": ["sentence", "cell"],
            "minimum_evidence_units": minimum_evidence_units,
            "excluded_labels": ["NOT ENOUGH INFO"],
            "ranked_by": (
                "canonical_p_gold_then_official_evidence_count_then_page_count_"
                "then_hybrid_challenge_priority_then_source_order"
            ),
            "rank": rank,
            "candidate_pool_size": len(candidates),
            "valid_candidate_pool_size": len(ranked_rows),
            "excluded_unresolvable_candidate_count": excluded_unresolvable,
        }
        selected.append(row)
    write_jsonl(output, selected)
    return len(selected)

def _unique_hover_facts(raw_facts: list[Any]) -> list[tuple[str, int]]:
    facts: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for raw in raw_facts:
        if not isinstance(raw, list) or len(raw) != 2:
            raise ValueError(f"Invalid HoVer supporting fact: {raw}")
        fact = (str(raw[0]), int(raw[1]))
        if fact not in seen:
            facts.append(fact)
            seen.add(fact)
    return facts


def _resolve_hover_facts(
    facts: list[tuple[str, int]],
    cache: dict[str, Any],
) -> list[dict[str, Any]]:
    resolved = []
    for title, sentence_id in facts:
        entry = _normalized_mapping_get(cache, title)
        if isinstance(entry, dict):
            sentences = list(entry.get("sentences") or [])
            resolver = entry.get("resolver") or "stanford_corenlp_3.9.2"
        else:
            sentences = list(entry or [])
            resolver = "stanford_corenlp_3.9.2"
        if not 0 <= sentence_id < len(sentences):
            raise ValueError(f"Unresolved HoVer supporting fact {title}:{sentence_id}")
        text = str(sentences[sentence_id]).strip()
        if not text:
            raise ValueError(f"Empty HoVer supporting sentence {title}:{sentence_id}")
        resolved.append(
            {
                "title": title,
                "sentence_id": sentence_id,
                "text": text,
                "resolver": resolver,
            }
        )
    return resolved


def _hover_documents(
    connection: sqlite3.Connection,
    support_titles: list[str],
    retrieved_titles: list[str],
    target_count: int = 10,
) -> list[tuple[str, str]]:
    titles = list(support_titles)
    for title in retrieved_titles:
        if not _normalized_contains(titles, title):
            titles.append(title)
        if len(titles) >= target_count:
            break
    documents = []
    for title in titles:
        row = _hover_document(connection, title)
        if row is not None:
            documents.append(row)
    resolved_supports = {
        unicodedata.normalize("NFC", title) for title, _ in documents
    }
    if any(unicodedata.normalize("NFC", title) not in resolved_supports for title in support_titles):
        raise ValueError("A HoVer support document is absent from the official database")
    return documents


def _hover_document(connection: sqlite3.Connection, title: str) -> tuple[str, str] | None:
    for candidate in dict.fromkeys(
        [title, unicodedata.normalize("NFC", title), unicodedata.normalize("NFD", title)]
    ):
        row = connection.execute(
            "SELECT id, text FROM documents WHERE id = ?", (candidate,)
        ).fetchone()
        if row:
            return str(row[0]), str(row[1])
    return None


def _hover_answer(label: Any) -> str:
    normalized = str(label or "").strip().upper()
    if normalized == "SUPPORTED":
        return "Supported"
    if normalized == "NOT_SUPPORTED":
        return "Not Supported"
    raise ValueError(f"Unsupported HoVer label: {label}")


def _normalized_mapping_get(mapping: dict[str, Any], key: str) -> Any:
    for candidate in dict.fromkeys(
        [key, unicodedata.normalize("NFC", key), unicodedata.normalize("NFD", key)]
    ):
        if candidate in mapping:
            return mapping[candidate]
    raise KeyError(key)


def _normalized_contains(values: list[str], candidate: str) -> bool:
    normalized = unicodedata.normalize("NFC", candidate)
    return any(unicodedata.normalize("NFC", value) == normalized for value in values)


def _select_feverous_evidence_set(
    raw_evidence: Any,
    minimum_evidence_units: int,
) -> dict[str, Any] | None:
    choices = []
    for evidence in raw_evidence or []:
        if not isinstance(evidence, dict):
            continue
        ids = list(dict.fromkeys(str(value) for value in evidence.get("content") or []))
        kinds = {_split_feverous_id(value)[1].split("_", 1)[0] for value in ids}
        has_sentence = "sentence" in kinds
        has_cell = bool({"cell", "header"} & kinds)
        if has_sentence and has_cell and len(ids) >= minimum_evidence_units:
            choices.append((len(ids), evidence))
    return max(choices, key=lambda item: item[0])[1] if choices else None


class _FeverousDatabase:
    def __init__(self, path: Path) -> None:
        self.connection = sqlite3.connect(path)
        self.cache: dict[str, dict[str, Any]] = {}

    def page(self, title: str) -> dict[str, Any]:
        if title not in self.cache:
            row = self.connection.execute("SELECT data FROM wiki WHERE id = ?", (title,)).fetchone()
            if row is None:
                raise KeyError(title)
            self.cache[title] = json.loads(row[0])
        return self.cache[title]

    def close(self) -> None:
        self.connection.close()


_FEVEROUS_ID = re.compile(
    r"^(?P<title>.+?)_(?P<local>(?:sentence|section|table_caption)_\d+|"
    r"(?:header_)?cell_\d+_\d+_\d+|item_\d+_\d+|title)$"
)


def _split_feverous_id(evidence_id: str) -> tuple[str, str]:
    match = _FEVEROUS_ID.fullmatch(str(evidence_id))
    if match is None:
        raise ValueError(f"Unsupported FEVEROUS evidence id: {evidence_id}")
    return match.group("title"), match.group("local")


def _resolve_feverous_evidence(
    database: _FeverousDatabase,
    evidence: dict[str, Any],
) -> list[dict[str, Any]]:
    contexts = dict(evidence.get("context") or {})
    units = []
    for evidence_id in dict.fromkeys(str(value) for value in evidence.get("content") or []):
        title, local_id = _split_feverous_id(evidence_id)
        page = database.page(title)
        value = _feverous_element_value(page, title, local_id)
        context_ids = [str(value) for value in contexts.get(evidence_id) or []]
        context_values = []
        for context_id in context_ids:
            context_title, context_local = _split_feverous_id(context_id)
            context_values.append(
                _feverous_element_value(database.page(context_title), context_title, context_local)
            )
        evidence_type = (
            "header_cell"
            if local_id.startswith("header_cell_")
            else local_id.split("_", 1)[0]
        )
        if evidence_type in {"cell", "header_cell"}:
            prefix = "; ".join(dict.fromkeys([title, *context_values]))
            text = f"{prefix}; cell value: {value}."
        else:
            text = f"{title}: {value}"
        units.append(
            {
                "evidence_id": evidence_id,
                "title": title,
                "local_id": local_id,
                "evidence_type": evidence_type,
                "text": _clean_wiki_text(text),
                "context_ids": context_ids,
            }
        )
    return units


def _feverous_element_value(page: dict[str, Any], title: str, local_id: str) -> str:
    if local_id == "title":
        return title
    value = page.get(local_id)
    if isinstance(value, str):
        return _clean_wiki_text(value)
    if local_id.startswith(("cell_", "header_cell_")):
        table_id = _table_id_from_cell(local_id)
        table = page.get(table_id)
        if not isinstance(table, dict):
            raise KeyError(local_id)
        for row in table.get("table") or []:
            for cell in row:
                if str(cell.get("id")) == local_id:
                    return _clean_wiki_text(cell.get("value", ""))
    if local_id.startswith("table_caption_"):
        table = page.get("table_" + local_id.rsplit("_", 1)[-1])
        if isinstance(table, dict):
            return _clean_wiki_text(table.get("caption", ""))
    if local_id.startswith("item_"):
        list_id = "list_" + local_id.split("_", 2)[1]
        wiki_list = page.get(list_id)
        if isinstance(wiki_list, dict):
            for item in wiki_list.get("list") or []:
                if str(item.get("id")) == local_id:
                    return _clean_wiki_text(item.get("value", ""))
    if isinstance(value, dict) and "value" in value:
        return _clean_wiki_text(value["value"])
    raise KeyError(local_id)


def _feverous_context_blocks(
    database: _FeverousDatabase,
    evidence_units: list[dict[str, Any]],
) -> list[str]:
    by_page: dict[str, dict[str, set[str]]] = {}
    for unit in evidence_units:
        page = by_page.setdefault(
            unit["title"],
            {"sentences": set(), "tables": set(), "lists": set()},
        )
        local_id = unit["local_id"]
        if local_id.startswith("sentence_"):
            page["sentences"].add(local_id)
        elif local_id.startswith(("cell_", "header_cell_")):
            page["tables"].add(_table_id_from_cell(local_id))
        elif local_id.startswith("table_caption_"):
            page["tables"].add("table_" + local_id.rsplit("_", 1)[-1])
        elif local_id.startswith("item_"):
            page["lists"].add("list_" + local_id.split("_", 2)[1])

    blocks = []
    for title in sorted(by_page):
        page = database.page(title)
        wanted = by_page[title]
        sentence_ids = [
            local_id
            for local_id in page.get("order") or []
            if str(local_id).startswith("sentence_")
        ]
        included_sentence_ids: set[str] = set()
        for local_id in wanted["sentences"]:
            if local_id not in sentence_ids:
                raise KeyError(local_id)
            position = sentence_ids.index(local_id)
            included_sentence_ids.update(sentence_ids[max(0, position - 2) : position + 3])
        if included_sentence_ids:
            lines = [
                _clean_wiki_text(page[local_id])
                for local_id in sentence_ids
                if local_id in included_sentence_ids
            ]
            blocks.append(f"[Page | {title} | Text]\n" + " ".join(lines))
        for table_id in sorted(wanted["tables"], key=_numeric_suffix):
            table = page.get(table_id)
            if not isinstance(table, dict):
                raise KeyError(table_id)
            rows = []
            for row_index, row in enumerate(table.get("table") or []):
                values = [_clean_wiki_text(cell.get("value", "")) for cell in row]
                rows.append(f"[Row {row_index}] " + " | ".join(values))
            if rows:
                caption = _clean_wiki_text(table.get("caption", ""))
                prefix = f"[Page | {title} | Table {table_id.split('_')[-1]}]"
                if caption:
                    prefix += f"\nCaption: {caption}"
                blocks.append(prefix + "\n" + "\n".join(rows))
        for list_id in sorted(wanted["lists"], key=_numeric_suffix):
            wiki_list = page.get(list_id)
            if not isinstance(wiki_list, dict):
                raise KeyError(list_id)
            items = [
                _clean_wiki_text(item.get("value", ""))
                for item in wiki_list.get("list") or []
                if _clean_wiki_text(item.get("value", ""))
            ]
            if items:
                blocks.append(
                    f"[Page | {title} | List {list_id.split('_')[-1]}]\n"
                    + "\n".join(f"- {item}" for item in items)
                )
    if not blocks:
        raise ValueError("FEVEROUS evidence environment is empty")
    return blocks


def _table_id_from_cell(local_id: str) -> str:
    match = re.fullmatch(r"(?:header_)?cell_(\d+)_\d+_\d+", local_id)
    if match is None:
        raise ValueError(f"Invalid FEVEROUS cell id: {local_id}")
    return f"table_{match.group(1)}"


def _numeric_suffix(value: str) -> tuple[int, str]:
    match = re.search(r"(\d+)$", value)
    return (int(match.group(1)) if match else 10**9, value)


def _clean_wiki_text(value: Any) -> str:
    text = str(value or "")
    text = re.sub(r"\[\[[^|\]]+\|([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()
