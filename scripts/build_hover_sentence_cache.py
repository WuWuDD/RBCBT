import argparse
import json
import os
import sqlite3
import sys
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resolve HoVer sentence indices using exact HotpotQA arrays and CoreNLP."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/hover_source"))
    parser.add_argument("--candidate-limit", type=int, default=1000)
    parser.add_argument("--corenlp-url", default="http://localhost:9001")
    args = parser.parse_args()

    candidates = _ranked_unique_candidates(args.raw_dir)
    candidates = candidates[: args.candidate_limit]
    wanted_titles = {
        str(fact[0])
        for row in candidates
        for fact in row.get("supporting_facts") or []
    }
    cache_path = args.raw_dir / "hover_sentence_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    exact = _hotpot_sentence_arrays(
        args.raw_dir.parent / "r4c_source",
        {str(row.get("hpqa_id")) for row in candidates},
        wanted_titles,
    )
    for title, sentences in exact.items():
        cache[title] = {"sentences": sentences, "resolver": "official_hotpotqa_sentence_array"}

    connection = sqlite3.connect(args.raw_dir / "wiki_wo_links.db")
    unresolved = []
    try:
        for position, title in enumerate(sorted(wanted_titles), start=1):
            if _cache_contains(cache, title):
                continue
            row = _hover_document(connection, title)
            if row is None:
                unresolved.append(title)
                continue
            _, paragraph = row
            sentences = _corenlp_sentences(args.corenlp_url, paragraph)
            cache[title] = {
                "sentences": sentences,
                "resolver": "stanford_corenlp_3.9.2_tokenize_ssplit",
            }
            if position % 50 == 0:
                _write_json(cache_path, cache)
    finally:
        connection.close()
    _write_json(cache_path, cache)
    print(
        json.dumps(
            {
                "candidate_count": len(candidates),
                "wanted_title_count": len(wanted_titles),
                "cached_title_count": len(cache),
                "unresolved_titles": unresolved,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def _ranked_unique_candidates(raw_dir: Path) -> list[dict[str, Any]]:
    rows = []
    source_order = 0
    for path in [
        raw_dir / "hover_train_release_v1.1.json",
        raw_dir / "hover_dev_release_v1.1.json",
    ]:
        for row in json.loads(path.read_text(encoding="utf-8")):
            source_order += 1
            if int(row.get("num_hops") or 0) != 4:
                continue
            facts = {tuple(value) for value in row.get("supporting_facts") or []}
            rows.append((-len(facts), source_order, row))
    rows.sort(key=lambda item: item[:2])
    selected = []
    seen = set()
    for _, _, row in rows:
        hpqa_id = str(row.get("hpqa_id") or "")
        if not hpqa_id or hpqa_id in seen:
            continue
        seen.add(hpqa_id)
        selected.append(row)
    return selected


def _hotpot_sentence_arrays(
    raw_dir: Path,
    wanted_ids: set[str],
    wanted_titles: set[str],
) -> dict[str, list[str]]:
    try:
        import pyarrow.parquet as parquet
    except ImportError:
        return {}
    normalized_titles = {
        unicodedata.normalize("NFC", title): title for title in wanted_titles
    }
    found = {}
    for path in sorted(raw_dir.glob("hotpot_distractor_*.parquet")):
        for batch in parquet.ParquetFile(path).iter_batches(columns=["id", "context"]):
            for row in batch.to_pylist():
                if str(row.get("id")) not in wanted_ids:
                    continue
                context = dict(row.get("context") or {})
                for title, sentences in zip(
                    context.get("title") or [],
                    context.get("sentences") or [],
                ):
                    target = normalized_titles.get(unicodedata.normalize("NFC", str(title)))
                    if target is not None:
                        found[target] = [str(sentence).strip() for sentence in sentences]
    return found


def _hover_document(
    connection: sqlite3.Connection,
    title: str,
) -> tuple[str, str] | None:
    for candidate in dict.fromkeys(
        [title, unicodedata.normalize("NFC", title), unicodedata.normalize("NFD", title)]
    ):
        row = connection.execute(
            "SELECT id, text FROM documents WHERE id = ?", (candidate,)
        ).fetchone()
        if row:
            return str(row[0]), str(row[1])
    return None


def _corenlp_sentences(url: str, text: str) -> list[str]:
    properties = json.dumps({"annotators": "tokenize,ssplit", "outputFormat": "json"})
    request_url = url.rstrip("/") + "/?" + urllib.parse.urlencode({"properties": properties})
    request = urllib.request.Request(
        request_url,
        data=text.encode("utf-8"),
        headers={"Content-Type": "text/plain; charset=utf-8"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        result = json.loads(response.read())
    return [
        text[
            sentence["tokens"][0]["characterOffsetBegin"] :
            sentence["tokens"][-1]["characterOffsetEnd"]
        ].strip()
        for sentence in result.get("sentences") or []
        if sentence.get("tokens")
    ]


def _cache_contains(cache: dict[str, Any], title: str) -> bool:
    normalized = unicodedata.normalize("NFC", title)
    return any(unicodedata.normalize("NFC", key) == normalized for key in cache)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


if __name__ == "__main__":
    main()
