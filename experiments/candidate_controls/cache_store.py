"""Atomic response/usage entries shared by independent run directories."""

from __future__ import annotations

import fcntl
import json
import logging
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from src.utils.hashing import stable_hash


LOGGER = logging.getLogger(__name__)
TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens")


def shared_key(legacy_key: str, base_url: str, reasoning_effort: str | None = None) -> str:
    return stable_hash({"cache_schema": 2, "legacy_key": legacy_key,
                        "base_url": base_url.rstrip("/"), "reasoning_effort": reasoning_effort or None})


class CacheStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, key: str) -> Path:
        return self.root / f"{key}.json"

    @contextmanager
    def locked(self, key: str) -> Iterator[None]:
        directory = self.root / ".locks"
        directory.mkdir(exist_ok=True)
        with (directory / f"{key}.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def read(self, key: str) -> dict[str, Any] | None:
        path = self.path(key)
        if not path.exists():
            return None
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            response = entry.get("response")
            if (entry.get("schema") != 2 or entry.get("cache_key") != key
                    or not isinstance(response, str) or not response.strip()
                    or entry.get("response_hash") != stable_hash(response)):
                raise ValueError("Invalid cache entry or response checksum")
            if not isinstance(entry.get("usage"), dict):
                raise ValueError("Cache usage must be an object")
            return entry
        except (ValueError, AttributeError, TypeError):
            # Preserve corrupt data for inspection; never treat it as a completion.
            quarantine = self.root / "corrupt"
            quarantine.mkdir(exist_ok=True)
            target = quarantine / f"{key}.{stable_hash(path.read_bytes().hex())}.json"
            path.replace(target)
            LOGGER.warning("Quarantined invalid shared cache entry: %s", target)
            return None

    def write(self, entry: dict[str, Any], path: Path | None = None) -> None:
        target = path or self.path(entry["cache_key"])
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                json.dump(entry, handle, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        try:
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


def make_entry(key: str, legacy_key: str, response: str, model: str, base_url: str,
               reasoning_effort: str | None, usage: dict[str, Any] | None,
               provenance: str | None = None) -> dict[str, Any]:
    return {"schema": 2, "cache_key": key, "legacy_key": legacy_key,
            "response": response, "response_hash": stable_hash(response),
            "model": model, "base_url": base_url.rstrip("/"), "reasoning_effort": reasoning_effort,
            "usage": {field: (usage or {}).get(field) for field in TOKEN_FIELDS},
            "provenance": provenance}


def merge_run_caches(runs_root: Path, cache_root: Path) -> dict[str, Any]:
    """Import legacy .txt responses without changing any original run files."""
    store = CacheStore(cache_root)
    report: dict[str, Any] = {"source_runs": [], "legacy_files": 0, "imported": 0,
                              "duplicates": 0, "conflicts": 0, "skipped_empty": 0,
                              "skipped_unverified_provider": 0, "skipped_changing": 0,
                              "known_usage_imported": 0, "unknown_usage_imported": 0,
                              "malformed_usage_lines": 0,
                              "policy": "Keep existing shared entries; on first import, newest legacy file wins. Preserve different responses as conflict entries; never use quality scores."}
    pending = []
    for folder in sorted(runs_root.iterdir()) if runs_root.exists() else []:
        cache_files = list((folder / "cache").glob("*.txt"))
        if not cache_files:
            continue
        manifest_path = folder / "manifest.json"
        if not manifest_path.exists():
            report["skipped_unverified_provider"] += len(cache_files)
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        llm = manifest.get("llm") or {}
        if not llm.get("model") or not llm.get("base_url"):
            report["skipped_unverified_provider"] += len(cache_files)
            continue
        report["source_runs"].append(str(folder))
        usage = {}
        events = folder / "usage_events.jsonl"
        if events.exists():
            with events.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    try:
                        event = json.loads(line)
                        if not isinstance(event, dict):
                            raise ValueError("Usage event must be an object")
                    except ValueError:
                        report["malformed_usage_lines"] += 1
                        continue
                    if event.get("kind") == "api_response" and event.get("has_text") is True:
                        usage[event.get("cache_key")] = event
        for path in cache_files:
            report["legacy_files"] += 1
            pending.append((path.stat().st_mtime_ns, str(path), path, llm, usage.get(path.stem)))
    for _, _, path, llm, event in sorted(pending, key=lambda item: (-item[0], item[1])):
        before = path.stat()
        response = path.read_text(encoding="utf-8")
        after = path.stat()
        if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
            report["skipped_changing"] += 1
            continue
        if not response.strip():
            report["skipped_empty"] += 1
            continue
        if event and (event.get("model") != llm["model"]
                      or str(event.get("base_url", "")).rstrip("/") != llm["base_url"].rstrip("/")):
            report["skipped_unverified_provider"] += 1
            continue
        key = shared_key(path.stem, llm["base_url"], llm.get("reasoning_effort"))
        entry = make_entry(key, path.stem, response, llm["model"], llm["base_url"],
                           llm.get("reasoning_effort"), event, str(path))
        with store.locked(key):
            existing = store.read(key)
            if existing and existing["response"] != response:
                conflict = store.root / "conflicts" / f"{key}.{entry['response_hash']}.json"
                if not conflict.exists():
                    store.write(entry, conflict)
                report["conflicts"] += 1
            elif existing:
                report["duplicates"] += 1
            else:
                store.write(entry)
                report["imported"] += 1
                known = isinstance(entry["usage"].get("total_tokens"), int)
                report["known_usage_imported" if known else "unknown_usage_imported"] += 1
    report["cache_root"] = str(cache_root)
    store.write(report, cache_root / "migration_report.json")
    return report
