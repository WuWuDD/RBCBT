import json
import logging
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from src.utils.hashing import stable_hash


LOGGER = logging.getLogger(__name__)


class EmptyLLMResponseError(RuntimeError):
    """The provider completed a request without textual message content."""


class LLMClient:
    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        cache_dir: str | Path = "outputs/cache",
        mock: bool | None = None,
        default_max_tokens: int = 2048,
        empty_response_retries: int = 2,
        request_timeout_seconds: float = 60.0,
        transport_retries: int = 2,
        retry_backoff_seconds: float = 1.0,
        reasoning_effort: str | None = None,
        saturation_log_path: str | Path | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.model = model or os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
        self.default_max_tokens = max(1, int(default_max_tokens))
        self.empty_response_retries = max(0, int(empty_response_retries))
        self.request_timeout_seconds = max(1.0, float(request_timeout_seconds))
        self.transport_retries = max(0, int(transport_retries))
        self.retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        self.reasoning_effort = str(reasoning_effort).strip() if reasoning_effort else None
        self.saturation_log_path = Path(saturation_log_path) if saturation_log_path else None
        self.request_context: dict[str, str] = {}
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.mock = bool(mock) if mock is not None else not bool(self.api_key)
        if self.mock and not self.api_key:
            print("Warning: OPENAI_API_KEY is not set; using mock LLM mode.", file=sys.stderr)

    def set_request_context(self, **context: str | None) -> None:
        self.request_context = {key: str(value) for key, value in context.items() if value is not None}

    def _record_token_saturation(
        self,
        prompt: str,
        choice: dict[str, Any],
        usage: dict[str, Any],
        max_tokens: int,
        has_content: bool,
    ) -> None:
        if str(choice.get("finish_reason")) != "length" or self.saturation_log_path is None:
            return
        completion_details = usage.get("completion_tokens_details") or {}
        event = {
            **self.request_context,
            "request_type": self._request_type(prompt),
            "model": self.model,
            "finish_reason": "length",
            "max_tokens": max_tokens,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": completion_details.get("reasoning_tokens"),
            "has_visible_content": has_content,
        }
        self.saturation_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.saturation_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _request_type(self, prompt: str) -> str:
        lower = prompt.lower()
        if "task-grounded reasoning specification" in lower:
            return "code_reasoning_spec"
        if "generating an executable python proof program" in lower:
            return "code_generation"
        if "set-level evaluator for complete semantic predicate graphs" in lower:
            return "predicate_set_evaluator"
        if "refine two high-scoring complete semantic predicate sets" in lower:
            return "predicate_set_refinement"
        if "candidate semantic proof graph for set-level p_ess optimization" in lower:
            return "predicate_set_candidate"
        if "semantic proof graph p_ess" in lower:
            return "predicate_distillation"
        if (
            "build an evidence plan for r_star" in lower
            or "build a private evidence plan for r_star" in lower
        ):
            return "rstar_evidence_plan"
        if "write the final r_star explanation" in lower:
            return "rstar_final"
        if "strict evaluator of explanations" in lower:
            return "explanation_judge"
        if "match p_raw and p_ess predicates" in lower:
            return "predicate_match"
        if "evaluating whether each anonymous explanation explicitly covers" in lower:
            return "gold_coverage"
        if "assigning importance weights to official dataset gold predicates" in lower:
            return "gold_predicate_importance"
        if "ast back-translation" in lower:
            return "ast_backtranslation"
        if "back-translating the generated code" in lower:
            return "code_explanation"
        if "write a reasoning explanation" in lower:
            return "direct_explanation"
        return "other"

    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int | None = None) -> str:
        resolved_max_tokens = self.default_max_tokens if max_tokens is None else max(1, int(max_tokens))
        cache_path = self._cache_path(prompt, temperature, resolved_max_tokens)
        if cache_path.exists():
            cached = cache_path.read_text(encoding="utf-8")
            if cached.strip():
                return cached
            cache_path.unlink()

        for attempt in range(self.empty_response_retries + 1):
            try:
                text = (
                    self._mock_generate(prompt)
                    if self.mock
                    else self._api_generate(prompt, temperature, resolved_max_tokens)
                )
                if not text.strip():
                    raise EmptyLLMResponseError("LLM returned an empty response.")
            except EmptyLLMResponseError:
                if attempt >= self.empty_response_retries:
                    raise
                continue
            cache_path.write_text(text, encoding="utf-8")
            return text

        raise EmptyLLMResponseError("LLM returned an empty response.")

    def invalidate_cache(self, prompt: str, temperature: float = 0.0, max_tokens: int | None = None) -> None:
        """Remove one cached completion so a validated caller can retry it."""
        resolved_max_tokens = self.default_max_tokens if max_tokens is None else max(1, int(max_tokens))
        cache_path = self._cache_path(prompt, temperature, resolved_max_tokens)
        if cache_path.exists():
            cache_path.unlink()

    def _cache_path(self, prompt: str, temperature: float, max_tokens: int) -> Path:
        cache_key = stable_hash(
            {
                "prompt": prompt,
                "model": self.model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "mock": self.mock,
            }
        )
        return self.cache_dir / f"{cache_key}.txt"

    def _api_generate(self, prompt: str, temperature: float, max_tokens: int) -> str:
        url = f"{self.base_url}/chat/completions"
        payload = self._chat_payload(prompt, temperature, max_tokens)
        data: dict[str, Any] | None = None
        for attempt in range(self.transport_retries + 1):
            request = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.request_timeout_seconds) as response:
                    data = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if exc.code not in {408, 409, 429, 500, 502, 503, 504} or attempt >= self.transport_retries:
                    raise RuntimeError(
                        f"LLM API request failed: HTTP {exc.code} {exc.reason}: {body}"
                    ) from exc
                self._wait_before_retry(attempt, f"HTTP {exc.code}")
            except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
                if attempt >= self.transport_retries:
                    raise RuntimeError(f"LLM API request failed: {exc}") from exc
                self._wait_before_retry(attempt, type(exc).__name__)
        if data is None:
            raise RuntimeError("LLM API request failed without a response.")
        choice = data["choices"][0]
        content = (choice.get("message") or {}).get("content")
        usage = data.get("usage") or {}
        has_content = isinstance(content, str) and bool(content.strip())
        self._record_token_saturation(prompt, choice, usage, max_tokens, has_content)
        if not has_content:
            raise EmptyLLMResponseError("LLM API returned no textual message content.")
        return content.strip()

    def _wait_before_retry(self, attempt: int, reason: str) -> None:
        delay = self.retry_backoff_seconds * (2**attempt)
        LOGGER.warning(
            "Transient LLM API failure (%s); retrying in %.1fs (%d/%d).",
            reason,
            delay,
            attempt + 1,
            self.transport_retries,
        )
        if delay > 0:
            time.sleep(delay)

    def _chat_payload(self, prompt: str, temperature: float, max_tokens: int) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        if self._uses_max_completion_tokens():
            payload["max_completion_tokens"] = max_tokens
            # New reasoning-family models often reject non-default temperature values.
            # Omitting the field lets the provider use the model default.
        else:
            payload["temperature"] = temperature
            payload["max_tokens"] = max_tokens
        return payload

    def _uses_max_completion_tokens(self) -> bool:
        model = self.model.lower()
        return model.startswith(("gpt-5", "o1", "o3", "o4"))

    def _mock_generate(self, prompt: str) -> str:
        lower = prompt.lower()
        if "assigning importance weights to official dataset gold predicates" in lower:
            weights = {}
            for line in prompt.splitlines():
                match = re.match(r"\s*- id=(g\d+); kind=([^;]+); final_answer=(True|False);", line)
                if not match:
                    continue
                predicate_id, kind, final_answer = match.groups()
                weights[predicate_id] = 3 if final_answer == "True" else (2 if kind == "inference" else 1)
            return json.dumps({"weights": weights})
        if "set-level evaluator for complete semantic predicate graphs" in lower:
            candidate_ids = list(
                dict.fromkeys(
                    re.findall(r'"candidate_id"\s*:\s*"(Candidate \d+)"', prompt)
                )
            )
            return json.dumps(
                {
                    "evaluations": [
                        {
                            "candidate_id": candidate_id,
                            "importance": 80,
                            "sufficiency": 80,
                            "connectivity": 80,
                            "non_redundancy": 80,
                            "conciseness": 80,
                            "missing_bridge_source_ids": [],
                            "unsupported_claims": [],
                            "redundant_groups": [],
                            "task_conflict": False,
                            "critique": "The complete set is structurally valid in mock mode.",
                        }
                        for candidate_id in candidate_ids
                    ]
                }
            )
        if (
            "candidate semantic proof graph for set-level p_ess optimization" in lower
            or "refine two high-scoring complete semantic predicate sets" in lower
        ):
            semantic_predicates = []
            for line in prompt.splitlines():
                stripped = line.strip()
                if not stripped.startswith("- id="):
                    continue
                pred_id = stripped.split(";", 1)[0].replace("- id=", "").strip()
                content = stripped.split("content=", 1)[-1].strip()
                role = "answer" if "type=answer" in stripped.lower() else (
                    "premise" if "type=constant" in stripped.lower() else "bridge"
                )
                semantic_predicates.append(
                    {
                        "claim": content,
                        "role": role,
                        "source_ids": [pred_id],
                        "depends_on_source_ids": [],
                    }
                )
            return json.dumps({"semantic_predicates": semantic_predicates, "omitted_source_ids": []})
        if "semantic proof graph p_ess" in lower and "semantic_predicates" in lower:
            semantic_predicates = []
            for line in prompt.splitlines():
                stripped = line.strip()
                if not stripped.startswith("- id="):
                    continue
                pred_id = stripped.split(";", 1)[0].replace("- id=", "").strip()
                content = stripped.split("content=", 1)[-1].strip()
                role = "answer" if "type=answer" in stripped.lower() else (
                    "premise" if "type=constant" in stripped.lower() else "bridge"
                )
                semantic_predicates.append(
                    {
                        "claim": content,
                        "role": role,
                        "source_ids": [pred_id],
                        "depends_on_source_ids": [],
                    }
                )
            return json.dumps({"semantic_predicates": semantic_predicates, "omitted_source_ids": []})
        if "match p_raw and p_ess predicates" in lower:
            return json.dumps({"P_raw": [], "P_ess": []})
        if (
            "build an evidence plan for r_star" in lower
            or "build a private evidence plan for r_star" in lower
        ):
            predicate_ids = []
            match = re.search(r"available predicate ids:\s*(\[[^\n]*\])", prompt, flags=re.IGNORECASE)
            if match:
                try:
                    predicate_ids = json.loads(match.group(1))
                except json.JSONDecodeError:
                    predicate_ids = []
            return json.dumps(
                {
                    "global_strategy": "Organize the explanation around the code-derived intermediate evidence and final conclusion.",
                    "ordered_steps": [
                        {
                            "step_id": f"s{index}",
                            "claim": f"Express code-derived claim {predicate_id}.",
                            "role": "core",
                            "support_ids": [predicate_id],
                            "depends_on_steps": [f"s{index - 1}"] if index > 1 else [],
                            "complementary_sources": [],
                        }
                        for index, predicate_id in enumerate(predicate_ids, start=1)
                    ],
                    "conflicts": [],
                    "redundant_predicate_ids": [],
                }
            )
        if "write the final r_star explanation from the evidence plan" in lower:
            predicate_ids = list(dict.fromkeys(re.findall(r'"(e\d{4}|p\d{4})"', prompt)))
            phrases = {predicate_id: f"Evidence {predicate_id}" for predicate_id in predicate_ids}
            explanation = ". ".join(phrases.values())
            if explanation:
                explanation += ". Therefore, the code-derived conclusion follows."
            else:
                explanation = "The available complementary evidence supports the conclusion."
            return json.dumps(
                {
                    "final_explanation": explanation,
                    "used_predicate_ids": predicate_ids,
                    "omitted_predicate_ids": [],
                    "core_claim_evidence": phrases,
                }
            )
        if "final r_star ablation explanation without p_ess" in lower:
            return json.dumps(
                {"final_explanation": "The available direct, code, and AST evidence supports the final conclusion."}
            )
        if "score several explanations" in lower:
            labels = []
            for line in prompt.splitlines():
                line = line.strip()
                if line.startswith("[") and "]" in line:
                    labels.append(line[1 : line.index("]")])
            return json.dumps(
                {
                    "scores": {
                        label: {
                            "clarity": 80,
                            "completeness": 80,
                            "coherence": 80,
                            "faithfulness": 80,
                        }
                        for label in labels
                    }                }
            )
        if "return only python code" in lower:
            return "answer = None"
        if "produce r_star" in lower or "final back-translated explanation" in lower:
            return "The final answer follows from the generated code, execution trace, AST back-translation, and selected essential predicates."
        if "ast-level back-translation" in lower:
            return "The AST assigns intermediate values and constructs the final answer through the generated code's reasoning path."
        if "explain the generated code" in lower or "generate r_b" in lower:
            return "The code computes intermediate quantities and assigns the final result to answer."
        return "The answer is obtained by applying the stated reasoning steps to the task."
