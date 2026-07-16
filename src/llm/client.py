import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from src.utils.hashing import stable_hash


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
        saturation_log_path: str | Path | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.model = model or os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
        self.default_max_tokens = max(1, int(default_max_tokens))
        self.empty_response_retries = max(0, int(empty_response_retries))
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
        if "generating an executable python proof program" in lower:
            return "code_generation"
        if "select the essential predicates" in lower:
            return "predicate_distillation"
        if "build an evidence plan for r_star" in lower:
            return "rstar_evidence_plan"
        if "write the final r_star explanation" in lower:
            return "rstar_final"
        if "strict evaluator of explanations" in lower:
            return "explanation_judge"
        if "match p_raw and p_ess predicates" in lower:
            return "predicate_match"
        if "evaluating whether each anonymous explanation explicitly covers" in lower:
            return "gold_coverage"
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
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data: dict[str, Any] = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM API request failed: HTTP {exc.code} {exc.reason}: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LLM API request failed: {exc}") from exc
        choice = data["choices"][0]
        content = (choice.get("message") or {}).get("content")
        usage = data.get("usage") or {}
        has_content = isinstance(content, str) and bool(content.strip())
        self._record_token_saturation(prompt, choice, usage, max_tokens, has_content)
        if not has_content:
            raise EmptyLLMResponseError("LLM API returned no textual message content.")
        return content.strip()

    def _chat_payload(self, prompt: str, temperature: float, max_tokens: int) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
        }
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
        if "select the essential predicates" in lower and "selected_predicate_ids" in lower:
            selected = []
            for line in prompt.splitlines():
                stripped = line.strip()
                if not stripped.startswith("- id="):
                    continue
                pred_id = stripped.split(";", 1)[0].replace("- id=", "").strip()
                lowered = stripped.lower()
                if "type=assign" in lowered or "type=dependency" in lowered:
                    continue
                if "unused" in lowered:
                    continue
                selected.append(pred_id)
            return json.dumps({"selected_predicate_ids": selected})
        if "match p_raw and p_ess predicates" in lower:
            return json.dumps({"P_raw": [], "P_ess": []})
        if "build an evidence plan for r_star" in lower:
            return json.dumps(
                {
                    "global_strategy": "Organize the explanation around the code-derived intermediate evidence and final conclusion.",
                    "ordered_steps": [
                        {
                            "step_id": "s1",
                            "claim": "Use the task facts and code-derived evidence to establish the intermediate reasoning path.",
                            "support_ids": [],
                            "source_hint": "P_ess/R_B/R_C",
                        },
                        {
                            "step_id": "s2",
                            "claim": "Connect the intermediate reasoning path to the final answer.",
                            "support_ids": [],
                            "source_hint": "P_ess",
                        },
                    ],
                    "conflicts": [],
                    "redundant_predicate_ids": [],
                }
            )
        if "write the final r_star explanation from the evidence plan" in lower:
            return json.dumps(
                {
                    "final_explanation": "The relevant facts are identified from the task, then the code-derived reasoning path connects them through the necessary intermediate steps. This supports the final answer without adding unsupported assumptions.",
                    "used_predicate_ids": [],
                    "omitted_predicate_ids": [],
                }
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

