import json
from typing import Any

from src.llm.client import LLMClient
from src.llm.prompts import PromptLibrary


class CodeGenerator:
    def __init__(self, llm: LLMClient, prompts: PromptLibrary) -> None:
        self.llm = llm
        self.prompts = prompts
        self.last_reasoning_spec: dict[str, Any] | None = None

    def generate_code(
        self,
        question: str,
        metadata: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> str:
        metadata = metadata or {}
        self.last_reasoning_spec = None
        if self.llm.mock and metadata.get("mock_code"):
            return str(metadata["mock_code"])

        # The default pipeline uses the original one-call code prompt. Legacy
        # dataset-specific prompt files may still opt into a reasoning spec.
        if "code_reasoning_spec" not in self.prompts.templates:
            prompt = self.prompts.format("code_generation", question=question)
            return self.llm.generate(prompt, temperature=temperature, max_tokens=max_tokens).strip()

        specification_prompt = self.prompts.format("code_reasoning_spec", question=question)
        specification_raw = self.llm.generate(
            specification_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        ).strip()
        specification = _parse_json_object(specification_raw)
        if specification is None or not isinstance(specification.get("ordered_steps"), list):
            raise RuntimeError("Code reasoning specification did not contain valid ordered_steps.")
        self.last_reasoning_spec = specification
        prompt = self.prompts.format(
            "code_generation",
            question=question,
            reasoning_spec=json.dumps(specification, ensure_ascii=False, indent=2),
        )
        return self.llm.generate(prompt, temperature=temperature, max_tokens=max_tokens).strip()

    def repair_code(
        self,
        question: str,
        code: str,
        error: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> str:
        prompt = self.prompts.format(
            "code_repair",
            question=question,
            reasoning_spec=json.dumps(self.last_reasoning_spec or {}, ensure_ascii=False, indent=2),
            code=code,
            error=error,
        )
        return self.llm.generate(prompt, temperature=temperature, max_tokens=max_tokens).strip()


def _parse_json_object(text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return parsed if isinstance(parsed, dict) else None
