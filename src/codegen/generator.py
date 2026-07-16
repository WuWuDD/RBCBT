from typing import Any

from src.llm.client import LLMClient
from src.llm.prompts import PromptLibrary


class CodeGenerator:
    def __init__(self, llm: LLMClient, prompts: PromptLibrary) -> None:
        self.llm = llm
        self.prompts = prompts

    def generate_code(
        self,
        question: str,
        metadata: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> str:
        metadata = metadata or {}
        if self.llm.mock and metadata.get("mock_code"):
            return str(metadata["mock_code"])
        prompt = self.prompts.format("code_generation", question=question)
        return self.llm.generate(prompt, temperature=temperature, max_tokens=max_tokens).strip()

