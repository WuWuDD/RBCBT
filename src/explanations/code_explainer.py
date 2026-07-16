from src.llm.client import LLMClient
from src.llm.prompts import PromptLibrary


class CodeExplainer:
    def __init__(self, llm: LLMClient, prompts: PromptLibrary) -> None:
        self.llm = llm
        self.prompts = prompts

    def generate(self, question: str, code: str) -> str:
        prompt = self.prompts.format("R_B_code_explanation", question=question, code=code)
        return self.llm.generate(prompt).strip()

