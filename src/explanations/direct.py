from src.llm.client import LLMClient
from src.llm.prompts import PromptLibrary


class DirectExplainer:
    def __init__(self, llm: LLMClient, prompts: PromptLibrary) -> None:
        self.llm = llm
        self.prompts = prompts

    def generate(self, question: str) -> str:
        prompt = self.prompts.format("R_A_direct_explanation", question=question)
        return self.llm.generate(prompt).strip()

