import ast

from src.llm.client import LLMClient
from src.llm.prompts import PromptLibrary


class ASTBackTranslationExplainer:
    def __init__(self, llm: LLMClient, prompts: PromptLibrary) -> None:
        self.llm = llm
        self.prompts = prompts

    def generate(self, question: str, code: str) -> str:
        ast_structure = _ast_structure(code)
        prompt = self.prompts.format(
            "R_C_ast_backtranslation",
            question=question,
            code=code,
            ast_structure=ast_structure,
        )
        return self.llm.generate(prompt).strip()


def _ast_structure(code: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"
    return ast.dump(tree, indent=2)
