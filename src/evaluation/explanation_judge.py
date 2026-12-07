import json
import random
from statistics import mean
from typing import Any

from src.llm.client import LLMClient
from src.llm.prompts import PromptLibrary
from src.utils.hashing import stable_hash


JUDGE_DIMS = ("clarity", "completeness", "coherence", "faithfulness")
SCORE_DIMS = (*JUDGE_DIMS, "overall")
DEFAULT_SCORES = {dim: 80 for dim in JUDGE_DIMS}
DEFAULT_SCORES["overall"] = 80
DEFAULT_EXPLANATION_ORDER = ("R_A_direct", "R_B_code", "R_C_ast", "R_star_final")


class ExplanationJudge:
    def __init__(self, llm: LLMClient, prompts: PromptLibrary, config: dict[str, Any] | None = None) -> None:
        self.llm = llm
        self.prompts = prompts
        self.config = config or {}

    def score_explanations(
        self,
        question: str,
        explanations: dict[str, str],
        reference_answer: Any = "",
        reference_reasoning: Any = "",
    ) -> dict[str, Any]:
        ordered = self._ordered_explanations(explanations)
        if self._randomize_order_enabled() and len(ordered) > 1:
            return self._score_random_order_average(
                question, ordered, reference_answer, reference_reasoning
            )
        return self._score_explanations_once(
            question,
            ordered,
            reference_answer,
            reference_reasoning,
            order_mode="fixed",
            judge_passes=1,
        )

    def score_single(
        self,
        question: str,
        explanation: str,
        label: str = "candidate",
        reference_answer: Any = "",
        reference_reasoning: Any = "",
    ) -> dict[str, Any]:
        return self.score_explanations(
            question, {label: explanation}, reference_answer, reference_reasoning
        )[label]

    def evaluate_all(
        self,
        question: str,
        R_A: str,
        R_B: str,
        R_C: str,
        R_star: str,
        reference_answer: Any = "",
        reference_reasoning: Any = "",
    ) -> dict[str, Any]:
        return self.score_explanations(
            question,
            {
                "R_A_direct": R_A,
                "R_B_code": R_B,
                "R_C_ast": R_C,
                "R_star_final": R_star,
            },
            reference_answer,
            reference_reasoning,
        )

    def _score_random_order_average(
        self,
        question: str,
        explanations: dict[str, str],
        reference_answer: Any,
        reference_reasoning: Any,
    ) -> dict[str, Any]:
        repeats = max(1, int(self.config.get("random_order_repeats", 4)))
        labels = list(explanations.keys())
        runs = []
        for pass_index in range(repeats):
            shuffled = self._shuffled_explanations(question, explanations, pass_index)
            runs.append(
                self._score_explanations_once(
                    question,
                    shuffled,
                    reference_answer,
                    reference_reasoning,
                    order_mode="randomized_average",
                    judge_passes=repeats,
                )
            )

        averaged: dict[str, Any] = {}
        for label in labels:
            averaged[label] = {
                "label": label,
                "scores": self._average_scores([(run.get(label) or {}).get("scores", {}) for run in runs]),
                "judge_scale": "0-100",
                "judge_order_mode": "randomized_average",
                "judge_passes": repeats,
            }
        return averaged

    def _score_explanations_once(
        self,
        question: str,
        explanations: dict[str, str],
        reference_answer: Any,
        reference_reasoning: Any,
        order_mode: str,
        judge_passes: int,
    ) -> dict[str, Any]:
        labels = list(explanations.keys())
        anonymous, anon_to_label = self._anonymize_explanations(explanations)
        anon_labels = list(anonymous.keys())
        if self.llm.mock:
            raw = {"scores": {label: dict(DEFAULT_SCORES) for label in anon_labels}}
        else:
            prompt = self.prompts.format(
                "llm_judge",
                question=question,
                explanations=self._format_explanations(anonymous),
            )
            try:
                raw = json.loads(self.llm.generate(prompt))
            except Exception:
                raw = {"scores": {label: dict(DEFAULT_SCORES) for label in anon_labels}}
        anonymized_scores = self._normalize_scores(raw, anon_labels)
        return self._deanonymize_scores(anonymized_scores, anon_to_label, labels, order_mode, judge_passes)

    def _ordered_explanations(self, explanations: dict[str, str]) -> dict[str, str]:
        configured = self.config.get("explanation_order") or list(DEFAULT_EXPLANATION_ORDER)
        ordered: dict[str, str] = {}
        for label in configured:
            if label in explanations and label not in ordered:
                ordered[label] = explanations[label]
        for label, explanation in explanations.items():
            if label not in ordered:
                ordered[label] = explanation
        return ordered

    def _shuffled_explanations(self, question: str, explanations: dict[str, str], pass_index: int) -> dict[str, str]:
        items = list(explanations.items())
        seed = self.config.get("random_order_seed", 0)
        payload = {
            "seed": seed,
            "question": question,
            "labels": [label for label, _ in items],
            "pass_index": pass_index,
        }
        rng = random.Random(stable_hash(payload))
        rng.shuffle(items)
        return dict(items)

    def _randomize_order_enabled(self) -> bool:
        return bool(self.config.get("randomize_order", False))

    def _format_explanations(self, explanations: dict[str, str]) -> str:
        blocks = []
        for label, explanation in explanations.items():
            blocks.append(f"[{label}]\n{explanation}")
        return "\n\n".join(blocks)

    def _anonymize_explanations(self, explanations: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
        anonymous: dict[str, str] = {}
        anon_to_label: dict[str, str] = {}
        for index, (label, explanation) in enumerate(explanations.items(), start=1):
            anon_label = f"Explanation {index}"
            anonymous[anon_label] = explanation
            anon_to_label[anon_label] = label
        return anonymous, anon_to_label

    def _deanonymize_scores(
        self,
        anonymized_scores: dict[str, Any],
        anon_to_label: dict[str, str],
        labels: list[str],
        order_mode: str,
        judge_passes: int,
    ) -> dict[str, Any]:
        remapped: dict[str, Any] = {}
        for anon_label, real_label in anon_to_label.items():
            item = dict(anonymized_scores.get(anon_label) or {})
            item["label"] = real_label
            item["judge_order_mode"] = order_mode
            item["judge_passes"] = judge_passes
            remapped[real_label] = item
        for label in labels:
            if label not in remapped:
                remapped[label] = {
                    "label": label,
                    "scores": dict(DEFAULT_SCORES),
                    "judge_scale": "0-100",
                    "judge_order_mode": order_mode,
                    "judge_passes": judge_passes,
                }
        return remapped

    def _normalize_scores(self, raw: dict[str, Any], labels: list[str]) -> dict[str, Any]:
        raw_scores = raw.get("scores", {}) if isinstance(raw, dict) else {}
        normalized = {}
        for label in labels:
            value = raw_scores.get(label, {}) if isinstance(raw_scores, dict) else {}
            normalized[label] = {
                "label": label,
                "scores": self._scores(value if isinstance(value, dict) else {}),
                "judge_scale": "0-100",
            }
        return normalized

    def _scores(self, value: dict[str, Any]) -> dict[str, int]:
        scores: dict[str, int] = {}
        for dim in JUDGE_DIMS:
            scores[dim] = self._bounded_score(value.get(dim, 80))
        scores["overall"] = int(round(sum(scores[dim] for dim in JUDGE_DIMS) / len(JUDGE_DIMS)))
        return scores

    def _average_scores(self, score_items: list[dict[str, Any]]) -> dict[str, float]:
        scores: dict[str, float] = {}
        for dim in JUDGE_DIMS:
            values = [float(item.get(dim, 80)) for item in score_items if isinstance(item, dict)]
            scores[dim] = mean(values) if values else 80.0
        scores["overall"] = mean(scores[dim] for dim in JUDGE_DIMS)
        return scores

    def _bounded_score(self, value: Any) -> int:
        try:
            score = int(round(float(value)))
        except (TypeError, ValueError):
            score = 80
        return min(100, max(0, score))
