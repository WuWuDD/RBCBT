import json
from typing import Any

from src.llm.client import LLMClient
from src.llm.prompts import PromptLibrary
from src.predicates.predicate import Predicate


class BackTranslator:
    def __init__(self, llm: LLMClient, prompts: PromptLibrary) -> None:
        self.llm = llm
        self.prompts = prompts

    def generate(
        self,
        question: str,
        predicates: list[Predicate],
        R_A: str = "",
        R_B: str = "",
        R_C: str = "",
    ) -> str:
        return str(self.generate_bundle(question, predicates, R_A, R_B, R_C)["final_explanation"]).strip()

    def generate_bundle(
        self,
        question: str,
        predicates: list[Predicate],
        R_A: str = "",
        R_B: str = "",
        R_C: str = "",
    ) -> dict[str, Any]:
        pred_text = self._format_predicates(predicates)
        predicate_ids = [p.id for p in predicates]

        plan_prompt = self.prompts.format(
            "R_star_evidence_plan",
            question=question,
            R_A=R_A,
            R_B=R_B,
            R_C=R_C,
            predicates=pred_text,
            predicate_ids=json.dumps(predicate_ids, ensure_ascii=False),
        )
        plan_raw = self.llm.generate(plan_prompt).strip()
        plan = self._json_or_default(
            plan_raw,
            {
                "ordered_steps": [],
                "conflicts": [],
                "redundant_predicate_ids": [],
                "global_strategy": "Use the available code-derived evidence to produce a grounded reasoning explanation.",
            },
        )
        plan = self._with_plan_accounting(plan, predicate_ids)

        final_prompt = self.prompts.format(
            "R_star_final",
            question=question,
            R_A=R_A,
            R_B=R_B,
            R_C=R_C,
            predicates=pred_text,
            evidence_plan=json.dumps(plan, ensure_ascii=False, indent=2),
        )
        final_raw = self.llm.generate(final_prompt).strip()
        final_obj = self._json_or_default(final_raw, {})
        final_explanation = self._final_explanation(final_obj, final_raw, "")
        final_obj = self._with_final_accounting(final_obj, predicate_ids, plan)
        return {
            "final_explanation": final_explanation,
            "evidence_plan": plan,
            "final": final_obj,
        }

    def _with_plan_accounting(self, plan: Any, predicate_ids: list[str]) -> dict[str, Any]:
        normalized_plan = plan if isinstance(plan, dict) else {}
        valid_ids = set(predicate_ids)
        supported: list[str] = []
        steps = normalized_plan.get("ordered_steps")
        if not isinstance(steps, list):
            steps = []
            normalized_plan["ordered_steps"] = steps
        for step in steps:
            if not isinstance(step, dict):
                continue
            support_ids = self._normalized_ids(step.get("support_ids"), valid_ids)
            step["support_ids"] = support_ids
            supported.extend(support_ids)

        supported = list(dict.fromkeys(supported))
        redundant = self._normalized_ids(normalized_plan.get("redundant_predicate_ids"), valid_ids)
        normalized_plan["redundant_predicate_ids"] = redundant
        supported_set = set(supported)
        redundant_set = set(redundant)
        unaccounted = [predicate_id for predicate_id in predicate_ids if predicate_id not in supported_set | redundant_set]
        normalized_plan["predicate_accounting"] = {
            "available_predicate_ids": predicate_ids,
            "supported_predicate_ids": supported,
            "redundant_predicate_ids": redundant,
            "unaccounted_predicate_ids": unaccounted,
            "multiply_classified_predicate_ids": [
                predicate_id for predicate_id in predicate_ids if predicate_id in supported_set & redundant_set
            ],
            "complete": not unaccounted and not supported_set.intersection(redundant_set),
        }
        return normalized_plan

    def _with_final_accounting(
        self,
        final_obj: Any,
        predicate_ids: list[str],
        plan: dict[str, Any],
    ) -> dict[str, Any]:
        normalized_final = final_obj if isinstance(final_obj, dict) else {}
        valid_ids = set(predicate_ids)
        used = self._normalized_ids(normalized_final.get("used_predicate_ids"), valid_ids)
        omitted = self._normalized_ids(normalized_final.get("omitted_predicate_ids"), valid_ids)
        normalized_final["used_predicate_ids"] = used
        normalized_final["omitted_predicate_ids"] = omitted

        redundant = set(self._normalized_ids(plan.get("redundant_predicate_ids"), valid_ids))
        used_set = set(used)
        omitted_set = set(omitted)
        unaccounted = [predicate_id for predicate_id in predicate_ids if predicate_id not in used_set | omitted_set]
        normalized_final["predicate_accounting"] = {
            "available_predicate_ids": predicate_ids,
            "unaccounted_predicate_ids": unaccounted,
            "multiply_classified_predicate_ids": [
                predicate_id for predicate_id in predicate_ids if predicate_id in used_set & omitted_set
            ],
            "nonredundant_ids_not_used": [
                predicate_id for predicate_id in predicate_ids if predicate_id not in redundant and predicate_id not in used_set
            ],
            "omitted_ids_not_plan_redundant": [
                predicate_id for predicate_id in predicate_ids if predicate_id in omitted_set and predicate_id not in redundant
            ],
            "complete": (
                not unaccounted
                and not used_set.intersection(omitted_set)
                and all(predicate_id in used_set for predicate_id in predicate_ids if predicate_id not in redundant)
                and all(predicate_id in omitted_set for predicate_id in redundant)
            ),
        }
        return normalized_final

    def _normalized_ids(self, values: Any, valid_ids: set[str]) -> list[str]:
        if not isinstance(values, list):
            return []
        return list(dict.fromkeys(str(value) for value in values if str(value) in valid_ids))

    def method_description(self) -> str:
        return "evidence plan -> final explanation using only task, RA/RB/RC, and P_ess"

    def _format_predicates(self, predicates: list[Predicate]) -> str:
        if not predicates:
            return "- none"
        lines = []
        for predicate in predicates:
            metadata = predicate.metadata or {}
            execution_suffix = ""
            if "execution_value" in metadata:
                value = json.dumps(metadata["execution_value"], ensure_ascii=False, default=str)
                execution_suffix = f"; execution_value={value}"
            lines.append(
                f"- id={predicate.id}; type={predicate.type}; source={predicate.source}; "
                f"line={predicate.line_no}; content={predicate.content}{execution_suffix}"
            )
        return "\n".join(lines)

    def _json_or_default(self, text: str, default: Any) -> Any:
        parsed = self._parse_json(text)
        return default if parsed is None else parsed

    def _parse_json(self, text: str) -> Any | None:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None

    def _final_explanation(self, value: Any, raw: str, fallback: str) -> str:
        if isinstance(value, dict):
            candidate = value.get("final_explanation") or value.get("R_star") or value.get("explanation")
            if isinstance(candidate, str) and candidate.strip():
                return self._strip_fences(candidate.strip())
        cleaned = self._strip_fences(raw.strip())
        return cleaned or fallback

    def _strip_fences(self, text: str) -> str:
        stripped = text.strip()
        if stripped.startswith("```") and stripped.endswith("```"):
            lines = stripped.splitlines()
            if len(lines) >= 3:
                return "\n".join(lines[1:-1]).strip()
        return stripped
