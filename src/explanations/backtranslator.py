import json
from collections import Counter, deque
from typing import Any

from src.llm.client import LLMClient
from src.llm.prompts import PromptLibrary
from src.predicates.predicate import Predicate


class RStarGenerationError(RuntimeError):
    """R_star generation did not produce artifacts usable by the pipeline."""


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
        runtime_answer: Any = "",
    ) -> str:
        return str(self.generate_bundle(question, predicates, R_A, R_B, R_C, runtime_answer)["final_explanation"]).strip()

    def generate_bundle(
        self,
        question: str,
        predicates: list[Predicate],
        R_A: str = "",
        R_B: str = "",
        R_C: str = "",
        runtime_answer: Any = "",
    ) -> dict[str, Any]:
        pred_text = self._format_predicates(predicates)
        predicate_ids = [p.id for p in predicates]

        plan_prompt = self.prompts.format(
            "R_star_evidence_plan",
            question=question,
            runtime_answer=("not provided" if runtime_answer is None or runtime_answer == "" else json.dumps(runtime_answer, ensure_ascii=False, default=str)),
            R_A=R_A,
            R_B=R_B,
            R_C=R_C,
            predicates=pred_text,
            predicate_ids=json.dumps(predicate_ids, ensure_ascii=False),
        )
        try:
            plan_raw = self.llm.generate(plan_prompt).strip()
        except Exception as exc:
            raise RStarGenerationError(f"R_star evidence-plan request failed: {exc}") from exc
        plan = self._parse_json(plan_raw)
        if not isinstance(plan, dict):
            raise RStarGenerationError("R_star evidence plan was not valid JSON.")
        plan = self._with_plan_accounting(plan, predicate_ids)

        final_prompt = self.prompts.format(
            "R_star_final",
            question=question,
            runtime_answer=("not provided" if runtime_answer is None or runtime_answer == "" else json.dumps(runtime_answer, ensure_ascii=False, default=str)),
            R_A=R_A,
            R_B=R_B,
            R_C=R_C,
            predicates=pred_text,
            evidence_plan=json.dumps(plan, ensure_ascii=False, indent=2),
        )
        try:
            final_raw = self.llm.generate(final_prompt).strip()
        except Exception as exc:
            raise RStarGenerationError(f"R_star final request failed: {exc}") from exc
        final_obj = self._parse_json(final_raw)
        if not isinstance(final_obj, dict):
            raise RStarGenerationError("R_star final response was not valid JSON.")
        final_explanation = self._final_explanation(final_obj, final_raw, "")
        if not final_explanation:
            raise RStarGenerationError("R_star final explanation was empty.")
        final_obj = self._with_final_accounting(final_obj, predicate_ids, plan, final_explanation)
        return {
            "final_explanation": final_explanation,
            "evidence_plan": plan,
            "final": final_obj,
        }

    def generate_without_predicates(
        self,
        question: str,
        R_A: str,
        R_B: str,
        R_C: str,
        runtime_answer: Any = "",
    ) -> dict[str, Any]:
        """Generate the no-P_ess ablation in one final-generation call."""
        prompt = self.prompts.format(
            "R_star_final_without_P_ess",
            question=question,
            runtime_answer=("not provided" if runtime_answer is None or runtime_answer == "" else json.dumps(runtime_answer, ensure_ascii=False, default=str)),
            R_A=R_A,
            R_B=R_B,
            R_C=R_C,
        )
        try:
            raw = self.llm.generate(prompt).strip()
        except Exception as exc:
            raise RStarGenerationError(f"R_star no-P_ess final request failed: {exc}") from exc
        parsed = self._parse_json(raw)
        if not isinstance(parsed, dict):
            raise RStarGenerationError("R_star no-P_ess final response was not valid JSON.")
        final_explanation = self._final_explanation(parsed, raw, "")
        if not final_explanation:
            raise RStarGenerationError("R_star no-P_ess final explanation was empty.")
        return {
            "final_explanation": final_explanation,
            "evidence_plan": None,
            "final": parsed,
        }

    def _with_plan_accounting(self, plan: Any, predicate_ids: list[str]) -> dict[str, Any]:
        normalized_plan = plan if isinstance(plan, dict) else {}
        valid_ids = set(predicate_ids)
        role_ids: dict[str, list[str]] = {"core": [], "supporting": []}
        classification_occurrences: list[str] = []
        structure_errors: list[str] = []
        steps = normalized_plan.get("ordered_steps")
        if not isinstance(steps, list):
            steps = []
            normalized_plan["ordered_steps"] = steps
        seen_step_ids: set[str] = set()
        for step_index, step in enumerate(steps):
            if not isinstance(step, dict):
                structure_errors.append(f"ordered_steps[{step_index}] is not an object")
                continue
            step_id = str(step.get("step_id") or "").strip()
            if not step_id or step_id in seen_step_ids:
                structure_errors.append(f"ordered_steps[{step_index}] has a missing or duplicate step_id")
            prior_step_ids = set(seen_step_ids)
            if step_id:
                seen_step_ids.add(step_id)
            role = str(step.get("role") or "core").strip().lower()
            if role not in role_ids:
                role = "supporting"
            step["role"] = role
            support_ids = self._normalized_ids(step.get("support_ids"), valid_ids)
            step["support_ids"] = support_ids
            role_ids[role].extend(support_ids)
            classification_occurrences.extend(support_ids)
            dependencies = self._normalized_strings(step.get("depends_on_steps"))
            step["depends_on_steps"] = dependencies
            invalid_dependencies = [dependency for dependency in dependencies if dependency not in prior_step_ids]
            if invalid_dependencies:
                structure_errors.append(
                    f"step {step_id or step_index} depends on non-prior steps {invalid_dependencies}"
                )
            if valid_ids and role == "core" and not support_ids:
                structure_errors.append(f"core step {step_id or step_index} has no P_ess support")
            step["complementary_sources"] = [
                source
                for source in self._normalized_strings(step.get("complementary_sources"))
                if source in {"R_A", "R_B", "R_C"}
            ]

        core = list(dict.fromkeys(role_ids["core"]))
        supporting = list(dict.fromkeys(role_ids["supporting"]))
        redundant = self._normalized_ids(normalized_plan.get("redundant_predicate_ids"), valid_ids)
        normalized_plan["redundant_predicate_ids"] = redundant
        classification_occurrences.extend(redundant)
        core_set = set(core)
        supporting_set = set(supporting)
        redundant_set = set(redundant)
        classified = core_set | supporting_set | redundant_set
        occurrence_counts = Counter(classification_occurrences)
        multiply_classified = [predicate_id for predicate_id in predicate_ids if occurrence_counts[predicate_id] > 1]
        unaccounted = [predicate_id for predicate_id in predicate_ids if predicate_id not in classified]
        normalized_plan["predicate_accounting"] = {
            "available_predicate_ids": predicate_ids,
            "core_predicate_ids": core,
            "supporting_predicate_ids": supporting,
            "supported_predicate_ids": list(dict.fromkeys(core + supporting)),
            "redundant_predicate_ids": redundant,
            "unaccounted_predicate_ids": unaccounted,
            "multiply_classified_predicate_ids": multiply_classified,
            "structure_errors": structure_errors,
            "complete": not unaccounted and not multiply_classified and not structure_errors,
        }
        return normalized_plan

    def _with_final_accounting(
        self,
        final_obj: Any,
        predicate_ids: list[str],
        plan: dict[str, Any],
        final_explanation: str,
    ) -> dict[str, Any]:
        normalized_final = final_obj if isinstance(final_obj, dict) else {}
        valid_ids = set(predicate_ids)
        used = self._normalized_ids(normalized_final.get("used_predicate_ids"), valid_ids)
        omitted = self._normalized_ids(normalized_final.get("omitted_predicate_ids"), valid_ids)
        normalized_final["used_predicate_ids"] = used
        normalized_final["omitted_predicate_ids"] = omitted

        plan_accounting = plan.get("predicate_accounting") or {}
        core = set(self._normalized_ids(plan_accounting.get("core_predicate_ids"), valid_ids))
        supporting = set(self._normalized_ids(plan_accounting.get("supporting_predicate_ids"), valid_ids))
        redundant = set(self._normalized_ids(plan_accounting.get("redundant_predicate_ids"), valid_ids))
        used_set = set(used)
        omitted_set = set(omitted)
        raw_evidence = normalized_final.get("core_claim_evidence")
        evidence = {
            str(predicate_id): str(phrase).strip()
            for predicate_id, phrase in (raw_evidence.items() if isinstance(raw_evidence, dict) else [])
            if str(predicate_id) in valid_ids and str(phrase).strip()
        }
        normalized_final["core_claim_evidence"] = evidence
        normalized_text = final_explanation.casefold()
        core_ids_without_text_evidence = [
            predicate_id
            for predicate_id in predicate_ids
            if predicate_id in core
            and (
                predicate_id not in evidence
                or evidence[predicate_id].casefold() not in normalized_text
            )
        ]
        unaccounted = [predicate_id for predicate_id in predicate_ids if predicate_id not in used_set | omitted_set]
        normalized_final["predicate_accounting"] = {
            "available_predicate_ids": predicate_ids,
            "unaccounted_predicate_ids": unaccounted,
            "multiply_classified_predicate_ids": [
                predicate_id for predicate_id in predicate_ids if predicate_id in used_set & omitted_set
            ],
            "core_ids_not_used": [predicate_id for predicate_id in predicate_ids if predicate_id in core and predicate_id not in used_set],
            "supporting_ids_omitted": [predicate_id for predicate_id in predicate_ids if predicate_id in supporting and predicate_id in omitted_set],
            "redundant_ids_not_omitted": [predicate_id for predicate_id in predicate_ids if predicate_id in redundant and predicate_id not in omitted_set],
            "omitted_ids_not_plan_allowed": [
                predicate_id
                for predicate_id in predicate_ids
                if predicate_id in omitted_set and predicate_id not in supporting | redundant
            ],
            "core_ids_without_text_evidence": core_ids_without_text_evidence,
            "complete": (
                bool(plan_accounting.get("complete"))
                and not unaccounted
                and not used_set.intersection(omitted_set)
                and all(predicate_id in used_set for predicate_id in core)
                and all(predicate_id in omitted_set for predicate_id in redundant)
                and not core_ids_without_text_evidence
            ),
        }
        return normalized_final

    def _normalized_ids(self, values: Any, valid_ids: set[str]) -> list[str]:
        if not isinstance(values, list):
            return []
        return list(dict.fromkeys(str(value) for value in values if str(value) in valid_ids))

    def _normalized_strings(self, values: Any) -> list[str]:
        if not isinstance(values, list):
            return []
        return list(dict.fromkeys(str(value).strip() for value in values if str(value).strip()))

    def method_description(self) -> str:
        return "semantic P_ess proof graph -> evidence plan -> final explanation with complementary RA/RB/RC and non-blocking predicate accounting"

    def _format_predicates(self, predicates: list[Predicate]) -> str:
        if not predicates:
            return "- none"
        dependency_annotations = self._dependency_annotations(predicates)
        lines = []
        for predicate in predicates:
            metadata = predicate.metadata or {}
            annotation = dependency_annotations[predicate.id]
            execution_suffix = ""
            if "execution_value" in metadata:
                value = json.dumps(metadata["execution_value"], ensure_ascii=False, default=str)
                execution_suffix = f"; execution_value={value}"
            variables = json.dumps(predicate.variables or [], ensure_ascii=False)
            depends_on = json.dumps(predicate.depends_on or [], ensure_ascii=False)
            distance = annotation["answer_distance"]
            lines.append(
                f"- id={predicate.id}; type={predicate.type}; source={predicate.source}; "
                f"line={predicate.line_no}; variables={variables}; depends_on={depends_on}; "
                f"on_answer_path={str(annotation['on_answer_path']).lower()}; "
                f"answer_distance={distance if distance is not None else 'null'}; "
                f"code_role_hint={annotation['code_role_hint']}; content={predicate.content}{execution_suffix}"
            )
        return "\n".join(lines)

    def _dependency_annotations(self, predicates: list[Predicate]) -> dict[str, dict[str, Any]]:
        persisted = {}
        for predicate in predicates:
            metadata = predicate.metadata or {}
            if "answer_distance" not in metadata:
                persisted = {}
                break
            persisted[predicate.id] = {
                "on_answer_path": bool(metadata.get("on_answer_path")),
                "answer_distance": metadata.get("answer_distance"),
                "code_role_hint": str(metadata.get("code_role_hint") or "auxiliary"),
            }
        if len(persisted) == len(predicates):
            return persisted

        predicate_ids = {predicate.id for predicate in predicates}
        if any(set(predicate.depends_on or []).intersection(predicate_ids) for predicate in predicates):
            by_id = {predicate.id: predicate for predicate in predicates}
            answer_ids = [predicate.id for predicate in predicates if predicate.type == "answer"]
            distances = {predicate_id: 0 for predicate_id in answer_ids}
            queue: deque[str] = deque(answer_ids)
            while queue:
                predicate_id = queue.popleft()
                for dependency in by_id[predicate_id].depends_on or []:
                    if dependency not in by_id:
                        continue
                    distance = distances[predicate_id] + 1
                    if dependency not in distances or distance < distances[dependency]:
                        distances[dependency] = distance
                        queue.append(dependency)
            return {
                predicate.id: {
                    "on_answer_path": predicate.id in distances,
                    "answer_distance": distances.get(predicate.id),
                    "code_role_hint": (
                        "answer" if predicate.type == "answer" else
                        "core_bridge" if predicate.id in distances and predicate.depends_on else
                        "supporting_fact" if predicate.id in distances else "auxiliary"
                    ),
                }
                for predicate in predicates
            }

        graph: dict[str, set[str]] = {}
        targets: dict[str, str | None] = {}
        for predicate in predicates:
            metadata = predicate.metadata or {}
            target = str(metadata.get("target") or "").strip() or None
            if target is None and predicate.variables:
                target = str(predicate.variables[0])
            targets[predicate.id] = target
            if target:
                graph.setdefault(target, set()).update(str(dep) for dep in (predicate.depends_on or []) if str(dep))

        distances: dict[str, int] = {"answer": 0}
        queue: deque[str] = deque(["answer"])
        while queue:
            variable = queue.popleft()
            for dependency in graph.get(variable, set()):
                candidate_distance = distances[variable] + 1
                if dependency not in distances or candidate_distance < distances[dependency]:
                    distances[dependency] = candidate_distance
                    queue.append(dependency)

        annotations: dict[str, dict[str, Any]] = {}
        for predicate in predicates:
            target = targets[predicate.id]
            referenced_variables = [str(value) for value in (predicate.variables or [])]
            variables = ([target] if target else []) + referenced_variables
            candidate_distances = [distances[value] for value in variables if value in distances]
            distance = min(candidate_distances) if candidate_distances else None
            on_answer_path = distance is not None or predicate.type == "answer"
            if predicate.type == "answer" or target == "answer":
                role_hint = "answer"
            elif on_answer_path and predicate.depends_on:
                role_hint = "core_bridge"
            elif on_answer_path:
                role_hint = "supporting_fact"
            else:
                role_hint = "auxiliary"
            annotations[predicate.id] = {
                "on_answer_path": on_answer_path,
                "answer_distance": distance,
                "code_role_hint": role_hint,
            }

        return annotations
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
