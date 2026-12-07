import json
import logging
import math
import random
import re
from pathlib import Path
from statistics import mean
from typing import Any

from src.datasets.gold_predicates import is_canonical_p_gold, p_gold_source
from src.llm.client import EmptyLLMResponseError, LLMClient
from src.llm.prompts import PromptLibrary
from src.utils.hashing import stable_hash


DEFAULT_CANDIDATES = ("R_A_direct", "R_B_code", "R_C_ast", "R_star_final")
LOGGER = logging.getLogger(__name__)


class CoverageResponseError(RuntimeError):
    """Raised when a coverage judge response cannot be used as evidence."""


class GoldPredicateImportanceAnnotator:
    """Assign blinded 1--3 importance weights to dataset-side gold predicates."""

    def __init__(self, llm: LLMClient, prompts: PromptLibrary, config: dict[str, Any] | None = None) -> None:
        self.llm = llm
        self.prompts = prompts
        self.config = config or {}
        configured = self.config.get("importance_weights") or {}
        self.settings = configured if isinstance(configured, dict) else {}

    def evaluate(self, question: str, gold_predicates: list[dict[str, Any]]) -> dict[str, Any]:
        if not bool(self.settings.get("enabled", True)):
            return self._result("not_evaluated_disabled", {}, [])
        if not gold_predicates:
            return self._result("not_evaluated_no_gold_predicates", {}, [])

        gold_text = "\n".join(
            "- id={id}; kind={kind}; final_answer={final_answer}; proof_step={proof_step}; "
            "premise_index={premise_index}; marker={marker}; conclusion_id={conclusion_id}; text={text}".format(
                id=predicate["id"],
                kind=(predicate.get("metadata") or {}).get("p_gold_kind", predicate.get("kind", "unknown")),
                final_answer=bool((predicate.get("metadata") or {}).get("is_final_answer", predicate.get("is_final_answer", False))),
                proof_step=(predicate.get("metadata") or {}).get("step_index", ""),
                premise_index=(predicate.get("metadata") or {}).get("premise_index", ""),
                marker=(predicate.get("metadata") or {}).get("marker", ""),
                conclusion_id=(predicate.get("metadata") or {}).get("conclusion_id", ""),
                text=predicate.get("content", predicate.get("text", "")),
            )
            for predicate in gold_predicates
        )
        prompt = self.prompts.format(
            "gold_predicate_importance",
            question=question,
            gold_predicates=gold_text,
        )
        max_tokens = max(1, int(self.settings.get("max_tokens", 1024)))
        max_attempts = max(1, int(self.settings.get("max_retries", 2)) + 1)
        last_error = "unknown importance annotation error"
        for attempt in range(max_attempts):
            try:
                text = self.llm.generate(prompt, temperature=0.0, max_tokens=max_tokens)
                weights = self._validate_response(text, gold_predicates)
                return self._result("ok", weights, [])
            except EmptyLLMResponseError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                break
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if hasattr(self.llm, "invalidate_cache"):
                    self.llm.invalidate_cache(prompt, temperature=0.0, max_tokens=max_tokens)
                if attempt + 1 < max_attempts:
                    LOGGER.warning(
                        "Gold predicate importance annotator retry %d/%d after %s",
                        attempt + 1,
                        max_attempts - 1,
                        last_error,
                    )
        return self._result("invalid", {}, [{"error": f"importance annotation failed after {max_attempts} attempts: {last_error}"}])

    def _validate_response(self, text: str, gold_predicates: list[dict[str, Any]]) -> dict[str, int]:
        if not text.strip():
            raise CoverageResponseError("empty response")
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise CoverageResponseError(f"invalid JSON: {exc.msg}") from exc
        weights = raw.get("weights") if isinstance(raw, dict) else None
        if not isinstance(weights, dict):
            raise CoverageResponseError("response must contain a weights object")
        expected_ids = [str(predicate["id"]) for predicate in gold_predicates]
        if set(weights) != set(expected_ids):
            missing = sorted(set(expected_ids) - set(weights))
            extra = sorted(set(weights) - set(expected_ids))
            raise CoverageResponseError(f"weight keys mismatch; missing={missing}; extra={extra}")
        normalized: dict[str, int] = {}
        for predicate_id in expected_ids:
            weight = weights[predicate_id]
            if isinstance(weight, bool) or not isinstance(weight, int) or weight not in {1, 2, 3}:
                raise CoverageResponseError(f"weights[{predicate_id}] must be one of 1, 2, or 3")
            normalized[predicate_id] = weight
        return normalized

    @staticmethod
    def _result(status: str, weights: dict[str, int], errors: list[dict[str, str]]) -> dict[str, Any]:
        return {
            "status": status,
            "weights": weights,
            "annotator_input": "task_and_dataset_gold_predicates_only",
            "errors": errors,
        }


class GoldCoverageJudge:
    """Blindly determine which official gold predicates each explanation states."""

    def __init__(self, llm: LLMClient, prompts: PromptLibrary, config: dict[str, Any] | None = None) -> None:
        self.llm = llm
        self.prompts = prompts
        self.config = config or {}

    def evaluate(
        self,
        question: str,
        gold_predicates: list[dict[str, Any]],
        explanations: dict[str, str],
    ) -> dict[str, Any]:
        ordered = {label: explanations[label] for label in DEFAULT_CANDIDATES if label in explanations}
        for label, explanation in explanations.items():
            if label not in ordered:
                ordered[label] = explanation
        if not gold_predicates:
            return self._empty_result(ordered, gold_predicates)

        repeats = max(1, int(self.config.get("random_order_repeats", 3)))
        randomize = bool(self.config.get("randomize_order", True))
        votes = {label: {predicate["id"]: 0 for predicate in gold_predicates} for label in ordered}
        orders: list[dict[str, str]] = []
        errors: list[dict[str, Any]] = []
        valid_passes = 0
        for pass_index in range(repeats):
            candidate_order = self._ordered_candidates(question, ordered, pass_index, randomize)
            anonymous, anon_to_label = self._anonymize(candidate_order)
            orders.append(anon_to_label)
            try:
                covered = self._coverage_once(question, gold_predicates, anonymous)
            except CoverageResponseError as exc:
                errors.append({"pass_index": pass_index, "error": str(exc)})
                continue
            valid_passes += 1
            for predicate_id, labels in covered.items():
                for anonymous_label in labels:
                    label = anon_to_label.get(anonymous_label)
                    if label in votes and predicate_id in votes[label]:
                        votes[label][predicate_id] += 1

        required_valid_passes = self._required_valid_passes(repeats)
        evaluation_valid = valid_passes >= required_valid_passes
        threshold = math.floor(valid_passes / 2) + 1 if valid_passes else 1
        outputs = {}
        for label, explanation in ordered.items():
            covered_ids = [predicate_id for predicate_id, count in votes[label].items() if count >= threshold]
            outputs[label] = _coverage_item(
                label,
                explanation,
                covered_ids if evaluation_valid else [],
                len(gold_predicates),
                valid_passes,
                evaluation_valid=evaluation_valid,
            )
        return {
            "candidate_coverage": outputs,
            "P_gold_evaluated": gold_predicates,
            "evaluation_status": "ok" if evaluation_valid else "invalid",
            "judge_passes": valid_passes,
            "judge_passes_requested": repeats,
            "judge_passes_failed": repeats - valid_passes,
            "minimum_valid_passes": required_valid_passes,
            "judge_errors": errors,
            "judge_order_mode": "randomized_majority" if randomize and len(ordered) > 1 else "fixed_majority",
            "anonymous_orders": orders,
        }

    def _required_valid_passes(self, repeats: int) -> int:
        if bool(self.config.get("require_all_passes", True)):
            return repeats
        configured = int(self.config.get("minimum_valid_passes", 1))
        return min(repeats, max(1, configured))

    def _coverage_once(
        self,
        question: str,
        gold_predicates: list[dict[str, Any]],
        anonymous_explanations: dict[str, str],
    ) -> dict[str, list[str]]:
        gold_text = "\n".join(
            f"- {predicate['id']}; kind={(predicate.get('metadata') or {}).get('p_gold_kind', 'unknown')}; text={predicate.get('content', '')}"
            for predicate in gold_predicates
        )
        explanation_text = "\n\n".join(
            f"[{label}]\n{explanation}" for label, explanation in anonymous_explanations.items()
        )
        if self.llm.mock:
            return {predicate["id"]: [] for predicate in gold_predicates}
        prompt = self.prompts.format(
            "gold_predicate_coverage",
            question=question,
            gold_predicates=gold_text,
            explanations=explanation_text,
        )
        max_tokens = max(1, int(self.config.get("max_tokens", 4096)))
        max_attempts = max(1, int(self.config.get("max_retries", 2)) + 1)
        last_error = "unknown coverage response error"
        for attempt in range(max_attempts):
            try:
                text = self.llm.generate(prompt, temperature=0.0, max_tokens=max_tokens)
                return self._validate_coverage_response(text, gold_predicates, anonymous_explanations)
            except EmptyLLMResponseError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                break
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if hasattr(self.llm, "invalidate_cache"):
                    self.llm.invalidate_cache(prompt, temperature=0.0, max_tokens=max_tokens)
                if attempt + 1 < max_attempts:
                    LOGGER.warning(
                        "Gold coverage judge retry %d/%d after %s",
                        attempt + 1,
                        max_attempts - 1,
                        last_error,
                    )
        raise CoverageResponseError(f"coverage judge failed after {max_attempts} attempts: {last_error}")

    def _validate_coverage_response(
        self,
        text: str,
        gold_predicates: list[dict[str, Any]],
        anonymous_explanations: dict[str, str],
    ) -> dict[str, list[str]]:
        if not text.strip():
            raise CoverageResponseError("empty response")
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise CoverageResponseError(f"invalid JSON: {exc.msg}") from exc
        coverage = raw.get("coverage") if isinstance(raw, dict) else None
        if not isinstance(coverage, dict):
            raise CoverageResponseError("response must contain a coverage object")

        expected_ids = [str(predicate["id"]) for predicate in gold_predicates]
        if set(coverage) != set(expected_ids):
            missing = sorted(set(expected_ids) - set(coverage))
            extra = sorted(set(coverage) - set(expected_ids))
            raise CoverageResponseError(f"coverage keys mismatch; missing={missing}; extra={extra}")

        valid_labels = set(anonymous_explanations)
        normalized: dict[str, list[str]] = {}
        for predicate_id in expected_ids:
            labels = coverage[predicate_id]
            if not isinstance(labels, list):
                raise CoverageResponseError(f"coverage[{predicate_id}] must be a list")
            unknown = sorted({str(label) for label in labels} - valid_labels)
            if unknown:
                raise CoverageResponseError(f"coverage[{predicate_id}] contains unknown labels: {unknown}")
            normalized[predicate_id] = list(dict.fromkeys(str(label) for label in labels))
        return normalized

    def _ordered_candidates(
        self,
        question: str,
        explanations: dict[str, str],
        pass_index: int,
        randomize: bool,
    ) -> dict[str, str]:
        items = list(explanations.items())
        if randomize and len(items) > 1:
            seed = self.config.get("random_order_seed", 2026)
            rng = random.Random(stable_hash({"seed": seed, "question": question, "pass_index": pass_index, "labels": list(explanations)}))
            rng.shuffle(items)
        return dict(items)

    def _anonymize(self, explanations: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
        anonymous: dict[str, str] = {}
        anon_to_label: dict[str, str] = {}
        for index, (label, explanation) in enumerate(explanations.items(), start=1):
            anonymous_label = f"Explanation {index}"
            anonymous[anonymous_label] = explanation
            anon_to_label[anonymous_label] = label
        return anonymous, anon_to_label

    def _empty_result(self, explanations: dict[str, str], gold_predicates: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "candidate_coverage": {
                label: _coverage_item(label, explanation, [], 0, 0, evaluation_valid=False)
                for label, explanation in explanations.items()
            },
            "evaluation_status": "not_evaluated_no_gold_predicates",
            "P_gold_evaluated": gold_predicates,
            "judge_passes": 0,
            "judge_passes_requested": 0,
            "judge_passes_failed": 0,
            "minimum_valid_passes": 0,
            "judge_errors": [],
            "judge_order_mode": "not_evaluated_no_gold_predicates",
            "anonymous_orders": [],
        }



def coverage_row(
    row: dict[str, Any],
    judge: GoldCoverageJudge,
    config: dict[str, Any] | None = None,
    importance_annotator: GoldPredicateImportanceAnnotator | None = None,
) -> dict[str, Any]:
    config = config or {}
    if "P_gold" not in row or not is_canonical_p_gold(row.get("P_gold")):
        raise ValueError(
            "Gold Coverage requires persisted P_gold. Run --stage gold_prepare once for this historical run."
        )
    predicates = row.get("P_gold") or []
    evaluated = judge.evaluate(
        str(row.get("question") or ""),
        predicates,
        {
            "R_A_direct": str(row.get("R_A") or ""),
            "R_B_code": str(row.get("R_B") or ""),
            "R_C_ast": str(row.get("R_C") or ""),
            "R_star_final": str(row.get("R_star") or ""),
        },
    )
    result = {
        "id": row.get("id"),
        "dataset": row.get("dataset"),
        "p_gold_source": p_gold_source(row.get("P_gold") or []),
        **evaluated,
    }
    return attach_importance_to_coverage(result, str(row.get("question") or ""), predicates, importance_annotator)


def attach_importance_to_coverage(
    coverage: dict[str, Any],
    question: str,
    gold_predicates: list[dict[str, Any]],
    importance_annotator: GoldPredicateImportanceAnnotator | None,
) -> dict[str, Any]:
    """Apply importance weights only after anonymous coverage matching is complete."""
    if importance_annotator is None:
        return coverage
    annotation = importance_annotator.evaluate(question, gold_predicates)
    return attach_importance_annotation_to_coverage(coverage, annotation)


def attach_importance_annotation_to_coverage(
    coverage: dict[str, Any],
    annotation: dict[str, Any],
) -> dict[str, Any]:
    """Attach a persisted blinded importance annotation to any candidate panel."""
    coverage["P_gold_importance"] = annotation
    weights = annotation.get("weights") or {}
    annotation_valid = annotation.get("status") == "ok"
    for item in (coverage.get("candidate_coverage") or {}).values():
        _attach_weighted_metrics(item, weights if annotation_valid else {})
    return coverage


def coverage_has_importance_annotation(coverage: dict[str, Any] | None) -> bool:
    annotation = (coverage or {}).get("P_gold_importance")
    return isinstance(annotation, dict) and annotation.get("status") in {
        "ok",
        "not_evaluated_disabled",
        "not_evaluated_no_gold_predicates",
    }


def coverage_has_all_candidates(coverage: dict[str, Any] | None) -> bool:
    candidates = (coverage or {}).get("candidate_coverage") or {}
    return all(label in candidates for label in DEFAULT_CANDIDATES)


def summarize_gold_coverage_rows(rows: list[dict[str, Any]], config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or {}
    labels = sorted({label for row in rows for label in (row.get("candidate_coverage") or {})})
    summaries = {}
    for label in labels:
        items = [((row.get("candidate_coverage") or {}).get(label) or {}) for row in rows]
        valid = [
            item
            for item in items
            if bool(item.get("evaluation_valid", True)) and int(item.get("gold_predicate_count", 0)) > 0
        ]
        summaries[label] = {
            "mean_gold_coverage": _mean_numeric(valid, "gold_coverage"),
            "mean_coverage_per_100_words": _mean_numeric(valid, "coverage_per_100_words"),
            "mean_weighted_gold_coverage": _mean_numeric(valid, "weighted_gold_coverage"),
            "mean_weighted_coverage_per_100_words": _mean_numeric(valid, "weighted_coverage_per_100_words"),
            "mean_critical_predicate_recall": _mean_numeric(valid, "critical_predicate_recall"),
            "mean_word_count": _mean_numeric(valid, "word_count"),
            "num_evaluated": len(valid),
            "num_weighted_evaluated": len([item for item in valid if isinstance(item.get("weighted_gold_coverage"), (int, float))]),
            "num_invalid": len(items) - len(valid),
        }

    baselines = tuple(label for label in DEFAULT_CANDIDATES if label != "R_star_final")
    comparison = {
        _comparison_key(label): _coverage_comparison(rows, "gold_coverage", config, label)
        for label in baselines
    }
    weighted_comparison = {
        _comparison_key(label): _coverage_comparison(rows, "weighted_gold_coverage", config, label)
        for label in baselines
    }
    critical_comparison = {
        _comparison_key(label): _coverage_comparison(rows, "critical_predicate_recall", config, label)
        for label in baselines
    }
    ra_comparison = comparison.get(_comparison_key("R_A_direct"), {})
    return {
        "num_rows": len(rows),
        "num_rows_with_gold_predicates": ra_comparison.get("n", 0),
        "num_invalid_rows": len(rows) - ra_comparison.get("n", 0),
        "candidate_summaries": summaries,
        "comparison": comparison,
        "weighted_comparison": weighted_comparison,
        "critical_comparison": critical_comparison,
    }


def render_gold_coverage_tables(summary: dict[str, Any]) -> str:
    candidates = summary.get("candidate_summaries") or {}
    lines = [
        "# Gold Predicate Coverage",
        "",
        "Gold predicates are derived only from dataset-side annotations. Raw coverage is judged from anonymous explanation panels. Importance weights are assigned separately from task context and P_gold only, before coverage metrics are aggregated.",
        "",
        "| explanation | raw coverage | weighted coverage | critical recall | raw / 100 words | weighted / 100 words | mean words | raw n | weighted n | invalid n |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in DEFAULT_CANDIDATES:
        item = candidates.get(label) or {}
        lines.append(
            "| {label} | {coverage} | {weighted} | {critical} | {density} | {weighted_density} | {words} | {n} | {weighted_n} | {invalid} |".format(
                label=label,
                coverage=_format_number(item.get("mean_gold_coverage")),
                weighted=_format_number(item.get("mean_weighted_gold_coverage")),
                critical=_format_number(item.get("mean_critical_predicate_recall")),
                density=_format_number(item.get("mean_coverage_per_100_words")),
                weighted_density=_format_number(item.get("mean_weighted_coverage_per_100_words")),
                words=_format_number(item.get("mean_word_count")),
                n=item.get("num_evaluated", 0),
                weighted_n=item.get("num_weighted_evaluated", 0),
                invalid=item.get("num_invalid", 0),
            )
        )
    comparison_groups = (
        ("raw coverage", summary.get("comparison") or {}),
        ("weighted coverage", summary.get("weighted_comparison") or {}),
        ("critical predicate recall", summary.get("critical_comparison") or {}),
    )
    lines.extend(
        [
            "",
            "| metric | comparison | mean delta | bootstrap 95% CI | paired randomization p | n |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for metric, comparisons in comparison_groups:
        for baseline in ("R_A_direct", "R_B_code", "R_C_ast"):
            comparison = comparisons.get(_comparison_key(baseline), {})
            ci = comparison.get("bootstrap_95_ci") or [None, None]
            lines.append(
                "| {metric} | R_star_final - {baseline} | {delta} | [{low}, {high}] | {pvalue} | {n} |".format(
                    metric=metric,
                    baseline=baseline,
                    delta=_format_number(comparison.get("mean_delta")),
                    low=_format_number(ci[0]),
                    high=_format_number(ci[1]),
                    pvalue=_format_number(comparison.get("paired_randomization_p")),
                    n=comparison.get("n", 0),
                )
            )
    lines.append("")
    return "\n".join(lines)


def write_gold_coverage_tables(path: str | Path, summary: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_gold_coverage_tables(summary), encoding="utf-8")


def _coverage_item(
    label: str,
    explanation: str,
    covered_ids: list[str],
    total: int,
    passes: int,
    evaluation_valid: bool = True,
) -> dict[str, Any]:
    words = len(re.findall(r"\S+", explanation))
    coverage = 100.0 * len(covered_ids) / total if evaluation_valid and total else None
    density = 100.0 * len(covered_ids) / words if evaluation_valid and words else None
    return {
        "label": label,
        "covered_predicate_ids": covered_ids,
        "covered_count": len(covered_ids),
        "gold_predicate_count": total,
        "gold_coverage": coverage,
        "word_count": words,
        "coverage_per_100_words": density,
        "judge_passes": passes,
        "evaluation_valid": evaluation_valid,
    }


def _attach_weighted_metrics(item: dict[str, Any], weights: dict[str, int]) -> None:
    covered_ids = set(str(predicate_id) for predicate_id in (item.get("covered_predicate_ids") or []))
    total = int(item.get("gold_predicate_count", 0))
    evaluation_valid = bool(item.get("evaluation_valid", True))
    if not weights or len(weights) != total:
        item.update(
            {
                "weighted_covered_count": None,
                "weighted_gold_predicate_total": None,
                "weighted_gold_coverage": None,
                "weighted_coverage_per_100_words": None,
                "critical_predicate_count": None,
                "critical_covered_count": None,
                "critical_covered_predicate_ids": [],
                "critical_predicate_recall": None,
            }
        )
        return
    weighted_total = sum(weights.values())
    weighted_covered = sum(weight for predicate_id, weight in weights.items() if predicate_id in covered_ids)
    critical_ids = [predicate_id for predicate_id, weight in weights.items() if weight == 3]
    critical_covered = [predicate_id for predicate_id in critical_ids if predicate_id in covered_ids]
    words = int(item.get("word_count", 0))
    item.update(
        {
            "weighted_covered_count": weighted_covered if evaluation_valid else 0,
            "weighted_gold_predicate_total": weighted_total,
            "weighted_gold_coverage": 100.0 * weighted_covered / weighted_total if evaluation_valid and weighted_total else None,
            "weighted_coverage_per_100_words": 100.0 * weighted_covered / words if evaluation_valid and words else None,
            "critical_predicate_count": len(critical_ids),
            "critical_covered_count": len(critical_covered) if evaluation_valid else 0,
            "critical_covered_predicate_ids": critical_covered if evaluation_valid else [],
            "critical_predicate_recall": 100.0 * len(critical_covered) / len(critical_ids) if evaluation_valid and critical_ids else None,
        }
    )


def _comparison_key(baseline_label: str) -> str:
    return f"R_star_final_minus_{baseline_label}"


def _coverage_comparison(rows: list[dict[str, Any]], metric: str, config: dict[str, Any], baseline_label: str) -> dict[str, Any]:
    paired = []
    for row in rows:
        candidates = row.get("candidate_coverage") or {}
        baseline = candidates.get(baseline_label) or {}
        rstar = candidates.get("R_star_final") or {}
        if (
            bool(baseline.get("evaluation_valid", True))
            and bool(rstar.get("evaluation_valid", True))
            and int(baseline.get("gold_predicate_count", 0)) > 0
            and int(rstar.get("gold_predicate_count", 0)) > 0
            and isinstance(baseline.get(metric), (int, float))
            and isinstance(rstar.get(metric), (int, float))
        ):
            paired.append(float(rstar[metric]) - float(baseline[metric]))
    return _paired_comparison(
        paired,
        bootstrap_samples=int(config.get("bootstrap_samples", 2000)),
        permutation_samples=int(config.get("permutation_samples", 5000)),
        seed=int(config.get("random_order_seed", 2026)),
    )


def _paired_comparison(values: list[float], bootstrap_samples: int, permutation_samples: int, seed: int) -> dict[str, Any]:
    if not values:
        return {"mean_delta": None, "bootstrap_95_ci": [None, None], "paired_randomization_p": None, "n": 0}
    observed = mean(values)
    rng = random.Random(seed)
    bootstrap = []
    for _ in range(max(100, bootstrap_samples)):
        bootstrap.append(mean(rng.choice(values) for _ in values))
    bootstrap.sort()
    lower = bootstrap[int(0.025 * (len(bootstrap) - 1))]
    upper = bootstrap[int(0.975 * (len(bootstrap) - 1))]
    extreme = 0
    for _ in range(max(100, permutation_samples)):
        permuted = mean(value if rng.random() < 0.5 else -value for value in values)
        if abs(permuted) >= abs(observed):
            extreme += 1
    return {
        "mean_delta": observed,
        "bootstrap_95_ci": [lower, upper],
        "paired_randomization_p": (extreme + 1) / (max(100, permutation_samples) + 1),
        "n": len(values),
    }


def _mean_numeric(items: list[dict[str, Any]], key: str) -> float | None:
    values = [float(item[key]) for item in items if isinstance(item.get(key), (int, float))]
    return mean(values) if values else None


def _format_number(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.3f}"
