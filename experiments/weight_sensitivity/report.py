"""Readable Markdown/LaTeX reports with explicit statistical and causal scope."""

from __future__ import annotations


def number(value):
    return f"{value:.2f}"


def interval(entry, scale=1, digits=2):
    return f"{entry['mean']*scale:.{digits}f} [{entry['ci95'][0]*scale:.{digits}f}, {entry['ci95'][1]*scale:.{digits}f}]"


def latex(value):
    return str(value).replace("_", r"\_").replace("%", r"\%")


def make_tables(summary):
    schemes, audit = summary["schemes"], summary["input_audit"]
    primary = [item for item in schemes if item["family"] == "primary"]
    lines = ["# Predicate-Selection Weight Sensitivity", "",
             "**Scope: fixed-candidate-pool, frozen-score, offline sensitivity analysis.**",
             "This is not an end-to-end regeneration or an explanation-quality/coverage experiment.", "",
             "## Integrity and Replay", "",
             f"- Analysis N: {summary['n']}; valid eligible source records: {audit['valid_eligible_records']}.",
             f"- Original final selections reproduced: {audit['baseline_final_replay_matches']}/{audit['valid_eligible_records']}.",
             f"- Original ordered refinement inputs reproduced: {audit['baseline_refinement_input_replay_matches']}/{audit['valid_eligible_records']}.",
             f"- Source-marked ineligible rows: {len(audit['excluded_source_rows'])}; artifact failures: {len(audit['eligible_artifact_failures'])}.",
             f"- Singleton saved selection pools: {summary['pool_diagnostics']['singleton_pool_n']} (reported separately, not evidence that weights never matter).",
             f"- Mean pairwise source overlap within multi-candidate pools: {summary['pool_diagnostics']['pool_pairwise_source_jaccard_macro']} (macro-average across instances; absent if all pools are singletons).",
             "- Historical gate pools are frozen. Missing historical gate-protocol labels remain missing; current code does not backfill them.",
             "- No gold propositions, answers, judge scores, or human preferences are used for selection. API calls: 0.", "",
             "## Primary Weight Settings", "",
             "Dimension order: importance / sufficiency / connectivity / non-redundancy / conciseness.", "",
             "| Setting | Weights |", "| --- | --- |"]
    for item in primary:
        lines.append(f"| {item['label']} | {' / '.join(number(w) for w in item['weights'])} |")
    lines += ["", "## Primary Sensitivity Results", "",
              "Intervals are instance-bootstrap 95% intervals (including paired predicate-count differences), not uncertainty over new LLM generations.", "",
              "| Setting | Winner changed % [CI] | Source Jaccard [CI] | Predicates | Delta predicates [CI] | Size/raw % | Size/prepared % | Refinement inputs changed % |",
              "| --- | --- | --- | ---: | --- | ---: | ---: | ---: |"]
    for item in primary:
        stat = item["summary"]
        lines.append("| " + " | ".join([item["label"], interval(stat["winner_changed"], 100),
            interval(stat["source_jaccard"], digits=3), number(stat["predicate_count"]["mean"]),
            interval(stat["predicate_count_delta"]), number(100*stat["size_ratio_full_raw"]["mean"]),
            number(100*stat["size_ratio_prepared"]["mean"]), number(100*stat["screening_order_changed"]["mean"])]) + " |")
    lines += ["", "## One-Factor Perturbations", "",
              "Multiply one original weight by 0.75 or 1.25, then renormalize all five. These are relative perturbations, not percentage-point changes.", "",
              "| Perturbation | Winner changed % | Source Jaccard | Predicates | Refinement inputs changed % |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for item in schemes:
        if item["family"] != "one_factor":
            continue
        stat = item["summary"]
        lines.append(f"| {item['label']} | {100*stat['winner_changed']['mean']:.2f} | {stat['source_jaccard']['mean']:.3f} | {stat['predicate_count']['mean']:.2f} | {100*stat['screening_order_changed']['mean']:.2f} |")
    lines += ["", "## Random Weight Stress Tests", "",
              "Each row summarizes a fixed number of sampled weight vectors over the SAME instances. The 5th/95th percentiles describe weight-vector variability; they are NOT confidence intervals.", "",
              "| Weight family | Draws | Mean winner changed % | Weight P05--P95 % | Mean source Jaccard | Mean Size/raw % |",
              "| --- | ---: | ---: | --- | ---: | ---: |"]
    for name, item in summary["random_sensitivity"].items():
        stat = item["distributions"]
        change = stat["winner_changed"]
        lines.append(f"| {name} | {item['draws']} | {100*change['mean']:.2f} | [{100*change['p05']:.2f}, {100*change['p95']:.2f}] | {stat['source_jaccard']['mean']:.3f} | {100*stat['size_ratio_full_raw']['mean']:.2f} |")
    lines += ["", "## Reading the Results", "",
              "- Winner change means a different stored candidate ID. Two different candidates may still cover exactly the same source IDs.",
              "- Source Jaccard compares sets of P_raw provenance IDs; it is not gold coverage, semantic similarity, or predicate precision/recall.",
              "- High selected-source overlap can partly reflect high overlap already present among the candidate sets. candidate_pairwise_overlap.csv and pool_diagnostics contextualize this; do not attribute it solely to the weighting mechanism.",
              "- Exact semantic-graph identity compares content, type, provenance, and dependency provenance, ignoring candidate-local predicate IDs. It does not treat paraphrases as equivalent.",
              "- Size/raw uses the complete saved raw-record count. Size/prepared uses the sliced/merged selector-input count. Both are per-instance ratios, macro-averaged.",
              "- Utility margins and selected criterion averages describe the frozen internal evaluator, not independent evidence of final explanation quality.",
              "- If ordered screening top-two inputs change, the original refinement candidate would need regeneration for an end-to-end claim. Here it remains in the fixed pool and the change is explicitly counted.",
              "- All settings, including unfavorable or highly sensitive ones, are retained. No setting is selected using gold or final judge outcomes.",
              "- Local random tests multiply each original weight independently by U(1-r,1+r), then normalize. They do not uniformly sample a metric ball.",
              "- Global Dirichlet sampling and the two-dimensional grid are broad stress tests, not assertions that extreme weights are reasonable deployment choices.", "",
              "## Statistical and Reproduction Details", "",
              f"Bootstrap resamples: {summary['statistics']['bootstrap_samples']}; NumPy PCG64 seed: {summary['statistics']['seed']}. The same instance-resampling indices are reused for all named settings.",
              "Random-weight sampling uses seed+1 and a separate RNG stream. No p-values are computed for internal utility or stability summaries.",
              "See manifest.json for hashes, source_snapshot.jsonl for exact replay inputs, per_instance.jsonl for every named-setting decision, and candidate_scores.csv for all frozen five-dimensional scores.",
              "See changed_cases.jsonl for ALL changed primary-profile cases, not a hand-selected success subset. Replay audit precedes analysis and aborts on any eligible artifact failure.", ""]
    tex = [r"\begin{table*}[t]", r"\centering\small", r"\begin{tabular}{lrrrrrr}", r"\hline",
           r"Weights & Changed (\%) & Source Jaccard & $|P_{ess}|$ & $\Delta |P_{ess}|$ & Size/raw (\%) & Plan inputs changed (\%) \\", r"\hline"]
    for item in primary:
        stat = item["summary"]
        tex.append(" & ".join([latex(item["label"]), number(100*stat["winner_changed"]["mean"]),
            f"{stat['source_jaccard']['mean']:.3f}", number(stat["predicate_count"]["mean"]),
            interval(stat["predicate_count_delta"]), number(100*stat["size_ratio_full_raw"]["mean"]),
            number(100*stat["screening_order_changed"]["mean"])]) + r" \\")
    tex += [r"\hline", r"\end{tabular}",
            r"\caption{Fixed-candidate-pool weight sensitivity on " + str(summary["n"]) + r" EntailmentBank instances. Candidate sets, evaluator scores, and historical gate pools are frozen. Changed denotes a different selected candidate from the original weights. Source Jaccard compares provenance IDs, not gold coverage. Size/raw is the macro-average selected-predicate/full-raw-record ratio. Bracketed intervals for paired count changes use " + str(summary["statistics"]["bootstrap_samples"]) + r" instance-bootstrap resamples (seed " + str(summary["statistics"]["seed"]) + r"). Changed ordered refinement inputs indicate that end-to-end regeneration would be needed; the present analysis does not rerun refinement or explanations.}",
            r"\label{tab:weight-sensitivity}", r"\end{table*}", ""]
    return "\n".join(lines), "\n".join(tex)
