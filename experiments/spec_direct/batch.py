"""Run the specification-direct experiment on all paper datasets or one."""

from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys

from experiments.spec_direct.run import DATASET_NAMES, PROJECT_ROOT


def run_name(dataset: str, limit: int, tag: str = "") -> str:
    if limit <= 0:
        raise ValueError("--limit must be positive")
    if tag and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", tag):
        raise ValueError("--tag may contain only letters, digits, underscore, hyphen, and period")
    return f"{dataset}_{limit}" + (f"_{tag}" if tag else "")


def command_for(
    dataset: str, limit: int, stage: str, config: str,
    tag: str = "", resume: bool = True,
) -> list[str]:
    command = [
        sys.executable, "-m", "experiments.spec_direct.run",
        "--config", config, "--dataset", dataset,
        "--limit", str(limit), "--run-name", run_name(dataset, limit, tag),
        "--stage", stage,
    ]
    if resume and stage != "validate":
        command.append("--resume")
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("all", *DATASET_NAMES), default="all")
    parser.add_argument("--limit", type=int, required=True, help="First N eligible source instances per dataset")
    parser.add_argument("--stage", choices=("validate", "generate", "judge", "coverage", "summarize", "all"), default="all")
    parser.add_argument("--config", default="experiments/spec_direct/config.yaml")
    parser.add_argument("--tag", default="", help="Optional suffix for a separate run version")
    parser.add_argument("--no-resume", action="store_true", help="Rewrite result files; LLM cache may still be reused")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    args = parser.parse_args()

    if args.limit <= 0:
        parser.error("--limit must be positive")
    try:
        datasets = DATASET_NAMES if args.dataset == "all" else (args.dataset,)
        commands = [
            command_for(dataset, args.limit, args.stage, args.config, args.tag, not args.no_resume)
            for dataset in datasets
        ]
    except ValueError as exc:
        parser.error(str(exc))

    for dataset, command in zip(datasets, commands):
        print(f"[{dataset}] {shlex.join(command)}", flush=True)
        if args.dry_run:
            continue
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)
        print(f"[{dataset}] finished", flush=True)


if __name__ == "__main__":
    main()
