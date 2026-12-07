import sys

import pytest

from experiments.spec_direct.batch import command_for, run_name


def test_default_name_includes_dataset_and_limit():
    assert run_name("hover", 20) == "hover_20"
    assert run_name("musique_4hop", 200, "prompt_v2") == "musique_4hop_200_prompt_v2"


def test_name_rejects_invalid_input():
    with pytest.raises(ValueError, match="positive"):
        run_name("hover", 0)
    with pytest.raises(ValueError, match="--tag"):
        run_name("hover", 20, "../other")


def test_command_uses_current_python_and_resume():
    command = command_for("proofwriter", 20, "all", "experiments/spec_direct/config.yaml")
    assert command[0] == sys.executable
    assert command[command.index("--dataset") + 1] == "proofwriter"
    assert command[command.index("--run-name") + 1] == "proofwriter_20"
    assert "--resume" in command
    validate = command_for("proofwriter", 20, "validate", "experiments/spec_direct/config.yaml")
    assert "--resume" not in validate
