from src.main import _sanitize_run_name, _unique_run_dir


def test_sanitize_run_name_preserves_readable_name() -> None:
    assert _sanitize_run_name("entailmentbank task2 / 100") == "entailmentbank_task2_100"


def test_unique_run_dir_reuses_requested_name_for_overwrite(tmp_path) -> None:
    existing = tmp_path / "entailmentbank_task2_100"
    existing.mkdir()
    assert _unique_run_dir(tmp_path, "entailmentbank_task2_100") == existing
