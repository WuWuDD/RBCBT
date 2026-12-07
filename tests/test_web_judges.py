import json
import zipfile

import pytest

from experiments import review_utils as common
from experiments.external_judges import web


def pool(n=20):
    return [{"id": f"source-{index}", "question": f"Exact task {index}", "R_A": f"Direct text {index}",
             "R_star": f"Final text {index}", "gold_answer": "DO_NOT_UPLOAD",
             "explanation_eval": {"old": 99}} for index in range(n)]


def scores(key, a=70, b=90):
    return {"id": key, "A": {dim: a for dim in common.DIMS}, "B": {dim: b for dim in common.DIMS}}


def test_export_blinding_balance_and_verbatim(tmp_path, monkeypatch):
    source = pool()
    monkeypatch.setattr(web, "source_pool", lambda settings: source)
    settings = {"source_results": "reference.jsonl"}
    mapping = web.export(settings, tmp_path)
    with zipfile.ZipFile(tmp_path / "judge_upload.zip") as archive:
        assert set(archive.namelist()) == {"PROMPT.txt", "batch_01.jsonl", "batch_02.jsonl"}
        assert not any("PRIVATE" in name for name in archive.namelist())
        assert "DO_NOT_UPLOAD" not in "".join(archive.read(name).decode() for name in archive.namelist())
    for file in (tmp_path / "UPLOAD_ONLY").glob("batch_*.jsonl"):
        data = common.rows(file)
        assert sum(mapping[row["id"]]["A"] == "R_A" for row in data) == 5
        for row in data:
            assert set(row) == {"id", "task", "A", "B"}
            origin = source[int(row["id"][1:]) - 1]
            assert row["task"] == origin["question"]
            assert row["A"] == origin[mapping[row["id"]]["A"]]
    assert web.export(settings, tmp_path) == mapping
    with pytest.raises(ValueError, match="changed"):
        web.export(settings, tmp_path, batch_size=20)


@pytest.mark.parametrize("text", [
    '{"id":"q001","A":1}',
    '```jsonl\n{"id":"q001","A":1}\n```',
    '[{"id":"q001","A":1}]',
    '{"results":[{"id":"q001","A":1}]}',
])
def test_website_formats(text):
    assert web.parse_document(text) == [{"id": "q001", "A": 1}]


def test_import_conflicts_missing_and_external_overall(tmp_path):
    mapping = {"q001": {"source_id": "one", "A": "R_A", "B": "R_star"},
               "q002": {"source_id": "two", "A": "R_star", "B": "R_A"}}
    common.save_rows(tmp_path / "one.jsonl", [scores("q001"), scores("q002")])
    records, audit = web.import_model(tmp_path, mapping)
    assert records["q001"]["scores"]["R_star"]["overall"] == 90
    assert records["q002"]["scores"]["R_star"]["overall"] == 70
    common.save_rows(tmp_path / "two.jsonl", [scores("q001", b=60)])
    records, audit = web.import_model(tmp_path, mapping)
    assert set(records) == {"q002"}
    assert audit["conflicting_ids"] == audit["missing_ids"] == ["q001"]
    with pytest.raises(ValueError):
        web.validate_record({"id": []}, mapping)


def test_summary_mapping_and_completeness(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "source_pool", lambda settings: pool(2))
    package = tmp_path / "package"
    mapping = web.export({"source_results": "source"}, package, batch_size=2)
    response = tmp_path / "response.jsonl"
    common.save_rows(response, [scores(key, a=80, b=80) for key in mapping])
    result = web.summarize(package, {"model_one": response, "model_two": response}, tmp_path / "summary")
    assert result["common_n"] == 2
    assert result["models"]["model_one"]["per_model_pairs"]["methods"]["R_star"]["overall"] == 80
    assert (tmp_path / "summary/tables.tex").exists()
    (package / "UPLOAD_ONLY/batch_01.jsonl").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        web.summarize(package, {"model": response}, tmp_path / "summary2")


def test_single_json_retains_all_original_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "source_pool", lambda settings: pool(20))
    package = tmp_path / "package"
    web.export({"source_results": "source"}, package)
    output = tmp_path / "all.json"
    tasks = web.single_json(package, output)
    result = json.loads(output.read_text())
    assert set(result) == {"instructions", "tasks"}
    assert len(result["tasks"]) == 20
    assert result["tasks"] == tasks
    assert "q001 through q010" in result["instructions"]
    assert "DO_NOT_UPLOAD" not in output.read_text()
    assert all(set(row) == {"id", "task", "A", "B"} for row in tasks)
