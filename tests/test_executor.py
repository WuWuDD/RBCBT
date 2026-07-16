from src.codegen.executor import execute_code


def test_execute_code_success() -> None:
    result = execute_code("x = 2\ny = 3\nanswer = x + y\n")
    assert result.success
    assert result.answer == 5


def test_execute_code_blocks_open() -> None:
    result = execute_code("answer = open('/tmp/x').read()\n")
    assert not result.success
    assert "Blocked call" in (result.error or "")


def test_execute_code_requires_answer() -> None:
    result = execute_code("x = 1\n")
    assert not result.success
    assert "answer" in (result.error or "")

