"""Offline unit tests for run_reliable safe tools."""

from pathlib import Path

from scripts.run_reliable import execute_tool, is_safe_shell_command


def test_shell_safety_filter():
    assert is_safe_shell_command("g++ skydive-demo.cpp -o skydive-demo.exe && .\\skydive-demo.exe") is True
    assert is_safe_shell_command("rm -rf /") is False
    assert is_safe_shell_command("shutdown /s") is False


def test_write_file_and_run_shell_dry_run():
    msg, stop = execute_tool(
        "write_file",
        {"path": "test_pal.cpp", "content": "int main() { return 0; }"},
        1920,
        1080,
        dry_run=True,
    )
    assert stop is False
    assert "[DRY-RUN]" in msg

    done_msg, done_stop = execute_tool("done", {"summary": "all good"}, 1920, 1080, dry_run=True)
    assert done_stop is True
    assert done_msg == "all good"
