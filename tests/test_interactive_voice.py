"""Offline unit tests for interactive voice agent tools."""

from scripts.run_interactive_voice import execute_tool


def test_interactive_tools_dry_run():
    msg, done = execute_tool("focus_window", {"title": "Chrome"}, 1920, 1080, dry_run=True)
    assert done is False and "[DRY-RUN]" in msg

    msg, done = execute_tool("scroll", {"amount": -400}, 1920, 1080, dry_run=True)
    assert done is False and "scroll(-400)" in msg

    msg, done = execute_tool("press_key", {"key": "ctrl+t"}, 1920, 1080, dry_run=True)
    assert done is False and "ctrl+t" in msg

    msg, done = execute_tool("done", {"summary": "ok"}, 1920, 1080, dry_run=True)
    assert done is True and msg == "ok"
