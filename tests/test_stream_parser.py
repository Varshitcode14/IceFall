"""Offline unit tests for Phase 3: IncrementalCommandParser early dispatch."""

from src.inference.stream_parser import IncrementalCommandParser


def test_parser_emits_immediately_before_trailing_text():
    parser = IncrementalCommandParser(frame_id=7, intent_version=3)
    chunks = [
        'Sure! {"act',
        'ion": "click", ',
        '"x": 420, "y": 310}',
        ' and now I am still streaming lots of trailing explanation...',
    ]
    seen = []
    for i, ch in enumerate(chunks):
        cmds = parser.feed(ch)
        if cmds:
            seen.append((i, cmds))

    # Must dispatch on chunk index 2 (the instant '}' arrives), NOT after chunk 3
    assert len(seen) == 1
    chunk_idx, cmds = seen[0]
    assert chunk_idx == 2
    assert len(cmds) == 1
    assert cmds[0].action == "click"
    assert cmds[0].x == 420
    assert cmds[0].y == 310
    assert cmds[0].frame_id == 7
    assert cmds[0].intent_version == 3


def test_parser_handles_multiple_commands_and_escaped_braces():
    parser = IncrementalCommandParser(frame_id=1, intent_version=1)
    stream = (
        '```json\n'
        '{"action":"type","text":"hello } \\"world\\""}\n'
        '{"action":"click","x":100,"y":200}\n'
        '```'
    )
    all_cmds = []
    for ch in stream:
        all_cmds.extend(parser.feed(ch))

    assert len(all_cmds) == 2
    assert all_cmds[0].action == "type"
    assert all_cmds[0].text == 'hello } "world"'
    assert all_cmds[1].action == "click"
    assert (all_cmds[1].x, all_cmds[1].y) == (100, 200)
