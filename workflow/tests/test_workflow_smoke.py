"""工作流烟雾測試：不需模型權重、GPU 或 FFmpeg，只驗證純文字與路徑邏輯。

normalize_text 使用 Windows 的 LCMapStringEx，因此本檔案必須在 Windows 上執行。
"""

import sys

import pytest

if sys.platform != "win32":
    pytest.skip("工作流的繁簡轉換使用 Windows API，僅在 Windows 執行", allow_module_level=True)

import workflow
from app.manuscript import (
    continuation_gap,
    format_script,
    group_paragraph,
    last_mark,
    normalize_text,
    prepare_groups,
    spoken_length,
    split_retry,
)
from app.runtime import safe_name


def test_normalize_text_casefolds_and_strips_punctuation():
    assert normalize_text("Hello 世界！") == "hello世界"


def test_normalize_text_simplifies_traditional():
    assert normalize_text("科技時代") == normalize_text("科技时代")


def test_spoken_length_counts_alnum_only():
    assert spoken_length("你好，world！") == 7


def test_last_mark_ignores_closing_quotes():
    assert last_mark("他說「好。」") == "。"
    assert last_mark("真的嗎") == "嗎"


def test_format_script_uses_headings_as_sections():
    text = "# 第一章\n第一句。第二句。\n\n# 第二章\n第三句。"
    paragraphs = format_script(text)
    assert [section for section, _ in paragraphs] == [1, 2]
    assert paragraphs[0][1] == "第一句。第二句。"


def test_format_script_strips_markdown_emphasis():
    assert format_script("這是**重點**與 `程式`。")[0][1] == "這是重點與 程式。"


def test_prepare_groups_preserves_all_characters():
    text = "科技時代的主人。我們一起來看看。"
    groups = prepare_groups(text)
    assert "".join(group["text"] for group in groups) == text
    assert [group["id"] for group in groups] == list(range(1, len(groups) + 1))


def test_prepare_groups_rejects_heading_only_script():
    with pytest.raises(ValueError):
        prepare_groups("# 只有標題\n## 另一個標題")


def test_prepare_groups_marks_repeated_word_focus():
    groups = prepare_groups("自由很重要。自由需要代價。自由不是免費的。")
    assert any(group["focus"] for group in groups)


def test_group_paragraph_respects_char_limit():
    rows = [{"text": f"第{index}句。", "chars": 20, "gap_after_s": 0.3} for index in range(6)]
    for chunk in group_paragraph(rows):
        assert sum(row["chars"] for row in chunk) <= 53


def test_split_retry_keeps_short_group_intact():
    group = {"text": "很短的一句。", "chars": 6}
    assert split_retry(group) == ["很短的一句。"]


CADENCE = {"within_phrase_s": 0.14, "clause_s": 0.21, "sentence_s": 0.36,
           "paragraph_s": 0.55, "section_s": 0.79}


def _group(text, section=1, paragraph=1):
    return {"text": text, "section": section,
            "rows": [{"text": text, "paragraph": paragraph, "gap_after_s": 0.3}]}


def test_continuation_gap_crosses_section():
    assert continuation_gap(_group("甲。", 1), _group("乙。", 2), CADENCE) == CADENCE["section_s"]


def test_continuation_gap_question_is_longer():
    plain = continuation_gap(_group("甲。"), _group("乙。"), CADENCE)
    question = continuation_gap(_group("甲？"), _group("乙。"), CADENCE)
    assert question > plain


@pytest.mark.parametrize("value,expected", [("90", 90.0), ("02:34", 154.0), ("00:02:34", 154.0)])
def test_timestamp_parses_formats(value, expected):
    assert workflow.timestamp(value) == expected


@pytest.mark.parametrize("value", ["abc", "00:99:00", "-1", "1:2:3:4"])
def test_timestamp_rejects_invalid(value):
    import argparse

    with pytest.raises(argparse.ArgumentTypeError):
        workflow.timestamp(value)


def test_safe_name_accepts_normal_name():
    assert safe_name("  Agent主講者  ") == "Agent主講者"


@pytest.mark.parametrize("value", ["", "..", "a/b", "CON", "x" * 71, "bad:name"])
def test_safe_name_rejects_invalid(value):
    with pytest.raises(ValueError):
        safe_name(value)


def test_bounded_int_enforces_range():
    import argparse

    parse = workflow.bounded_int(1, 32)
    assert parse("8") == 8
    with pytest.raises(argparse.ArgumentTypeError):
        parse("33")


def test_arguments_requires_command():
    with pytest.raises(SystemExit):
        workflow.arguments([])


def test_arguments_speak_needs_manuscript():
    with pytest.raises(SystemExit):
        workflow.arguments(["speak", "--profile", "Agent主講者"])


def test_arguments_speak_accepts_text():
    args = workflow.arguments(["speak", "--profile", "Agent主講者", "--text", "你好"])
    assert args.command == "speak"
    assert args.text == "你好"
    assert args.device == "auto"
