"""Tests for JSON parser."""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.llm.json_utils import JSONParseError, extract_json


def test_extract_strict_json_array():
    result = extract_json('[{"name": "A"}]')
    assert isinstance(result, list)
    assert result[0]["name"] == "A"


def test_extract_markdown_codeblock():
    text = 'Here is output:\n```json\n{"title": "Test"}\n```'
    result = extract_json(text)
    assert result["title"] == "Test"


def test_extract_json_with_surrounding_text():
    text = 'Some text before [{"a": 1}] and after'
    result = extract_json(text)
    assert result == [{"a": 1}]


def test_extract_json_fails():
    with pytest.raises(JSONParseError):
        extract_json("not json at all")
