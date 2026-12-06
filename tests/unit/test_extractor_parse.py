import json

import pytest

from src.graph.extractor import parse_json_object


def test_plain_object():
    empty = {"entities": [], "relationships": []}
    assert parse_json_object('{"entities": [], "relationships": []}') == empty


def test_fenced_object():
    text = '```json\n{"entities": [{"name": "CISO"}]}\n```'
    assert parse_json_object(text)["entities"][0]["name"] == "CISO"


def test_text_after_the_object_is_ignored():
    # The worker log showed "Extra data: line 45 column 1" for replies like this.
    text = '{"entities": [], "relationships": []}\n\nNote: no dates were found.'
    assert parse_json_object(text) == {"entities": [], "relationships": []}


def test_no_object_raises():
    with pytest.raises(json.JSONDecodeError):
        parse_json_object("I could not find any entities.")
