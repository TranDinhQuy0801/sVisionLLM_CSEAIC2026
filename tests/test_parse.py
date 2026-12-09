"""BTC recovery and the T1 whole-output JSON check are intentionally separate."""
import pytest

from src.eval.scorer import parse_model_output
from src.infer.vllm_infer import is_pure_json


@pytest.mark.parametrize(("raw", "btc_ok", "pure"), [
    pytest.param('{"a":1}', True, True, id="object"),
    pytest.param(' \n{}\t', True, True, id="empty-object"),
    pytest.param('', False, False, id="empty-text"),
    pytest.param('không phải JSON', False, False, id="prose"),
    pytest.param('{"a":1', False, False, id="truncated"),
    pytest.param('```json\n{"a":1}\n```', True, False, id="fenced"),
    pytest.param('<think>thinking</think>{"a":1}', True, False, id="think"),
    pytest.param('prefix {"a":1} suffix', True, False, id="surrounding-prose"),
    pytest.param('{"a":1}{"b":2}', False, False, id="two-objects"),
    pytest.param('[{"a":1}]', True, False, id="array-with-object"),
    pytest.param('[]', False, False, id="array"),
])
def test_parser_flags(raw, btc_ok, pure):
    parsed, valid = parse_model_output(raw)
    assert isinstance(parsed, dict)
    assert valid is btc_ok
    assert is_pure_json(raw) is pure
    if not valid:
        assert parsed == {}
