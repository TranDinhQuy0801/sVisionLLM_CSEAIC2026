"""T1 CPU tests: real inputs/prompt/scorer/files and a fake vLLM runtime."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from src.infer import vllm_infer as infer
from src.prompting import load_prompts

REPO_ROOT = Path(__file__).resolve().parents[1]


def jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in records), encoding='utf-8')
    return path


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def md5(path):
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def prediction(raw, finish, completion_tokens, image_count):
    span = [1, 90, *([91] * image_count), 92, 2] if image_count is not None else [1, 2]
    return SimpleNamespace(prompt_token_ids=span, outputs=[SimpleNamespace(
        text=raw, finish_reason=finish, token_ids=list(range(completion_tokens)),
    )])


class FakeVLLM:
    __version__ = 'cpu-test-double'

    def __init__(self, *results):
        self.results = list(results)
        self.calls = []

    def LLM(self, **kwargs):
        self.calls.append(('LLM', kwargs))
        return self

    def SamplingParams(self, **kwargs):
        self.calls.append(('SamplingParams', kwargs))
        return kwargs

    def chat(self, messages, *, sampling_params):
        self.calls.append(('chat', messages, sampling_params))
        return self.results

    def get_tokenizer(self):
        return SimpleNamespace(get_vocab=lambda: dict(zip(infer.IMAGE_TOKEN_MARKERS, (90, 91, 92), strict=True)))


@pytest.fixture
def batch(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    val = tmp_path / 'val' / 'val.jsonl'
    golden = tmp_path / 'golden' / 'golden.jsonl'
    for file, image in ((val, Image.new('L', (19, 11), 0)), (golden, Image.new('RGBA', (9, 7), 'white'))):
        (file.parent / 'images').mkdir(parents=True)
        exif = image.getexif()
        if file == val:
            exif[274] = 6
        image.save(file.parent / 'images' / 'document.png', exif=exif)
    common = {'image': 'images/document.png', 'domain': 'bien_nhan_dat_coc', 'difficulty': 'easy'}
    a = dict(common, sample_id='val_p1', task=infer.PART1, source='synth_v1',
             schema_json='{"deposit_amount":"string | null"}', ground_truth_json='{"deposit_amount":"NEVER_SEND_ANSWER"}')
    b = dict(common, sample_id='golden_p2', task=infer.PART2, source='golden',
             schema_json=None, ground_truth_json='{"x":"NEVER_SEND_ANSWER"}')
    jsonl(val, [a])
    jsonl(golden, [b])
    system = tmp_path / 'system.txt'
    system.write_bytes('Prompt thử nghiệm\r\nDòng thứ hai\r\n'.encode('utf-8'))
    out = tmp_path / 'out' / 't1.jsonl'
    argv = ['--model', 'Qwen/Qwen3-VL-2B-Instruct', '--data', str(val), '--data', str(golden),
            '--system', str(system), '--temperature', '0', '--top_p', '1', '--max_tokens', '2048', '--out', str(out)]
    return val, golden, system, out, argv


def test_t1_cli_end_to_end_with_fake_engine(batch, monkeypatch, capsys):
    val, golden, system, out, argv = batch
    raw_a = '  ```json\n{"deposit_amount":"20.000.000 đ"}\n```\n'
    raw_b = '{"partial":'
    runtime = FakeVLLM(prediction(raw_a, 'stop', 11, 256), prediction(raw_b, 'length', 2048, 1024))
    monkeypatch.setattr(infer, 'load_vllm', lambda: runtime)
    assert infer.main(argv) == 0
    assert '2 predictions' in capsys.readouterr().out
    assert [call[0] for call in runtime.calls] == ['LLM', 'SamplingParams', 'chat']
    assert runtime.calls[0][1] == {'model': 'Qwen/Qwen3-VL-2B-Instruct', 'limit_mm_per_prompt': {'image': 1},
                                  'max_model_len': 4096, 'dtype': 'auto'}
    sampling = {'temperature': 0.0, 'top_p': 1.0, 'max_tokens': 2048}
    assert runtime.calls[1][1] == runtime.calls[2][2] == sampling
    a, b = runtime.calls[2][1]
    shared = load_prompts()
    for message in (a, b):
        assert [m['role'] for m in message] == ['system', 'user']
        assert message[0]['content'][0]['text'] == 'Prompt thử nghiệm\nDòng thứ hai'
        assert [part['type'] for part in message[1]['content']] == ['image_pil', 'text']
        assert 'NEVER_SEND_ANSWER' not in repr(message)
    a_image, b_image = (message[1]['content'][0]['image_pil'] for message in (a, b))
    assert a_image.mode == b_image.mode == 'RGB'
    assert a_image.size == (11, 19)  # EXIF rotated once, not enlarged by the training loader.
    assert b_image.size == (9, 7)
    assert a[1]['content'][1]['text'] == shared['user_part1'].replace('{schema}', '{"deposit_amount": "string | null"}')
    assert b[1]['content'][1]['text'] == shared['user_part2']
    meta = json.loads(out.with_suffix('.meta.json').read_bytes())
    rate = meta['seconds_per_image']
    assert read_jsonl(out) == [
        {'sample_id': 'val_p1', 'task': infer.PART1, 'raw': raw_a, 'pred': {'deposit_amount': '20.000.000 đ'},
         'valid_json': True, 'pure_json': False, 'finish_reason': 'stop', 'n_output_tokens': 11, 'latency_s': rate},
        {'sample_id': 'golden_p2', 'task': infer.PART2, 'raw': raw_b, 'pred': {},
         'valid_json': False, 'pure_json': False, 'finish_reason': 'length', 'n_output_tokens': 2048, 'latency_s': rate},
    ]
    assert meta['model'] == 'Qwen/Qwen3-VL-2B-Instruct'
    assert meta['system_prompt_path'] == str(system) and meta['system_prompt_md5'] == md5(system)
    assert meta['data_files'] == [{'path': str(p), 'md5': md5(p)} for p in (val, golden)]
    assert meta['sampling_params'] == sampling and meta['vllm_version'] == FakeVLLM.__version__
    assert meta['latency_method'] == 'batch_chat_wall_time_divided_by_num_samples'
    assert meta['num_samples'] == 2 and meta['total_wall_time_s'] >= 0
    assert rate == meta['total_wall_time_s'] / meta['num_samples']
    assert meta['image_tokens_by_sample'] == {'val_p1': 256, 'golden_p2': 1024}


def test_limit_applies_across_files_and_defaults_to_team_system_prompt(batch, monkeypatch):
    _, _, _, out, argv = batch
    index = argv.index('--system')
    del argv[index:index + 2]
    runtime = FakeVLLM(prediction('{}', 'stop', 1, 1))
    monkeypatch.setattr(infer, 'load_vllm', lambda: runtime)
    assert infer.main(argv + ['--limit', '1']) == 0
    assert [row['sample_id'] for row in read_jsonl(out)] == ['val_p1']
    assert runtime.calls[-1][1][0][0]['content'][0]['text'] == load_prompts()['system']
    assert json.loads(out.with_suffix('.meta.json').read_bytes())['image_tokens_by_sample'] == {'val_p1': None}


@pytest.mark.parametrize(('change', 'message'), [
    ({'sample_id': 'val_p1'}, 'duplicate sample_id'),
    ({'task': 'part3'}, 'unknown task'),
    ({'schema_json': '{}'}, 'requires schema_json: null'),
    ({'task': infer.PART1, 'schema_json': '{}oops'}, 'needs a JSON object'),
    ({'image': 'images/missing.png'}, 'cannot open image'),
])
def test_rejects_invalid_input_before_loading_runtime(batch, change, message):
    _, golden, _, out, argv = batch
    row, = read_jsonl(golden)
    jsonl(golden, [row | change])
    runtime = FakeVLLM()
    with pytest.raises(ValueError, match=message):
        infer.run(infer.make_parser().parse_args(argv), runtime=runtime)
    assert not runtime.calls
    assert not out.exists() and not out.with_suffix('.meta.json').exists()


@pytest.mark.parametrize(('results', 'error'), [
    ([], 'returned 0 responses for 2 records'),
    ([SimpleNamespace(outputs=[]), SimpleNamespace(outputs=[])], 'expected exactly one text completion'),
])
def test_incomplete_runtime_response_does_not_write_success_files(batch, results, error):
    _, _, _, out, argv = batch
    with pytest.raises(RuntimeError, match=error):
        infer.run(infer.make_parser().parse_args(argv), runtime=FakeVLLM(*results))
    assert not out.exists() and not out.with_suffix('.meta.json').exists()


def test_existing_metadata_is_not_overwritten(batch):
    _, _, _, out, argv = batch
    out.parent.mkdir()
    out.with_suffix('.meta.json').write_text('keep', encoding='utf-8')
    with pytest.raises(FileExistsError):
        infer.run(infer.make_parser().parse_args(argv), runtime=FakeVLLM())
    assert out.with_suffix('.meta.json').read_text(encoding='utf-8') == 'keep'
    assert not out.exists()


@pytest.mark.parametrize(('token_ids', 'count'), [
    ([91, 91], None),  # Shape/tokenizer not recognized, no measurement.
    ([90, 91, 92], None),  # Placeholder not expanded.
    ([6, 90, 91, 91, 92, 7], 2),  # Expanded span exists; do not clamp to target.
    ([91, 90, 91, 91, 92], None),  # Ambiguous use of image-pad marker.
])
def test_image_token_measurement(token_ids, count):
    assert infer.count_image_tokens(token_ids, (90, 91, 92)) == count
