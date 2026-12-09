"""T1: run a vLLM chat batch and export predictions for src.eval.score."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections.abc import Mapping
from importlib import import_module
from pathlib import Path

from PIL import Image, ImageOps

from src.eval.scorer import parse_model_output
from src.prompting import build_messages, load_prompts, load_records

PART1 = "part1_schema_guided"
PART2 = "part2_schema_induction"
IMAGE_TOKEN_MARKERS = ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local model directory or Hugging Face ID")
    parser.add_argument("--data", required=True, action="append", type=Path, help="A JSONL input; repeat for multiple files")
    parser.add_argument("--system", type=Path, default=Path("prompts/system.txt"))
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max_model_len", type=int, default=4096,
                        help="ngữ cảnh tối đa của engine; ảnh (≤1024) + prompt + max_tokens phải lọt vào (dùng 8192 khi max_tokens 4096)")
    parser.add_argument("--limit", type=int, help="Total records in input order, not per file")
    return parser


def is_pure_json(raw: str) -> bool:
    """The T1 check: parse the whole string without the BTC parser's recovery."""
    try:
        return isinstance(json.loads(raw.strip()), dict)
    except (ValueError, RecursionError):
        return False


def read_inputs(paths: list[Path], limit: int | None) -> list[dict]:
    records = []
    seen = set()
    for path in paths:
        try:
            rows = load_records(path)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Cannot read records in {path}: {exc}") from exc
        if not rows:
            raise ValueError(f"No records in {path}")
        for index, row in enumerate(rows, 1):
            sample_id = row.get("sample_id")
            if not isinstance(sample_id, str) or not sample_id.strip():
                raise ValueError(f"{path}, record {index}: missing or invalid sample_id")
            if sample_id in seen:
                raise ValueError(f"{path}: duplicate sample_id {sample_id!r}; check for overlapping data (e.g. golden in val)")
            seen.add(sample_id)
            task = row.get("task")
            if task == PART1:
                try:
                    valid_schema = isinstance(json.loads(row["schema_json"]), dict)
                except (KeyError, TypeError, ValueError, RecursionError):
                    valid_schema = False
                if not valid_schema:
                    raise ValueError(f"{path}: {sample_id} needs a JSON object encoded as a string in schema_json")
            elif task == PART2:
                if "schema_json" not in row or row["schema_json"] is not None:
                    raise ValueError(f"{path}: {sample_id} requires schema_json: null for Part 2")
            else:
                raise ValueError(f"{path}: {sample_id} has unknown task {task!r}")
            records.append(row)
    return records[:limit]


def prepare_messages(record: dict, prompts: dict) -> list[dict]:
    """Do not call the training image loader, which also resizes the image."""
    try:
        with Image.open(record["_image_path"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError) as exc:
        raise ValueError(f"{record['sample_id']}: cannot open image {record['_image_path']}: {exc}") from exc
    messages = build_messages(record, image, prompts, with_answer=False)
    for message in messages:
        for i, part in enumerate(message["content"]):
            if part["type"] == "image":
                message["content"][i] = {"type": "image_pil", "image_pil": part["image"]}
    return messages


def load_vllm():
    # Import only after input validation; CPU tests and --help do not need vLLM.
    try:
        return import_module("vllm")
    except ImportError as exc:
        raise RuntimeError("vLLM is unavailable; use the separate vLLM environment for this run") from exc



def vision_marker_ids(engine) -> tuple[int, int, int] | None:
    get_tokenizer = getattr(engine, "get_tokenizer", None)
    if not callable(get_tokenizer):
        return None
    get_vocab = getattr(get_tokenizer(), "get_vocab", None)
    if not callable(get_vocab):
        return None
    vocab = get_vocab()
    if not isinstance(vocab, Mapping) or not all(marker in vocab for marker in IMAGE_TOKEN_MARKERS):
        return None
    start, image, end = (vocab[marker] for marker in IMAGE_TOKEN_MARKERS)
    if not all(type(token) is int for token in (start, image, end)) or len({start, image, end}) != 3:
        return None
    return start, image, end


def count_image_tokens(token_ids, markers: tuple[int, int, int] | None) -> int | None:
    """Count Qwen image-pad IDs only in one expanded vision span, or report unmeasured."""
    if token_ids is None or markers is None:
        return None
    start, image, end = markers
    ids = list(token_ids)
    if ids.count(start) != 1 or ids.count(end) != 1:
        return None
    span = ids[ids.index(start) + 1 : ids.index(end)]
    if not span or any(token_id != image for token_id in span) or ids.count(image) != len(span):
        return None
    # A single marker can be an unexpanded placeholder, not a usable measurement.
    return len(span) if len(span) > 1 else None


def make_predictions(records: list[dict], results: list, seconds_per_image: float) -> list[dict]:
    if len(records) != len(results):
        raise RuntimeError(f"vLLM returned {len(results)} responses for {len(records)} records")
    predictions = []
    # LLM.chat documents that response order matches input conversation order.
    for record, result in zip(records, results, strict=True):
        if len(result.outputs) != 1 or not isinstance(result.outputs[0].text, str):
            raise RuntimeError(f"{record['sample_id']}: expected exactly one text completion from vLLM")
        completion = result.outputs[0]
        pred, valid = parse_model_output(completion.text)
        predictions.append({
            "sample_id": record["sample_id"],
            "task": record["task"],
            "raw": completion.text,
            "pred": pred,
            "valid_json": valid,
            "pure_json": is_pure_json(completion.text),
            "finish_reason": completion.finish_reason,
            "n_output_tokens": len(completion.token_ids),
            "latency_s": seconds_per_image,
        })
    return predictions


def file_digest(path: Path) -> str:
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def write_outputs(path: Path, meta_path: Path, predictions: list[dict], metadata: dict) -> None:
    artifacts = (
        (path, "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in predictions)),
        (meta_path, json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        for target, text in artifacts:
            with target.open("x", encoding="utf-8", newline="\n") as handle:
                created.append(target)
                handle.write(text)
    except OSError:
        for target in reversed(created):
            target.unlink(missing_ok=True)
        raise


def run(args: argparse.Namespace, *, runtime=None) -> dict:
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        raise ValueError("--temperature must be finite and non-negative")
    if not 0 < args.top_p <= 1 or args.max_tokens <= 0:
        raise ValueError("--top_p must be in (0, 1] and --max_tokens must be positive")
    if args.out.suffix != ".jsonl":
        raise ValueError("--out must end in .jsonl")
    meta_path = args.out.with_suffix(".meta.json")
    for target in (args.out, meta_path):
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Output already exists; choose a new --out: {target}")
    records = read_inputs(args.data, args.limit)
    if not records:
        raise ValueError("No input records")
    prompts = load_prompts()
    system_bytes = args.system.read_bytes()
    prompts["system"] = system_bytes.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not prompts["system"]:
        raise ValueError(f"Empty system prompt: {args.system}")
    data_files = [{"path": str(p), "md5": file_digest(p)} for p in args.data]
    conversations = [prepare_messages(record, prompts) for record in records]

    runtime = load_vllm() if runtime is None else runtime
    engine_args = {"limit_mm_per_prompt": {"image": 1}, "max_model_len": getattr(args, "max_model_len", 4096), "dtype": "auto"}
    sampling_args = {"temperature": args.temperature, "top_p": args.top_p, "max_tokens": args.max_tokens}
    engine = runtime.LLM(model=args.model, **engine_args)
    sampling = runtime.SamplingParams(**sampling_args)
    start = time.perf_counter()
    results = engine.chat(conversations, sampling_params=sampling)
    total = time.perf_counter() - start
    seconds_per_image = total / len(records)
    predictions = make_predictions(records, results, seconds_per_image)
    markers = vision_marker_ids(engine)
    image_counts = {
        row["sample_id"]: count_image_tokens(getattr(result, "prompt_token_ids", None), markers)
        for row, result in zip(predictions, results, strict=True)
    }
    metadata = {
        "model": args.model, "engine_args": engine_args, "sampling_params": sampling_args,
        "system_prompt_path": str(args.system),
        "system_prompt_md5": hashlib.md5(system_bytes, usedforsecurity=False).hexdigest(),
        "data_files": data_files, "vllm_version": runtime.__version__,
        "num_samples": len(records), "limit": args.limit,
        "total_wall_time_s": total, "seconds_per_image": seconds_per_image,
        "latency_method": "batch_chat_wall_time_divided_by_num_samples",
        "image_tokens_method": "count_image_pad_ids_in_single_expanded_vision_span_of_prompt_token_ids",
        "image_tokens_by_sample": image_counts,
    }
    write_outputs(args.out, meta_path, predictions, metadata)
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    try:
        metadata = run(args)
    except (OSError, ValueError, RuntimeError, AssertionError) as exc:
        parser.exit(1, f"T1 error: {exc}\n")
    print(f"{metadata['num_samples']} predictions -> {args.out}; metadata -> {args.out.with_suffix('.meta.json')}")
    print(f"llm.chat: {metadata['total_wall_time_s']:.3f} s total; {metadata['seconds_per_image']:.3f} s/image (batch average)")
    for sample_id, count in metadata["image_tokens_by_sample"].items():
        if count is None:
            print(f"Image tokens not measured: {sample_id}", file=sys.stderr)
        elif not 256 <= count <= 1024:
            print(f"WARN: {sample_id} has {count} image tokens (T1 merged-model target: 256..1024)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
