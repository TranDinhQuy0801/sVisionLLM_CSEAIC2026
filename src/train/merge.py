"""Merge LoRA adapter vào base 16-bit → repo model đầy đủ để nộp (05.3 §3.3, CONTRACTS.md mục 6).

    python -m src.train.merge --adapter outputs/checkpoints/<run_id>/checkpoint-560 --out outputs/merged/<run_id>

Các bước:
 1. Nạp base ở bf16 (KHÔNG BAO GIỜ merge vào base 4-bit) + adapter → merge_and_unload → lưu safetensors.
 2. Khóa ngân sách pixel trong preprocessor_config.json để vLLM của BTC xử lý ảnh y như lúc train.
 3. Chat template: mặc định tắt thinking (nếu template có enable_thinking).
 4. generation_config.json: greedy mặc định.
 5. Đếm tham số từ header safetensors (≤ 2.5B).
Chạy được trên CPU (2B ~ 9 GB RAM) hoặc GPU.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

from src.prompting import MAX_PIXELS, MIN_PIXELS

PARAM_LIMIT = 2_500_000_000
NO_THINK_PREFIX = "{%- if enable_thinking is not defined %}{%- set enable_thinking = false %}{%- endif %}"


def count_params(model_dir: Path) -> int:
    """Đếm số phần tử từ header các file .safetensors (không cần nạp trọng số)."""
    total = 0
    for f in sorted(model_dir.glob("*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
        for k, v in header.items():
            if k == "__metadata__":
                continue
            c = 1
            for d in v["shape"]:
                c *= d
            total += c
    return total


def _patch_image_proc(cfg: dict, min_px: int, max_px: int) -> None:
    if isinstance(cfg.get("size"), dict) or "min_pixels" in cfg or "max_pixels" in cfg:
        cfg["size"] = {"shortest_edge": min_px, "longest_edge": max_px}
    cfg["min_pixels"], cfg["max_pixels"] = min_px, max_px


def ensure_legacy_configs(model_dir: Path, base: str | None) -> None:
    """transformers ≥ 5 gộp cấu hình vào processor_config.json; transformers 4.x (có thể là bản trên máy chấm)
    lại cần preprocessor_config.json / video_preprocessor_config.json → chép bản gốc từ base nếu thiếu."""
    for name in ("preprocessor_config.json", "video_preprocessor_config.json"):
        if (model_dir / name).exists() or not base:
            continue
        try:
            from huggingface_hub import hf_hub_download
            src = Path(base) / name if Path(base).is_dir() else Path(hf_hub_download(base, name))
            if src.exists():
                (model_dir / name).write_bytes(src.read_bytes())
                print(f"[compat] chép {name} từ {base}")
        except Exception as e:  # noqa: BLE001
            print(f"[warn] không lấy được {name} từ {base}: {e}")


def lock_preprocessor(model_dir: Path, min_px: int, max_px: int) -> None:
    """Khóa ngân sách pixel ở MỌI nơi processor có thể đọc (cả định dạng transformers 4.x lẫn 5.x)."""
    done = []
    p = model_dir / "preprocessor_config.json"
    if p.exists():
        cfg = json.loads(p.read_text(encoding="utf-8"))
        _patch_image_proc(cfg, min_px, max_px)
        p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        done.append(p.name)
    p = model_dir / "processor_config.json"
    if p.exists():
        cfg = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(cfg.get("image_processor"), dict):
            _patch_image_proc(cfg["image_processor"], min_px, max_px)
            p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
            done.append(p.name + "[image_processor]")
    if done:
        print(f"[preprocessor] khóa pixels [{min_px}, {max_px}] trong: {', '.join(done)}")
    else:
        print("[CẢNH BÁO] không tìm thấy cấu hình image processor để khóa pixel!")


def disable_thinking(model_dir: Path) -> None:
    """Nếu chat template có nhánh thinking (vd Qwen3.5), đặt mặc định enable_thinking=false."""
    changed = []
    jinja = model_dir / "chat_template.jinja"
    if jinja.exists():
        t = jinja.read_text(encoding="utf-8")
        if "enable_thinking" in t and not t.startswith(NO_THINK_PREFIX):
            jinja.write_text(NO_THINK_PREFIX + t, encoding="utf-8")
            changed.append(jinja.name)
    for name, key in (("chat_template.json", "chat_template"), ("tokenizer_config.json", "chat_template")):
        p = model_dir / name
        if p.exists():
            cfg = json.loads(p.read_text(encoding="utf-8"))
            t = cfg.get(key)
            if isinstance(t, str) and "enable_thinking" in t and not t.startswith(NO_THINK_PREFIX):
                cfg[key] = NO_THINK_PREFIX + t
                p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
                changed.append(name)
    print(f"[chat_template] {'tắt thinking trong ' + ', '.join(changed) if changed else 'không có nhánh thinking, giữ nguyên'}")


def greedy_generation_config(model_dir: Path) -> None:
    p = model_dir / "generation_config.json"
    cfg = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    for k in ("temperature", "top_p", "top_k"):
        cfg.pop(k, None)
    cfg.update({"do_sample": False, "repetition_penalty": 1.0})
    p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print("[generation_config] greedy mặc định")


def resolve_base(adapter: Path, base: str | None) -> str | None:
    if base:
        return base
    cfg = adapter / "adapter_config.json"
    if not cfg.exists():
        return None
    b = json.loads(cfg.read_text())["base_model_name_or_path"]
    return b.replace("-unsloth-bnb-4bit", "").replace("-bnb-4bit", "")


def merge(adapter: Path, out: Path, base: str | None, dtype: str) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    acfg = json.loads((adapter / "adapter_config.json").read_text())
    base = base or acfg["base_model_name_or_path"]
    if "bnb-4bit" in base:  # adapter train bằng QLoRA trên bản 4-bit của Unsloth → merge vào bản gốc 16-bit
        base = base.replace("-unsloth-bnb-4bit", "").replace("-bnb-4bit", "")
        print(f"[base] adapter train trên bản 4-bit → merge vào {base}")
    td = {"bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
    print(f"[load] base {base} ({dtype}) + adapter {adapter}")
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=td, device_map="auto")
    model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True, max_shard_size="5GB")
    proc_src = adapter if (adapter / "preprocessor_config.json").exists() else base
    AutoProcessor.from_pretrained(str(proc_src)).save_pretrained(str(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=None, help="mặc định: lấy từ adapter_config.json")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--min-pixels", type=int, default=MIN_PIXELS)
    ap.add_argument("--max-pixels", type=int, default=MAX_PIXELS)
    ap.add_argument("--postprocess-only", action="store_true", help="chỉ chạy bước 2–5 trên thư mục --out có sẵn")
    args = ap.parse_args()
    out = Path(args.out)
    if not args.postprocess_only:
        merge(Path(args.adapter), out, args.base, args.dtype)
    ensure_legacy_configs(out, resolve_base(Path(args.adapter), args.base))
    lock_preprocessor(out, args.min_pixels, args.max_pixels)
    disable_thinking(out)
    greedy_generation_config(out)
    n = count_params(out)
    print(f"[params] {n:,} ({n / 1e9:.3f}B) → {'HỢP LỆ' if n <= PARAM_LIMIT else 'VƯỢT 2.5B — KHÔNG ĐƯỢC NỘP'}")
    print("[files]", sorted(p.name for p in out.iterdir()))
    print(f"[next] kiểm tra bằng check_submission rồi chạy vLLM trên val trước khi đẩy lên HF Hub: {out}")


if __name__ == "__main__":
    main()
