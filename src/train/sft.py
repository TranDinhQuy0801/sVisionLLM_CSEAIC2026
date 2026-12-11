"""SFT LoRA cho VLM bằng Unsloth + TRL (05.3). Chạy trên GPU NVIDIA (Colab/Kaggle/server).

    python -m src.train.sft --config configs/run1_qwen3vl2b.yaml              # train thật
    python -m src.train.sft --config configs/run1_qwen3vl2b.yaml --check-only # chỉ kiểm token & masking
    python -m src.train.sft --config configs/run1_qwen3vl2b.yaml --overfit 16 # test sống còn 5 phút

Đầu ra: outputs/checkpoints/<run_id>/ (adapter, checkpoint-*, train_config.yaml, token_stats.json).
Chọn checkpoint để merge theo điểm scorer trên val (KHÔNG theo eval_loss), xem 05.3 §3.3.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import shutil
from pathlib import Path

import yaml

from src.prompting import build_messages, load_image, load_prompts, load_records


def lora_coverage(model) -> "Counter":
    """Đếm module mang LoRA theo vùng: language / vision.blocks (ViT) / vision.merger / vision.deepstack_merger."""
    from collections import Counter
    cov = Counter()
    for name, mod in model.named_modules():
        if not getattr(mod, "lora_A", None):
            continue
        if "deepstack_merger" in name:
            cov["vision.deepstack_merger"] += 1
        elif ".merger." in name:
            cov["vision.merger"] += 1
        elif "visual" in name:
            cov["vision.blocks"] += 1
        else:
            cov["language"] += 1
    return cov


def build_optimizer(model, tcfg: dict, lcfg: dict):
    """LR riêng cho LoRA phần thị giác (lora.vision_lr_mult × lr). None = để Trainer tự tạo như cũ."""
    mult = float(lcfg.get("vision_lr_mult", 1.0))
    if not lcfg.get("vision", False) or mult == 1.0:
        return None
    import torch
    lr, wd = float(tcfg["lr"]), float(tcfg.get("weight_decay", 0.01))
    vis = [p for n, p in model.named_parameters() if p.requires_grad and "visual" in n]
    oth = [p for n, p in model.named_parameters() if p.requires_grad and "visual" not in n]
    groups = [{"params": oth, "lr": lr}, {"params": vis, "lr": lr * mult}]
    if "8bit" in tcfg.get("optim", "adamw_8bit"):
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(groups, lr=lr, weight_decay=wd)
    else:
        opt = torch.optim.AdamW(groups, lr=lr, weight_decay=wd)
    n_v, n_o = sum(p.numel() for p in vis), sum(p.numel() for p in oth)
    print(f"[optim] LoRA ngôn ngữ {n_o / 1e6:.1f}M tham số @ lr={lr:g} · thị giác {n_v / 1e6:.1f}M @ lr={lr * mult:g}")
    return opt


class LazyConvDataset:
    """Đọc ảnh khi cần (không giữ hàng nghìn ảnh trong RAM)."""

    def __init__(self, recs, prompts, min_px, max_px, aug_p=0.0, seed=3407):
        self.recs, self.prompts, self.min_px, self.max_px, self.aug_p = recs, prompts, min_px, max_px, aug_p
        self.seed = seed

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        img = load_image(r["_image_path"], self.min_px, self.max_px)
        rng = random.Random(self.seed * 1_000_003 + i) if self.aug_p > 0 else None
        return {"messages": build_messages(r, img, self.prompts, with_answer=True, rng=rng, aug_p=self.aug_p)}


def to_hf_dataset(lazy: LazyConvDataset):
    """TRL ≥ 1.x bắt buộc `datasets.Dataset`: bọc chỉ số mẫu + transform đọc ảnh khi cần (vẫn lazy)."""
    from datasets import Dataset as HFDataset
    base = HFDataset.from_dict({"idx": list(range(len(lazy)))})

    def tf(batch):
        return {"messages": [lazy[i]["messages"] for i in batch["idx"]]}
    return base.with_transform(tf)


def make_run_id(cfg: dict) -> str:
    return f"{dt.datetime.now().strftime('%y%m%d-%H%M')}_{cfg['run_name']}"


def token_audit(processor, ds: LazyConvDataset, n: int, max_length: int, out: Path) -> dict:
    """Phân phối độ dài token (ảnh + prompt + JSON) trên n mẫu ngẫu nhiên (05.2 §9)."""
    import numpy as np
    idx = random.Random(0).sample(range(len(ds)), min(n, len(ds)))
    lens = []
    for i in idx:
        msgs = ds[i]["messages"]
        enc = processor.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt")
        lens.append(int(enc["input_ids"].shape[1]))
    a = np.array(lens)
    stats = {"n": len(a), "p50": int(np.percentile(a, 50)), "p95": int(np.percentile(a, 95)),
             "p99": int(np.percentile(a, 99)), "max": int(a.max()), "max_length": max_length,
             "over_max_length": int((a > max_length).sum())}
    (out / "token_stats.json").write_text(json.dumps(stats, indent=2))
    print("[token audit]", stats)
    return stats


def masking_check(collator, ds, tokenizer) -> None:
    """Giải mã các vị trí labels != -100 của 1 mẫu: phải bắt đầu bằng '{' và chỉ chứa JSON đáp án."""
    i = next((k for k, r in enumerate(ds.recs) if r["ground_truth_json"] != "{}"), 0)  # tránh mẫu negative "{}"
    batch = collator([ds[i]])
    ids, lab = batch["input_ids"][0], batch["labels"][0]
    kept = ids[lab != -100]
    text = tokenizer.decode(kept, skip_special_tokens=False) if hasattr(tokenizer, "decode") else \
        tokenizer.tokenizer.decode(kept, skip_special_tokens=False)
    print("[masking check] phần được tính loss:\n", text[:300], "...", text[-80:])
    if "image_grid_thw" in batch:  # số visual token thực sự mà collator đưa vào model
        thw = batch["image_grid_thw"][0].tolist()
        n_vis = thw[0] * thw[1] * thw[2] // 4
        print(f"[collator] image_grid_thw={thw} → {n_vis} visual tokens (kỳ vọng 256..1024, giống token audit)")
        if n_vis < 200:
            print("[CẢNH BÁO] Collator đang thu nhỏ ảnh quá mức → train/infer lệch độ phân giải!")
    assert text.lstrip().startswith("{"), "Masking sai: phần tính loss không bắt đầu bằng JSON đáp án"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--check-only", action="store_true", help="chỉ chạy token audit + masking check")
    ap.add_argument("--overfit", type=int, default=0, help="train N mẫu trong 40 step để kiểm pipeline")
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    run_id = args.run_id or make_run_id(cfg) + ("_overfit" if args.overfit else "")
    out = Path(cfg.get("output_root", "outputs/checkpoints")) / run_id
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, out / "train_config.yaml")
    print(f"[run] {run_id} → {out}")

    import torch
    from unsloth import FastVisionModel  # import trước trl/transformers để Unsloth vá
    from unsloth.trainer import UnslothVisionDataCollator
    from trl import SFTConfig, SFTTrainer

    tcfg, lcfg = cfg["train"], cfg["lora"]
    min_px, max_px = cfg["pixels"]["min"], cfg["pixels"]["max"]
    vram = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    load_4bit = cfg.get("load_in_4bit", "auto")
    load_4bit = vram < 20 if load_4bit == "auto" else bool(load_4bit)  # T4 ~15 GiB, L4 ~22 GiB
    bf16 = torch.cuda.is_bf16_supported()
    print(f"[gpu] {torch.cuda.get_device_name(0)} · {vram:.0f} GB · 4bit={load_4bit} · bf16={bf16}")

    model, processor = FastVisionModel.from_pretrained(
        cfg["base_model"], load_in_4bit=load_4bit, use_gradient_checkpointing="unsloth",
        max_seq_length=cfg["max_length"])
    ip = getattr(processor, "image_processor", None)
    if ip is not None:  # khóa ngân sách pixel giống lúc suy luận (05.2)
        if getattr(ip, "size", None) is not None:  # dict hoặc SizeDict (transformers ≥ 5)
            ip.size = {"shortest_edge": min_px, "longest_edge": max_px}
        for k, v in (("min_pixels", min_px), ("max_pixels", max_px)):
            try:  # transformers ≥ 5 dùng property chỉ-đọc suy ra từ `size` → bỏ qua
                setattr(ip, k, v)
            except AttributeError:
                pass
        print(f"[pixels] image processor size = {getattr(ip, 'size', None)}")

    peft_kw = dict(
        finetune_vision_layers=lcfg.get("vision", False),
        finetune_language_layers=lcfg.get("language", True),
        finetune_attention_modules=lcfg.get("attention", True),
        finetune_mlp_modules=lcfg.get("mlp", True),
        r=lcfg["r"], lora_alpha=lcfg["alpha"], lora_dropout=lcfg.get("dropout", 0.0), bias="none",
        use_rslora=lcfg.get("rslora", False), random_state=tcfg.get("seed", 3407),
    )
    if lcfg.get("target_regex"):  # chỉ định module tường minh (vd để chắc chắn có merger/deepstack, D-014)
        peft_kw["target_modules"] = lcfg["target_regex"]
    model = FastVisionModel.get_peft_model(model, **peft_kw)
    if cfg.get("init_adapter"):  # Run 4 (D-018): train tiếp từ adapter v3 thay vì LoRA khởi tạo mới
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        sd = load_file(str(Path(cfg["init_adapter"]) / "adapter_model.safetensors"))
        res = set_peft_model_state_dict(model, sd)
        unexpected = list(getattr(res, "unexpected_keys", []) or [])
        lora_params = {k: p for k, p in model.named_parameters() if "lora_" in k}
        b_norm = sum(float(p.detach().float().abs().sum()) for k, p in lora_params.items() if "lora_B" in k)
        print(f"[init] nạp {len(sd)} tensor từ {cfg['init_adapter']} · unexpected={len(unexpected)} · "
              f"tham số LoRA={len(lora_params)} · |lora_B|={b_norm:.1f}")
        if unexpected or len(sd) != len(lora_params) or b_norm == 0:
            raise SystemExit(f"[init] adapter KHÔNG khớp cấu trúc LoRA hiện tại (unexpected {unexpected[:3]}) → dừng")
    cov = lora_coverage(model)
    print(f"[lora] số module có LoRA theo vùng: {dict(cov)}")
    if lcfg.get("vision", False):
        missing = [a for a in ("vision.blocks", "vision.merger", "vision.deepstack_merger") if not cov.get(a)]
        if missing:
            raise SystemExit(f"[lora] bật vision nhưng KHÔNG có LoRA ở {missing}. Đặt lora.target_regex "
                             f"(xem configs/run2_qwen3vl2b.yaml) rồi chạy lại --check-only.")

    prompts = load_prompts(cfg.get("prompts_dir", "prompts"))
    recs = load_records(cfg["train_file"])
    assert not any(r.get("source") == "golden" for r in recs), "Golden samples không được nằm trong train!"
    if args.overfit:
        recs = random.Random(0).sample(recs, args.overfit)
    ds = LazyConvDataset(recs, prompts, min_px, max_px, cfg.get("user_prompt_aug", 0.0), tcfg.get("seed", 3407))
    print(f"[data] {len(ds)} mẫu train từ {cfg['train_file']}")

    try:
        # resize="max" = KHÔNG co ảnh (mặc định "min" của Unsloth co cạnh đầu tiên về 512 px khi model
        # không khai báo image_size, như Qwen3-VL). Ảnh đã được giới hạn pixel ở load_image() giống lúc suy luận.
        collator = UnslothVisionDataCollator(model, processor, resize=cfg.get("collator_resize", "max"),
                                             train_on_responses_only=True,
                                             instruction_part="<|im_start|>user\n",
                                             response_part="<|im_start|>assistant\n")
    except TypeError as e:
        raise SystemExit(f"Không tạo được UnslothVisionDataCollator: {e}\n"
                         "Nếu do thiếu tham số train_on_responses_only: pip install -U unsloth unsloth_zoo")

    stats = token_audit(processor, ds, cfg.get("audit_samples", 200), cfg["max_length"], out)
    masking_check(collator, ds, processor)
    if stats["over_max_length"] > 0:
        raise SystemExit(f"{stats['over_max_length']} mẫu vượt max_length={cfg['max_length']}: JSON sẽ bị cắt. "
                         "Giảm pixels.max hoặc tăng max_length.")
    if args.check_only:
        print("[check-only] OK")
        return

    eff = tcfg.get("effective_bs", 16)
    bs = tcfg.get("per_device_bs", "auto")
    if bs == "auto":
        bs = 2 if vram < 20 else (4 if vram < 39 else 8)
    accum = max(1, eff // bs)
    steps_per_epoch = max(1, len(ds) // (bs * accum))
    save_steps = max(10, int(steps_per_epoch * tcfg.get("save_every_epoch_frac", 0.5)))

    FastVisionModel.for_training(model)
    sft_args = SFTConfig(
        output_dir=str(out), per_device_train_batch_size=bs, gradient_accumulation_steps=accum,
        num_train_epochs=tcfg["epochs"] if not args.overfit else 1, max_steps=40 if args.overfit else int(tcfg.get("max_steps", -1)),
        learning_rate=float(tcfg["lr"]), warmup_ratio=tcfg.get("warmup_ratio", 0.05),
        lr_scheduler_type=tcfg.get("scheduler", "cosine"), optim=tcfg.get("optim", "adamw_8bit"),
        weight_decay=tcfg.get("weight_decay", 0.01), max_grad_norm=tcfg.get("max_grad_norm", 1.0),
        bf16=bf16, fp16=not bf16, logging_steps=5, seed=tcfg.get("seed", 3407),
        save_strategy="no" if args.overfit else "steps", save_steps=save_steps,
        save_total_limit=tcfg.get("save_total_limit", 3),
        report_to=cfg.get("report_to", "none"), remove_unused_columns=False,
        dataset_text_field="", dataset_kwargs={"skip_prepare_dataset": True},
        max_length=cfg["max_length"], dataloader_num_workers=tcfg.get("num_workers", 2),
    )
    opt = build_optimizer(model, tcfg, lcfg)
    trainer = SFTTrainer(model=model, tokenizer=processor, data_collator=collator, train_dataset=to_hf_dataset(ds),
                         args=sft_args, optimizers=(opt, None))
    print(f"[train] bs={bs} × accum={accum} · {steps_per_epoch} step/epoch · save mỗi {save_steps} step")
    res = trainer.train()
    print(f"[train] xong sau {res.metrics['train_runtime']:.0f}s · loss cuối {res.metrics.get('train_loss')}")
    print(f"[gpu] VRAM đỉnh {torch.cuda.max_memory_allocated() / 1024 ** 3:.1f} GB")

    final = out / "final"
    model.save_pretrained(str(final))
    processor.save_pretrained(str(final))
    (out / "train_metrics.json").write_text(json.dumps(res.metrics, indent=2))
    with open(out / "log_history.json", "w") as f:
        json.dump(trainer.state.log_history, f, indent=1)

    if args.overfit:
        FastVisionModel.for_inference(model)
        ok = 0
        for i in range(len(ds)):
            msgs = ds[i]["messages"][:2]
            enc = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                                return_dict=True, return_tensors="pt").to(model.device)
            gen = model.generate(**enc, max_new_tokens=1024, do_sample=False)
            text = processor.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            try:
                ok += json.loads(text) == json.loads(recs[i]["ground_truth_json"])
            except json.JSONDecodeError:
                pass
        print(f"[overfit] khớp hoàn toàn {ok}/{len(ds)} mẫu (kỳ vọng gần {len(ds)}/{len(ds)})")
    print(f"[done] adapter: {final}")


if __name__ == "__main__":
    main()
