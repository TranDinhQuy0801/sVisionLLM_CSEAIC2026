# EXPERIMENTS.md

Mỗi thí nghiệm / lượt nộp = 1 dòng. **Mỗi lần chỉ đổi MỘT biến** so với dòng tham chiếu.
Lượt nộp chính thức: ghi thêm điểm leaderboard. Giới hạn: 10 lượt nộp ở vòng chung khảo.

**Tập val đã chốt:** `data/splits/val.jsonl`, 357 bản ghi (351 synth_v1 bố cục 4 + 6 golden), md5 `1d72ac0fa98323575e144ef37c7b0d40`. Điểm val dưới đây chấm bằng vLLM 0.35.0, temperature 0, top_p 1, max_tokens 2048 trên toàn bộ 357 mẫu.

| run_id | So với | Thay đổi | Base model | Dữ liệu train | Prompt | max_tokens | val P1 | val P2 | val final | valid_json | s/ảnh | Nộp? | LB final | Ghi chú |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 261209-1008_run0b_zeroshot | — | Mốc zero-shot | Qwen/Qwen3-VL-2B-Instruct | — | system.txt | 2048 | 0.7405 | 0.1703 | 0.3984 | 96.1% (pure 3.9%) | 0.408 | Không | | golden 0.449; cắt cụt 3.6%; code fence gần như mọi mẫu |
| 261209-1008_run1_ck417 | run0b | SFT, checkpoint 1.5 epoch | Qwen3-VL-2B | synth_v1 (4.449) | system.txt | 2048 | 0.9599 | 0.9592 | 0.9595 | 99.4% | 0.226 | Không | | golden 0.982; E3=20 |
| 261209-1008_run1_final | run0b | SFT LoRA r16 LLM-only, 2 epoch | Qwen3-VL-2B | synth_v1 (4.449) | system.txt | 2048 | 0.9585 | 0.9673 | 0.9638 | 99.7% | 0.217 | **Lượt #1** (`svlm-doc-v1`) | dev_quick_50 **84.41** · chung_khao **82.54** | golden 0.982 (= trần); token ảnh 264–1023; greedy 6/6; E7=27, E3=16 |
| 261209-1008_run1_final (mt4096) | run1_final | chỉ đổi max_tokens 2048 → 4096 khi nộp | Qwen3-VL-2B | synth_v1 | system.txt | 4096 | – | – | – | – | – | Lượt #3 | dev_quick_50 **84.41** (y hệt) | đề không có output bị cắt ở 2048 → mất điểm không do cắt cụt; BTC chấm 50 câu mất ~2–2,5 phút |
| 261209-1711_qwen3vl2b_synthv2_vis_r16 (final) | run1_final | synth_v2 + LoRA ViT/merger (lr×0.25) + LLM, 1 epoch, max_length 5120 | Qwen3-VL-2B | synth_v2 (3.780) | system.txt | 4096 | 0.9574 | 0.9631 | 0.9608 | 100% | 0.219 | dev_quick (không tính lượt) | _chờ_ | probe: long_table +0.067, negative +0.037; is_total_valid 44%; E3 16→43 (bố cục 4); xem D-017 |
