# EXPERIMENTS.md

Mỗi thí nghiệm / lượt nộp = 1 dòng. **Mỗi lần chỉ đổi MỘT biến** so với dòng tham chiếu.
Lượt nộp chính thức: ghi thêm điểm leaderboard. Giới hạn: 10 lượt nộp ở vòng chung khảo.

**Tập val đã chốt:** `data/splits/val.jsonl`, 357 bản ghi (351 synth_v1 bố cục 4 + 6 golden), md5 `1d72ac0fa98323575e144ef37c7b0d40`. Điểm val dưới đây chấm bằng vLLM 0.35.0, temperature 0, top_p 1, max_tokens 2048 trên toàn bộ 357 mẫu.

| run_id | So với | Thay đổi | Base model | Dữ liệu train | Prompt | max_tokens | val P1 | val P2 | val final | valid_json | s/ảnh | Nộp? | LB final | Ghi chú |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 261209-1008_run0b_zeroshot | — | Mốc zero-shot | Qwen/Qwen3-VL-2B-Instruct | — | system.txt | 2048 | 0.7405 | 0.1703 | 0.3984 | 96.1% (pure 3.9%) | 0.408 | Không | | golden 0.449; cắt cụt 3.6%; code fence gần như mọi mẫu |
| 261209-1008_run1_ck417 | run0b | SFT, checkpoint 1.5 epoch | Qwen3-VL-2B | synth_v1 (4.449) | system.txt | 2048 | 0.9599 | 0.9592 | 0.9595 | 99.4% | 0.226 | Không | | golden 0.982; E3=20 |
| 261209-1008_run1_final | run0b | SFT LoRA r16 LLM-only, 2 epoch | Qwen3-VL-2B | synth_v1 (4.449) | system.txt | 2048 | 0.9585 | 0.9673 | 0.9638 | 99.7% | 0.217 | **Lượt #1** (`svlm-doc-v1`) | _chờ_ | golden 0.982 (= trần); token ảnh 264–1023; greedy 6/6; E7=27, E3=16 |
