# 06. Lộ Trình Thí Nghiệm (Experiment Roadmap), Chiến Lược 10 Lượt Nộp & Câu Hỏi Mở

> **Mục tiêu điều phối:** Biến quá trình nghiên cứu và tối ưu hóa mô hình thành chuỗi thí nghiệm có kiểm soát, định lượng rõ ràng, tận dụng hiệu quả từng giờ GPU và từng lượt nộp trong **quỹ 10 lượt nộp tối đa ở Vòng Chung khảo**.

---

## 1. Lộ Trình Thí Nghiệm Theo Thứ Tự Ưu Tiên (Phased Experiment Roadmap)

Mỗi giai đoạn có điều kiện tiên quyết (**Entry Criteria**) và tiêu chí hoàn thành (**Exit / Acceptance Criteria**) cụ thể, ghi nhật ký đầy đủ vào [`EXPERIMENTS.md`](../../../EXPERIMENTS.md).

```mermaid
flowchart TD
    P0["Phase 0 · Hạ tầng & Zero-Shot Anchors<br/>Run 0a: Qwen2-VL-2B Zero-shot<br/>Run 0b: Qwen3-VL-2B Zero-shot"] --> P1["Phase 1 · Baseline Core SFT (Mốc Chuẩn Đầu Tiên)<br/>Run 1: Qwen3-VL-2B + synth_v1 (~4.5k mẫu)<br/>LLM-only LoRA (r=16), Merged 16-bit"]
    P1 -->|"Nộp Lượt #1 lên dev_quick_50<br/>Đo độ lệch Local Val vs LB"| P2["Phase 2 · Data Scaling & Hard-Case Iteration<br/>Run 2a: +User Prompt Perturbation<br/>Run 2b: synth_v2 (~10k-12k mẫu, xoay 90/180/270, con dấu đè số, bảng khó)"]
    P2 --> P3["Phase 3 · Architecture & Vision Ablations<br/>Run 3a: Mở khóa ViT+Merger LoRA (finetune_vision_layers=True)<br/>Run 3b: Tăng Pixel Budget (1024 -> 1536 visual tokens)<br/>Run 3c: Nâng Rank r=32 + rsLoRA"]
    P3 --> P4["Phase 4 · Challenger Model & Post-SFT Alignment<br/>Run 4a: Đối chứng Qwen3.5-2B (Merged 16-bit, No-Think)<br/>Run 4b: DPO với Scorer Reward (trị lỗi bịa null & is_total_valid)"]
    P4 --> P5["Phase 5 · Chung Kết Readiness (3-Minute Stress Test)<br/>Tối ưu Latency <= 120s/gói + Luyện chiến thuật chỉnh System Prompt 3 phút"]
```

### Bảng Chi Tiết Các Thí Nghiệm Ưu Tiên

| Thứ tự | Mã Run dự kiến | Biến số thay đổi duy nhất | Mục tiêu kiểm chứng | Tiêu chí đạt (Acceptance Criteria) |
|---|---|---|---|---|
| **P0.1** | `Run 0a` | `Qwen2-VL-2B-Instruct` Zero-shot trên `val_v1` + `golden` | Thiết lập mốc đáy của BTC tutorial và kiểm tra thông suốt luồng `vLLM -> scorer.py`. | Pipeline chạy 0 lỗi; có bảng phân rã lỗi `E1..E7` đầu tiên. |
| **P0.2** | `Run 0b` | Đổi Base sang `Qwen3-VL-2B-Instruct` Zero-shot | Đo mức tăng trưởng thuần túy nhờ kiến trúc `DeepStack` & OCR 32 ngôn ngữ. | `final_score(0b) > final_score(0a)` trên cùng tập `val_v1`. |
| **P1.1** | **`Run 1` *(Baseline Core)*** | SFT `Qwen3-VL-2B` trên `synth_v1` (~4.5k mẫu, 30 chủ đề), LLM-only LoRA `r=16`, Merge 16-bit | Dạy dứt điểm định dạng Pure JSON, 6 luật Hybrid Rulebook, kỷ luật `null` và `is_total_valid`. | `pure_json_rate >= 99%`, `check_submission` PASS 8/8, $\Delta \text{final\_score} \ge +0.20$ so với `Run 0b` $\rightarrow$ **Dùng Lượt nộp #1 lên Leaderboard!** |
| **P2.1** | `Run 2a` | Bật `User Prompt Perturbation` (4–5 biến thể user prompt khi train) | Chống giảm điểm nếu User Prompt ẩn của Server BTC khác câu chữ với Notebook. | Không giảm điểm trên prompt chuẩn, tăng $\ge +0.03$ trên tập test prompt biến đổi. |
| **P2.2** | `Run 2b` | Nâng dữ liệu lên `synth_v2` (~10k–12k mẫu): vá đúng top 3 nhóm lỗi từ `Run 1` + pha 10–15% góc xoay $90^\circ/180^\circ/270^\circ$ & con dấu đè chữ | Nâng chất lượng tổng quát hóa dữ liệu (đòn bẩy số 1 theo Slide 20 của BTC). | $\Delta \text{final\_score} \ge +0.025$ trên `val_v1` (và trên tập con ảnh thật). |
| **P3.1** | `Run 3a` | Bật `finetune_vision_layers = True` (LR tổng `1e-4` hoặc LR ViT `2e-5`) trên `synth_v2` | Kiểm chứng xem tinh chỉnh ViT có giảm nhóm lỗi **E4** (nhầm dấu tiếng Việt / số ngắn dưới con dấu đỏ) hay không. | Nhóm lỗi **E4** giảm $\ge 15\%$ và `final_score` trên tập ảnh thật tăng $\ge +0.010$ (không bị overfit HTML). |
| **P3.2** | `Run 3b` | Nâng `max_pixels` từ `1024×32²` (~1.05 MP) lên `1536×32²` (~1.57 MP) trong `preprocessor_config.json` | Kiểm tra đánh đổi Độ nét chữ nhỏ vs Thời gian suy luận `vLLM`. | Tăng $\ge +0.010$ trên mẫu bảng chữ nhỏ (`hard`) VÀ tổng thời gian chạy 100 ảnh trên `vLLM` vẫn $< 120$ giây. |
| **P4.1** | `Run 4a` | Đổi Base sang `Qwen/Qwen3.5-2B` (Merged 16-bit, xóa `<think>` trong `chat_template.jinja`) trên cùng tập `synth_v2` | Kiểm chứng xem kiến trúc `Qwen3.5-2B` có vượt `Qwen3-VL-2B` khi chạy thực tế qua `vLLM` hay không. | Load mượt trên `vLLM`, `0%` sinh `<think>`, $\Delta \text{final\_score} \ge +0.015$ so với bản `Qwen3-VL-2B` tốt nhất. |
| **P4.2** | `Run 4b` | Chạy 1 vòng **DPO** ngắn (~300–500 cặp lọc bằng `scorer.py`, $\beta = 0.1 .. 0.2$) trên checkpoint SFT tốt nhất | Dập tắt nốt các ca ngoan cố bịa giá trị vào ô `null` (**E2**) và sai phép tính `is_total_valid` (**E7**). | Giảm lỗi **E2 + E7** mà không làm giảm `pure_json_rate` hay độ chính xác chuỗi ngắn. |

---

## 2. Chiến Lược Phân Bổ Quỹ 10 Lượt Nộp Vòng Chung Khảo

> [!IMPORTANT]
> **Nguyên tắc vàng:** Tuyệt đối không nộp "thử vận may" khi chưa qua `check_submission` và chưa vượt `Acceptance Gate` ở local. Mỗi lượt nộp trên `dev_quick_50` là một phép đo thực nghiệm có mục đích rõ ràng.

| Nhóm lượt nộp | Số lượt dự kiến | Thời điểm & Mục đích chiến thuật |
|---|---|---|
| **Lượt #1 (Calibration Anchor)** | `1` lượt | Ngay khi hoàn tất **`Run 1` (Baseline Core `Qwen3-VL-2B` Merged 16-bit)**. Mục tiêu: Xác nhận repo merged hoạt động trơn tru 100% trên server thật của BTC và thiết lập độ tương quan giữa `val.jsonl` với `dev_quick_50`. |
| **Lượt #2 – #4 (Data & Rulebook Levers)** | `3` lượt | Dành cho các bước nhảy lớn về dữ liệu (`synth_v2` vá lỗi guideline Phần 2, xoay góc, bảng khó, prompt perturbation). Mỗi lượt chỉ nộp khi `val_final` tăng rõ rệt ($\ge +1.5\% - 2.0\%$). |
| **Lượt #5 – #7 (Architecture & ViT/Resolution Levers)** | `3` lượt | Kiểm chứng bước nhảy từ mở khóa ViT LoRA (`Run 3a`), tinh chỉnh `max_pixels` (`Run 3b`), hoặc thử nghiệm ứng viên `Qwen3.5-2B` (`Run 4a` — chỉ nộp nếu vượt xa ở local). |
| **Lượt #8 – #9 (Alignment & Polishing)** | `2` lượt | Nộp bản tinh chỉnh sau DPO (`Run 4b`) hoặc bản train tổng hợp trên tập dữ liệu sạch nhất với LoRA `bf16` (`r=32`). |
| **Lượt #10 (Final Reserve Buffer)** | `1` lượt dự phòng | Giữ lại cho ngày cuối cùng của Vòng 1 để xử lý tình huống khẩn cấp hoặc chốt bản ổn định nhất (cân bằng cả điểm số lẫn tốc độ $< 3$ phút cho Vòng 2 Chung kết, vì **Thể lệ Vòng 2 quy định sử dụng chính model cuối cùng đội đã nộp ở Vòng 1!**). |

> [!CAUTION]
> **Lưu ý sống còn từ Thể lệ Vòng 2 (`context/details.png` Mục 4):**
> *"Vòng 2 – Private Test: Sử dụng model cuối cùng mà đội đã nộp ở Vòng 1."* (Trong khi điểm xếp hạng Vòng 1 lấy điểm cao nhất, thì **model mang vào thi đấu trực tiếp Vòng Chung kết lại là model của lượt nộp cuối cùng ở Vòng 1!**). Do đó, **lượt nộp cuối cùng ở Vòng 1 bắt buộc phải là model mạnh nhất, tổng quát nhất và nhanh nhất**, tuyệt đối không dùng lượt cuối cùng ở Vòng 1 để nộp thử một model mạo hiểm chưa chắc ăn!

---

## 3. Tổng Hợp Các Khoảng Trống Nghiên Cứu & Câu Hỏi Mở (Consolidated Open Research Questions)

Bảng dưới đây tập hợp toàn bộ các giả định hiện tại (**Assumptions**) cần được chuyển hóa thành sự thật đã kiểm chứng (**Verified Facts**) thông qua hỏi BTC hoặc chạy thực nghiệm sớm:

| Mã | Phân loại | Vấn đề bỏ ngỏ / Giả định hiện tại | Phương án giải quyết & Thí nghiệm kiểm chứng |
|---|---|---|---|
| **OQ-01** | **Hỏi BTC** | Nguyên văn `user_prompt` mà Server BTC truyền vào cho Phần 1 và Phần 2 là gì? Schema Phần 1 được chèn theo format nào? | Gửi câu hỏi xác nhận với BTC. Trong lúc chờ, dùng template của Notebook BTC làm chuẩn và bật `User Prompt Perturbation` (`Run 2a`) để mô hình miễn nhiễm với khác biệt câu chữ nhỏ. |
| **OQ-02** | **Hỏi BTC** | Phiên bản `vLLM` trên server chấm Vòng 1 & Vòng 2 là bao nhiêu? Trần `Max output tokens` và `Timeout` mỗi lượt chấm là bao nhiêu? | Hỏi BTC để chốt có nên tốn công thử `Qwen3.5-2B` hay tập trung 100% nguồn lực cho `Qwen3-VL-2B-Instruct`. |
| **OQ-03** | **Hỏi BTC / Thực nghiệm** | Trên server chấm thật, hàm tính điểm Phần 2 có giữ nguyên hành vi của `_align_flatten` trong notebook (bỏ qua key có giá trị `None` trong `pf` làm trần điểm mẫu có `null` $< 1.0$) hay đã sửa để đối chiếu trực tiếp key `null`? | Giữ nguyên kỷ luật sinh `"<key>": null` cho nhãn có ô trống theo đúng Luật 6 trên Slide 4 (an toàn cho cả 2 trường hợp code server). |
| **OQ-04** | **Guideline Dữ liệu** | Quy ước đặt tên key chuẩn ở Phần 2 khi một bảng xuất hiện độc lập **không có dòng tiêu đề bảng** đứng trước, và ranh giới phân loại giữa `footer_note` với slogan cảm thán. | Chốt quy tắc nhất quán trong tài liệu Guideline gán nhãn Phần 2 dựa trên đối chiếu 6 Golden Samples + Slide 3–4, sau đó kiểm nghiệm qua điểm $F1_{\text{schema}}$ ở Lượt nộp #1–#2. |
| **OQ-05** | **Thực nghiệm Kỹ thuật** | Hệ quả của **3 phút chỉnh System Prompt ở Vòng Chung kết trực tiếp**: Làm sao để mô hình đã SFT vẫn "nghe lời" các tinh chỉnh nhỏ trong System Prompt tại Chung kết (ví dụ khi BTC tung ra một gói câu hỏi có quy ước đặc biệt ở Vòng 2)? | **Thiết kế cực hay cho giai đoạn nâng cao:** Khi train `synth_v2`, không chỉ cố định 100% một chuỗi System Prompt cứng nhắc, mà cho phép ~15–20% mẫu train có thêm một dòng chỉ dẫn phụ linh hoạt trong System Prompt (instruction-following retention) để mô hình không bị "điếc prompt" sau SFT! |
