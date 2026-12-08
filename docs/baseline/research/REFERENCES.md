# Danh Mục Tài Liệu Tham Khảo (Verified References)

> Mọi nguồn tài liệu dưới đây đều là tài liệu chính thống từ BTC, bài báo khoa học gốc, tài liệu chính thức của thư viện hoặc Model/Dataset Card đã xác minh trực tiếp phục vụ thiết kế Baseline Pipeline.

---

## 1. Tài Liệu Chính Thức Từ Ban Tổ Chức (Primary Competition Sources)

1. **BTC Hội thi Kỹ thuật AI 2026 (CSE – HCMUT).** *Online Session: Hướng dẫn dành cho các đội thi — Thách thức Mô hình Thị giác nhỏ (Small VLM).* File đề bài: `context/slides/Hoi_thi_Ky_thuat_AI_2026_VLM.pptx.pdf` (20 slides).
2. **Golden Samples Dataset (Hugging Face).** `danny2507/HoiThiKyThuatAI2026_VLM_OCR_golden_samples` — 6 mẫu chuẩn minh họa Hybrid Rulebook (3 ảnh × 2 phần thi). URL: https://huggingface.co/datasets/danny2507/HoiThiKyThuatAI2026_VLM_OCR_golden_samples
---

## 2. Kiến Trúc Vision-Language Models (VLM) & OCR

6. **Wang, P., Bai, S., Tan, S., Wang, S., Fan, Z., Bai, J., ... & Lin, J. (2024).** *Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution.* arXiv preprint `arXiv:2409.12191` (được trích dẫn tại Slide 11 của BTC).
   - Model Card & Config đã xác minh: https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct (`2,208,985,600` tham số, Apache-2.0).
7. **Qwen Team (2025).** *Qwen3-VL Technical Report & Model Card (`Qwen/Qwen3-VL-2B-Instruct`).*
   - Kiến trúc `DeepStack` (`deepstack_visual_indexes: [5, 11, 17]`), `Interleaved M-RoPE` (`[24, 20, 20]`), `patch_size=16`, `spatial_merge_size=2`, hỗ trợ OCR 32 ngôn ngữ.
   - Model Card & Config đã xác minh: https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct (`2,127,532,032` tham số, Apache-2.0).
8. **Qwen Team.** *Qwen3.5-2B Model Card (`Qwen/Qwen3.5-2B`).*
   - Model Card đã xác minh: https://huggingface.co/Qwen/Qwen3.5-2B (`2,274,069,824` tham số, Apache-2.0).
9. **OpenGVLab.** *InternVL3-2B & InternVL3.5-2B Model Cards.*
   - Model Cards đã xác minh: https://huggingface.co/OpenGVLab/InternVL3-2B (`2,088,957,440` tham số, Apache-2.0) và https://huggingface.co/OpenGVLab/InternVL3_5-2B (`2,348,347,392` tham số, Apache-2.0).
10. **Kim, G., Hong, T., Yim, M., Nam, J., Park, J., Yim, J., ... & Park, S. (2022).** *OCR-free Document Understanding Transformer (Donut) & SynthDoG.* ECCV 2022 (`arXiv:2111.15664`) — Nền tảng phương pháp luận cho End-to-End Document-to-JSON không qua bước OCR trung gian và sinh tài liệu tổng hợp đa bố cục.

---

## 3. Phương Pháp Fine-Tuning (PEFT) & Alignment

11. **Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., ... & Chen, W. (2022).** *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022 (`arXiv:2106.09685`).
12. **Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023).** *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS 2023 (`arXiv:2305.14314`) — Cơ sở lý thuyết của lượng tử hóa 4-bit NormalFloat (NF4), Double Quantization và Paged Optimizers.
13. **Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023).** *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* NeurIPS 2023 (`arXiv:2305.18290`) — Cơ sở cho giai đoạn Post-SFT Alignment (Slide 9 & Slide 17 của BTC).
14. **Unsloth AI Documentation.** *Vision Fine-Tuning (`FastVisionModel` & `UnslothVisionDataCollator` with `train_on_responses_only`).*
    - URL: https://docs.unsloth.ai/basics/vision-fine-tuning
    - Pre-configured Repo: https://huggingface.co/unsloth/Qwen3-VL-2B-Instruct
15. **Hugging Face TRL Documentation.** *Supervised Fine-Tuning Trainer (`SFTTrainer`, `SFTConfig`).*
    - URL: https://huggingface.co/docs/trl/sft_trainer

---

## 4. Hệ Thống Suy Luận Hiệu Năng Cao & Đánh Giá (Serving & Evaluation)

16. **Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., ... & Stoica, I. (2023).** *Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM).* SOSP 2023 (`arXiv:2309.06180`).
    - Tài liệu Multimodal Input & `mm_processor_kwargs` của vLLM: https://docs.vllm.ai/en/latest/serving/multimodal_inputs.html
17. **Biten, A. F., Tito, R., Mafla, A., Gomez, L., Rusinol, M., Valveny, E., ... & Karatzas, D. (2019).** *Scene Text Visual Question Answering (ANLS — Average Normalized Levenshtein Similarity).* ICCV 2019 (`arXiv:1905.13648`) — Thước đo gốc đứng sau hàm `values_match(..., threshold=0.9)` trong `scorer.py`.
18. **Kuhn, H. W. (1955).** *The Hungarian Method for the Assignment Problem.* Naval Research Logistics Quarterly — Thuật toán ghép cặp cực đại hai phía được cài đặt qua `scipy.optimize.linear_sum_assignment` để chấm bảng `List[Dict]` trong `scorer.py`.
19. **Vu, X. S., et al. (2021).** *MC-OCR Challenge: Mobile-Captured Image Document Recognition for Vietnamese Receipts.* RIVF 2021 — Tài liệu tham chiếu về nhiễu thực tế trên hóa đơn tiếng Việt và lưu ý điều khoản giấy phép *Research-only*.
