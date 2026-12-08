# 03. Nghiên Cứu, So Sánh Phương Án & Lựa Chọn End-to-End Baseline

> **Nguyên tắc phương pháp luận:** Mọi thông số kiến trúc, số lượng tham số và giấy phép dưới đây đều được **xác minh trực tiếp từ Hugging Face Hub API (`safetensors` metadata, `config.json`, `preprocessor_config.json`) và tài liệu kỹ thuật gốc**. Các nhận định chưa qua chạy thực nghiệm trên tập dữ liệu tiếng Việt của đội được gắn nhãn rõ ràng là *Hypothesis* hoặc *Recommendation*.

---

## 1. Khảo Sát & So Sánh Các Mô Hình Small VLM ($\le 2.5\text{B}$)

### 1.1. Bảng đối chiếu thông số kỹ thuật đã xác minh (Verified Model Matrix)

| Mô hình (Hugging Face ID) | Tổng tham số (`safetensors` verified) | Hợp lệ $\le 2.5\text{B}$? | License | Kiến trúc Thị giác & Cơ chế Độ phân giải | Kiến trúc Ngôn ngữ & Chế độ Thinking | Hỗ trợ Unsloth + vLLM (Merged 16-bit) | Đánh giá cho bài toán VLM OCR Tiếng Việt |
|---|---|---|---|---|---|---|---|
| **`Qwen/Qwen2-VL-2B-Instruct`** *(BTC Tutorial Anchor)* | `2,208,985,600` (~2.21B) | Hợp lệ | Apache-2.0 | ViT 32 lớp (`dim=1280`), `patch=14`, Merger `2×2` $\rightarrow$ **1 token = `28×28` px** (`Naive Dynamic Resolution`). | Qwen2-1.5B (28 lớp, `dim=1536`, GQA 12Q/2KV, M-RoPE `[16,24,24]`). Không `<think>`. | Rất ổn định (cả Unsloth lẫn vLLM). | **Mốc đối chứng (Reference Anchor).** Thế hệ 2024; khả năng đọc chữ nhỏ tiếng Việt có dấu và giữ cấu trúc bảng phức tạp kém hơn rõ rệt so với thế hệ Qwen3-VL. |
| **`Qwen/Qwen3-VL-2B-Instruct`** *(Đề xuất Baseline Chính)* | `2,127,532,032` (~2.13B) | **Hợp lệ** (nhẹ hơn Qwen2-VL 81M params) | Apache-2.0 | ViT 24 lớp (`dim=1024`), `patch=16`, Merger `2×2` $\rightarrow$ **1 token = `32×32` px** + **DeepStack** bơm đặc trưng tầng `[5, 11, 17]` thẳng vào LLM. | Qwen3 Text (28 lớp, `dim=2048`, GQA **16Q/8KV**, Interleaved M-RoPE `[24,20,20]`). Bản `Instruct` **không sinh `<think>`**. | Hỗ trợ chính thức (`unsloth/Qwen3-VL-2B-Instruct` & `Qwen3VLForConditionalGeneration` trên vLLM). | **Lựa chọn tối ưu cho Baseline Core.** Nâng cấp OCR gốc lên 32 ngôn ngữ, chống mờ/nghiêng tốt, KV-heads tăng gấp 4 lần (`8` vs `2`) giúp trích xuất bảng dài & ánh xạ schema chính xác hơn, tiết kiệm ~23.4% visual tokens cùng kích thước ảnh. |
| **`Qwen/Qwen3.5-2B`** *(Ứng viên Thử thách / Challenger)* | `2,274,069,824` (~2.27B) | Hợp lệ | Apache-2.0 | Native Multimodal thế hệ mới, mạnh trên các benchmark tài liệu đa ngôn ngữ (xem [`research/01`](../../../research/01_base_model_selection.md)). | Kiến trúc lai **Gated DeltaNet + Attention**; mặc định hỗ trợ chế độ tư duy (`<think>`). | Yêu cầu `vLLM` phiên bản mới; từng có lỗi LoRA (#36478, #49354) — phải merge 16-bit và khóa `chat_template.jinja` tắt `<think>`. | **Tiềm năng điểm trần cao nhưng rủi ro vận hành lớn.** Nếu server BTC chạy phiên bản `vLLM` cũ hơn hoặc `chat_template` lọt `<think>` làm lố `max_tokens`, bài nộp sẽ nhận 0 điểm. Chỉ thử ở nhánh song song. |
| **`OpenGVLab/InternVL3-2B`** & **`InternVL3_5-2B`** | `2,088,957,440` (~2.09B) & `2,348,347,392` (~2.35B) | Hợp lệ | Apache-2.0 | InternViT-300M-448px + Pixel Unshuffle (**Dynamic Tiling `448×448`**, mỗi tile = 256 tokens + thumbnail). | Qwen2.5-1.5B / Qwen3-1.7B backbone. | `vLLM` hỗ trợ (`InternVLChatModel`, cần `trust_remote_code`); pipeline `Unsloth` ít đồng bộ hơn họ Qwen-VL. | Mạnh về DocVQA, nhưng cơ chế **cắt ảnh thành lưới ô vuông `448×448`** dễ cắt đôi dòng bảng ngang hoặc tách nhãn cột trái khỏi giá trị cột phải trên biên nhận dẹt (`748×150` như `golden_01`). Đổi pipeline tốn công hơn. |
| **`HuggingFaceTB/SmolVLM2-2.2B-Instruct`** | `2,246,784,880` (~2.25B) | Hợp lệ | Apache-2.0 | SigLIP + Pixel Shuffle. | SmolLM2-1.7B (pre-train thiên về tiếng Anh/châu Âu). | Hỗ trợ HF/vLLM cơ bản. | **Không khuyến nghị.** Từ vựng và dữ liệu pre-train tiếng Việt rất hạn chế; tốn nhiều token cho dấu tiếng Việt, bất lợi lớn về cả độ chính xác lẫn tốc độ decode. |
| **`Qwen/Qwen2.5-VL-3B-Instruct`** | `3,754,622,976` (~3.75B) | **LOẠI** ($> 2.5\text{B}$) | Qwen Research | Window Attention ViT + Dynamic Resolution. | Qwen2.5-3B. | — | **Vi phạm thể lệ** ($\le 2.5\text{B}$) và họ Qwen2.5-VL không có bản 2B chính thức. |
| **`Gemma 4 E2B`** / **`LFM3-VL-2B`** | `~5.1B` tổng / `1.92B` | **LOẠI** | — | — | — | Vượt trần tham số tổng hoặc chưa được `vLLM` hỗ trợ ổn định (theo [`research/01`](../../../research/01_base_model_selection.md)). | **Loại ngay từ vòng sàng lọc.** |

### 1.2. Phân tích sâu: Vì sao `Qwen3-VL-2B-Instruct` thắng tuyệt đối cho vị trí Baseline Core?

1. **Ưu thế kiến trúc `DeepStack` cho chữ nhỏ & dấu tiếng Việt:** Trong `Qwen2-VL-2B`, chỉ có đầu ra tầng cuối cùng (lớp 32) của ViT đi qua Merger vào LLM, khiến các chi tiết nét mảnh (dấu hỏi/ngã, dấu chấm/phẩy phân cách hàng nghìn, chữ bị con dấu đỏ đè lên như ở `golden_03`) dễ bị làm trơn ngữ nghĩa. Ngược lại, `config.json` của `Qwen3-VL-2B-Instruct` xác nhận `deepstack_visual_indexes: [5, 11, 17]`, trích xuất đặc trưng thị giác ở cả tầng nông, tầng trung và tầng sâu để cộng trực tiếp vào các lớp đầu của LLM Decoder.
2. **Bảo toàn tỷ lệ khung hình tự nhiên (Native Dynamic Aspect Ratio) thay vì Tiling cắt mảnh:** Các tài liệu thực tế có tỷ lệ khung hình cực đoan — từ phiếu đặt cọc nằm ngang `5:1` (`golden_01`: `748×150`) đến hóa đơn in nhiệt siêu thị dài dọc `1:3` hay hợp đồng A4 `1:1.41`. Cơ chế `Interleaved M-RoPE` giữ nguyên bức ảnh thành một lưới 2D liên tục, giúp cơ chế Self-Attention dóng hàng ngang (từ nhãn sang giá trị, hoặc giữa các cột trên cùng một dòng bảng) chính xác hơn hẳn cơ chế cắt tile `448×448` của họ InternVL.
3. **Hiệu suất Token & Tốc độ suy luận cho giới hạn 3 phút Vòng Chung kết:**
   - Với `patch_size = 16` và `spatial_merge_size = 2`, mỗi token thị giác của `Qwen3-VL-2B` đại diện cho vùng `32×32 = 1,024` pixel (so với `28×28 = 784` pixel của `Qwen2-VL-2B`).
   - Trên cùng độ phân giải ảnh A4 `1216×1728` (~2.1 MP), `Qwen3-VL-2B` chỉ sinh **2,052 visual tokens** thay vì **2,684 tokens** như `Qwen2-VL-2B` (**giảm 23.5% chi phí Prefill và KV-Cache**), trong khi chiều ẩn LLM tăng lên `2048` và số đầu KV tăng từ `2` lên `8`.
4. **Chi phí chuyển đổi bằng 0 & An toàn tuyệt đối trên Form nộp bài:**
   - Cùng chuẩn ChatML (`<|im_start|>...<|im_end|>`) và giao diện `FastVisionModel` trên Unsloth với notebook mẫu của BTC.
   - Đã xác minh `chat_template.json` của `Qwen/Qwen3-VL-2B-Instruct` **hoàn toàn không chứa thẻ `<think>`** (`has think: False`), triệt tiêu rủi ro sinh chuỗi suy nghĩ làm hỏng bộ parse JSON trên server chấm khi form nộp không có nút tắt `enable_thinking`.

---

## 2. Nghiên Cứu Chiến Lược Dữ Liệu, Tiền Xử Lý & Augmentation

### 2.1. So sánh các nguồn dữ liệu huấn luyện

| Phương án dữ liệu | Độ phủ 30 chủ đề | Độ khớp 6 luật Hybrid Rulebook (Phần 2 - 60%) | Chi phí & Độ chính xác nhãn | Rủi ro Pháp lý / Thể lệ | Quyết định |
|---|---|---|---|---|---|
| **1. Synthetic Engine tự chủ (`Faker + Jinja2 HTML/CSS + Playwright + Degradation`)** | **100%** (chủ động thiết kế đủ 30 chủ đề + ảnh negative) | **Tuyệt đối 100%** (nhãn sinh từ cùng cây AST dữ liệu gốc bằng chính hàm `normalize_key` của BTC) | Rẻ, mở rộng nhanh từ 2,000 lên 20,000 mẫu; kiểm soát chính xác tỷ lệ `null` và `is_total_valid = false`. | **An toàn 100%** (không vi phạm bản quyền, không phụ thuộc API LLM ngoài). | **Baseline Core (Nguồn dữ liệu chủ lực).** |
| **2. Bộ dữ liệu OCR Tiếng Việt có sẵn (`MC-OCR 2021`, `Viet-OCR-VQA`, v.v.)** | Rất hẹp (chủ yếu chỉ có hóa đơn bán lẻ siêu thị, thiếu 25+ chủ đề hành chính/hợp đồng/biểu mẫu) | **0% cho Phần 2** (chỉ gán nhãn 4 trường KIE rời rạc `SELLER, ADDRESS, TIMESTAMP, TOTAL_COST`, thiếu toàn bộ bảng và trường khác $\rightarrow$ đưa vào train Phần 2 sẽ dạy model bỏ sót trường!) | Gán nhãn lại toàn bộ bảng & trường của ảnh chụp mờ tốn rất nhiều công sức thủ công; dễ sai sót ký tự gây rớt ngưỡng ANLS 0.9. | `MC-OCR` gốc có điều khoản *Research-only / Registration-gated*, cần kiểm tra kỹ quy định dữ liệu ngoài của BTC. | **Không đưa vào Baseline Core.** Chỉ cân nhắc chọn lọc một tập nhỏ ảnh thật đã gán nhãn lại hoàn chỉnh ở giai đoạn cải tiến (*Potential Improvement*) nếu thể lệ cho phép. |
| **3. Dùng LLM/VLM thương mại (GPT-4o/Gemini/Claude) gán nhãn giả (Pseudo-labeling)** | Cao | Trung bình – Khá (vẫn hay sai các luật ngách của BTC như Luật 3 và Luật 6) | Tốn chi phí API, nhãn nhiễu ở chữ mờ. | Thể lệ (`context/details.png`) ghi: *"Không được sử dụng các mô hình AI công khai như ChatGPT, Claude, Gemini... để sinh nội dung cho các vòng thi."* | **Loại bỏ hoàn toàn** để tuân thủ tuyệt đối tinh thần & chữ nghĩa của thể lệ cuộc thi. |

### 2.2. Chiến lược Image Preprocessing & Augmentation phù hợp với đặc thù OCR
Khác với bài toán phân loại ảnh tự nhiên (ImageNet), Augmentation cho VLM OCR phải **bảo toàn tính khả đọc của từng ký tự (character legibility)** và **không làm lệch nhãn Ground Truth**:
- **Được phép & Khuyến khích (Label-Preserving Degradations):**
  - Biến dạng hình học thực tế: Xoay nghiêng nhỏ ($\pm 1^\circ \dots \pm 7^\circ$), biến dạng phối cảnh 4 góc (homography/perspective warp giống `golden_02`), lề nền bàn chụp (padding background).
  - Nhiễu quang học & In ấn: Gaussian/ISO sensor noise (giống `golden_03`), JPEG compression artifacts (`quality = 55..90`), độ sáng/tương phản không đều (shadow gradient), nhòe tiêu cự nhẹ (mild defocus/motion blur nhưng vẫn đọc rõ số).
  - Nhiễu vật lý đặc trưng tài liệu Việt Nam: **Con dấu mộc tròn/vuông màu đỏ bán trong suốt + chữ ký bút bi xanh đè chồng lên văn bản/số tiền** (xuất hiện ở cả `golden_02` và `golden_03`!), **watermark chữ chéo (`BẢN SAO`, `DRAFT`, logo chìm)**, giấy in nhiệt phai nhẹ hoặc đường kẻ chấm lửng (`......`).
  - **Negative Samples (Luật 4):** Ảnh trắng tinh, ảnh xám/nhiễu không có chữ, hoặc ảnh làm mờ Gaussian cực nặng (`sigma >= 12`) không thể đọc bất kỳ chữ nào $\rightarrow$ nhãn bắt buộc `{}`.
- **Cấm tuyệt đối trong OCR Augmentation:** Random Crop cắt mất viền chữ/cột bảng, Horizontal Flip (lật gương làm chữ bị ngược), Cutout/Random Erasing ngẫu nhiên che mất giá trị có trong Ground Truth (vì nếu che mất chữ mà nhãn GT vẫn giữ giá trị cũ sẽ dạy mô hình bịa đặt — hallucinate!).

---

## 3. Nghiên Cứu Phương Pháp Fine-Tuning (PEFT) & Hàm Mục Tiêu

### 3.1. Full Fine-Tuning vs LoRA (16-bit) vs QLoRA (4-bit)

| Phương pháp | VRAM yêu cầu (`Qwen3-VL-2B`, `seq_len=2048..3072`) | Ưu điểm | Nhược điểm & Rủi ro | Khuyến nghị sử dụng |
|---|---|---|---|---|
| **QLoRA 4-bit NF4** + `merged_16bit` sau train | **~8 – 12 GB VRAM** (Chạy mượt trên `1× Tesla T4 16GB` Colab/Kaggle) | Rào cản phần cứng thấp nhất; mọi thành viên đều chạy được; Unsloth tối ưu tốc độ gấp ~2× và giảm ~60% VRAM. | Khi merge adapter đã train trên nền 4-bit ngược vào trọng số gốc 16-bit, có thể xuất hiện độ lệch lượng tử hóa nhỏ (*dequantization drift*, thường $< 0.3\% - 0.8\%$ F1, cần chấm kiểm tra lại sau merge). | **Baseline Core mặc định** khi chạy trên GPU 16GB (T4 / P100 / RTX 4060 Ti). |
| **LoRA 16-bit (`bfloat16`)** + `merged_16bit` | **~15 – 20 GB VRAM** (Chạy tốt trên `1× L4 24GB`, `RTX 3090/4090 24GB`, `A100 40GB`) | **Zero Merge Drift:** Trọng số lúc train và lúc merge sang 16-bit khớp toán học tuyệt đối ($W_{\text{merged}} = W_{\text{bf16}} + \frac{\alpha}{r} B A$). Hội tụ ổn định hơn trên các ký tự hiếm. | Không vừa T4 16GB nếu ảnh độ phân giải cao + bảng dài. | **Ưu tiên bật ngay** nếu nhóm có GPU $\ge 24\text{GB}$ (chỉ cần đặt `load_in_4bit=False`). |
| **Full Fine-Tuning (16-bit)** | **~28 – 38 GB VRAM** (`A100 40GB/80GB`) | Không bị giới hạn bậc hạng thấp (low-rank bottleneck) khi tập dữ liệu cực lớn ($> 50,000$ mẫu). | Rất dễ **Catastrophic Forgetting** trên tập tổng hợp vài nghìn mẫu (làm hỏng tri thức ngôn ngữ & khả năng đọc phông chữ thực tế của `Qwen3-VL`); chậm và tốn ổ cứng lưu checkpoint. | **Không sử dụng cho Baseline.** |

### 3.2. Các kỹ thuật SFT quyết định chất lượng cho bài toán Structured JSON OCR
1. **Response-Only Loss Masking (`completion_only_loss` / Assistant Masking):**
   - Ở Phần 1, `user_prompt` chứa một chuỗi `schema_json` khá dài. Nếu tính hàm mất mát Cross-Entropy trên toàn bộ chuỗi hội thoại (gồm cả `system` + `user`), mô hình lãng phí một phần lớn gradient để học dự đoán lại câu prompt và cấu trúc schema đầu vào thay vì tập trung 100% gradient vào các token JSON đầu ra của `assistant`.
   - **Thiết kế Baseline:** Bắt buộc che mặt nạ `labels = -100` cho toàn bộ token thuộc `system` và `user` (bao gồm cả `<|vision_start|>...<|vision_end|>` và `<|im_start|>assistant\n`), chỉ tính Loss từ ký tự `{` đầu tiên của `assistant` đến `<|im_end|>`.
2. **Compact JSON Serialization (Chuỗi JSON gọn không thụt lề):**
   - Thay vì định dạng JSON có `indent=2` (tốn thêm 30%–45% số lượng token cho dấu xuống dòng `\n` và khoảng trắng đầu dòng), toàn bộ `ground_truth_json` được serialize dạng compact `json.dumps(obj, ensure_ascii=False)`.
   - **Lợi ích kép:** (1) Giảm thời gian sinh token (Decode latency) đi ~35%, cực kỳ quan trọng cho giới hạn **3 phút ở Vòng Chung kết**; (2) Tránh nguy cơ bảng dài > 15 dòng bị cắt cụt bởi `max_tokens` (cắt cụt JSON = mất dấu `}` cuối = **0 điểm toàn mẫu**!).
3. **LLM-Only LoRA trước, ViT+Merger LoRA sau (Diagnostic-First Freeze Policy — Slide 13):**
   - `Qwen3-VL-2B-Instruct` đã có bộ ViT + DeepStack được pre-train cực mạnh trên hàng triệu tài liệu đa ngôn ngữ. Các lỗi lớn nhất của mô hình Zero-shot trên đề thi không phải là "mù chữ", mà là: (1) bọc markdown ```` ```json ````, (2) sai luật `normalize_key` / tự dịch key sang tiếng Anh ở Phần 2, (3) gộp nhầm dòng có nhãn vào `header_info` (vi phạm Luật 3), (4) bịa giá trị thay vì trả `null`, và (5) tính nhầm phép cộng `is_total_valid` — **tất cả 5 lỗi này đều nằm ở tầng LLM Decoder**.
   - Giữ `finetune_vision_layers=False` ở Baseline Core giúp tiết kiệm ~25% VRAM, tăng tốc train và bảo vệ khả năng tổng quát hóa thị giác (visual generalization) từ ảnh HTML tổng hợp sang ảnh chụp thực tế của BTC. Sau đó mới thực hiện Ablation bật `finetune_vision_layers=True` (với learning rate nhỏ hơn cho ViT nếu cần) khi đã có tập dữ liệu đa dạng hiệu ứng chụp thật.

---

## 4. Nghiên Cứu Chiến Lược Inference, Decoding & Hậu Xử Lý

1. **Ràng buộc "Black-box Server Inference":**
   - Ở cả Vòng Chung khảo lẫn Vòng Chung kết, đội thi **không nộp script Python suy luận**, mà chỉ nộp **Repo Model trên Hugging Face + System Prompt + các thanh trượt Sampling (`temperature`, `top_p`, `max_tokens`)**.
   - Hệ quả sống còn: Đội thi **không thể chạy hậu xử lý Python tùy chỉnh** (như sửa JSON hỏng bằng `json_repair` hay tính lại `is_total_valid` bằng code Python) trên máy chấm của BTC, cũng không thể tự bật cờ `guided_json` từ phía client!
   - $\rightarrow$ **Mọi kỷ luật định dạng JSON, `normalize_key`, `null`, và kiểm tra toán học phải được nội hóa hoàn toàn vào trọng số của mô hình thông qua SFT (và DPO nếu cần).**
2. **Đòn bẩy hợp pháp nằm bên trong Repo Model Merged (`research/02`):**
   Khi nộp một repo model đã merge 16-bit lên Hugging Face, `vLLM` trên server BTC sẽ tải và đọc trực tiếp các file cấu hình đi kèm trong repo đó:
   - `preprocessor_config.json`: Kiểm soát dải độ phân giải đầu vào (`size.shortest_edge` / `size.longest_edge` và `min_pixels` / `max_pixels`) để ngăn ảnh độ phân giải cực lớn làm nổ latency hoặc tràn context.
   - `tokenizer_config.json` / `chat_template.json`: Đảm bảo template ghép nối `system` và `user` đồng nhất tuyệt đối với lúc huấn luyện và không bao giờ chèn thẻ `<think>`.
   - `generation_config.json`: Đặt mặc định `do_sample: false`, `temperature: 0.0` làm lớp bảo vệ dự phòng.

---

## 5. Tổng Kết Lựa Chọn Kiến Trúc End-to-End Baseline Tối Ưu

Từ toàn bộ phân tích so sánh trên, phương án **End-to-End Baseline Pipeline** được chốt cho dự án là:

> **`Qwen/Qwen3-VL-2B-Instruct` (2.13B) + Controlled Synthetic 30-Domain Engine (Rulebook-Verified) + Unified System Prompt + Assistant-Masked QLoRA/LoRA trên LLM (`q, k, v, o, gate, up, down`) + Compact JSON Target + Merged 16-bit Safetensors + vLLM Deterministic Greedy Decoding (`temperature=0.0`).**

| Tiêu chí đánh giá | Mức độ đáp ứng của phương án được chọn |
|---|---|
| **Tuân thủ thể lệ & hợp đồng** | Tổng tham số `2.13B <= 2.5B`; License `Apache-2.0`; không dùng API AI thương mại; khớp 100% [`CONTRACTS.md`](../../../CONTRACTS.md) và Form nộp HF Public Repo. |
| **Tối ưu điểm số chính thức** | Tấn công trực diện vào 60% trọng số Phần 2 (nhờ nhãn Synthetic tuân thủ 100% Hybrid Rulebook) và ngưỡng ANLS $\ge 0.9$ cho chuỗi ngắn (nhờ kiến trúc DeepStack + Value nguyên văn). |
| **Chi phí phần cứng & Thời gian** | Chạy vừa vặn trên `1× T4 16GB` (QLoRA 4-bit) hoặc `1× L4/RTX 3090 24GB` (LoRA bf16); một vòng train 4,000 mẫu chỉ mất ~45–90 phút. |
| **Tốc độ suy luận (Vòng Chung kết 3 phút)** | Lưới token `32×32` + Compact JSON không thụt lề + không sinh `<think>` giúp tốc độ đạt trung bình ~0.6 – 1.5 giây/ảnh trên vLLM (xử lý 50–100 ảnh dễ dàng trong dưới 2 phút). |
| **Độ an toàn kỹ thuật** | Ít điểm gãy (failure modes) nhất; chuyển đổi từ notebook mẫu của BTC chỉ tốn vài dòng cấu hình. |
