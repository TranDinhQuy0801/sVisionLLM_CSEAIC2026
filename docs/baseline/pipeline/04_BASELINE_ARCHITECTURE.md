# 04. Kiến Trúc Mô Hình Baseline & Phối Trí Tài Nguyên Hệ Thống

> **Mô hình trung tâm (Baseline Core):** `Qwen/Qwen3-VL-2B-Instruct` (`2,127,532,032` tham số, `Apache-2.0`).
> **Mô hình đối chứng (Reference Anchor):** `Qwen/Qwen2-VL-2B-Instruct` (`2,208,985,600` tham số, `Apache-2.0`).

---

## 1. Sơ Đồ Kiến Trúc Vi Mô `Qwen3-VL-2B-Instruct` & Ranh Giới LoRA

Khác với kiến trúc nối tiếp đơn tuyến (ViT $\rightarrow$ Merger $\rightarrow$ LLM) của `Qwen2-VL-2B`, `Qwen3-VL-2B-Instruct` bổ sung đường truyền đa tầng **DeepStack** từ các lớp giữa của Vision Encoder sang thẳng các lớp đầu của LLM Decoder. Sơ đồ dưới đây thể hiện chính xác thông số từ `config.json` đã xác minh và phân vùng **Trainable vs Frozen**:

```mermaid
flowchart TD
    subgraph VIS["Nhánh Thị Giác (Vision Branch · Frozen ở Baseline Core)"]
        IMG["Ảnh tài liệu RGB (Tỷ lệ khung hình tự nhiên)"] --> RES["Smart Resize về bội số của 32 (Patch 16x16, Merge 2x2)"]
        RES --> VIT["Vision Transformer (24 khối, hidden=1024, 16 heads, 2D-RoPE)"]
        VIT -->|"Tầng cuối (Layer 24)"| MERGE["Spatial Patch Merger 2x2 (Gộp 4 patches -> 1 token chiều 2048)"]
        VIT -.->|"DeepStack Indexes [5, 11, 17]"| DS["Multi-level Visual Projectors (Chiều 2048 · Giữ nét mảnh & dấu tiếng Việt)"]
    end

    subgraph TXT["Nhánh Ngôn Ngữ (Text Branch · Frozen Embedding/Tokenizer)"]
        SYS["Unified System Prompt (prompts/system.txt)"] --> CHAT["ChatML Formatter (<|im_start|>...<|im_end|>)"]
        USR["User Prompt (P1: kèm {schema} | P2: không schema)"] --> CHAT
        CHAT --> TOK["Qwen3 Tokenizer (vocab=151,936) + Tied Word Embedding (dim=2048)"]
    end

    MERGE -->|"Chuỗi Visual Tokens (<|image_pad|>)"| CONCAT["Ghép chuỗi Multimodal Sequence"]
    TOK -->|"Chuỗi Text Tokens"| CONCAT

    subgraph DEC["LLM Decoder · Qwen3-2B Backbone (28 khối, hidden=2048)"]
        CONCAT --> L1["Các khối Decoder đầu + Cộng đặc trưng DeepStack"]
        DS -.->|"Tiêm đặc trưng đa cấp"| L1
        L1 --> L28["28x Transformer Blocks"]

        subgraph BLK["Bên trong mỗi khối Decoder (Gắn LoRA Adapter: TRAINABLE)"]
            ATT["GQA Self-Attention (16 Q heads, 8 KV heads, head_dim=128) + Interleaved M-RoPE [24,20,20]<br/>LoRA trên: q_proj, k_proj, v_proj, o_proj"]
            MLP["SwiGLU MLP (2048 -> 6144 -> 2048, SiLU)<br/>LoRA trên: gate_proj, up_proj, down_proj"]
            NORM["RMSNorm (eps=1e-6) · FROZEN"]
            ATT --> NORM --> MLP
        end
    end

    L28 --> HEAD["Tied LM Head (2048 -> 151,936) · FROZEN"]
    HEAD --> OUT["Autoregressive Greedy Decode -> Compact JSON Object {...}"]
```

---

## 2. Đối Chiếu Cấu Hình Nội Tại: `Qwen3-VL-2B` vs `Qwen2-VL-2B`

Bảng này tóm tắt những thay đổi tham số cốt lõi khi chuyển từ Notebook mẫu (`Qwen2-VL-2B`) sang Baseline chính (`Qwen3-VL-2B`):

| Thành phần | `Qwen/Qwen2-VL-2B-Instruct` *(Anchor)* | `Qwen/Qwen3-VL-2B-Instruct` *(Baseline Core)* | Ý nghĩa thực tiễn cho bài toán OCR / JSON |
|---|---|---|---|
| **Class Kiến trúc (`transformers`)** | `Qwen2VLForConditionalGeneration` | `Qwen3VLForConditionalGeneration` *(yêu cầu `transformers >= 4.57`)* | Đã có sẵn `transformers>=4.57` trong `requirements.txt` của nhóm. |
| **Tổng số tham số** | `2,208,985,600` (~2.21B) | `2,127,532,032` (~2.13B) | An toàn tuyệt đối dưới trần $\le 2.5\text{B}$ (còn dư ~372M tham số). |
| **Vision Encoder (ViT)** | 32 lớp, `embed_dim = 1280`, 16 heads | 24 lớp, `hidden_size = 1024`, 16 heads + **DeepStack `[5, 11, 17]`** | ViT gọn và nhanh hơn nhưng giàu thông tin chi tiết cục bộ hơn nhờ đường tắt DeepStack. |
| **Kích thước Patch & Lưới Token** | `patch = 14`, `merge = 2` $\rightarrow$ **bội số `28` (`784` px/token)** | `patch = 16`, `merge = 2` $\rightarrow$ **bội số `32` (`1,024` px/token)** | Cùng một bức ảnh, `Qwen3-VL` giảm **23.4%** số visual tokens $\rightarrow$ tăng tốc Prefill trên vLLM. |
| **LLM Decoder & KV Heads** | 28 lớp, `hidden = 1536`, `MLP = 8960`, **12 Q / 2 KV heads** | 28 lớp, `hidden = 2048`, `MLP = 6144`, **16 Q / 8 KV heads** | Dung lượng bộ nhớ chú ý KV tăng gấp **4 lần** (`8×128 = 1024` so với `2×128 = 256`), giảm mạnh hiện tượng "quên cột / trượt dòng" khi đọc bảng dài. |
| **Mã hóa vị trí không gian** | M-RoPE chuẩn `[16, 24, 24]` (`max_pos = 32,768`) | **Interleaved M-RoPE** `[24, 20, 20]` (`max_pos = 262,144`) | Phân bổ tần số xen kẽ đều cho chiều Cao & Rộng, cải thiện khả năng dóng hàng ngang trên biểu mẫu rộng. |
| **Khóa cấu hình Preprocessor** | `min_pixels`, `max_pixels` | `size.shortest_edge`, `size.longest_edge` *(vẫn nhận `min_pixels`/`max_pixels` qua `mm_processor_kwargs`)* | Khi khóa độ phân giải trong `preprocessor_config.json` của bản merge, phải kiểm tra đúng khóa `size` của `Qwen3VLProcessor`. |

---

## 3. Cơ Chế Điều Phối Hai Phần Thi Trong Một Mô Hình Duy Nhất (Unified Dual-Task Routing)

Do Form nộp bài chỉ cung cấp **01 ô System Prompt duy nhất**, mô hình hoạt động như một **Conditional Extraction State Machine** tự động rẽ nhánh dựa trên sự hiện diện của JSON Schema trong `user` message:

```mermaid
stateDiagram-v2
    [*] --> ReadInput: Nhận (System Prompt chung + Ảnh + User Prompt)
    ReadInput --> DetectMode: Phân tích ngữ cảnh User Prompt
    DetectMode --> ModeA_Part1: Phát hiện cấu trúc JSON Schema trong User Prompt
    DetectMode --> ModeB_Part2: Không có JSON Schema (Yêu cầu trích xuất toàn bộ)

    state ModeA_Part1 {
        [*] --> MapKeys: Ánh xạ ngữ nghĩa Nhãn Việt -> Key trong Schema
        MapKeys --> NullCheck1: Trường vắng mặt / bị che / ô trống -> null
        NullCheck1 --> MathCheck: Có key is_total_valid? -> Tính tổng & trả true/false
        MathCheck --> EmitJSON1: Xuất đúng các key thuộc Schema (không tự thêm key)
    }

    state ModeB_Part2 {
        [*] --> BlankCheck: Ảnh trắng tinh hoặc mờ không đọc được chữ nào?
        BlankCheck --> EmitEmpty: Đúng -> Xuất {}
        BlankCheck --> ParseZones: Sai -> Tách vùng Có nhãn vs Không nhãn (Luật 2 & 3)
        ParseZones --> FilterNoise: Loại bỏ số trang, watermark, slogan, con dấu (Luật 4)
        FilterNoise --> NormKeys: Chuẩn hóa nhãn bằng normalize_key (Luật 1)
        NormKeys --> GroupStruct: Gom Bên A/Bên B -> Nested Dict; Bảng -> List[Dict] (Luật 5)
        GroupStruct --> CopyLiteral: Giữ nguyên văn chuỗi giá trị; nhãn có ô trống -> null (Luật 6)
    }

    EmitJSON1 --> [*]
    EmitEmpty --> [*]
    CopyLiteral --> [*]
```

---

## 4. Phân Vùng Chiến Lược Tham Số: "Đụng Gì, Khóa Gì?"

Áp dụng nguyên lý chẩn đoán từ Slide 13 kết hợp đặc thù nộp **Merged 16-bit Model**:

| Khối kiến trúc | Chế độ ở `Baseline Core` | Chế độ ở `Potential Improvement` | Căn cứ kỹ thuật |
|---|---|---|---|
| **LLM Self-Attention** (`q_proj, k_proj, v_proj, o_proj`) | **TRAIN (LoRA)** | **TRAIN (LoRA)** | Học cách dóng tọa độ không gian từ token văn bản trên ảnh sang đúng `key_path` của JSON và phân biệt cặp nhãn đối xứng (`Bên A` vs `Bên B`). |
| **LLM SwiGLU MLP** (`gate_proj, up_proj, down_proj`) | **TRAIN (LoRA)** | **TRAIN (LoRA)** | Nội hóa quy tắc biến đổi ký tự `normalize_key` (bỏ dấu tiếng Việt, `đ -> d`), cú pháp JSON compact và phép kiểm tra số học `is_total_valid`. |
| **Vision Encoder (ViT 24 khối) + Merger + DeepStack** | **FROZEN** (`finetune_vision_layers=False`) | **ABLATION** (`finetune_vision_layers=True`, ưu tiên LR nhỏ hơn `2e-5 .. 5e-5`) | Giữ đóng băng ở vòng đầu để chống overfit vào phông chữ HTML tổng hợp. Vì đội nộp **Merged 16-bit**, khi bật ở vòng sau sẽ **không còn bị lỗi vLLM bỏ qua LoRA ViT**! |
| **Tokenizer, Tied Embeddings & `lm_head`, M-RoPE** | **FROZEN TUYỆT ĐỐI** | **FROZEN TUYỆT ĐỐI** | Thay đổi vocab/embedding với dữ liệu nhỏ gây sụp đổ phân phối ngôn ngữ và dễ gây lỗi tương thích trên engine `vLLM` của BTC. |

---

## 5. Ước Lượng Tài Nguyên Phần Cứng, Chi Phí & Thời Gian (Resource Estimation)

> **Ghi chú minh bạch:** Các con số dưới đây là ước lượng kỹ thuật dựa trên kích thước trọng số thực tế của `Qwen3-VL-2B-Instruct` (`2.13B` params $\approx 4.26\text{ GB}$ ở `bf16/fp16`, $\approx 1.35\text{ GB}$ ở `4-bit NF4`), kích hoạt Gradient Checkpointing của Unsloth và độ dài chuỗi `max_length = 2048 .. 3072`. Cần ghi nhận lại số đo `max_memory_allocated` thực tế ở lần chạy Smoke Test đầu tiên.

### 5.1. Ma trận cấu hình theo ngân sách GPU huấn luyện
| Cấu hình Phần cứng | Chế độ Nạp & Precision | Batch Size × Grad Accum | VRAM đỉnh dự kiến | Thời gian train ~4,000 mẫu (2 epochs, ~1,000 steps) | Chi phí / Nguồn khả dụng |
|---|---|---|---|---|---|
| **Tier 1 (Miễn phí): `1× NVIDIA T4 16GB`** *(Colab / Kaggle)* | QLoRA `4-bit NF4`, `fp16` *(T4 không hỗ trợ native `bf16`)* | `bs = 2`, `grad_accum = 8` *(Effective BS = 16)* | **~9.5 – 12.5 GB** *(LLM-only LoRA, `r=16`)* | ~90 – 130 phút | \$0 (Colab Free / Kaggle 30h/tuần). Lưu ý: khi merge sang 16-bit cần ~10–12 GB System RAM + GPU/CPU merge. |
| **Tier 2 (Khuyến nghị): `1× NVIDIA L4 24GB` hoặc `RTX 3090/4090 24GB`** | **LoRA `bfloat16`** (`load_in_4bit=False`) hoặc QLoRA `bf16` | `bs = 4`, `grad_accum = 4` *(Effective BS = 16)* | **~16.0 – 20.5 GB** *(LoRA 16-bit)* / **~10.5 GB** *(QLoRA)* | ~35 – 55 phút | Rất rẻ (~ \$0.30 – \$0.60 / run trên Vast.ai / RunPod / Colab Pro). **Triệt tiêu hoàn toàn lệch lượng tử hóa khi merge!** |
| **Tier 3 (Tốc độ cao): `1× NVIDIA A100 40GB/80GB`** | **LoRA `bfloat16`** (`load_in_4bit=False`), hỗ trợ `r=32..64` + ViT LoRA | `bs = 8`, `grad_accum = 2` *(Effective BS = 16)* | **~21.0 – 28.0 GB** *(kể cả bật ViT LoRA & `max_len=3072`)* | ~18 – 30 phút | Phù hợp cho chạy Ablation hàng loạt hoặc DPO ở giai đoạn nước rút. |

### 5.2. Ngân sách Dung lượng Lưu trữ & Thời gian Suy luận (`vLLM`)
- **Dung lượng gói nộp (Merged 16-bit Repo trên Hugging Face Hub):** `2.127B × 2 bytes ≈ 4.26 GB` trọng số `.safetensors` + ~15 MB tokenizer/config $\rightarrow$ Tổng repo **~4.3 GB** (upload từ Colab/Kaggle/Server lên HF Hub chỉ mất ~1–3 phút).
- **Ngân sách Suy luận Vòng Chung kết (Giới hạn cứng 3 phút = 180 giây):**
  - Với `vLLM` (PagedAttention + Continuous Batching) chạy mô hình `2.13B` ở `bf16/fp16`, giới hạn ảnh khoảng `512 – 1,024` visual tokens và sinh trung bình `180 – 350` compact JSON tokens:
  - Tốc độ xử lý tuần tự (`batch=1`): ~`0.8 – 1.8` giây/ảnh; xử lý theo lô đồng thời (`continuous batching` trên server BTC): ~`0.25 – 0.6` giây/ảnh $\rightarrow$ **Xử lý gói 50–100 câu hỏi trong khoảng 20 – 90 giây**, an toàn dưới ngưỡng 180 giây nếu kiểm soát chặt `max_pixels` và không để sinh lặp vô tận.

---

## 6. Đề Xuất Công Nghệ Khả Dụng (Optional Applicable Technologies)

> *Chỉ mang tính chất đề xuất tham khảo theo nhu cầu mở rộng của đội lập trình, không bắt buộc áp dụng toàn bộ vào Baseline Core.*

| Nhóm chức năng | Công nghệ Baseline đề xuất | Công nghệ thay thế / Bổ trợ tùy chọn | Khi nào nên cân nhắc sử dụng? |
|---|---|---|---|
| **Framework Huấn luyện** | `Unsloth` (`FastVisionModel`) + `TRL` (`SFTTrainer`) | `LLaMA-Factory`, `ms-swift` (ModelScope SWIFT — chính chủ đội Qwen) | Cân nhắc `ms-swift` nếu muốn đặt Learning Rate riêng biệt cho ViT/Merger và LLM một cách tự nhiên hoặc khi thử `Qwen3.5-2B` / `InternVL3.5-2B` chưa tương thích tốt trên Unsloth. |
| **Tăng tốc Attention** | `SDPA` (PyTorch 2.5+ mặc định) / Unsloth kernels | `FlashAttention-2` (`flash-attn`) | Bật trên GPU kiến trúc Ampere trở lên (`RTX 3090/4090, L4, A100`) khi chạy chuỗi dài $> 2048$ tokens để giảm bộ nhớ bậc hai. |
| **Quản lý Môi trường** | `uv` (2 venv tách rời: `.venv-train` và `.venv-vllm`) | `Docker` / `Modal` / `RunPod Template` | Tách 2 môi trường ảo bằng `uv` là cách nhẹ nhất để tránh xung đột phiên bản `torch`/`triton` giữa `unsloth` và `vllm` (như đã lưu ý trong `requirements.txt`). |
| **Theo dõi Thí nghiệm** | Bảng [`EXPERIMENTS.md`](../../../EXPERIMENTS.md) + log JSON nội bộ | `Weights & Biases (wandb)` hoặc `MLflow` | Bật `report_to="wandb"` nếu muốn theo dõi trực quan đường cong `train_loss` vs `eval_loss` để bắt sớm hiện tượng overfitting. |
