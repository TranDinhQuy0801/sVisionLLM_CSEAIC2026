# REAL_VAL tiếng Việt v3 — bàn giao cho trưởng nhóm duyệt

## Trạng thái

- Đã chuẩn bị `real_val.zip` tại máy Thọ: 21 ảnh (8 nội bộ, 13 công khai), 21 nhãn ghép và 42 bản ghi (21 P1, 21 P2). Gói dùng `data/real_val/` làm tiền tố và chứa thêm ghi chú bàn giao chi tiết.
- `build` và `qc` PASS; đã giải nén vào thư mục mới, chạy lại `qc` và kiểm đúng ảnh, nhãn, schema và đáp án theo từng bản ghi. Golden QC PASS với 6 bản ghi.
- Chưa chuyển được tệp lên Drive; chưa ghi nhận kết quả kiểm chéo độc lập R1.5 hay điểm v1 trên REAL_VAL. Đây là bộ đầu cho hiệu chuẩn, chưa đạt toàn bộ mục tiêu R1: metadata độ khó đang đồng nhất, chưa có negative và chưa xác nhận tỷ lệ kiểu chụp.
- PR này **chỉ bàn giao tài liệu**. Không đưa ZIP, ảnh, nhãn, manifest, OCR, văn bản nguồn hoặc thông tin cá nhân lên Git. Chuyển dữ liệu qua Drive theo `THO.md` §R1.2; bộ giữ riêng cho đánh giá, không dùng để train.

## Quy ước và ngoại lệ cần duyệt

- P1 dùng schema tiếng Anh `snake_case`, giữ distractor `null`; giá trị chung khớp P2. P2 dùng nhãn in đã chuẩn hóa, giữ nhóm, thứ tự hàng và cách viết nguyên văn. Có nhãn nhưng ô trống hoặc bị che → `null`; trường không xuất hiện không tự thêm vào P2.
- Bản v3 giữ `m3_…` cho các trường mét khối ở `pub_002` và `pub_004`. Đây là ngoại lệ cần nhóm chốt: normalizer hiện bỏ ký tự `³` trong `M³`. QC xác nhận cú pháp key, không xác nhận ngoại lệ đúng luật chấm. Không đổi scorer.
- `NOTE` cho cột chưa có tên ở `int_003`, `pub_007`, `pub_012` nằm cạnh `p2`, không vào ground truth; không đồng nhất với `note` của bảng không có tiêu đề. Rà riêng phạm vi phần Payoo của `int_003` và phần `header_info` thứ hai ở `int_007` trước khi khóa bản chấm.
- `pub_008` và `pub_009` khác file ảnh nhưng bản chép có cùng nội dung. Cần chốt giữ cả hai hay chỉ tính một chứng từ khi diễn giải kết quả.

## Việc cần trưởng nhóm xác nhận

- [ ] Chỉ định người kiểm chéo R1.5 (Long hoặc Quý): lấy ngẫu nhiên 10 nhãn so với ảnh; nếu một ảnh sai hơn một trường thì rà toàn bộ tập.
- [ ] Chốt các ngoại lệ key, phạm vi và hai ảnh cùng nội dung trước khi khóa tập; nếu đổi ảnh/nhãn hoặc loại mẫu thì tạo phiên bản mới và chạy `build`/`qc` lại.
- [ ] Xác nhận thư mục Drive và quyền tải lên cho Thọ; không đính kèm dữ liệu vào GitHub.
- [ ] Sau khi nhận ZIP và chốt kiểm chéo, chạy Phần B của `notebooks/colab_run2_eval.ipynb`. Nếu dùng nguyên v3, xác nhận `HAS_REAL=True` và `real` có 42 bản ghi trước khi chạy. Nếu `data/real_val/` đã có sẵn, notebook có thể bỏ qua bước giải nén; kiểm manifest đang được dùng. Báo điểm v1 trên REAL_VAL và ba lỗi phổ biến cho Quý, không dùng điểm val cũ thay thế.
