# Protocol test cuối (ĐÃ DUYỆT 10/12/2026, chưa chạy)

Người dùng duyệt ngày 10/12/2026. Code đóng băng tại commit `2a7cb5d`.

Viết 9/12/2026, trước khi mở bất kỳ điểm nào trên DeepSpeak test. Chạy một lần trong đợt 21–27/12. Không chỉnh gì sau khi xem kết quả.

## 1. Câu hỏi
API mới (V-B + M1 + M2, chọn trên val 30/11) có bắt được nhiều video giả DeepSpeak hơn API cũ (chỉ V-B, ngưỡng 0,7976) trên dữ liệu chưa từng dùng để chọn gì không?

## 2. Dữ liệu
- DeepSpeak v2 test: 3.285 video ở /mnt/d/datasets/deepspeak_v2/test_raw. Gồm 1.863 thật và 1.422 giả: diff2lip 192, facefusion 218, hellomeme 245, latentsync 277, liveportrait 252, memo 238. 56 danh tính test, không trùng với train/val (configs/deepspeak_split.csv).
- Chưa video nào trong tập này được dùng để train, chọn epoch, chọn ngưỡng hay chọn kết hợp.
- Nhãn lấy theo thư mục: `real` là thật, các thư mục còn lại là giả. Danh tính để bootstrap theo cụm: video thật lấy cột `identity` trong annotations-real; video giả lấy `identity-target` trong annotations-fake. 6 video HelloMeme có tên không khớp annotations (ghi nhận từ lúc xử lý) nên mỗi video là một cụm riêng.

## 3. Hai hệ so sánh (đóng băng)
- **API cũ:** V-B 3 seed, cùng đường ống cắt mặt như API mới, cờ giả khi V-B ≥ 0,7976.
- **API mới:** code `src/combo_core.py` + `configs/combo_api.json` ở commit đóng băng `2a7cb5d`. Cờ giả khi V-B ≥ 0,83425 hoặc TB(z M1, z M2) ≥ 2,36515.
- Chạy trên GPU (autocast), giống lúc kiểm tra khớp. Khác biệt CPU/GPU được báo ở mục kiểm tra khớp.
- Video không chấm được (không thấy mặt, hoặc ít hơn 16 frame) tính là "không gắn cờ" cho cả hai hệ, và báo số lượng.

## 4. Chỉ số chính (quyết định)
- **Tỉ lệ bắt video giả** (TPR) của API mới trừ đi của API cũ, trên 1.422 video giả.
- Khoảng 95% tính bằng bootstrap ghép cặp, lấy mẫu lại theo danh tính (56 cụm), 2.000 lần.
- **Kết luận "API mới tốt hơn"** khi cận dưới khoảng 95% của hiệu TPR > 0 **và** tỉ lệ báo nhầm trên 1.863 video thật của API mới không cao hơn API cũ quá 3 điểm (cận trên khoảng 95% của hiệu FPR ≤ 3 điểm).

## 5. Báo thêm (không quyết định)
- TPR theo từng kiểu giả.
- FPR trên video thật, có khoảng 95%.
- AUC của từng thành phần (V-B, M1, M2).
- Thành phần nào kích hoạt cờ.
- Thời gian xử lý.
- So với val: bắt 61,09%, báo nhầm DS val 8,15% (API mới); bắt 31,47%, báo nhầm DS val 11,18% (API cũ).

## 6. Quy tắc
- Code, ngưỡng và hằng số đóng băng tại commit ghi ở mục 3. Không chạy thử trên test, không xem điểm từng phần trước khi chạy xong.
- Chạy đúng một lần. Lỗi kỹ thuật (máy tắt, hết đĩa) thì chạy tiếp các video còn lại, không chạy lại video đã có điểm.
- Báo mọi kết quả, kể cả khi API mới không tốt hơn.
- Audio (v4) và SyncNet không thuộc protocol này; nếu cần thì viết mục riêng.

## Ghi trước khi chạy (23/12/2026)
- Người dùng yêu cầu chạy test cuối ngày 23/12/2026. Chưa có điểm test nào của hệ mới được mở trước lúc ghi mục này.
- Script: `scripts/final_test.py` (đã thử trên val, không dùng test). Mã `src/`, `configs/` ở commit `33928a9`; các file của API hình không đổi so với `2a7cb5d`.
- Bootstrap: 2.000 lần, seed 2026, phân vị 2,5–97,5. Hiệu báo nhầm và hiệu bắt tính trên cùng cách chia cụm.
- Hai phần hình (GPU) và audio (CPU) chạy song song, nên thời gian xử lý đo được là lúc máy bận, không phải latency chuẩn.
- SHA-256 (16 ký tự đầu):
- `scripts/final_test.py`: `33a333932d587f9e`
- `src/combo_core.py`: `399676c59c59c94d`
- `src/preprocess_ds.py`: `ea4c425fc94d7dad`
- `src/train_ds_m2.py`: `6b9b9b1b0d2415d1`
- `src/api_core.py`: `413386f16664fd25`
- `src/audio_core.py`: `e7dfd92d3674cfcf`
- `src/audio_common.py`: `8c9efa8039fa26d3`
- `configs/combo_api.json`: `277836c4e01712cb`
- `configs/audio_api.json`: `4e42331ceec2c2b3`
- `checkpoints_audio_v2c_s44/best_mlp.pt`: `b4252ba82233d5ed`
- `checkpoints_audio_v4_s42/best_mlp.pt`: `194ac95e2e6a6de4`
- `checkpoints_audio_v4_s43/best_mlp.pt`: `359d4e014e10ba39`
- `checkpoints_audio_v4_s44/best_mlp.pt`: `b398251eb1032262`
- `checkpoints_ds_m1_s42/best_effnet_b0.pt`: `54305b7f6d31ce91`
- `checkpoints_ds_m1_s43/best_effnet_b0.pt`: `bdbb493fefdc9977`
- `checkpoints_ds_m1_s44/best_effnet_b0.pt`: `bd26487c1f4c34ff`
- `checkpoints_ds_m2_s42/best_r2p1d.pt`: `92efc91e51124fa7`
- `checkpoints_ds_m2_s43/best_r2p1d.pt`: `cf783bb6a5ef81f3`
- `checkpoints_ds_m2_s44/best_r2p1d.pt`: `4923932ec42e97e1`
- `checkpoints_video_vb_s42/best_effnet_b0.pt`: `3957b0f2d2796ab0`
- `checkpoints_video_vb_s43/best_effnet_b0.pt`: `c4129a17360cf947`
- `checkpoints_video_vb_s44/best_effnet_b0.pt`: `e377472a4c6b9a89`

## Kết quả (23/12/2026 11:26, chạy một lần)
- 3.285/3.285 video chấm được. Nguồn số: `reports/final/ket_qua.json`, `reports/final/video.csv`.
- Bắt: API mới 964/1.422 = 67,8% (65,3–70,2); API cũ 538/1.422 = 37,8% (35,3–40,4). Hiệu +30,0 điểm (+22,3; +37,9).
- Báo nhầm: API mới 259/1.863 = 13,9% (12,4–15,5); API cũ 309/1.863 = 16,6% (15,0–18,3). Hiệu −2,7 điểm (−4,4; −1,3).
- **Đạt cả hai điều kiện: API mới tốt hơn API cũ.** Giữ V-B + M1 + M2 trong API, không đổi ngưỡng.
- Báo nhầm cao hơn kiểm định (8,15%): 258/259 do V-B, thuộc 18/56 người (phân tích thêm sau khi có kết quả).
