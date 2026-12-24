# Protocol test cuối, phần audio (ĐÃ DUYỆT 23/12/2026)

Viết 12/12/2026, trước khi chấm audio v4 trên bất kỳ tập test nào. Chạy một lần trong đợt 21–27/12, cùng đợt với test video (`docs/protocol_test_cuoi.md`). Không chỉnh gì sau khi xem kết quả.

## 1. Câu hỏi
API audio mới (v4, trung bình 3 seed) có bắt được giọng giả nhiều hơn API audio cũ (v2c_s44) mà không báo nhầm giọng thật nhiều hơn không?

## 2. Hai hệ so sánh (đóng băng)
- **Cũ:** `api_core.AudioEngine` (v2c_s44). Cờ nghi ngờ cao khi logit ≥ 7,4202. Code ở commit `2a7cb5d`.
- **Mới:** `audio_core.AudioEngineV4` + `configs/audio_api.json` (v4 ba seed). Cờ nghi ngờ cao khi logit trung bình ≥ 6,2065. Code ở commit ghi khi duyệt.
- Cả hai chạy trên CPU như API thật: đọc tối đa 60 s, cắt im lặng, lấy 4 s.
- File không có tiếng (`no_audio`) tính là "không gắn cờ" và vẫn nằm trong mẫu số. Báo số lượng.

## 3. Dữ liệu
- **DeepSpeak v2 test:** 3.285 file gốc ở `/mnt/d/datasets/deepspeak_v2/test_raw` (56 danh tính, không dùng để train hay chọn gì).
  - Nhãn tiếng giống bước 0 (`src/eval_ds.py`): giả khi audio-config ∈ {elevenlabs, playht, speechify} (476 video). Thật khi là video thật hoặc audio-config = real.
  - Tên HelloMeme khớp theo 3 phần đầu như `preprocess_ds`. Đã kiểm tra: khớp hết 3.285 file.
  - Đã xem trước: bước 0 (25/11) đã chấm v2c trên tập này (bắt TTS 2,9%, báo nhầm 4,5%). v3/v4 chưa bao giờ chấm trên tập này.
- **R1, R2:** mỗi tập 149 clip tiếng thật (`configs/realworld_R{1,2}.manifest.csv`, dòng audio). v2c đã chấm trước (2026-11-17).
- **In-the-Wild:**
  - File gốc đã xóa, nên tính từ đặc trưng đã trích `/mnt/d/audio_feats_v2/itw_trim.npz`. Đặc trưng này cùng đường cắt im lặng + 4 s; kiểm tra khớp 11/12 cho thấy API và đường đặc trưng cho cùng logit.
  - Các bản audio cũ (v1, v2a, v2b) đã chấm In-the-Wild nhiều lần; v3/v4 chưa.

## 4. Điều kiện quyết định
Đây là 3 điều kiện đã viết từ 26/11 cho audio mới (lúc đó là v3; v4 đã thay v3), giữ nguyên:
- **(a)** Tỉ lệ bắt giọng TTS DeepSpeak test ở ngưỡng nghi ngờ cao: v4 ≥ v2c + 10 điểm.
- **(b)** Báo nhầm trên tiếng thật tăng ≤ 3 điểm trên **mỗi** tập: R1, R2 và tiếng thật DeepSpeak test.
- **(c)** EER In-the-Wild tăng ≤ 1 điểm.

Kết luận:
- **Đạt cả 3:** audio v4 tốt hơn, giữ trong API.
- **Không đạt bất kỳ điều kiện nào:** báo là kết quả âm tính. Theo quy tắc 26/11, API trả nhánh audio về v2c bằng cách đổi lại import trong `src/api.py`. Không đổi ngưỡng nào.

## 5. Báo thêm (không quyết định)
- Khoảng 95% cho hiệu tỉ lệ bắt TTS: bootstrap ghép cặp theo danh tính, 2.000 lần, cùng cách với test video.
- Tỉ lệ bắt theo nhà cung cấp giọng (elevenlabs, playht, speechify), có khoảng Wilson.
- AUC trên DeepSpeak test; EER và AUC In-the-Wild.
- Báo nhầm trên tiếng thật của video thật và của video giả hình nhưng tiếng thật, tách riêng.
- Ngưỡng nhãn (EER): v4 4,5390; v2c 6,8268.
- So với val: v4 bắt 60,5% TTS DS val, báo nhầm 0,39% (trên âm thanh mã hóa lại, ≥ 4 s lời). Test dùng file gốc, mọi độ dài.
- Kết luận gộp (mô tả, theo quyết định của người dùng ngày 12/12): video bị gắn cờ khi API hình hiện tại gắn cờ **hoặc** tiếng v4 ≥ 6,2065. Báo tỉ lệ bắt trên 1.422 video giả và báo nhầm trên 1.863 video thật DS test, so với chỉ hình. Trên DS val số mô tả là +4,0 điểm bắt, báo nhầm thêm 6/1.154; đây là quy tắc đặt sau khi xem val nên không quyết định gì.
- Giới hạn đã biết từ kiểm tra khớp: tiếng chỉ bị sửa một đoạn ngoài 4 s đầu thì API bỏ sót.

## 6. Quy tắc
- Code, ngưỡng và hằng số đóng băng tại commit ghi khi duyệt. Không chạy thử trên test.
- Chạy đúng một lần. Lỗi kỹ thuật (máy tắt, hết đĩa) thì chạy tiếp các file còn lại, không chạy lại file đã có điểm.
- Ghi vào `reports/eval_ledger.csv`. Báo mọi kết quả, kể cả khi v4 không tốt hơn.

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
- (a) Bắt TTS: v4 233/476 = 48,9%; v2c 14/476 = 2,9%; hiệu +46,0 điểm: đạt.
- (b) Báo nhầm v4 / v2c: R1 1,3% / 3,4%; R2 5,4% / 6,7%; tiếng thật DeepSpeak 0,28% / 4,49%: đạt cả ba tập.
- (c) EER In-the-Wild: v4 22,42%; v2c 19,88%; hiệu +2,54 điểm: **không đạt** (cho phép ≤ 1 điểm).
- **Kết quả âm tính.** Câu "không đạt bất kỳ điều kiện nào" ở mục 4 được hiểu là "có ít nhất một điều kiện không đạt", vì vế kia yêu cầu "đạt cả 3".
- Đã trả API về v2c: `src/api.py` import `api_core.AudioEngine`; chữ trên `src/static/index.html` và `tests/test_api.py` đổi theo. Không đổi ngưỡng nào.
- Nguồn số: `reports/final/ket_qua.json`, `reports/final/audio.csv`.
