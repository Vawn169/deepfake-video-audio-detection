# Giao thức đánh giá (đóng băng ở tuần 1)

| Hạng mục | Quyết định cố định |
| --- | --- |
| Huấn luyện | FF++ c23: video thật và các phương pháp giả, theo split chính thức của bộ dữ liệu; lấy mẫu cân bằng thật/giả trong mỗi batch |
| Validation | Val split của FF++; dùng chọn epoch và ngưỡng quyết định |
| Test in-domain | Test split FF++ c23 |
| Cross-compression | FF++ c40 (test split) và bản nén lại H.264 CRF 30 của tập con Celeb-DF |
| Cross-dataset | Celeb-DF v2: tập con cố định 200 video (100 thật, 100 giả) lấy từ danh sách test chính thức bằng seed cố định; không bao giờ dùng để huấn luyện |
| Frame và video | 16 frame đều nhau mỗi video; điểm video = trung bình xác suất giả của các frame |
| Chỉ số | AUC cấp video là chính; accuracy và F1 tại ngưỡng cố định chọn từ validation; khoảng tin cậy bootstrap theo video |
| Audio | ASVspoof 2019 LA theo train/dev/eval chính thức; báo EER và AUC |
| Seed | Đo thời gian một lần huấn luyện ở tuần 3: đủ nhanh thì chạy 3 seed và báo trung bình ± độ lệch, nếu không thì 1 seed và nói rõ trong báo cáo |

## Quy tắc

- Video gốc của các tập test (FF++ test, tập con Celeb-DF) được giữ đến hết tuần 8 và bản nén được sinh ở tuần 2. Chỉ video gốc của tập train mới xóa sau khi xử lý xong.
- Không đổi ma trận sau khi đã thấy kết quả test.
- Kết quả cross-dataset thấp hơn in-domain là hiện tượng đã biết, không phải lỗi. Accuracy ở ngưỡng cố định sẽ thấp hơn AUC khi đổi miền, nên AUC là chỉ số chính.

## Quy tắc xử lý dữ liệu

- Celeb-DF v2 chỉ dùng làm tập test, cho nghiên cứu phi thương mại.
- Không đưa video, ảnh mặt đã cắt hay dữ liệu phái sinh từ Celeb-DF lên GitHub hoặc nơi công khai; thư mục data/ nằm trong .gitignore.
- Cần trích dẫn bài báo Celeb-DF (CVPR 2020) trong báo cáo.

- Tập con Celeb-DF: chọn bằng src/select_subset.py, seed 42, 100 thật (63 Celeb-real, 37 YouTube-real) và 100 giả (Celeb-synthesis) từ List_of_testing_videos.txt (518 video: 178 thật, 340 giả); danh sách ở configs/celebdf_test_subset.csv.

## Sửa đổi (ngày: 2026-10-17, trước khi huấn luyện baseline)
- Cân bằng lớp thật/giả bằng `pos_weight = N_real / N_fake` trong hàm mất mát (`BCEWithLogitsLoss`) kết hợp `shuffle=True` thay vì lấy mẫu cân bằng cứng trong từng batch. Lý do: tận dụng toàn bộ các khung hình của lớp đa số trong mỗi epoch mà không cần lặp lại mẫu lớp thiểu số, vẫn giữ nguyên mục đích cân bằng gradient. Chưa có kết quả test nào được xem.

## Sửa đổi: quy tắc báo cáo và chọn seed (2026-10-17, trước khi chạy test)
- Huấn luyện 3 seed (42, 43, 44), chọn checkpoint mỗi seed theo Val Video AUC.
- Báo cáo kết quả test là trung bình ± độ lệch chuẩn mẫu của cả 3 seed.
- Seed 44 (Val AUC cao nhất, 0,9901) là checkpoint chính cho Grad-CAM và API; chọn theo Val, không theo test.
- Ngưỡng phân loại là ngưỡng EER chọn trên FF++ Val của từng seed; AUC là chỉ số chính.
- Mỗi tập test được đánh giá một lần cho mỗi checkpoint; evaluate.py ghi nhật ký tại reports/eval_ledger.csv.

## Sửa đổi: augmentation nén (2026-10-19, trước khi huấn luyện, sau khi đã đo baseline)
- Baseline (checkpoints_s42/43/44) đã được đánh giá trên FF++ test, c40, Celeb-DF 200, CRF30; không đánh giá lại baseline.
- Một cấu hình duy nhất, không thử biến thể: RandomDegrade p=0,7 (giảm/phóng độ phân giải 0,5-1,0 với xác suất 0,5; JPEG chất lượng 20-90; nhiễu Gauss σ 1-6 với xác suất 0,5), chỉ áp dụng khi train. Mọi siêu tham số khác giữ như baseline (10 epoch, batch 64, lr 2e-4, pos_weight, seed 42/43/44).
- Chọn checkpoint theo trung bình AUC của FF++ Val sạch và FF++ Val làm nhiễu cố định (nhiễu tổng hợp, seed theo đường dẫn ảnh). Không dùng Celeb-DF, c40, CRF30 để chọn bất cứ thứ gì.
- Checkpoint mới ở checkpoints_aug_s42/43/44; mỗi tập test đánh giá một lần cho mỗi checkpoint mới. So sánh có/không augmentation theo trung bình ± SD ba seed. Kết quả báo cáo dù tốt hay xấu; không điều chỉnh augmentation sau khi xem điểm test.
- Mã: src/augment.py, src/train_aug.py.

## Sửa đổi: checkpoint chính cho Grad-CAM và API (2026-10-20, sau khi có kết quả aug)
- Checkpoint chính: checkpoints_aug_s44/best_effnet_b0.pt (score chọn theo FF++ Val sạch + Val nhiễu cao nhất trong 3 seed aug: 0,9752).
- Lý do chọn bản augmentation: trung bình 3 seed bền hơn với nén ở c40, Celeb-DF, CRF30 (xem reports/eval). Quyết định dựa trên Val và kết quả trung bình ba seed, không dựa vào điểm riêng của seed 44 trên các tập test.
- Báo cáo kết quả vẫn là trung bình ± SD của 3 seed; checkpoint chính chỉ dùng cho demo, Grad-CAM, API.

## Sửa đổi: giao thức nhánh audio, Mức 2 (2026-10-31, trước khi trích đặc trưng và huấn luyện)
- Dữ liệu: ASVspoof 2019 LA (Edinburgh DataShare, giấy phép ODC-By), chia train/dev/eval theo protocol chính thức ASVspoof2019.LA.cm.{train.trn,dev.trl,eval.trl}.txt. Chỉ dùng file flac có trong protocol (bỏ qua 142 file thừa ở dev và 696 file thừa ở eval). Số mẫu: train 25.380 (2.580 bonafide, 22.800 spoof), dev 24.844 (2.548, 22.296), eval 71.237 (7.355, 63.882).
- Tiền xử lý: đọc flac 16 kHz, cắt tối đa 4 giây từ đầu file, không pad, mỗi file xử lý riêng.
- Đặc trưng: wav2vec2-base (facebook/wav2vec2-base) đóng băng, lấy trung bình theo thời gian của cả 13 tầng ẩn, lưu một lần ở dạng float16.
- Chọn tầng: logistic regression (class_weight cân bằng) trên từng tầng, chọn tầng có EER thấp nhất trên dev.
- Bộ phân loại: MLP nhỏ (768 -> 256 -> 1), BCEWithLogitsLoss với pos_weight = N_bonafide / N_spoof (bonafide là lớp thiểu số), 3 seed (42, 43, 44), chọn checkpoint mỗi seed theo EER trên dev. Một cấu hình duy nhất, không thử biến thể.
- Ngưỡng: ngưỡng EER chọn trên dev, giữ nguyên khi đánh giá eval.
- Chỉ số: EER là chính, kèm AUC. Báo trung bình ± độ lệch chuẩn mẫu của 3 seed. Không báo t-DCF.
- Tập eval đánh giá đúng một lần cho mỗi checkpoint, ghi vào reports/eval_ledger.csv. Không điều chỉnh gì sau khi xem điểm eval; kết quả báo cáo dù tốt hay xấu.
- Chưa có kết quả audio nào được xem tại thời điểm ghi mục này.

## Sửa đổi: siêu tham số MLP audio (ghi bổ sung 2026-11-01, SAU khi đã chạy train và xem kết quả dev; chưa xem eval)
- 20 epoch, batch 256, Adam lr 1e-3, không weight decay, không dropout. Chuẩn hóa đặc trưng theo trung bình và độ lệch chuẩn của train ở tầng đã chọn. Chọn tầng và epoch theo EER trên dev.
- Các giá trị này được cố định trong src/audio_train.py trước khi chạy và không đổi sau khi xem dev. Lỗi quy trình: mục này lẽ ra phải commit trước khi chạy huấn luyện.
- Kết quả dev (reports/audio_dev_results.csv): tầng 2, EER 0,11% đến 0,15%.

## Ghi nhận: kiểm tra đường tắt audio trên dev (2026-11-01, trước khi xem eval)
- Mô hình chỉ dùng độ dài file: AUC 0,525. Mô hình chỉ dùng độ dài đoạn im lặng đầu file: AUC 0,695 (4.000 file dev ngẫu nhiên, seed 0). Ngưỡng cảnh báo 0,70 do người làm tự đặt sau khi đã làm kiểm tra, nên kết quả này được ghi như một hạn chế, không coi là đạt.
- Không đổi cấu hình nào sau ghi nhận này. Báo cáo EER eval kèm cảnh báo rằng một phần có thể đến từ đường tắt im lặng đầu file.

## Sửa đổi: endpoint audio trong API (2026-11-02, trước khi viết code; không huấn luyện thêm)
- Checkpoint audio cho API: checkpoints_audio_s43/best_mlp.pt (dev EER thấp nhất trong 3 seed: 0,113%; chọn theo dev, không theo eval). Kết quả báo cáo vẫn là trung bình ± SD của 3 seed.
- Ngưỡng: ngưỡng EER trên dev lưu trong checkpoint (s43: 2,9935, tính trên logit, không phải xác suất). Nhãn spoof khi logit >= ngưỡng; điểm trả về là sigmoid(logit) = xác suất spoof, chỉ để tham khảo.
- Endpoint riêng (POST /predict_audio), trả điểm riêng của nhánh audio. /predict (video) giữ nguyên. Không gộp điểm hai nhánh (không làm fusion, Mức 3).
- Đầu vào: file .wav/.flac, hoặc video. Video được tách tiếng bằng ffmpeg thành mono 16 kHz. File âm thanh không phải 16 kHz hoặc nhiều kênh cũng được ffmpeg chuyển về mono 16 kHz. Video không có track âm thanh: trả status no_audio, score null, không kết luận.
- Tiền xử lý giống lúc đánh giá: tối đa 4 giây đầu, không pad, chuẩn hóa từng file về trung bình 0 và phương sai 1, wav2vec2-base đóng băng, tầng 2 trung bình theo thời gian, chuẩn hóa bằng mean/std của train lưu trong checkpoint, MLP.
- Trọng số wav2vec2-base được chép vào image lúc build từ cache đã dùng khi trích đặc trưng; không tải từ mạng khi chạy. Trước khi đóng gói, kiểm tra hai snapshot trong cache có trọng số giống nhau.
- Kiểm tra parity: điểm API so với điểm offline của audio_eval.py trên 10 file eval, sai lệch phải rất nhỏ. Đo lại latency CPU trong Docker (cả audio và video) theo cách đo video ở Tuần 6.
- Hạn chế: mô hình chỉ được đánh giá trên ASVspoof 2019 LA (giọng đọc tiếng Anh, 16 kHz, flac). Âm thanh tách từ video (nén AAC, tốc độ lấy mẫu khác, nhạc, tiếng ồn, 4 giây đầu có thể là im lặng hoặc nhạc mở đầu) nằm ngoài miền đánh giá; điểm trên video thực tế chưa được kiểm chứng và chỉ mang tính tham khảo. Cộng thêm hạn chế đường tắt im lặng đầu file đã ghi ở trên.

## Đóng băng thí nghiệm (cuối Tuần 8, 2026-11-03)
- Từ thời điểm này không huấn luyện thêm, không tạo checkpoint mới, không đánh giá lại bất kỳ tập test/eval nào (FF++ c23/c40, Celeb-DF 200, CRF30, ASVspoof 2019 LA eval). reports/eval_ledger.csv không được thêm dòng mới.
- Checkpoint cuối cùng: video checkpoints_s42/43/44 (baseline) và checkpoints_aug_s42/43/44 (augmentation); audio checkpoints_audio_s42/43/44. API dùng checkpoints_aug_s44 (video) và checkpoints_audio_s43 (audio).
- Được phép sau mốc này: unit test, README, LICENSE, sửa lỗi code, dọn repo, báo cáo, slide, demo. Mọi thay đổi trong src/ có ảnh hưởng tới API phải chạy lại scripts/api_parity.py và scripts/api_parity_audio.py; điểm phải giữ nguyên trong sai số đã ghi (video max |d| 0,0044; audio max |d logit| 0,0049).
- Đo latency lại (nếu cần cho demo) không tính là thí nghiệm mới, nhưng phải ghi rõ là lần đo khác.
- Các điểm lệch so với kế hoạch ban đầu, ghi trung thực trong báo cáo:
  - Cân bằng lớp bằng pos_weight thay vì lấy mẫu cân bằng trong batch (sửa đổi 2026-10-17, trước khi huấn luyện).
  - Augmentation thêm sau khi đã xem kết quả baseline (ghi trước khi huấn luyện lại, 2026-10-19).
  - Siêu tham số MLP audio commit sau khi chạy dev, trước khi xem eval (2026-11-01).
  - Video không tìm được mặt bị loại khỏi đánh giá: FF++ c40 test 699/700 (thiếu NeuralTextures_376_381), FF++ Val 694/700 (ngưỡng chọn trên 694 video).
  - Grad-CAM theo vùng: 48 video (kế hoạch 50).
  - MLflow và DVC không dùng; thay bằng git commit, docs/protocol.md, reports/eval_ledger.csv và các file trong reports/.
  - Mức 3 (fusion FakeAVCeleb) không làm: chưa có quyền dữ liệu.

## Sửa đổi: mở lại thí nghiệm có kiểm soát (2026-11-06, trước khi tải dữ liệu mới về giải nén và trước khi chạy bất kỳ mô hình nào trên dữ liệu mới)
- Lý do: mốc "Tuần 8" ở mục đóng băng (2026-11-03) tính theo tiến độ công việc; theo lịch thật dự án mới khoảng tuần 3–4 trên 10, còn khoảng 7 tuần. Thử trên dữ liệu ngoài đời (2026-11-05) cho thấy nhánh audio chấm mọi giọng thật ngoài đời là spoof và nhánh video báo nhầm clip mạng xã hội. Kế hoạch nâng cấp v2 dùng thời gian còn lại để đo và sửa các lỗi này.
- Mọi kết quả, checkpoint và mục đóng băng cũ giữ nguyên, không đánh giá lại các tập test cũ với checkpoint cũ. Mô hình mới lưu ở thư mục mới (checkpoints_audio_v2_*, checkpoints_video_v2_*).
- Tập test mới, chỉ dùng để test, không dùng để train, chọn mô hình, chọn tầng hay chọn ngưỡng:
  - In-the-Wild (Müller và cộng sự, 2022; Hugging Face mueller91/In-The-Wild, CC BY-SA 4.0): toàn bộ bộ dữ liệu, nhãn theo file meta đi kèm. Số câu phải khớp README (19.963 thật, 11.816 giả); nếu lệch thì ghi lại số thực tế trước khi chạy mô hình.
  - Deepfake-Eval-2024 (Hugging Face nuriachandra/Deepfake-Eval-2024, CC BY-SA 4.0, điều khoản chỉ cho phép dùng để đánh giá): phần video và phần audio, chỉ các mục có nhãn real/fake. Đang chờ duyệt quyền; chỉ dùng sau khi được duyệt.
- Giai đoạn 1a (đo mô hình hiện tại, không train):
  - Video: 6 checkpoint (checkpoints_s42/43/44, checkpoints_aug_s42/43/44) trên Deepfake-Eval-2024 video, mỗi checkpoint một lần, cùng tiền xử lý như cũ (16 frame, MediaPipe, ngưỡng EER từ FF++ Val). Chỉ số chính: AUC cấp video trên các video có ít nhất 4 frame có mặt, kèm tỷ lệ video đủ điều kiện. Chỉ số phụ: AUC trên toàn bộ video, video không đủ mặt nhận điểm 0,5.
  - Audio: 3 checkpoint (checkpoints_audio_s42/43/44) trên In-the-Wild và Deepfake-Eval-2024 audio, mỗi checkpoint một lần, cùng tiền xử lý như cũ (16 kHz mono, tối đa 4 giây đầu, không cắt im lặng). File không phải 16 kHz mono chuyển bằng ffmpeg như API. Chỉ số: EER và AUC; ngưỡng EER từ ASVspoof 2019 dev để báo tỷ lệ bỏ sót và báo nhầm. Không loại clip nào sau khi xem điểm; nếu metadata có ngôn ngữ thì báo thêm riêng tiếng Anh và không phải tiếng Anh.
  - Fusion không train: trên các video Deepfake-Eval-2024 có cả điểm video (đủ mặt) và điểm audio, điểm gộp = trung bình xác suất giả của checkpoint API (aug_s44 và audio_s43), so với nhãn video. Không chọn trọng số.
  - Mỗi lần đánh giá ghi vào reports/eval_ledger.csv; báo trung bình ± SD mẫu của 3 seed. Kết quả báo cáo dù tốt hay xấu.
- Giai đoạn 1b (audio v2) và 2 (video v2): cấu hình A/B/C và V-A/V-B theo kế hoạch v2. Siêu tham số chi tiết, tập validation và tiêu chí chọn checkpoint ghi trong một mục sửa đổi riêng, commit trước khi train.
- Bộ clip ngoài đời (clip đã được đồng ý của người làm và người thân, clip CC trên Wikimedia Commons): danh sách chốt trước, chỉ dùng để minh họa, không dùng để chọn hay tinh chỉnh.
- Không công khai mẫu từ Deepfake-Eval-2024 hay In-the-Wild trong repo, slide hay báo cáo. Dữ liệu lưu trên ổ D.
- Đóng băng lần hai dự kiến 2026-12-13.

## Sửa đổi: cấu hình Giai đoạn 1b (audio v2) và Giai đoạn 2 cấu hình V-A (2026-11-08, trước khi viết code train và trước khi train)
- Người làm ủy quyền thực hiện các bước 1b, chuẩn bị script Deepfake-Eval-2024, V-A và viết báo cáo mà không duyệt từng mục; mục này vẫn được commit trước mọi lần train.
- Audio v2, chung cho mọi cấu hình: wav2vec2-base đóng băng, trung bình theo thời gian của 13 tầng (float16), MLP 768-256-1, BCEWithLogitsLoss pos_weight = N_bonafide/N_spoof của tập train dùng, 20 epoch, batch 256, Adam lr 1e-3, không weight decay, không dropout, chuẩn hóa theo mean/std của tập train dùng, 3 seed (42, 43, 44). Tối đa 4 giây, không pad, chuẩn hóa từng file như cũ.
- Cắt im lặng (cấu hình A và B, cả lúc train lẫn lúc đánh giá): khung 20 ms; năng lượng khung tính bằng dB; bỏ các khung đầu và cuối có năng lượng thấp hơn khung lớn nhất quá 40 dB; cắt 4 giây tính từ khung giữ lại đầu tiên.
- Augmentation (cấu hình B, chỉ trên train và trên bản dev làm nhiễu cố định): mỗi file một chuỗi ngẫu nhiên có seed theo tên file. Tiếng vang p=0,4 (RIR mô phỏng trong RIRS_NOISES, OpenSLR 28, Apache 2.0); tiếng ồn p=0,6 (pointsource_noises của RIRS_NOISES, SNR đều trong 5–20 dB); băng thoại p=0,2 (16 kHz → 8 kHz → 16 kHz); codec p=0,5 (AAC 32–96 kbps, MP3 32–128 kbps hoặc Opus 16–48 kbps qua ffmpeg). Thứ tự: tiếng vang, tiếng ồn, băng thoại, codec; sau đó mới cắt im lặng. Train B = bản sạch đã cắt im lặng + một bản augmentation của mỗi file train.
- Validation (A và B như nhau): ASVspoof 2019 dev đã cắt im lặng + một bản dev augmentation cố định (cùng quy tắc trên, seed theo tên file). Chọn tầng bằng logistic regression (class_weight cân bằng) trên train của cấu hình, theo trung bình EER của dev sạch và dev nhiễu. Chọn epoch theo cùng tiêu chí. Ngưỡng: ngưỡng EER trên dev sạch gộp dev nhiễu.
- Cấu hình C (thêm giọng thật Common Voice và giọng giả AV-Deepfake1M) hoãn: chưa có dữ liệu. Nếu làm sẽ có mục sửa đổi riêng.
- Đánh giá audio v2: In-the-Wild (tập test mới) và ASVspoof 2019 LA eval (đã xem trước, báo cáo kèm), mỗi checkpoint một lần, ghi eval_ledger.csv. Deepfake-Eval-2024 audio khi được duyệt. Checkpoint ở checkpoints_audio_v2a_s*/ và checkpoints_audio_v2b_s*/.
- Video V-A: như augmentation cũ (RandomDegrade p=0,7, 10 epoch, batch 64, AdamW lr 2e-4, weight decay 1e-4, cosine, pos_weight, seed 42/43/44) cộng SocialDegrade p=0,5 trên train: mỗi lần chọn ngẫu nhiên 1–3 biến đổi trong: nén JPEG hai lần (chất lượng 30–80 mỗi lần), thu nhỏ 0,35–0,7 rồi phóng lại, làm mịn (bilateral d 5–9 hoặc Gauss σ 0,5–1,5), chữ chồng lên hình (chuỗi ngẫu nhiên, cỡ 14–28 px, trắng hoặc vàng viền đen), đổi độ sáng/tương phản/bão hòa ±20%. Chọn checkpoint theo trung bình AUC của FF++ Val sạch và FF++ Val SocialDegrade cố định (seed theo đường dẫn ảnh). Checkpoint ở checkpoints_video_v2a_s*/.
- Đánh giá V-A: Deepfake-Eval-2024 video khi được duyệt (hoặc DFDC theo phương án dự phòng); FF++ c23 test, c40, Celeb-DF 200, CRF30 báo cáo kèm, ghi "đã xem trước", không dùng để chọn.
- Script đánh giá Deepfake-Eval-2024 (src/eval_de24.py) viết và commit trước khi có dữ liệu, theo đúng quy tắc 1a; chỉ thêm bước đọc nhãn khi đã thấy định dạng file, không đổi cách tính điểm.

## Sửa đổi: API audio v2, bộ test thực tế, kết quả ba mức (2026-11-09, trước khi viết code và trước khi tải dữ liệu mới)
- Người làm yêu cầu thực hiện ba việc này (09/11); DFDC bỏ (Kaggle đã đóng đăng ký từ 03/03/2020 và chỉ cho dùng trong cuộc thi; bản của Meta cần tài khoản AWS).
- Checkpoint audio cho API: checkpoints_audio_v2b_s43, chọn theo validation (trung bình EER dev sạch và dev nhiễu thấp nhất trong 6 checkpoint A và B: 4,769%), không dựa vào In-the-Wild hay ASVspoof eval. API cắt im lặng giống audio_v2.py; ngưỡng nhãn là ngưỡng EER lưu trong checkpoint. Phải chạy lại parity (sai số chấp nhận: max |d logit| không quá 0,02 so với điểm offline từ đặc trưng đã lưu) và unit test, build lại Docker, đo lại latency.
- Kết quả ba mức (thêm vào API, giữ các trường cũ): "high_suspicion" khi điểm ≥ ngưỡng báo nhầm 5%; "no_sign_detected" khi dưới ngưỡng; "inconclusive" khi không chấm được (dưới 4 frame mặt, không có tiếng, quá ngắn). Ngưỡng báo nhầm 5% = phân vị 95 của điểm mẫu thật trên validation: video là FF++ c23 Val (video thật, checkpoint aug_s44); audio là ASVspoof dev sạch gộp dev nhiễu (bona fide, checkpoint v2b_s43). Chọn một lần, không chỉnh theo kết quả test.
- Bộ test thực tế, chỉ dùng để test:
  - R1 "Commons thật": video có giấy phép tự do trên Wikimedia Commons (CC0, CC BY, CC BY-SA, Public domain), tìm bằng các từ khóa cố định: interview, vlog, lecture, speech, talk, conversation, testimony, presentation. Điều kiện: file video webm/ogv, dài 20 giây đến 30 phút, cao ít nhất 360 px, dung lượng tối đa 200 MB; loại file có từ deepfake, AI-generated, synthetic, animation, cartoon, game trong tên hoặc danh mục. Danh sách ứng viên sắp theo tên file, chọn 150 file bằng seed 2026 (ít hơn nếu không đủ ứng viên). Mỗi file cắt một đoạn 15 giây bắt đầu ở 30% thời lượng. Coi là video thật; giới hạn: không kiểm chứng được tuyệt đối.
  - R2 "Commons mô phỏng cuộc gọi": từng clip R1 nén lại như cuộc gọi: tối đa 640×360, 15 khung/giây, H.264 300 kbps; âm thanh Opus 16 kbps mono 16 kHz.
  - R3 "Celeb-DF 200 mô phỏng cuộc gọi": 200 video Celeb-DF cố định, cùng cách nén như R2 (tập gốc đã xem trước; đây là điều kiện mới).
  - R4 "In-the-Wild mô phỏng cuộc gọi": 5.000 file In-the-Wild chọn bằng seed 2026, nén Opus 16 kbps.
- Đánh giá: video gồm 9 checkpoint (baseline, aug, V-A × 3 seed), audio gồm 9 checkpoint (cũ, v2a, v2b × 3 seed), mỗi checkpoint một lần trên mỗi tập, ghi eval_ledger.csv. Tập chỉ có video thật (R1, R2): báo tỷ lệ báo nhầm (kèm khoảng tin cậy Wilson 95%) ở ngưỡng EER của từng checkpoint và ở ngưỡng báo nhầm 5% (chỉ checkpoint API), cùng tỷ lệ video đủ điều kiện chấm. Tập có cả thật và giả (R3, R4): AUC/EER như cũ. Video dưới 4 frame mặt và clip không có tiếng không bị bỏ âm thầm: báo riêng số lượng.
- Clip của chính người làm chỉ dùng để minh họa, không tính vào số liệu.
- Ghi nhận khi chạy (2026-11-09): parity audio v2 so với đặc trưng offline đã lưu đạt max |d logit| 0,0321, vượt mức 0,02 đã chốt; nhãn trùng 10/10. Nguyên nhân đã kiểm chứng: đặc trưng offline được trích bằng float16 trên GPU; tính lại đúng pipeline audio_v2.py bằng float32 trên CPU thì API trùng hoàn toàn (max |d| 0,0000 trên 4 file). Không nới mức sai số; ghi như một điểm lệch. Số liệu test của audio v2 (In-the-Wild, ASVspoof eval) tính từ đặc trưng float16.
- Ghi nhận khi chạy R1/R2 (2026-11-10):
  - Danh sách ứng viên Commons dừng khi vượt 5.000 file (giới hạn có trong code nhưng không ghi trong mục này). Vì tìm lần lượt theo từ khóa, các từ khóa sau ít hoặc không được lấy; tập 5.098 ứng viên nghiêng về các từ khóa đầu. Không sửa sau khi đã chọn.
  - Giữ đúng 150 file đã chọn, kể cả clip không có người nói (ví dụ mô phỏng thiên văn); các clip này thường dưới 4 frame mặt hoặc không có tiếng và được báo riêng là không chấm.
  - r1_114 (File:Triton’s Summer Sky of Methane and Carbon Monoxide.ogv): tải đủ 24.471.893 byte (khớp metadata) hai lần, ffmpeg không mở được (lỗi CRC ogg) nên R1 và R2 có 149 clip.
  - R2 r1_037: sau khi nén và giải nén Opus có 343 mẫu vượt ±1 (đỉnh 7.992; R1 cùng clip đỉnh 0,52). Không mã hóa lại. Script đánh giá áp dụng đúng quy tắc API: checkpoint cắt im lặng còn dưới 400 mẫu thì không chấm (inconclusive); checkpoint không cắt vẫn chấm (commit c5c88df). R1 không có clip nào bị ảnh hưởng.
  - Lần chạy R2 đầu tiên dừng lỗi ở phần audio sau khi đã in tỷ lệ báo nhầm video, chưa ghi ledger. Chạy lại một lần; số video trùng hoàn toàn với lần đầu, không đổi gì giữa hai lần ngoài việc sửa lỗi trên.

## Sửa đổi: V-B, train và test trên deepfake tạo bằng công cụ đổi mặt đời mới (2026-11-10, trước khi cài đặt hay tạo dữ liệu)
- Người làm duyệt kế hoạch docs/plan_v3_faceswap.md ngày 10/11. Lý do: nhánh video chỉ phát hiện 57% video giả ở R3 (ngưỡng báo nhầm 5%), chưa có số đo trên công cụ đổi mặt đời mới; Deepfake-Eval-2024 bị từ chối trên Hugging Face (đã nhờ tác giả reset), DeepSpeak đang chờ.
- Nguồn: chỉ 1.000 video thật FF++ c23 (điều khoản FF++: "non-commercial research and educational purposes"; người dùng chịu trách nhiệm với video tạo ra từ dữ liệu, điều 3). Ghép cặp theo danh sách chính thức configs/splits (train 360, val 70, test 70 cặp; mỗi cặp hai chiều), danh tính không giao nhau.
- Công cụ và vai trò (chốt trước khi tạo dữ liệu, không đổi theo kết quả):
  - Train (cả train, val, test): FaceFusion với inswapper_128 và simswap_256.
  - Chỉ test, Test-B (mô hình chưa thấy): FaceFusion ghost_1_256 (Apache-2.0) và hyperswap_1a_256 (mô hình mặc định của FaceFusion).
  - Chỉ test, Test-C (cùng mô hình inswapper, pipeline khác): roop.
  - Chỉ test, Test-A-enh: inswapper_128 + làm nét mặt gfpgan_1.4 (Apache-2.0).
  - Mọi đầu ra mã hóa H.264 CRF 23; không dùng làm nét mặt cho dữ liệu train. Tham số FaceFusion khác giữ mặc định; ghi phiên bản và lệnh đã chạy.
- Giấy phép (đọc 10/11): FaceFusion code "OpenRAIL-AS" (file LICENSE chỉ có tên, không tìm được toàn văn); nhãn giấy phép mô hình theo metadata trong code FaceFusion: inswapper "Non-Commercial" (README InsightFace: phải liên hệ contact@insightface.ai để xin giấy phép), simswap "Non-Commercial" (repo SimSwap CC BY-NC 4.0), ghost Apache-2.0, hyperswap "ResearchRAIL" (không tìm được toàn văn), gfpgan Apache-2.0; roop AGPL-3.0 (đã lưu trữ 05/2026). Người làm quyết định dùng inswapper, hyperswap và FaceFusion cho nghiên cứu phi thương mại khi giấy phép chưa đầy đủ và tự chịu trách nhiệm; người làm quyết định không liên hệ InsightFace (10/11). Báo cáo ghi giấy phép inswapper là chưa được xác nhận.
- An toàn: chỉ đổi mặt giữa các người trong FF++; không dùng mặt người ngoài, người nổi tiếng, hay người chưa đồng ý bằng văn bản; video và ảnh tạo ra chỉ lưu trên máy (/mnt/d), không công bố, không đưa lên GitHub; không tắt bộ lọc nội dung của công cụ.
- Train V-B: như V-A (RandomDegrade p=0,7 + SocialDegrade p=0,5, 10 epoch, batch 64, AdamW lr 2e-4, weight decay 1e-4, cosine, pos_weight, seed 42/43/44); train set = FF++ c23 train (thật + 4 phương pháp) cộng inswapper và simswap của cặp train. Chọn checkpoint theo trung bình AUC của FF++ Val và Val mới (inswapper + simswap). Ngưỡng báo nhầm 5% = phân vị 95 điểm video thật FF++ Val.
- Đánh giá (mỗi checkpoint một lần mỗi tập, ghi eval_ledger.csv; baseline, aug, V-A, V-B đều chạy): Test-A (inswapper + simswap trên cặp test + 140 video thật test), Test-A-enh, Test-B, Test-C, và bản nén cuộc gọi của từng tập (như R2); R1, R2 (tỷ lệ báo nhầm); tập cũ chỉ báo kèm. Chỉ số: AUC, EER, tỷ lệ phát hiện và báo nhầm ở ngưỡng 5% (khoảng tin cậy Wilson).
- Mục tiêu đặt trước: V-B phát hiện ít nhất 80% video giả Test-A ở ngưỡng 5%. Test-B, Test-C báo đúng số đo, đạt hay không.
- Hạn chế ghi sẵn: video thật trong các tập test là FF++ test đã xem trước; danh tính FF++ là người trên YouTube, không phải cuộc gọi thật.
- Bước thử (10 video từ cặp train, không đánh giá): đo tốc độ, dung lượng, xem chất lượng; được sửa lỗi cài đặt nhưng không đổi công cụ hay vai trò ở trên.
- Ghi nhận bước thử V-B (2026-11-10, 10 video inswapper + 2 video mỗi mô hình còn lại, cặp train; video thử đã xóa, log ở reports/faceswap_pilot/):
  - FaceFusion 3.9.2 (commit decc6c9), Python 3.12 riêng (uv), onnxruntime-gpu 1.24.4. 3 video đầu chạy trên CPU vì onnxruntime không tìm thấy thư viện CUDA; đã sửa bằng LD_LIBRARY_PATH trong scripts/faceswap_gen.py. Mọi video dữ liệu chính sẽ tạo lại từ đầu sau khi sửa.
  - Tốc độ đo (sau khi tải mô hình): inswapper khoảng 10 frame/s, simswap 14, ghost 12,5, hyperswap 14, inswapper + gfpgan 1,4. Dung lượng khoảng 2,5 MB/video.
  - Số video đúng là 2.560 (inswapper và simswap mỗi mô hình 1.000; ghost, hyperswap, inswapper + gfpgan, roop mỗi loại 140), không phải "khoảng 4.000" như kế hoạch ước. FF++ thật có 509.128 frame (trung bình 509/video).
  - roop: repo s0md3v/roop hiện chỉ còn bản extension cho Stable Diffusion WebUI (xử lý ảnh), không còn bản chạy video độc lập. Test-C sẽ dùng lõi đổi mặt của extension này viết lại cho từng frame: InsightFace FaceAnalysis buffalo_l, inswapper_128, dán mặt về khung (paste back), kiểm tra nội dung bằng ifnude như bản gốc; không làm nét mặt. Cần cài insightface 0.7.3 (chờ người làm cài trình biên dịch).
- Ghi nhận và quyết định khi tạo dữ liệu V-B (2026-11-11, sau đợt 1–2 inswapper, trước khi xem bất kỳ kết quả mô hình nào trên dữ liệu V-B):
  - Inswapper: train 705/720, val 137/140, test 134/140 video. 24 cặp lỗi, tất cả do FaceFusion không thấy mặt ở ảnh nguồn tại cả 25%, 50%, 75% (video nguồn lỗi: train 019, 081, 095, 101, 146, 164, 179, 240, 268, 324, 334, 392, 496, 659, 734; val 175, 325, 443; test 114, 420, 421, 423, 445, 608). Cặp test 421–423 mất cả hai chiều. Log ở /mnt/d/faceswap/vb/*_log.csv.
  - Quyết định (người làm đồng ý 11/11): bỏ các cặp lỗi, không thử thêm vị trí frame; áp dụng cùng quy tắc 25/50/75% cho mọi công cụ còn lại. Cặp lỗi của mỗi công cụ được ghi lại.
  - Khi đánh giá: báo số trên toàn bộ video tạo được của từng công cụ; thêm bảng so sánh giữa các công cụ chỉ trên các cặp test mà mọi công cụ đều tạo được.
  - Video thật FF++ không bị bỏ (test vẫn 140 video thật).
  - Đợt 2 phần val chạy khi máy ở chế độ tiết kiệm điện (khoảng 6,6 frame/s); không ảnh hưởng nội dung video.
- Dự phòng V-SBI (Self-Blended Images) được ghi trước ở docs/plan_v3_faceswap.md mục 9 (2026-11-11, trước khi có kết quả V-B): điều kiện kích hoạt và thiết kế cố định; chưa kích hoạt, cần người làm duyệt.
- Chi tiết thực hiện V-B (2026-11-14, trước khi train; chưa đánh giá checkpoint nào trên dữ liệu V-B):
  - Dữ liệu tạo xong: inswapper và simswap mỗi công cụ train 705, val 137, test 134; ghost, hyperswap, inswapper + gfpgan mỗi loại test 134 (cùng tập cặp, đã bỏ cặp lỗi). Danh sách: configs/manifest_vb.csv (scripts/make_manifest_vb.py). Roop (Test-C) chưa tạo; sẽ tạo trước khi đánh giá bất kỳ tập test nào.
  - Cắt mặt giống FF++: src/preprocess_ffpp.py (16 frame, MediaPipe, lề 0,3, 224) → data/processed/vb, log reports/preprocess_vb.csv.
  - src/train_vb.py: giống src/train_v2a.py (augmentation, siêu tham số, 10 epoch, seed 42/43/44), train = FF++ c23 train + inswapper và simswap của cặp train; pos_weight tính lại trên tập gộp.
  - "Val mới" = 274 video giả inswapper + simswap cặp val cùng 140 video thật FF++ Val (để tính được AUC). Điểm chọn checkpoint = trung bình AUC FF++ Val và AUC Val mới. Khác V-A: không dùng Val SocialDegrade để chọn.
  - Checkpoint: checkpoints_video_vb_s{42,43,44}; lịch sử: reports/train_vb_history_s*.csv.
  - Đánh giá chỉ chạy sau khi có đủ mọi tập test (gồm Test-C) và bản nén cuộc gọi.
- Train V-B và Test-C (2026-11-15, chưa đánh giá checkpoint nào trên tập test):
  - Train V-B xong 3 seed (máy chế độ Quiet). Seed 43, 44 có tạm dừng tiến trình để làm mát GPU (SIGSTOP khi ≥83°C, chạy tiếp khi ≤70°C; không đổi dữ liệu hay tham số). Một lần chạy đầu seed 42 và seed 43 bị dừng vì nhiệt (>85°C), đã xóa và chạy lại từ đầu cùng seed; log lưu reports/train_vb_s4{2,3}_stopped_heat.log.
  - Test-C (roop): scripts/roop_gen.py, môi trường riêng ~/faceswap/roop_full/.venv-roop (Python 3.12, insightface 0.7.3, onnxruntime-gpu 1.24.4, ifnude 0.0.3). Viết lại lõi scripts/swapper.py của s0md3v/roop (bản extension): FaceAnalysis buffalo_l, det_size 640 rồi 320, mặt trái nhất; inswapper_128 (cùng file .onnx FaceFusion dùng), INSwapper.get paste_back=True; không làm nét, không upscale; frame không thấy mặt đích giữ nguyên.
  - Khác bản gốc (ghi rõ): chạy CUDA thay CPU; một FaceAnalysis dùng lại cho mọi frame thay vì tạo mới mỗi lần; ifnude (ngưỡng 0,7 như gốc) kiểm tra 1 frame mỗi giây thay vì mọi ảnh, video bị gắn cờ thì bỏ cả video. Cặp, ảnh mặt nguồn 25/50/75% và mã hóa H.264 CRF 23 giống scripts/faceswap_gen.py. Cặp không thấy mặt nguồn bị bỏ như quy tắc 11/11 (bộ phát hiện mặt khác FaceFusion nên danh sách cặp lỗi có thể khác; bảng so sánh vẫn dùng cặp chung).
  - Chạy thử 2 video cặp train (2026-11-15): 2/2 OK, khoảng 5,3 frame/s; video thử đã xóa, log ở reports/faceswap_pilot/roop_pilot_log.csv.
- Cách đánh giá V-B (2026-11-15, viết trước khi chấm bất kỳ checkpoint nào trên tập test V-B; đã chạy thử phần tổng hợp trên ảnh nhiễu ngẫu nhiên, không dùng video test, không ghi ledger):
  - Thứ tự: (1) tạo lại configs/manifest_vb.csv có roop; (2) scripts/make_call_vb.py: bản nén cuộc gọi của mọi video test (giả + 140 thật FF++ test), cùng tham số video R2 (≤640x360, 15 fps, H.264 300 kbps), bỏ tiếng; (3) src/evaluate.py cho 3 checkpoint V-B trên FF++ c23 Val, Test, Celeb-DF 200, CRF30, c40 (tập cũ, chỉ báo kèm; Val dùng để lấy ngưỡng); (4) src/eval_vb.py.
  - src/eval_vb.py: 12 checkpoint (baseline, aug, V-A, V-B × 3 seed). Tập: Test-A (inswapper + simswap), Test-A-enh (inswapper + gfpgan), Test-B (ghost + hyperswap), Test-C (roop), mỗi tập cùng 140 video thật FF++ test; bản gốc và bản nén cuộc gọi. R1, R2 chỉ chấm 3 checkpoint V-B (9 checkpoint cũ đã chấm 10/11). Tiền xử lý giống eval_realworld.py (16 frame, MediaPipe, lề 0,3, 224, JPEG 95); video dưới 4 frame mặt không chấm, báo riêng.
  - Ngưỡng báo nhầm 5% của từng checkpoint = phân vị 95 điểm video thật FF++ Val từ reports/eval/<checkpoint>/predictions/ffpp_c23_val_preds.csv (cách này tái tạo đúng ngưỡng API 0,5961 của aug_s44). Ngưỡng EER FF++ Val báo kèm.
  - Chỉ số: AUC, EER, tỷ lệ phát hiện (giả) và báo nhầm (thật) ở ngưỡng 5% kèm Wilson 95%; bảng theo tập, theo từng công cụ, và theo cặp chung (cặp mà cả 6 công cụ đều tạo được và đủ mặt, tính riêng cho từng bản). Kết quả gộp theo họ mô hình: trung bình, độ lệch chuẩn, nhỏ nhất, lớn nhất qua 3 seed. Mục tiêu đặt trước so với trung bình 3 seed V-B, Test-A bản gốc.
  - Ledger: mỗi checkpoint × tập ("Test-A", "Test-A call", ...; "R1 video", "R2 video" cho V-B) một dòng; đã có thì script dừng. Kết quả: reports/eval_vb/.
  - Chạy tự động sau đợt 7 nếu xong trước 06:00 và nhiệt ổn (người làm đồng ý 15/11); tạm dừng tiến trình để làm mát như khi train; không bắt đầu bước mới sau 06:00.
- Kết quả đánh giá V-B (2026-11-15, chạy một lần 03:42–04:22, reports/eval_vb/, log reports/eval_vb_run.log):
  - Test-C (roop): 133/140 video; 7 cặp không thấy mặt nguồn (6 cặp trùng FaceFusion, thêm 705_707). Cặp chung của 6 công cụ: 131.
  - Mục tiêu đặt trước đạt: V-B phát hiện 94,0% video giả Test-A ở ngưỡng báo nhầm 5% (seed 42/43/44: 94,0/93,2/94,7%; Wilson thấp nhất 89,6%). AUC Test-A 0,98.
  - V-B trung bình 3 seed, bản gốc: Test-B 78,7% (76,3–80,8%), Test-C 85,6%, Test-A-enh 48,0%; báo nhầm video thật FF++ test 6,2%. Bản nén cuộc gọi: Test-A 93,7%, Test-B 79,2%, Test-C 85,5%, báo nhầm 17,2%. R1/R2 báo nhầm 8–11% (111/149 video đủ mặt).
  - So sánh Test-A bản gốc: baseline 61%, aug 29%, V-A 30%, V-B 94%.
  - Điều kiện kích hoạt V-SBI (docs/plan_v3_faceswap.md mục 9) đã chạm do Test-B dưới 80%; chưa chạy, chờ người làm duyệt.
- Kích hoạt V-SBI (2026-11-15, người làm duyệt sau khi xem kết quả V-B; là thí nghiệm sau khi đã xem test, như ghi ở docs/plan_v3_faceswap.md mục 9). Chi tiết chốt trước khi train:
  - Giấy phép code SBI chính thức (mapooon/SelfBlendedImages): chỉ nghiên cứu phi thương mại, bản sửa đổi thuộc tác giả → không dùng code, tự viết lại (src/sbi.py); chỉ lấy giá trị tham số từ bài báo và repo (đọc 15/11). Bài báo không ghi khoảng tham số số học.
  - Tham số (theo repo): biến đổi màu/tần số áp vào nguồn hoặc đích (mỗi bên 0,5): RGB shift ±20 (p 0,3), HSV ±0,3 (đơn vị uint8), độ sáng/tương phản ±0,1, một trong hai: thu nhỏ 2 hoặc 4 lần rồi phóng lại, hoặc làm nét alpha 0,2–0,5 lightness 0,5–1,0. Nguồn và mặt nạ: tỉ lệ [0,95; 1/0,95] độc lập hai chiều, dịch ±3% ngang ±1,5% dọc, biến dạng đàn hồi alpha 50 sigma 7. Mặt nạ: đổi cỡ ngẫu nhiên 192–256, làm mờ lần 1 (kernel lẻ 5–25, sigma 0), chuẩn hóa, <1 → 0, làm mờ lần 2 (kernel lẻ 5–25, sigma 5–45), tỉ lệ trộn {0,25; 0,5; 0,75; 1; 1; 1}.
  - Khác bài báo/repo (ghi rõ): điểm mốc MediaPipe face_landmarker 478 điểm thay Dlib 81 điểm; xác suất 0,25 bỏ vùng trán (thay cho dùng 68 điểm); áp lên ảnh mặt đã cắt sẵn 224 (lề 0,3) thay vì cắt lại với lề ngẫu nhiên; không dùng augmentation sau trộn của repo mà dùng augmentation V-B; không ghép cặp ảnh thật với SBI của nó trong cùng batch.
  - Điểm mốc tính trước: scripts/sbi_landmarks.py → data/processed/sbi_landmarks_train.npz; 11.220/11.232 ảnh thật train có điểm mốc (ảnh còn lại không tạo SBI).
  - src/train_vsbi.py: giống src/train_vb.py (dữ liệu, augmentation, siêu tham số, chọn checkpoint); mỗi ảnh thật train xác suất 0,5 thành SBI nhãn giả trước augmentation V-B. pos_weight tính trên nhãn gốc như V-B (không tính lại theo SBI). Kiểm tra: 400 ảnh thật ngẫu nhiên → 48,25% thành SBI; 6 ảnh SBI xem bằng mắt rồi xóa.
  - Checkpoint checkpoints_video_vsbi_s{42,43,44}; lịch sử reports/train_vsbi_history_s*.csv. Đánh giá bằng src/eval_vb.py thêm họ V-SBI, cùng tập và ngưỡng; chỉ chấm 3 checkpoint V-SBI (12 checkpoint kia đã chấm).
- Kết quả V-SBI (2026-11-16, chạy một lần, reports/eval_vb_V-SBI/; thí nghiệm sau khi đã xem test): so với V-B (trung bình 3 seed, ngưỡng báo nhầm 5%), bản gốc: Test-A 94,9% (V-B 94,0%), Test-B 79,8% (78,7%; seed 75,9/83,5/80,1%), Test-C 84,9% (85,6%), Test-A-enh 43,7% (48,0%); báo nhầm video thật FF++ test 5,5% (6,2%). Nén cuộc gọi: báo nhầm 12,6% (17,2%), Test-A-enh 49,6% (57,3%). R1/R2 báo nhầm 15,3% (V-B 9,3–9,6%). Chênh lệch nằm trong dao động giữa các seed; không có cải thiện rõ.
- API video chuyển sang V-B (2026-11-16, người làm duyệt): checkpoints_video_vb_s44 (điểm chọn Val cao nhất trong 3 seed V-B: 0,9832; s42, s43: 0,9823). Không chọn V-SBI (không cải thiện rõ, báo nhầm R1/R2 cao hơn). Ngưỡng nhãn = ngưỡng EER FF++ Val 0,6697; ngưỡng báo nhầm 5% = phân vị 95 điểm video thật FF++ Val 0,7163 (cùng cách tính mục 2026-11-09). Chọn theo Val, không chỉnh theo test. Phải chạy lại parity video (max |d| ≤ 0,02 so với điểm offline FF++ test của vb_s44), unit test, build lại Docker, đo lại latency. Audio giữ v2b_s43.
  - Kiểm tra sau khi chuyển (16/11): parity video 10 video FF++ test max |d| 0,0048 (đạt ≤ 0,02); unit test 24 passed (cập nhật 3 điểm hồi quy video sang vb_s44: 186 và 280_249 trùng offline, 862 khác offline vì API lọc landmark còn 7/16 frame). Docker build lại (46814d76ded6, 3,84 GB; .dockerignore đổi sang checkpoint mới). Latency Docker CPU (--cpus=4 --memory=4g, cùng 20 video, bỏ 2 warm-up): server mean 1,51 s, p50 1,22 s, p95 2,40 s (aug_s44: 1,57/1,31/2,49 s); RAM 594 MiB. reports/latency_docker_cpu_vb.csv.

## Sửa đổi: tập test ngoài miền LAV-DF và MAVOS-DD (2026-11-16, trước khi tải video; chưa chạy mô hình nào trên hai bộ này)
- Lý do: Deepfake-Eval-2024, DeepSpeak, AV-Deepfake1M chưa được cấp quyền. Người làm đồng ý điều khoản và được cấp quyền trên Hugging Face ngày 16/11: ControlNet/LAV-DF (CC BY-NC 4.0, TERMS_AND_CONDITIONS.md: chỉ nghiên cứu/giáo dục phi thương mại, tuân theo điều khoản VoxCeleb2) và unibuc-cs/MAVOS-DD (CC BY-NC-SA 4.0, không làm thí nghiệm gây hại cho con người, phi thương mại).
- Vai trò: chỉ đánh giá (không train, không chọn ngưỡng, không chọn checkpoint). Dữ liệu chỉ lưu /mnt/d/datasets; không công bố video, frame hay ảnh mặt; chỉ công bố số liệu tổng hợp; trích dẫn bài báo của hai bộ.
- MAVOS-DD: chỉ dùng split "test" của tác giả (61.773 video, 218,8 GB, không đủ ổ). Tập con cố định configs/mavos_test_subset.csv: xáo split test theo seed 42 (sau khi sắp theo video_path), lấy tối đa 75 video mỗi ô (generative_method × language) cho video có nhãn fake và tối đa 250 video real mỗi ngôn ngữ → 6.800 video (25,0 GB): 2.000 thật hoàn toàn, 2.899 chỉ giả hình, 1.301 giả cả hình và tiếng, 600 chỉ giả tiếng. 8 phương pháp hình (echomimic, memo, liveportrait, inswapper, sonic, hififace, roop, và "real" cho video chỉ giả tiếng), 8 ngôn ngữ.
- LAV-DF: tải nguyên LAV-DF.tar (25,6 GB), chỉ giải nén phần test và metadata. Tập con (nếu cần) sẽ chốt bằng seed 42 trong mục ghi trước khi đánh giá.
- Cách đánh giá (nhánh video dùng nhãn video_fake, nhánh audio dùng nhãn audio_fake, checkpoint, ngưỡng từ FF++ Val/ASVspoof dev, chỉ số) sẽ ghi trong mục riêng trước khi chạy bất kỳ mô hình nào; mỗi checkpoint một lần (eval_ledger.csv).
- AV-Deepfake1M (bổ sung 2026-11-16, trước khi tải video): HF ControlNet/AV-Deepfake1M cấp quyền 16/11 (EULA đã gửi 06/11). Điều khoản (TERMS_AND_CONDITIONS.md, đọc 16/11): chỉ nghiên cứu/giáo dục phi thương mại; tuân theo điều khoản VoxCeleb2; người dùng tự chịu trách nhiệm; phải trích dẫn. Chỉ đánh giá, quy tắc lưu trữ như trên.
  - Chỉ dùng split val của tác giả (test không có nhãn công khai): 57.340 video, 4 loại đều nhau (real, visual_modified, audio_modified, both_modified). Tập con cố định configs/av1m_val_subset.csv: xáo theo seed 42 (sau khi sắp theo file), 1.500 video mỗi loại → 6.000 video. Tải 20 phần val.zip (20,5 GB), chỉ giải nén tập con, rồi xóa các phần zip.
  - Ghi nhận trước khi chạy: đoạn bị sửa ngắn (tập con: trung vị 0,36 giây, video dài trung vị 7,6 giây), nên mô hình chấm trung bình 16 frame dự kiến phát hiện kém; đây là giới hạn của thiết kế, sẽ báo cáo như vậy, không đổi cách chấm theo kết quả.
- Tải và kiểm tra (2026-11-16 02:53–05:48; chưa chạy mô hình): MAVOS-DD 6.800/6.800 đúng kích thước (25,0 GB); AV-Deepfake1M 6.000/6.000 (2,2 GB, đã xóa 20 phần zip); LAV-DF tar 25,6 GB, giải nén test 26.100 video (4,7 GB; 6.906 thật, 6.452 chỉ giả hình, 6.373 chỉ giả tiếng, 6.369 giả cả hai) và metadata. scripts/verify_ood.py: mọi video đọc được bằng ffprobe, có luồng hình và tiếng, giải mã được frame đầu (reports/verify_ood.log). AV-Deepfake1M và LAV-DF không có kích thước chuẩn để so.

## Sửa đổi: bỏ Deepfake-Eval-2024, thay bằng SocialDF cho phần video lan truyền thật (2026-11-16, trước khi tải SocialDF; chưa chạy mô hình nào trên các bộ mới)
- Deepfake-Eval-2024: trạng thái REJECTED trên Hugging Face (yêu cầu 06/11, chưa được reset). Người làm quyết định bỏ (16/11). Hệ quả: tập test chính đặt trước của V-A (mục 2026-11-08) và phép đo fusion trên Deepfake-Eval-2024 không làm được; thay bằng các bộ dưới, ghi là thay đổi sau kế hoạch (không dùng DFDC như dự phòng ban đầu).
- SocialDF (Batra và cs., MAD'25, arXiv 2506.05538; repo arnesh2212/SocialDF, LICENSE CC0-1.0, bài báo ghi CC BY-NC; áp dụng mức chặt hơn: chỉ nghiên cứu phi thương mại): theo bài báo 2.126 video Instagram (1.071 thật, 1.055 giả), deepfake lan truyền thật, nhãn dựa trên dấu hiệu người đăng và bình luận (có thể có nhãn sai). Tải nguyên thư mục Google Drive của tác giả. Chỉ đánh giá; quy tắc lưu trữ như FF++ (chỉ /mnt/d, không công bố video, frame hay ảnh mặt).
- Fake Speech Wild (arXiv 2508.10559): thay phần audio của Deepfake-Eval-2024 nếu được duyệt (form xin quyền do người làm tự điền).
- SocialDF thực tế (16/11): thư mục Drive chỉ có deepfake.csv (1.058 link Instagram không trùng) và real.csv (498 link; ít hơn 1.071 thật trong bài báo). Không có file video. Người làm quyết định tự tải video từ các link này và chịu trách nhiệm (16/11). Cách làm: yt-dlp, không đăng nhập (chỉ bài công khai), tải tuần tự có nghỉ, dừng nếu bị chặn; bài đã xóa hoặc cần đăng nhập thì bỏ, ghi lại. Tỷ lệ tải được và lệch nhãn thật/giả sẽ báo cáo. Chỉ đánh giá, không công bố.

## Sửa đổi: cách đánh giá ngoài miền MAVOS-DD, AV-Deepfake1M, LAV-DF, SocialDF (2026-11-16, viết trước khi chạy bất kỳ mô hình nào trên bốn bộ này; người làm duyệt chạy hôm nay)
- Script src/eval_ood.py (viết và commit trước khi chạy; chạy thử trên vài video với --no-ledger ra thư mục tạm rồi xóa, không ghi ledger).
- Tập: MAVOS-DD 6.800 (configs/mavos_test_subset.csv); AV-Deepfake1M 6.000 (configs/av1m_val_subset.csv); LAV-DF tập con 6.000 của 26.100 video test, xáo seed 42 sau khi sắp theo file, 1.500 mỗi ô (modify_video × modify_audio) (configs/lavdf_test_subset.csv; đoạn sửa trung vị 0,69 giây, video trung vị 7,2 giây); SocialDF: mọi video tải được (chạy sau khi tải xong, cùng script, lệnh riêng).
- Nhãn theo nhánh: nhánh video dùng nhãn hình (MAVOS video_fake, AV-Deepfake1M visual/both_modified, LAV-DF modify_video); nhánh audio dùng nhãn tiếng (MAVOS audio_fake, AV-Deepfake1M audio/both_modified, LAV-DF modify_audio). Mẫu chỉ giả ở nhánh kia tính là âm tính cho nhánh này (ví dụ video chỉ giả tiếng là hình thật), báo riêng tỷ lệ báo nhầm trên nhóm đó. SocialDF chỉ có nhãn chung: nhánh video dùng nhãn chung (chính); nhánh audio báo kèm, ghi rõ không biết tiếng có giả không.
- Checkpoint: video 15 (baseline, aug, V-A, V-B, V-SBI × seed 42/43/44); audio 9 (audio cũ, v2a, v2b × 3). Tiền xử lý như eval_vb.py / eval_de24.py (video: 16 frame, MediaPipe, lề 0,3, 224, JPEG 95, dưới 4 frame mặt không chấm, báo tỷ lệ bao phủ; audio: 16 kHz mono qua ffmpeg, tối đa 4 giây, cắt im lặng nếu checkpoint có trim).
- Ngưỡng (không chọn lại trên bộ mới): video = phân vị 95 điểm video thật FF++ Val của từng checkpoint (báo nhầm 5%), kèm ngưỡng EER FF++ Val; audio = ngưỡng EER trên ASVspoof dev lưu trong checkpoint; checkpoint API audio v2b_s43 thêm ngưỡng báo nhầm 5% 7,6671.
- Chỉ số: AUC, EER (chính, không phụ thuộc ngưỡng); tỷ lệ phát hiện và báo nhầm ở ngưỡng (Wilson 95%). Gộp theo họ mô hình: trung bình, SD, nhỏ nhất, lớn nhất qua 3 seed. Bảng phụ: MAVOS theo phương pháp, ngôn ngữ, open-set; AV-Deepfake1M và LAV-DF theo loại sửa.
- Fusion (Mức 3, thay cho Deepfake-Eval-2024): checkpoint API (video vb_s44, audio v2b_s43), nhãn chung (giả nếu hình hoặc tiếng giả), trên video có đủ mặt và có tiếng. Hai cách đặt trước: (1) điểm trung bình xác suất giả hai nhánh, báo AUC; (2) quy tắc như API: nghi cao nếu một trong hai nhánh vượt ngưỡng báo nhầm 5% của nhánh đó, báo tỷ lệ phát hiện và báo nhầm. So với từng nhánh riêng. Không chọn trọng số.
- Dự kiến ghi trước: AV-Deepfake1M và LAV-DF chỉ sửa đoạn ngắn nên điểm trung bình 16 frame dự kiến phát hiện kém; MAVOS-DD có phương pháp tạo cả khuôn mặt (echomimic, memo, liveportrait, sonic) khác kiểu đổi mặt đã học. Báo cáo mọi kết quả, không đổi cách chấm theo kết quả.
- Ledger: mỗi checkpoint × "<bộ> video" / "<bộ> audio" một dòng; fusion một dòng "<bộ> fusion". Có rồi thì dừng. Kết quả: reports/eval_ood/<bộ>/. Chạy có canh nhiệt GPU như các lần trước (tạm dừng ≥83°C đến ≤70°C; >85°C hai lần liên tiếp thì dừng hẳn).
  - Chạy thử src/eval_ood.py (16/11 21:38, --no-ledger --limit 3: 3 video mỗi nhóm, 12–24 video mỗi bộ, ra thư mục tạm, đã xóa): chạy hết, không thiếu điểm. Số liệu trên các video thử đã hiện ra màn hình; không dùng để chỉnh gì, script không sửa sau lần chạy thử.
  - Sự cố chạy thật (16–17/11): MAVOS-DD xong 23:48 16/11 (đã ghi ledger). AV-Deepfake1M bị treo do hết RAM: ThreadPoolExecutor.map nạp trước mặt và tiếng của cả tập (WSL 9,7 GB). Sửa 17/11 (commit e05ca7f): chỉ nạp trước tối đa 16 video; cách chấm không đổi. Chưa có dòng ledger nào của AV-Deepfake1M/LAV-DF trước khi sửa; chạy lại 01:45–02:40 17/11, 0 lần tạm dừng làm mát, nhiệt tối đa 73°C.
- Kết quả tải SocialDF (17/11 03:39, trước khi chạy mô hình trên SocialDF): đã thử mọi link, không đăng nhập. Giả: 535/1.058 link tải được (50,6%); thật: 456/498 (91,6%). Lỗi chủ yếu "Instagram sent an empty media response" (bài cần đăng nhập/đã xóa); 11 link lỗi do thiếu RAM lúc chạy song song với đánh giá, không thử lại riêng. Tập đánh giá SocialDF = 991 video (535 giả, 456 thật); lệch so với bài báo (1.055 giả, 1.071 thật), không đại diện đầy đủ, sẽ ghi rõ khi báo cáo. Log: reports/socialdf_download.csv (dòng cuối mỗi link là kết quả cuối).

## Sửa đổi: nâng cấp V-C (video) + audio v2c, train thêm phần train MAVOS-DD và LAV-DF (2026-11-17, viết trước khi tải dữ liệu train và trước khi train; kế hoạch docs/plan_vc.md, người làm duyệt 17/11)
- Lý do: cả 4 bộ ngoài miền cho thấy mô hình train trên FF++/ASVspoof không tổng quát hóa sang deepfake thế hệ mới (kết quả đã ghi ledger 16–17/11). Thay đổi này đến SAU khi thấy kết quả ngoài miền; vì vậy các tập dùng để kết luận về tổng quát hóa của V-C chỉ là những tập V-C không được train: MAVOS-DD open-set, AV-Deepfake1M, SocialDF.
- Điều khoản: người làm đã đọc điều khoản LAV-DF / MAVOS-DD (MAVOS: CC BY-NC-SA 4.0, không gây hại cho người) và chịu trách nhiệm việc dùng phần train (17/11). Thay cho dòng "chỉ đánh giá" ở mục 2026-11-16 đối với phần train/dev/validation của hai bộ này; phần test, AV-Deepfake1M và SocialDF vẫn chỉ đánh giá. Lưu trữ như cũ (dữ liệu thô chỉ ở /mnt/d, không công bố video, frame, ảnh mặt).
- Tập con (scripts/make_vc_subsets.py, seed 42, sắp rồi xáo):
  - Chống rò rỉ: bỏ mọi video train/validation MAVOS có cùng video YouTube nguồn với tập test configs/mavos_test_subset.csv (mã nguồn đọc từ tên file; đọc được 57% tên file — video memo dùng ảnh + Common Voice không có mã YouTube, không kiểm tra được trùng danh tính, ghi là giới hạn). Train 21.370 → 11.610; validation 3.895 → 2.179.
  - MAVOS train configs/mavos_train_subset.csv: 5.120 video, 13,8 GB (dự kiến 6.000 nhưng bộ lọc chống rò rỉ làm thiếu video thật và liveportrait): echomimic 750, inswapper 750, liveportrait 266, memo 800 (giả cả hình và tiếng), hình thật 2.554 (215 trong đó giả tiếng). Validation configs/mavos_validation_subset.csv: 800 video, 2,1 GB.
  - LAV-DF train configs/lavdf_train_subset.csv 6.000 (1.500 mỗi ô modify_video × modify_audio); dev configs/lavdf_dev_subset.csv 800 (200 mỗi ô). Không có video gốc dùng chung giữa các split của tác giả (cột original).
- V-C (video): như V-B (src/train_vb.py: EfficientNet-B0, AdamW lr 2e-4, cosine, 10 epoch, batch 64, RandomDegrade 0,7 + RandomSocialDegrade 0,5), dữ liệu train = dữ liệu V-B + MAVOS train + LAV-DF train. Nhãn: video_fake (MAVOS), modify_video (LAV-DF). Tiền xử lý như cũ (MediaPipe, lề 0,3, 224, JPEG 95, 16 frame), riêng video LAV-DF train có modify_video: 16 frame lấy đều TRONG các đoạn giả (fake_periods), vì đoạn giả ngắn; video khác lấy đều cả video. Validation lấy frame như lúc test (đều cả video). Chọn checkpoint: trung bình AUC mức video của 4 tập validation (FF++ Val, Val mới V-B, MAVOS validation, LAV-DF dev). Seed 42/43/44.
- Audio v2c: như v2b (src/audio_v2.py config b: wav2vec2-base, đặc trưng trung bình theo thời gian mỗi tầng, chọn tầng bằng hồi quy logistic, MLP 768-256-1, 20 epoch, Adam 1e-3, batch 256, cắt im lặng), train thêm tiếng MAVOS train (nhãn audio_fake) và LAV-DF train (nhãn modify_audio; video giả tiếng lấy cửa sổ 4 giây chứa đoạn giả). Chọn tầng, epoch và ngưỡng EER trên: ASVspoof dev, ASVspoof dev nhiễu, MAVOS validation + LAV-DF dev (gộp), lấy trung bình 3 EER. Cách đọc tiếng lúc test không đổi.
- Đánh giá (mỗi checkpoint một lần, ledger "V-C" / "audio v2c"): như mục 2026-11-16 (cùng tập, ngưỡng phân vị 95 FF++ Val cho video, ngưỡng EER validation cho audio, AUC/EER, Wilson). Báo riêng: ngoài miền (MAVOS open-set, AV-Deepfake1M, SocialDF) — chỉ số chính; trong miền mới (MAVOS closed-set, LAV-DF test) — không gọi là tổng quát hóa; tập cũ (Test-A/B/C, FF++ c23/c40, Celeb-DF, CRF30) — kiểm tra quên. So với V-B / v2b trên cùng tập. API giữ V-B / v2b cho tới khi người làm quyết định.
- Ước lượng (chưa đo): train video khoảng 3 lần số frame V-B. Canh nhiệt như cũ.
  - Chi tiết chạy (17/11, trước khi train): đặc trưng audio mới chỉ bản sạch (không augmentation); cửa sổ 4 giây chứa đoạn giả không cắt im lặng. Đánh giá V-C: src/evaluate.py (val, test, celebdf, crf30, c40 — cũng tạo ngưỡng FF++ Val), src/eval_vb.py --only V-C (Test-A/B/C), src/eval_ood.py --families V-C "audio v2c" (4 bộ ngoài miền, ra reports/eval_ood_vc/, không fusion vì API vẫn V-B/v2b). Audio v2c thêm kiểm tra quên trên In-the-Wild và ASVspoof 2019 eval (audio_v2.evaluate('c')). Mọi bước chạy có canh nhiệt (~/faceswap/guard.sh).

## Sửa đổi: API audio chuyển sang v2c (2026-11-17, người làm duyệt)
- Video API giữ V-B (checkpoints_video_vb_s44). V-C không dùng cho API: tăng trong miền (MAVOS-DD, LAV-DF) nhưng giảm trên nguồn ngoài miền (AV-Deepfake1M, SocialDF, Celeb-DF) so với V-B (reports/eval_ood_vc, reports/eval/checkpoints_video_vc_s*).
- Audio API: checkpoints_audio_v2c_s44, chọn theo validation (trung bình EER ASVspoof dev sạch, dev nhiễu, validation mới thấp nhất trong 3 seed v2c: 4,314%; s42 4,388%, s43 4,569%; reports/audio_v2c_dev_results.csv), không dựa vào test.
- Ngưỡng nhãn = ngưỡng EER lưu trong checkpoint (6,8268). Ngưỡng báo nhầm 5% giữ cách tính mục 2026-11-09: phân vị 95 logit bona fide ASVspoof dev sạch gộp dev nhiễu (5.096 mẫu) = 7,4202 (tính lại cách này cho v2b_s43 ra đúng 7,6671). Không chỉnh theo test.
- Phải chạy lại parity audio (max |d logit| ≤ 0,02 so với offline float32), cập nhật unit test hồi quy, build lại Docker, đo lại latency.
- Kết quả chuyển API (2026-11-17): parity audio v2c_s44 trên 10 file ASVspoof eval (cùng cách chọn seed 0): so với đặc trưng offline float16 max |d logit| 0,0566 (vượt 0,02, như v2b trước đây 0,0321); so với offline tính lại float32 trên CPU max |d| 0,0000 (reports/api_parity_audio_v2c.log). Unit test 24/24 qua (cập nhật 3 logit hồi quy audio). Docker build lại (.dockerignore đổi sang v2c_s44); video 280_249 vẫn ra 0,9976 trong container. Latency Docker CPU (--cpus=4 --memory=4g, n = 20, bỏ 2 warm-up): flac trung bình 0,140 s (p95 0,199 s), cùng 20 file như 10/11; tách từ video 0,256 s (p95 0,324 s). Lệch so với kế hoạch: bộ video có tiếng ngày 10/11 không còn trên máy, nên ghép lại 20 video FF++ c23 cùng tên với 20 file flac trên (AAC), có thể không giống hệt bộ cũ. RAM container khoảng 0,57–0,61 GB.
- Đo lại R1/R2 với audio v2c (2026-11-17, người làm yêu cầu): 3 checkpoint v2c, mỗi checkpoint một lần trên R1 audio, R2 audio (ghi eval_ledger.csv); tỷ lệ báo nhầm ở ngưỡng EER từng checkpoint, và ở ngưỡng báo nhầm 5% (7,4202) cho checkpoint API v2c_s44. Cùng manifest, cùng tiền xử lý (cắt im lặng, dưới MIN_SAMPLES thì không chấm). Kết quả reports/eval_realworld_v2c/, so với v2b ở reports/eval_realworld/. eval_realworld.py thêm --audio_only/--api_audio.

## Sửa đổi: đo lại phần còn thiếu với cấu hình API hiện tại (video vb_s44 + audio v2c_s44) và kiểm thử toàn bộ (2026-11-17, người làm yêu cầu; viết trước khi chạy)
- Fusion v2c: cùng định nghĩa mục 2026-11-16 (nhãn chung, video đủ mặt và có tiếng, AUC trung bình xác suất, quy tắc một nhánh vượt ngưỡng báo nhầm 5%), checkpoint vb_s44 + v2c_s44, ngưỡng video 5% FF++ Val của vb_s44, audio 7,4202. Tính từ điểm đã lưu (reports/eval_ood/*/preds.csv cột vb_s44, reports/eval_ood_vc/*/preds.csv cột v2c_s44), không chấm lại mô hình; script scripts/fusion_v2c.py (kiểm tra trước: thay v2c bằng v2b_s43 ra đúng số fusion đã ghi, MAVOS 0,4919, SocialDF 0,5880). Ledger "<bộ> fusion v2c" một lần. Kết quả reports/eval_ood_vc/fusion_v2c.csv.
- R4 audio v2c: 3 checkpoint v2c, eval_realworld.py --audio_only (như R1/R2), ra reports/eval_realworld_v2c/.
- Grad-CAM vb_s44: src/gradcam.py --ckpt checkpoints_video_vb_s44 cùng cách chọn video (seed 0, 10 video mỗi loại FF++ c23 test) và src/gradcam_regions.py (thêm tham số thư mục), ra data/gradcam_out_vb (ảnh mặt FF++, không công bố); chỉ công bố số liệu vùng.
- Kiểm thử toàn bộ: unit test, Docker build/chạy, trang demo tạm (GET /) qua trình duyệt headless, upload video SocialDF đã tải (Instagram, chỉ đánh giá; không train, không chọn ngưỡng). Ảnh chụp màn hình chứa mặt chỉ lưu trên máy, không công bố. Báo số liệu tổng hợp.
- Kết quả kiểm thử (17/11): unit test 24/24. Fusion v2c, R4 v2c, Grad-CAM vb_s44 ghi trong báo cáo. Trang demo (Docker, Chromium headless qua Playwright, scripts/ui_test.py, scripts/ui_test_edge.py): 30 video SocialDF (15 giả, 15 thật, chọn seed 0), mọi lần chạy hết, không lỗi console, đủ heatmap và biểu đồ frame; thời gian cả hai nhánh trung bình 1,75 s (max 2,5 s). Video: 6/15 giả "nghi ngờ cao", 0/15 thật bị báo nhầm; audio: 0/30 "nghi ngờ cao". Điểm video trên trang lệch offline vb_s44 ở 7/30 video > 0,02 (max 0,129), do API lọc landmark khác offline (như video 862). Audio trên trang khớp offline (max 0,009). Chỉ là minh họa trên mẫu nhỏ đã nằm trong tập đánh giá SocialDF. reports/ui_test_socialdf.csv (không có tên file); ảnh chụp chứa mặt chỉ lưu trên máy.
- Sửa trang demo và câu chữ API (17/11, người làm yêu cầu; không đổi mô hình, ngưỡng hay điểm): (1) thẻ âm thanh hiện điểm logit so với ngưỡng 7,42 thay vì "xác suất" sigmoid (logit chưa hiệu chỉnh: 99,3% vẫn dưới ngưỡng 99,94%, gây hiểu sai); trường score của API giữ nguyên; (2) ghi chú audio cập nhật cho v2c (train ASVspoof + MAVOS-DD + LAV-DF, ngưỡng dè dặt), chân trang bỏ câu "báo nhầm nhiều giọng thật", thông báo có dấu; (3) file không giải mã được: API trả status "unreadable" (trước là no_reliable_face), trang hiện lỗi dễ hiểu cho HTTP 413/415/422. Thêm test (25/25 đạt). Docker build lại; chạy lại 30 video SocialDF + 4 trường hợp biên: kết luận và điểm video không đổi, không lỗi console.

## 2026-11-18: Trang demo, xem lại file trước khi kiểm tra
- Theo yêu cầu người dùng: chọn file xong hiện trình phát (video hoặc âm thanh) bằng URL cục bộ của trình duyệt; file chưa gửi lên API cho đến khi bấm "Kiểm tra". Định dạng trình duyệt không phát được thì hiện thông báo, vẫn kiểm tra được. Chọn file mới thì ẩn kết quả cũ.
- Chỉ đổi `src/static/index.html`; mô hình, ngưỡng, API không đổi. Kiểm tra: 25/25 test; Docker build lại; Playwright: mp4 SocialDF phát được (12,9 s), flac phát được, file hỏng hiện thông báo; kết quả chấm giống trước (99,9% / −16,70; flac 30,78); không có lỗi trang.

## 2026-11-18: Giai đoạn cải thiện, bước 1–2: chấm theo đoạn, ghép seed, ngưỡng đa miền, fusion có học (viết trước khi chạy)
Người dùng yêu cầu làm lần lượt 1) chấm theo đoạn, 2) ghép seed + ngưỡng + fusion có học, 3) khớp môi–giọng, 4) đặc trưng mới (CLIP, XLS-R), 5) bộ test mới. Mục này chỉ cho bước 1–2; không train lại mạng nào (trừ hồi quy logistic của fusion).

**Mô hình dùng:** video V-B s42/s43/s44, audio v2c s42/s43/s44 (đã có). Cắt mặt bằng `eval_de24.face_crops` (như mọi lần đánh giá trước).

**Trích điểm theo đoạn (`src/segment_scores.py`), lưu trên /mnt/d/seg_scores/:**
- Video: lấy frame mỗi 0,25 giây (4 fps), tối đa 96 frame; video dài hơn 24 giây thì 96 frame cách đều. Luôn gộp thêm 16 frame cách đều như hiện tại để tái tạo đúng cách chấm cũ. Lưu xác suất giả từng frame cho 3 seed, kèm thời điểm.
- Audio: cắt khoảng lặng hai đầu như hiện tại, rồi cửa sổ 4 giây, bước 1 giây, phủ cả clip (cửa sổ cuối khớp cuối clip; clip ngắn hơn 4 giây là một cửa sổ). Cửa sổ đầu trùng với cách chấm hiện tại. Lưu logit từng cửa sổ cho 3 seed.

**Tập kiểm định dùng để chọn (không dùng tập test):**
- Video, nhãn hình: FF++ c23 val (140 thật, 560 giả), V-B val (274 giả + 140 thật FF++ val), MAVOS-DD validation (800), LAV-DF dev (800). MAVOS validation và LAV-DF dev đã dùng để chọn checkpoint V-C, chưa dùng cho V-B.
- Audio, nhãn tiếng: ASVspoof 2019 LA dev (lấy mẫu 2.000 file cố định, seed 0), MAVOS-DD validation, LAV-DF dev.

**Ứng viên gộp điểm (chọn một cho mỗi nhánh):**
- Video: trung bình 16 frame (hiện tại); trung bình mọi frame; max; trung bình top-k (k = 3, 5); max của trung bình trượt 1 giây và 2 giây.
- Audio: cửa sổ đầu (hiện tại); trung bình; max; trung bình top-2.
- Mỗi cách tính cho seed 44 riêng và trung bình 3 seed (video: trung bình xác suất; audio: trung bình logit).
- Tiêu chí: AUC trung bình các tập kiểm định (video) / EER trung bình (audio). Ràng buộc video: AUC FF++ val không giảm quá 0,01 so với cách hiện tại. Chênh dưới 0,005 thì chọn cách đơn giản hơn (ưu tiên cách hiện tại, rồi seed đơn).

**Ngưỡng:** ngưỡng nhãn = EER; ngưỡng "nghi ngờ cao" = phân vị 95 điểm mẫu thật gộp các tập kiểm định, mỗi tập trọng số bằng nhau. Báo kèm tỷ lệ báo nhầm từng tập.

**Fusion có học:** hồi quy logistic trên [điểm video đã gộp (logit), logit audio đã gộp], nhãn chung (giả nếu hình hoặc tiếng giả), train trên MAVOS validation + LAV-DF dev (video có cả mặt và tiếng). Đánh giá 5-fold CV trên chính tập này. Chỉ dùng nếu AUC CV cao hơn nhánh tốt nhất ít nhất 0,02.

**Sau khi chọn:** chạy cấu hình đã chọn một lần trên các tập test cũ (FF++ test, Celeb-DF, V-B test, MAVOS-DD, AV-Deepfake1M, LAV-DF, SocialDF, R1/R2/R4). Các tập này đã xem kết quả trước đây nên chỉ báo kèm, không là bằng chứng chính; bằng chứng chính chờ bộ test mới (bước 5). API chỉ đổi khi người dùng đồng ý.

**Dừng:** nhiệt ≥ 83°C tạm dừng, ≤ 70°C chạy tiếp; lỗi thì dừng và báo, không tự chạy lại.
- **Kết quả chọn trên kiểm định (18/11, trước khi chấm test; `reports/improve/`):**
  - Video: chấm theo đoạn không giúp. AUC trung bình 4 tập: cách cũ (16 frame, s44) 0,719; mọi cách gộp theo đoạn 0,678–0,723. MAVOS val và LAV-DF dev vẫn dưới 0,5 với mọi cách (0,43–0,47), tức mô hình không nhận ra frame giả, không phải do pha loãng. Chọn theo quy tắc: **16 frame, trung bình 3 seed** (0,7242). Ngưỡng báo nhầm 5% đa miền 0,7976 (cũ 0,7163); báo nhầm trên kiểm định: FF++ 2,2%, MAVOS 1,6%, LAV-DF 14,0%.
  - Audio: chấm theo cửa sổ giúp mạnh. EER trung bình 3 tập: cách cũ (cửa sổ đầu, s44) 11,8%; **max các cửa sổ, s44** 4,35% (chọn; max 3 seed 4,03% chênh dưới 0,5 điểm nên chọn seed đơn). LAV-DF dev: EER 30,5% → 7,0%. Lưu ý: v2c dùng MAVOS val và LAV-DF dev để chọn epoch, và cửa sổ train của audio giả LAV-DF đặt vào đoạn giả, nên cải thiện này một phần là trong miền. Ngưỡng báo nhầm 5% đa miền 4,6435 (cũ 7,4202), ngưỡng EER 5,1731.
  - Fusion có học: AUC CV 0,854 so với audio riêng 0,851 (+0,003 < 0,02): **không dùng**.

## 2026-11-18: Bước 3, đo khớp môi–giọng (SyncNet), viết trước khi chạy
- Mô hình: SyncNet `syncnet_v2.model` (VGG Oxford, dùng cho nghiên cứu theo CC Attribution; SHA-256 961e8696…5442), kiến trúc chép từ joonson/syncnet_python (MIT) vào `src/syncnet_model.py`. Cách tính như `SyncNetInstance.evaluate`, nhưng phát hiện mặt bằng MediaPipe thay S3FD; 20 giây đầu, 25 fps. Kiểm tra trên `example.avi` chính thức: độ lệch 3 (README 3), min dist 5,33 (5,353), confidence 9,87 (10,02).
- Trích (`src/sync_scores.py`): conf, offset, conf0 (độ tin cậy ở độ lệch 0), fconf_min, fconf_p10, f0_min (độ khớp thấp nhất theo thời gian ở độ lệch 0, kèm thời điểm). Video không đủ mặt (< 50% frame) hoặc không có tiếng: không chấm.
- Chọn trên kiểm định MAVOS validation + LAV-DF dev (nhãn chung): một đặc trưng (đổi dấu để cao = nghi giả) có AUC trung bình cao nhất trong conf, conf0, fconf_min, fconf_p10, f0_min, |offset|.
- Dùng cho kết luận khi hồi quy logistic [video, audio, khớp môi] (5-fold CV) cao hơn hồi quy [video, audio] ít nhất 0,02 AUC. Hiện trên trang demo như thẻ phân tích thứ ba (kèm thời điểm khớp kém nhất) khi AUC kiểm định của đặc trưng ≥ 0,60; dưới mức đó chỉ báo cáo.
- Sau đó chạy một lần trên tập test cũ (đã xem, chỉ báo kèm).

## 2026-11-18: Test lại toàn bộ chương trình (người dùng yêu cầu), bản API hiện tại (vb_s44 + v2c_s44)
- 25/25 unit test (12 phút, máy đang chạy song song trích điểm test). Trang web qua Docker, Playwright, 30 video SocialDF (`random_state=0`, 15 giả + 15 thật; 15 video giả trùng lần 17/11, 15 video thật khác lần trước): phát hiện 6/15 giả (như 17/11), báo nhầm 1/15 thật (72,6% so với ngưỡng 71,6%; offline 68,8%, lệch do bộ lọc landmark của API), 1 video thật "không kết luận được"; trung bình 3,15 s/video (máy bận). Trường hợp đặc biệt (flac thật/giả, video không tiếng, file hỏng) đúng; không lỗi trang. Kết quả `reports/ui_test_socialdf_1811.csv` (không tên file). Quay demo 60 giây, chỉ lưu trên máy.

## Grad-CAM trên demo: thang cố định và chỉ hiện khi "nghi ngờ cao" (2026-11-19)
- Vấn đề: với video thật điểm thấp, heatmap vẫn có chỗ đỏ đậm (thường ở góc ảnh), vì `cam / cam.max()` kéo giãn mọi bản đồ lên tối đa. Số đã đo trước đó (reports/gradcam_regions_vb.log, FF++ test): năng lượng ngoài mặt 7–15% ở video giả, 26% ở video thật.
- Thay đổi chỉ ở phần hiển thị, không đổi điểm, ngưỡng hay kết luận:
  1. Thang cố định: chia CAM thô (ReLU của tổng có trọng số) cho hằng số CAM_SCALE rồi cắt về [0, 1], thay cho chia theo max của từng ảnh. Độ phủ màu tỷ lệ với giá trị CAM (alpha = 0,6 × CAM), nên vùng tín hiệu yếu gần như trong suốt.
  2. Chỉ trả heatmap khi verdict = high_suspicion (điểm ≥ ngưỡng báo nhầm 5%). Các trường hợp khác trang ghi lý do không hiện.
- Chọn CAM_SCALE trên FF++ c23 val (ảnh mặt đã cắt, data/processed/ffpp_c23/val), checkpoint vb_s44: lấy các frame giả có xác suất ≥ 0,7163, tính max của CAM thô từng frame, CAM_SCALE = phân vị 95 (đa số frame nghi ngờ không bị bão hòa). Không xem tập test khi chọn.
- Kiểm tra: unit test, test giao diện (scripts/ui_test.py), quay lại demo.
- Sửa đổi cùng ngày, theo yêu cầu người dùng: heatmap hiện cho mọi video được chấm (bỏ điều kiện chỉ hiện khi nghi ngờ cao). Vẫn dùng thang cố định CAM_SCALE = 1,4794 (scripts/calib_cam.py, reports/cam_scale.json), nên video điểm thấp gần như không tô màu. Chú thích trên trang ghi rõ: không tô màu nghĩa là mô hình không thấy vùng đáng ngờ, không phải bằng chứng file là thật.
- Sửa đổi hiển thị cùng ngày (người dùng chọn): phủ màu trở lại kiểu cũ (ảnh 0,55 + bản đồ màu JET 0,45, nền xanh tím); vẫn thang cố định CAM_SCALE, không kéo giãn theo max từng ảnh.

## Kết quả bước 1–2 trên tập test (2026-11-19, chạy một lần)
- Lệnh: `src/select_agg.py --apply ffpp_test vb_test celebdf R1 R2 R4 ood_SocialDF ood_MAVOS-DD ood_LAV-DF ood_AV-Deepfake1M`, kết quả đầy đủ (kèm Wilson CI) ở reports/improve/test_results.csv. Cấu hình mới lấy từ chosen.json (chọn trên val ngày 18/11), không chỉnh gì sau khi xem test.
- Video (cũ mean16|s44 ngưỡng 0,7163 → mới mean16|ens ngưỡng 0,7976): AUC gần như không đổi (FF++ 0,967→0,972; V-B 0,936→0,945; Celeb-DF 0,809→0,835; 4 bộ ngoài miền thay đổi ≤0,01). Báo nhầm giảm ở mọi tập (R1 10,8%→6,3%; R2 10,8%→4,5%; Celeb-DF 32%→20%; LAV-DF 45,7%→22,7%), đổi lại tỷ lệ bắt giảm (Celeb-DF 75%→66%; SocialDF 28,6%→14,3%; LAV-DF 36,3%→15,8%).
- Audio (cũ first|s44 ngưỡng 7,4202 → mới max|s44 ngưỡng 4,6435): tốt hơn rõ khi file giả chỉ sửa một đoạn (LAV-DF AUC 0,782→0,983, bắt 46%→93%; MAVOS-DD bắt 62%→83%; R4 bắt 59%→77%), nhưng báo nhầm tăng mạnh trên audio thật dài, ngoài miền (R1 3,5%→16,7%; R2 7,0%→32,2%; SocialDF 1,5%→20,7%; R4 12,0%→17,8%). Ngưỡng chọn trên các clip val ngắn không chuyển được sang file dài nhiều cửa sổ.
- Chưa đổi API. Các tập test này đều đã được xem từ trước; số liệu cuối cần bộ test mới (bước 5).
- Áp dụng vào API (19/11, người dùng đồng ý): nhánh video chuyển sang trung bình 3 seed V-B (s42, s43, s44) trên 16 frame, ngưỡng nghi ngờ cao 0,7976, ngưỡng EER 0,4952 (chosen.json). Grad-CAM vẫn tính trên s44 (CAM_SCALE hiệu chỉnh trên s44), frame được chọn theo điểm ensemble. Audio giữ nguyên first|s44, ngưỡng 7,4202. Regression: 186 và 280_249 khớp offline (0,0225; 0,9991); 862 khác offline như trước do lọc landmark.

## Kết quả bước 3 trên kiểm định (2026-11-19)
- SyncNet chạy lại (2 luồng, hàng đợi 3) không lỗi, max 79°C. MAVOS val: 667/800 chấm được (133 không đủ mặt); LAV-DF dev: 800/800.
- AUC từng đặc trưng (cao = nghi giả), MAVOS val / LAV-DF dev / trung bình: conf 0,521 / 0,762 / 0,642; conf0 0,282 / 0,607 / 0,444; **fconf_min 0,526 / 0,841 / 0,683**; fconf_p10 0,524 / 0,807 / 0,665; f0_min 0,300 / 0,697 / 0,499; |offset| 0,327 / 0,521 / 0,424. Chọn fconf_min.
- Trên MAVOS val, SyncNet gần mức ngẫu nhiên (0,526); toàn bộ phần lợi đến từ LAV-DF.
- Fusion hồi quy logistic, 5-fold CV, 1.467 video có đủ ba điểm (video mean16|ens, audio first|s44 như API): [video, audio] 0,761 → [video, audio, khớp môi] 0,818 (+0,057 ≥ 0,02): đạt điều kiện dùng. AUC kiểm định của đặc trưng 0,683 ≥ 0,60: đạt điều kiện hiện thẻ trên demo. Lưu ý: audio v2c đã dùng hai tập này để chọn epoch.
- File: reports/improve/sync_select.csv, sync_fusion_cv.csv, sync_chosen.json. Chưa chạy test, chưa đổi API.

### 2026-11-20 — sync_scores: sửa lỗi hết RAM (không đổi cách đo)
- 19/11 20:13: chạy tập test bị OOM ở MAVOS-DD (~2.600/6.800, python 9,4 GB). Nguyên nhân: giữ cả ~500 frame gốc mỗi video (1080p ≈ 3 GB) cho 2–3 video cùng lúc.
- Sửa: đọc video 2 lượt (lượt 1 tìm mặt, lượt 2 cắt mặt), mỗi lúc chỉ giữ 1 frame gốc. Lưu tạm mỗi 200 video (`<tap>_sync.csv.part`), chạy lại tiếp từ chỗ dừng.
- Kiểm tra: 20 video đầu MAVOS val cho kết quả trùng khớp 100% (chênh 0 mọi cột) với lần chạy cũ; RAM tối đa ~2 GB.
- Chạy lại: ood_MAVOS-DD, ood_LAV-DF, ood_AV-Deepfake1M (SocialDF giữ kết quả cũ).

## Kết quả bước 3 trên tập test (2026-11-20, chạy một lần, chỉ báo kèm)
- SyncNet chấm được: SocialDF 926/991, MAVOS-DD 6.082/6.800, LAV-DF 5.996/6.000, AV-Deepfake1M 5.999/6.000.
- Hồi quy fit trên toàn bộ 1.467 video kiểm định (chuẩn hoá theo kiểm định), áp nguyên lên test, không chỉnh. Hệ số (đã chuẩn hoá): [v,a] = (−0,104; 1,385); [v,a,sync] = (−0,079; 1,472; 0,728).
- AUC theo nhãn chung (video|audio|fconf_min|[v,a]|[v,a,sync]): SocialDF 0,657|0,419|0,525|0,403|0,460 (+0,058); MAVOS-DD 0,506|0,696|0,581|0,688|0,717 (+0,029); LAV-DF 0,390|0,781|0,855|0,786|0,884 (+0,098); AV-Deepfake1M 0,601|0,711|0,712|0,700|0,770 (+0,069).
- Thêm khớp môi tăng AUC trên cả 4 tập. Nhưng hệ số video âm: nhãn chung của MAVOS val + LAV-DF dev có nhiều video chỉ giả tiếng, nên hồi quy gần như bỏ nhánh video. Trên SocialDF, fusion (0,460) kém video riêng (0,657). Vì vậy không thay kết luận của API bằng fusion này; nếu thêm thì chỉ là thẻ "Khớp môi" riêng (đạt điều kiện hiện thẻ). Các tập test đã xem từ trước; số cuối cần bộ test mới (bước 5).
- File: reports/improve/sync_test.csv.

## 2026-11-20: Thẻ "Khớp môi" trên trang demo (viết trước khi sửa API; người dùng đồng ý)
- Chỉ là thẻ phân tích thêm, **không đổi kết luận** của nhánh hình và nhánh tiếng (fusion không dùng, xem mục kết quả test bước 3).
- Đặc trưng fconf_min (độ khớp thấp nhất theo thời gian), cách tính y hệt `sync_scores.py` (code tách sang `src/sync_core.py`, thêm cột thời điểm `fconf_min_t`, các cột khác không đổi). Chạy CPU 4 luồng trong API.
- Ngưỡng "khớp môi kém bất thường": fconf_min ≤ −5,2003 = phân vị 5% của 444 video thật kiểm định (MAVOS val + LAV-DF dev) có điểm. Dưới ngưỡng: "Khớp kém bất thường"; trên: "Không thấy bất thường"; không đủ mặt/không tiếng/quá ngắn: "Không đo được".
- Tham khảo tại ngưỡng này (đã xem): báo nhầm / bắt được: MAVOS val 9,4% / 5,9%; LAV-DF dev 0% / 4,8%; test SocialDF 20,7% / 39,8%; MAVOS-DD 5,2% / 7,3%; LAV-DF 0% / 6,1%; AV-Deepfake1M 0% / 1,5%. Nhãn nhị phân yếu, nên thẻ ghi rõ là tham khảo và hiện kèm điểm thô, thời điểm khớp kém nhất.
- Đo CPU trên WSL (4 luồng, 6 video kiểm định 130–409 frame): đọc + tìm mặt 0,6–3,1 s, SyncNet 1,4–4,4 s; CPU so với GPU lệch fconf_min ≤ 0,002.
- Đã thêm (20/11): `src/sync_core.py`, `SyncEngine` + `/predict_sync` trong API, thẻ thứ ba trên trang, scipy + python_speech_features vào requirements-api. 28/28 test qua (thêm 3 test cho /predict_sync). Docker (4 CPU): 2 video demo SocialDF cho fconf_min −3,00 và −1,61 (khớp lần chấm hàng loạt), 6,8–9,6 s/video, RAM container ~650 MB.

## 2026-11-20: Bước 5, bộ test mới TalkingHeadBench (viết trước khi tải và chạy; người dùng đồng ý)
- Nguồn: huggingface.co/datasets/luchaoqi/TalkingHeadBench (arXiv 2505.24866), không gate, nhãn MIT; ảnh nguồn FFHQ, tín hiệu lái CelebV-HQ (giữ điều khoản gốc: phi thương mại, không công bố video/khung hình/mặt). Lưu ở /mnt/d/datasets/talkingheadbench.
- Chỉ tải phần test: fake/{AniPortraitAudio, AniPortraitVideo, EmoPortrait, Hallo, Hallo2, LivePortrait}/test (845 video giả) + fake/additional_dataset (Hallo3, MAGI-1; báo riêng) + real/*.json. Không tải train/val, không train gì.
- Bộ này không kèm video thật. Thật dùng 140 video thật FF++ c23 test (đã có, đã xem trước, mô hình không train trên chúng).
- Cấu hình đúng như API hiện tại, không chỉnh gì sau khi thấy kết quả: video mean16|ens ngưỡng 0,7976; audio first|s44 ngưỡng 7,4202; khớp môi fconf_min ngưỡng −5,2003.
- Số chính: tỉ lệ bắt được video giả ở ngưỡng web, từng công cụ, kèm khoảng tin cậy Wilson 95%. Số phụ: AUC so với 140 video thật FF++ test (thật và giả khác nguồn nên AUC có thể lạc quan), báo nhầm trên 140 video thật đó.
- Audio: công cụ lái bằng tiếng dùng tiếng thật của CelebV-HQ, nên nhánh tiếng chỉ báo mô tả (tỉ lệ bị gắn "nghi ngờ cao"), không tính là bắt/bỏ sót.

## Kết quả bước 5: TalkingHeadBench test (2026-11-21, chạy một lần, cấu hình API, không chỉnh)
- Lỗi khi chạy: lần đầu gắn ya=NaN nên segment_scores bỏ nhánh tiếng; sửa ya=0 cho video giả (tiếng lái là tiếng thật, chỉ mô tả), chạy lại cả tập. Kết quả lần đầu giữ ở /mnt/d/seg_scores/bak_thb_noaudio. Số frame có mặt lệch nhẹ giữa hai lần (65.170 vs 65.195, do luồng đọc video); tỉ lệ bắt video không đổi, AUC 0,4452 → 0,4451.
- 921 video giả tải đủ; 1 video thật FF++ không chấm được (ít mặt). Thật FF++ test không có tiếng nên không đo được báo nhầm của nhánh tiếng và khớp môi trên bộ này.
- Hình (mean16|ens, ngưỡng 0,7976), tỉ lệ gắn "nghi ngờ cao" [Wilson 95%] / AUC so với 139 thật FF++ test:
  AniPortraitAudio 1,4% [0,4–4,9] / 0,267; AniPortraitVideo 3,7% [1,4–9,1] / 0,397; EmoPortrait 10,4% [6,8–15,5] / 0,650; Hallo 2,6% [0,9–7,3] / 0,385; Hallo2 1,9% [0,5–6,7] / 0,297; LivePortrait 8,5% [5,2–13,5] / 0,527; **tổng 6 công cụ 5,4% [4,1–7,2] / 0,445**; báo nhầm thật FF++ 4,3% [2,0–9,1]. Thêm: Hallo3 1/10, MAGI-1 1/66.
- Kết luận: nhánh hình **không phát hiện được** video người nói tạo từ ảnh (bắt ≈ mức báo nhầm, AUC < 0,5). Mô hình học dấu vết ghép mặt (FF++, V-B), các công cụ này tạo cả khung hình nên không có dấu vết đó.
- Tiếng (first|s44, ngưỡng 7,4202): 2,6% video bị gắn nghi ngờ cao (tiếng lái là tiếng thật; đúng kỳ vọng).
- Khớp môi (fconf_min ≤ −5,2003): 28,1% tổng 6 công cụ (LivePortrait 53,1%, AniPortraitAudio 39,0%, AniPortraitVideo 33,3%, EmoPortrait 22,4%, Hallo 3,4%, Hallo2 2,9%); MAGI-1 không có tiếng. Chưa có video thật cùng miền để đo báo nhầm (kiểm định 5%, SocialDF 20,7%); nên chỉ ghi là tín hiệu tham khảo, mạnh hơn nhánh hình trên bộ này.
- File: reports/improve/thb_test.csv; script src/eval_thb.py.

## 2026-11-21: Giao diện trang demo mới (người dùng yêu cầu)
- Chỉ đổi giao diện `src/static/index.html` (thanh trên có trạng thái API, phần giới thiệu, ô tải file, ô "Cách hoạt động", dải tóm tắt ba kết luận, thẻ kết quả, giao diện sáng/tối). Không đổi API, mô hình, ngưỡng, nội dung kết luận hay chú thích. Không tải tài nguyên từ mạng.
- Dải tóm tắt chỉ liệt kê kết luận riêng của từng phần, không gộp thành một kết luận chung.
- Kiểm tra: 28/28 test; Docker build lại; chụp màn hình 1360 px và 390 px (không tràn ngang, không lỗi trang); quay demo 2 video SocialDF, kết luận như trước.

## 2026-11-21: Giao diện bảng điều khiển cho máy tính (bản 2) và thử 8 video AI trên Wikimedia Commons
- Giao diện: khung trái (chọn file, xem lại, bật/tắt từng phần, nhật ký), bên phải là bảng kết quả (dải tóm tắt ba phần, biểu đồ từng khung hình bấm để tua video, Grad-CAM, thời điểm khớp kém nhất, bảng thông tin kỹ thuật, SHA-256 của file tính trên trình duyệt, tải báo cáo JSON). Tham khảo cách trình bày của các trang phát hiện deepfake công khai; không chép giao diện hay thương hiệu. Không đổi API, mô hình, ngưỡng hay câu chữ kết luận. 28/28 test; Docker build lại; không lỗi trang.
- Video thử (minh họa, n = 8, không phải tỷ lệ lỗi): video AI/deepfake người thật trên Wikimedia Commons, giấy phép CC BY 3.0 hoặc phạm vi công cộng, đã ghi nhãn AI (Category:AI-generated videos of real people và Category:AI-generated videos); bỏ các video có nội dung hạ nhục người thật. Lưu ở /mnt/d/datasets/commons_ai, không công bố khung hình. Nguồn: reports/commons_ai_sources.tsv; kết quả: reports/commons_ai_2111.tsv.
- Kết quả (cấu hình API): nhánh hình không gắn "nghi ngờ cao" video nào (gần ngưỡng nhất: Putin RepresentUs 0,786; Betsy Ross 0,763; ngưỡng 0,7976); 2 video không chấm được (không đủ mặt). Nhánh tiếng không gắn video nào (gồm cả video minh họa nhân bản giọng). Khớp môi gắn "khớp kém" 1 video (Betsy Ross). Phù hợp với kết quả TalkingHeadBench: deepfake đời mới phần lớn không bị phát hiện.
- Bổ sung cùng ngày (người dùng yêu cầu tìm clip làm giả khuôn mặt): 3 clip đổi mặt CC0 trên Commons (cùng người tải lên, có cả video gốc và video sau khi đổi mặt) và 1 ảnh chân dung được AI làm chuyển động. Đổi mặt: "Face Swap" 0,933 và "Final video after Face swap" 0,906, đều "nghi ngờ cao" (16/16 và 15/15 khung hình có mặt); video gốc tương ứng 0,224, "không thấy dấu hiệu". Ảnh chân dung làm chuyển động: 0,143, không phát hiện. Tiếng và khớp môi không báo gì ở cả 4 clip. Không tìm thấy clip giả vùng mắt (chỉnh hướng nhìn) có giấy phép rõ ràng.

## 2026-11-21: V-D, train thêm video người nói tạo từ ảnh (TalkingHeadBench) và đổi mặt có làm nét GFPGAN (viết trước khi tạo dữ liệu, tải dữ liệu train hay train; người dùng yêu cầu)
- Lý do (số đã đo): API hiện tại (V-B ghép 3 seed) chỉ gắn nghi ngờ cao 5,4% video TalkingHeadBench test (AUC 0,445) và V-B bắt 48,0% Test-A-enh (inswapper + GFPGAN). Đây là thí nghiệm làm SAU khi đã xem các tập test này: kết quả trên chúng là trong miền về công cụ, chỉ báo kèm, không phải bằng chứng tổng quát.
- Dữ liệu thêm vào train (V-B giữ nguyên toàn bộ dữ liệu và công thức train):
  1. Đổi mặt + GFPGAN: inswapper_128 + face_enhancer gfpgan_1.4 (FaceFusion, như Test-A-enh) trên đúng các cặp train (705) và val (137) của V-B. Do GFPGAN chậm (đo 10/11: 1,4 frame/s), mỗi video đích được rút trước thành clip 16 frame lấy đều như bước cắt mặt (chỉ số int(i·(n−1)/15)), mã hóa không mất mát, rồi đổi mặt + làm nét, mã hóa H.264 CRF 23 như mọi công cụ khác. Ảnh mặt nguồn và quy tắc 25/50/75% giữ nguyên. Khác Test-A-enh: clip 16 frame thay cho cả video (ghi rõ trong báo cáo). Cặp test không dùng.
  2. TalkingHeadBench phần train (6 công cụ, khoảng 1.770 video giả) và phần val (300 video giả), tải về /mnt/d/datasets/talkingheadbench như phần test; không dùng train/val của additional_dataset (Hallo3, MAGI-1 không có train).
- Hạn chế biết trước: TalkingHeadBench không kèm video thật; video thật trong train vẫn chỉ là FF++. Mô hình có thể học "ảnh FFHQ/CelebV-HQ = giả" thay vì dấu vết tạo ảnh. Vì vậy điều kiện báo nhầm trên nhiều tập thật khác nguồn (dưới) là bắt buộc.
- Cắt mặt: src/preprocess_ffpp.py (16 frame, MediaPipe, lề 0,3, 224) → data/processed/vd; manifest configs/manifest_vd.csv.
- Train V-D (src/train_vd.py): như V-B (khởi tạo ImageNet, augmentation, siêu tham số, 10 epoch, seed 42/43/44); train = train V-B + GFPGAN train + TalkingHeadBench train; pos_weight tính lại. Chọn checkpoint theo trung bình 3 AUC: FF++ Val, Val V-B, Val mới (GFPGAN val + TalkingHeadBench val, cùng 140 video thật FF++ Val).
- Ngưỡng: cách như API hiện tại (mục 2026-11-18, bước 1–2): ghép 3 seed, 16 frame; ngưỡng nghi ngờ cao = phân vị 95 điểm video thật gộp các tập kiểm định (FF++ val, V-B val, MAVOS val, LAV-DF dev), mỗi tập trọng số bằng nhau. Không chọn trên test.
- Đánh giá (chạy một lần mỗi tập, sau khi train xong cả 3 seed, so với API hiện tại cùng tập): TalkingHeadBench test (6 công cụ) và Hallo3/MAGI-1; Test-A-enh và bản nén cuộc gọi; Test-A, B, C; FF++ c23 test; Celeb-DF 200; R1, R2 (báo nhầm); SocialDF, MAVOS-DD, LAV-DF, AV-Deepfake1M; 12 clip Commons (minh họa).
- Điều kiện đề xuất đưa V-D vào API (đặt trước; người dùng quyết định cuối):
  (a) tỉ lệ bắt TalkingHeadBench test 6 công cụ ≥ 50% và Test-A-enh ≥ 70% ở ngưỡng của V-D;
  (b) báo nhầm không tăng quá 3 điểm phần trăm so với API hiện tại trên mỗi tập: R1, R2, video thật Celeb-DF, video thật SocialDF, video thật FF++ test;
  (c) AUC FF++ c23 test giảm không quá 0,01; tỉ lệ bắt Test-A, B, C giảm không quá 5 điểm phần trăm.
  Không đạt bất kỳ điều kiện nào: giữ API hiện tại, báo cáo V-D là kết quả âm tính.
- Chạy: guard nhiệt như mọi lần; bước thử 5 video GFPGAN để đo tốc độ trước khi chạy hết (được sửa lỗi cài đặt, không đổi công cụ hay vai trò). Video tạo ra chỉ lưu trên /mnt/d, không công bố; chỉ đổi mặt giữa người trong FF++.
- Ghi nhận dữ liệu V-D (21/11, chưa train): GFPGAN train 705/705, val 137/137, không lỗi (01:02–08:51); TalkingHeadBench train 1.773, val 300; cắt mặt 2.915 video, không lỗi, 20 video dưới 8/16 frame có mặt (giữ nguyên). configs/manifest_vd.csv, reports/preprocess_vd.csv.

## 2026-11-22: V-D, chi tiết chạy train và đánh giá (viết khi seed 42 đang train, trước khi xem bất kỳ kết quả V-D nào; người dùng yêu cầu "làm nốt phần còn lại")
- Train: scripts/vd_train_all.sh, 3 seed lần lượt qua guard.sh; train 117.543 frame (7.441 video), pos_weight 0,106; Val FF++ 694, Val V-B 410, Val mới 575 video (2 video Val mới không đủ mặt).
- Chấm điểm: src/segment_scores.py --family vd (chỉ 16 frame, chỉ hình; cắt mặt như cũ) → /mnt/d/seg_scores_vd. API hiện tại dùng điểm đã lưu ở /mnt/d/seg_scores; thêm hai tập chưa có cho cả hai cấu hình: vb_call_test (bản nén cuộc gọi V-B test + 140 thật FF++ test nén cuộc gọi, như eval_vb.py) và commons12 (minh họa).
- src/eval_vd.py: điểm mean16|ens, video dưới 4/16 frame mặt không chấm (báo độ phủ). Ngưỡng V-D = select_agg.thresholds trên 4 tập kiểm định như mục 2026-11-18 (chạy thử trên điểm API tái tạo đúng 0,7976). Test-A/A-enh/B/C ghép với 140 thật FF++ test; TalkingHeadBench so với 140 thật FF++ test; điều kiện (a)(b)(c) tính tự động, mỗi cấu hình ở ngưỡng của nó. Chạy một lần, không chỉnh sau khi thấy kết quả. Chỉ đề xuất; API chỉ đổi khi người dùng đồng ý.

## Kết quả V-D (2026-11-22, chạy một lần, không chỉnh; reports/improve/vd_*.csv, vd_threshold.json, reports/eval_vd.log)
- Train 3 seed 01:02–03:18 (s43 22 lần, s44 19 lần tạm dừng làm mát; nhiệt cao nhất 85°C). Epoch chọn: s42 ep7, s43 ep9, s44 ep8.
- Ngưỡng V-D (báo nhầm 5% đa miền) 0,9877 (API 0,7976), EER 0,7132. Kiểm định V-D/API: AUC FF++ val 0,965/0,979; V-B val 0,981/0,993; MAVOS val 0,825/0,470; LAV-DF dev 0,483/0,455; báo nhầm MAVOS val 17,2% ở ngưỡng V-D, làm ngưỡng lên rất cao.
- Điều kiện: (a) ĐẠT: TalkingHeadBench 6 công cụ bắt 95,3% (API 5,4%), Test-A-enh 78,0% (API 39,4%). (b) KHÔNG ĐẠT: báo nhầm R1 14,4% (API 6,3%), SocialDF thật 5,3% (0,4%); R2 7,2% (4,5%), Celeb-DF thật 6,0% (20,0%), FF++ test thật 0,7% (4,3%) đạt. (c) KHÔNG ĐẠT: AUC FF++ test 0,9645 (0,9716, đạt) nhưng bắt Test-A 62,4% (92,5%), Test-B 38,0% (74,1%), Test-C 53,0% (83,3%).
- Kết luận theo quy tắc: giữ API hiện tại, V-D là kết quả âm tính. Ghi chú (không đổi kết luận): AUC ngoài miền thay đổi lẫn lộn: MAVOS-DD 0,814 (API 0,515) tăng mạnh; SocialDF 0,381 (0,658), AV-Deepfake1M 0,546 (0,571) giảm; LAV-DF như cũ. AUC TalkingHeadBench 0,998 cao bất thường trong khi SocialDF giảm, phù hợp nghi ngờ đã ghi trước: mô hình có thể học "ảnh chân dung tạo sinh = giả" thay vì dấu vết chung. 12 clip Commons (minh họa): V-D gắn nghi ngờ cao 3 video AI (c1 Pelkey, c2 Betsy Ross, Caragiale phục chế AI; API: 0) nhưng bỏ sót cả hai clip đổi mặt fs1, fs2_after (API bắt cả hai); clip gốc fs2_raw không bị gắn ở cả hai.

## 2026-11-24: DeepSpeak v2, đo hệ thống hiện tại và cải thiện phát hiện sửa miệng, avatar, giọng giả (viết khi đang tải và cắt mặt; mới chỉ đọc thông tin codec, chưa xem nội dung video nào và chưa chạy mô hình nào trên DeepSpeak; người dùng yêu cầu)
- Dữ liệu: DeepSpeak v2.0 (faridlab/deepspeak_v2, Hugging Face, quyền truy cập cấp 24/11, GVHD đã ký thỏa thuận). Điều khoản: chỉ học thuật, không phân phối lại, không dùng để tạo deepfake, trích dẫn arXiv 2408.05366 trong báo cáo và slide. Không công bố khuôn mặt, video hay mẫu.
- Chia tập: theo người, đúng annotations-split-def.csv: train 224 người, test 56 người. Kiểm định DeepSpeak = 15% số người của phần train (34 người), chọn ngẫu nhiên seed 42 trước khi train, ghi configs/deepspeak_split.csv. Phần test khóa: không dùng để chọn mô hình, ngưỡng hay siêu tham số.
- Tiền xử lý (src/preprocess_ds.py, scripts/ds_pipeline.sh): mọi video, thật và giả, qua cùng một đường ống: ffmpeg giải mã 20 s đầu, 25 fps, cắt mặt MediaPipe (lề 0,3, khung làm mượt), 16 frame đều JPEG 95, chuỗi mặt 224 H.264 crf 18, âm thanh 16 kHz mono. Video gốc phần test giữ ở /mnt/d/datasets/deepspeak_v2/test_raw (để chạy API thật trên file gốc); video gốc phần train xóa sau khi xử lý. Ghi nhận khi xử lý zip 0: video thật là VP9/Opus 640×480 VFR, video giả là H.264/AAC (512×512 hoặc 1280×720), tức có lối tắt codec trong dữ liệu gốc. Vài video HelloMeme có đuôi tên khác annotations (annotations ghi mọi HelloMeme dùng giọng thật): ghép theo engine + recording-source + recording-target, xử lý bổ sung sau khi tải xong.
- Kiểm tra lối tắt (trước khi train): hồi quy logistic và random forest chỉ dùng đặc trưng không phải nội dung của dữ liệu ĐÃ xử lý (số frame, độ dài âm thanh, độ nét Laplacian trung bình, dung lượng JPEG trung bình), train trên train, đo AUC trên kiểm định DeepSpeak. Nếu AUC ≥ 0,75: thêm tăng cường thu nhỏ/phóng to ngẫu nhiên (0,5–1,0) và nén JPEG khi train mọi mô hình hình ảnh, ghi lại và đo lại; không bỏ bớt dữ liệu.
- Bước 0, đo API hiện tại (chạy một lần, trước khi train gì): cấu hình API (V-B ghép 3 seed, ngưỡng 0,7976; audio v2c_s44, ngưỡng 7,4202; SyncNet, ngưỡng −5,2003) trên toàn bộ test_raw (file gốc, như người dùng tải lên). Báo: tỉ lệ bắt theo engine và theo loại (face-swap, lip-sync, avatar), báo nhầm trên video thật test, AUC theo loại; audio: nhãn giả khi audio-config ∈ {elevenlabs, playht, speechify}, thật khi audio-config = real hoặc video thật; báo theo nhà cung cấp. Khoảng tin cậy Wilson 95%.
- Mô hình mới (chỉ train trên phần train; giữ nguyên V-B, không train lại V-B):
  M1 "tạo sinh": EfficientNet-B0 trên 16 frame, train DeepSpeak train (mọi loại giả) + FF++ c23 thật, như cấu hình V-B (epoch, lr, tăng cường), 3 seed.
  M2 "vùng miệng theo thời gian": R(2+1)D-18 (torchvision, tiền huấn luyện Kinetics-400) trên nửa dưới mặt từ chuỗi mặt, 16 frame liên tiếp 112×112, tối đa 4 đoạn mỗi video, điểm video = trung bình đoạn; 3 seed.
  M3 "khớp môi có học": hồi quy logistic trên thống kê đường fconf của SyncNet (min, trung vị, trung bình, độ lệch chuẩn, độ lệch khung tốt nhất) tính từ chuỗi mặt + âm thanh đã xử lý.
  Audio v3: công thức v2c + âm thanh DeepSpeak train (giả = giọng TTS; thật = video thật và video giả có audio-config = real), 3 seed.
- Kết hợp (chọn trên kiểm định, không trên test): kết luận hình "nghi ngờ cao" khi V-B ≥ T_vb HOẶC điểm mới ≥ T_new; điểm mới = trung bình của tập con {M1, M2, M3} tốt nhất. Chọn tập con và cặp ngưỡng (T_vb, T_new) trên kiểm định để tối đa tỉ lệ bắt giả kiểm định DeepSpeak, với ràng buộc: báo nhầm gộp đa miền (FF++ val, V-B val, MAVOS val, LAV-DF dev, DeepSpeak val, mỗi miền trọng số bằng nhau) ≤ 5% và tỉ lệ bắt V-B val giảm ≤ 3 điểm. Một thành phần chỉ được đưa vào nếu tăng tỉ lệ bắt kiểm định DeepSpeak ≥ 5 điểm. Khớp môi trên giao diện vẫn là thẻ tham khảo, trừ khi M3 được chọn.
- Điều kiện đề xuất đưa vào API (đặt trước; người dùng quyết định cuối), so với API hiện tại, mỗi cấu hình ở ngưỡng của nó:
  (a) tỉ lệ bắt video giả DeepSpeak test ≥ 50% và cao hơn API ≥ 20 điểm;
  (b) báo nhầm không tăng quá 3 điểm phần trăm trên mỗi tập: video thật DeepSpeak test, R1, R2, video thật Celeb-DF, SocialDF, FF++ test;
  (c) AUC FF++ c23 test giảm ≤ 0,01; tỉ lệ bắt Test-A, B, C giảm ≤ 5 điểm.
  Audio v3: (a) tỉ lệ bắt giọng TTS DeepSpeak test cao hơn v2c ≥ 10 điểm; (b) báo nhầm audio R1, R2, DeepSpeak thật tăng ≤ 3 điểm; (c) EER In-the-Wild tăng ≤ 1 điểm.
  Không đạt bất kỳ điều kiện nào: giữ cấu hình hiện tại cho nhánh đó, báo cáo là kết quả âm tính.
- Báo kèm (không phải điều kiện, các bộ đã xem từ trước): TalkingHeadBench, MAVOS-DD, AV-Deepfake1M, LAV-DF, 12 clip Commons; AUC và tỉ lệ bắt.
- Chạy: guard nhiệt như mọi lần; mọi lần chạy test ghi vào reports/eval_ledger.csv; test DeepSpeak chạy hai lần: bước 0 (API hiện tại) và lần cuối (cấu hình chọn trên kiểm định), không chỉnh sau khi thấy kết quả. Được sửa lỗi cài đặt khi chạy, không đổi cách đo, ghi lại ở đây.
- Ghi nhận khi tạo configs/deepspeak_split.csv (25/11, trước khi train): train 190 người (giả 4.893, thật 6.359), kiểm định 34 người (giả 900, thật 1.154), test 56 người (giả 1.416, thật 1.863). Đổi mặt có người nguồn khác người đích: phần test sạch (nguồn và đích đều thuộc test). Giữa train và kiểm định có 173 video giả chéo người (80 video đích train, nguồn kiểm định; 93 video đích kiểm định, nguồn train): bỏ cả 173 video khỏi train và kiểm định để khuôn mặt kiểm định không xuất hiện khi train.

## Kết quả kiểm tra lối tắt DeepSpeak (2026-11-25, src/check_shortcut_ds.py, reports/improve/ds_shortcut.csv)
- Train 11.172 video, kiểm định 1.961 video. AUC kiểm định cao nhất: random forest chỉ dùng độ dài âm thanh 0,957; số frame 0,753; cả 4 đặc trưng 0,805; độ nét 0,547; dung lượng JPEG 0,606 (logistic cả 4 đặc trưng 0,722). Vượt ngưỡng 0,75.
- Nguyên nhân (xem 25 video mỗi loại ở kiểm định): âm thanh video thật dài đúng bội số 20 ms (25/25; khung Opus), video giả AAC phần lớn không chia hết (trừ LatentSync). Lối tắt nằm ở codec âm thanh, không ở hình.
- Hình: M1 (16 frame đều) và M2 (đoạn 16 frame) không thấy độ dài video; đã có tăng cường thu nhỏ/phóng to và JPEG theo quy tắc ở trên, không thêm gì.

## Kết quả bước 0: API hiện tại trên DeepSpeak test (2026-11-25, chạy một lần, cấu hình API, không chỉnh; reports/improve/ds_test_api.csv)
- Hình V-B (ngưỡng 0,7976): bắt video giả 38,2% [35,7–40,8] (1.416 video), AUC 0,642; sửa miệng 56,9%, đổi mặt 48,2%, avatar 23,2% (HelloMeme 14,2%, MEMO 22,7%, LivePortrait 32,1%). Báo nhầm video thật 16,9% [15,2–18,6] (1.863 video).
- Khớp môi SyncNet (ngưỡng −5,2003): bắt 8,9% [7,5–10,5], báo nhầm 8,0%; trên sửa miệng AUC 0,19 (đảo chiều).
- Audio v2c (ngưỡng 7,4202): bắt giọng TTS 2,9% [1,8–4,9] (476 video), AUC 0,475; báo nhầm tiếng thật 4,5%.

## 2026-11-25: sync_feats_ds, audio_v3 feats: sửa lỗi hết RAM (không đổi cách đo)
- Lần chạy 25/11 04:22 bị tắt (mã 137) do ThreadPoolExecutor.map nạp trước mọi video. Sửa: nạp trước tối đa 8 (ds_data.bounded_map), thứ tự giữ nguyên; chạy lại cho train và kiểm định (scripts/ds_feats.sh).

## 2026-11-26: Audio v3, xử lý lối tắt codec (viết trước khi train audio v3; người dùng đồng ý)
- Độ dài cố định: giữ cách lấy âm thanh của v2c (cắt khoảng lặng, lấy 4 s đầu, đặc trưng wav2vec2 lấy trung bình theo thời gian), nên với file ≥ 4 s mô hình không thấy độ dài thật. File ngắn hơn 4 s sau khi cắt khoảng lặng: được đưa vào phép kiểm tra lại bên dưới (đặc trưng độ dài sau cắt).
- Mã hóa lại ngẫu nhiên khi train: mọi file âm thanh DeepSpeak train và kiểm định, thật và giả như nhau, qua đúng một codec chọn ngẫu nhiên theo từng file (seed cố định theo tên file): Opus hoặc AAC, mỗi loại 50%, bitrate ngẫu nhiên đều trong {24, 32, 48, 64} kbps (Opus) và {64, 96, 128} kbps (AAC), rồi giải mã về 16 kHz mono và trích đặc trưng. Train audio v3 trên bản mã hóa lại; chọn checkpoint và ngưỡng trên kiểm định đã mã hóa lại theo cùng cách. Các bộ cũ trong công thức v2c (ASVspoof, MAVOS, LAV-DF) giữ nguyên như v2c.
- Kiểm tra lại lối tắt trước khi train: hồi quy logistic và random forest trên bản đã mã hóa lại, chỉ dùng đặc trưng không phải nội dung: độ dài sau cắt khoảng lặng (giới hạn 4 s), độ dài gốc chia dư 20 ms, tỉ lệ năng lượng 4–8 kHz trên 0–4 kHz, tần số rolloff 95%, độ phẳng phổ trung bình. Train trên train, AUC trên kiểm định, nhãn như audio v3 (giả = audio-config khác real). Train audio v3 chỉ khi mọi AUC < 0,75. Nếu ≥ 0,75: không train, ghi lại kết quả và hỏi người dùng trước khi làm gì thêm.
- Test DeepSpeak lần cuối vẫn chạy trên file gốc trong test_raw qua đường API (không mã hóa lại), như bước 0. Điều kiện (a)(b)(c) của audio v3 giữ nguyên.

## 2026-11-28: M3, đặc trưng thực dùng (viết trước khi train M3; người dùng yêu cầu "hoàn thành nốt kế hoạch")
- Lệch so với mục 24/11: sync_core.score (dùng chung với API, không sửa) không xuất trung vị, trung bình, độ lệch chuẩn của đường fconf. Không chạy lại trích đặc trưng; M3 dùng đúng các cột đã có trong reports/improve/ds_sync_<role>.csv: conf (trung vị − min khoảng cách, cả video), conf0 (độ khớp ở độ lệch 0), minval, fconf_min, fconf_p10, f0_min, |offset|.
- Không dùng: n_frames (độ dài video, đã thấy là lối tắt: RF số frame AUC 0,753), fconf_min_t, f0_min_t (thời điểm, phụ thuộc độ dài).
- Mô hình: StandardScaler + LogisticRegression (sklearn mặc định, max_iter 1000), fit trên train (chỉ video status ok), báo AUC trên kiểm định DeepSpeak, tổng và theo loại (face-swap, lip-sync, avatar). Video không chấm được (status khác ok) nhận điểm trung vị của train khi kết hợp. Không chọn siêu tham số; không chạm test.
- Ghi nhận cài đặt (28/11, trước khi chạy hết; src/audio_v3_rc.py): codec chọn bằng SHA-256 của tên file (chẵn → Opus, lẻ → AAC; bitrate theo các bit tiếp theo). Opus mã hóa ở 48 kHz (yêu cầu của Opus), AAC ở 16 kHz, rồi giải mã về 16 kHz mono. Đặc trưng kiểm tra lối tắt tính trên bản đã mã hóa lại (đúng thứ mô hình thấy): độ dài sau cắt khoảng lặng (tối đa 4 s), độ dài chia dư 20 ms, tỉ lệ năng lượng ≥ 4 kHz / < 4 kHz, rolloff 95%, độ phẳng phổ trung bình theo khung 512 mẫu; nhãn giả = audio-config khác real. Chạy thử 30 file kiểm định: Opus luôn cho độ dài bội số 20 ms, AAC thì không; vì codec chọn ngẫu nhiên, không theo nhãn, nên đặc trưng này không còn mang thông tin nhãn (sẽ đo).

## 2026-11-28: Audio v3, sửa sau kiểm tra lối tắt (viết SAU khi thấy kết quả kiểm tra lối tắt trên kiểm định, TRƯỚC khi train audio v3 và trước khi chạm test; người dùng chọn)
- Kết quả kiểm tra (reports/improve/ds_rc_shortcut.csv): cả 5 đặc trưng AUC 0,763 (logistic) / 0,794 (RF) ≥ 0,75 → theo quy tắc không train. Độ dài chia dư 20 ms giảm từ 0,957 (trước mã hóa lại) còn 0,635 (RF); đặc trưng phổ 0,49–0,54. Nguyên nhân chính còn lại: độ dài lời nói sau cắt khoảng lặng (0,72–0,73): giọng thật có ≥ 4 s lời nói ở 81% (train) / 79% (kiểm định), giọng TTS chỉ 38% / 37%.
- Sửa: audio v3 chỉ dùng file DeepSpeak có ≥ 4 s lời nói sau cắt khoảng lặng (đặc trưng wav2vec2 vốn lấy đúng 4 s đầu, nên mọi file dùng cho DeepSpeak dài bằng nhau). Áp dụng cho train và kiểm định; các bộ cũ của công thức v2c giữ nguyên.
- Kiểm tra lại lối tắt trên tập con này với đúng 5 đặc trưng cũ (giữ cả độ dài chia dư 20 ms của toàn file, dù mô hình chỉ thấy 4 s, để kiểm tra chặt hơn). Chỉ train khi mọi AUC < 0,75; nếu không, dừng audio v3 và báo kết quả âm tính.
- Hệ quả ghi trước: kết quả audio v3 chỉ áp dụng cho file có ≥ 4 s lời nói; file ngắn hơn dùng v2c. Trên test DeepSpeak lần cuối, báo riêng nhóm ≥ 4 s và nhóm còn lại; điều kiện (a)(b)(c) của audio v3 tính trên nhóm ≥ 4 s, kèm số trên toàn bộ.

## 2026-11-28: M1, kiểm tra lối tắt hình trên kiểm định (viết trước khi chấm M1 trên kiểm định theo từng video; không chạm test)
- Lý do: kiểm tra lối tắt 25/11 cho thấy dung lượng JPEG trung bình (logistic 0,686) và độ nét Laplacian (0,626) của 16 ảnh mặt tách thật/giả một phần; M1 nhìn thấy chính các ảnh này.
- Chấm M1 (3 seed, checkpoint tốt nhất, trung bình xác suất 16 frame rồi trung bình 3 seed) trên kiểm định DeepSpeak → reports/improve/ds_m1_val_scores.csv (dùng lại cho bước kết hợp).
- Phép đo (đặt trước): (1) tương quan Spearman giữa điểm M1 và jpeg_kb, sharp, trên video thật và trên video giả riêng; (2) AUC M1 trong từng nhóm 5 phân vị của jpeg_kb và của sharp (nhóm chia theo phân vị trên toàn kiểm định); (3) so với AUC của mô hình chỉ dùng [jpeg_kb, sharp] (logistic, fit train). Đọc kết quả: nếu AUC M1 trong các nhóm vẫn ≥ 0,85 thì M1 không chủ yếu dựa vào hai đặc trưng này; nếu AUC trong nhóm giảm về gần mức của mô hình chỉ dùng [jpeg_kb, sharp] thì ghi M1 là phụ thuộc lối tắt, báo cáo kèm, và không đưa M1 vào kết hợp trừ khi người dùng quyết định khác.

## Kết quả kiểm tra lối tắt hình M1 (2026-11-28, src/score_ds_m1.py, reports/improve/ds_m1_shortcut.csv; kiểm định, không chạm test)
- AUC M1 ghép 3 seed trên kiểm định DeepSpeak 0,9513 (s42 0,9466, s43 0,9489, s44 0,9313).
- Spearman điểm M1 với jpeg_kb: thật −0,23, giả −0,08; với sharp: thật −0,11, giả −0,07.
- AUC M1 trong 5 nhóm phân vị: jpeg_kb 0,882 / 0,974 / 0,963 / 0,969 / 0,960; sharp 0,887 / 0,969 / 0,968 / 0,939 / 0,961. Mô hình chỉ dùng [jpeg_kb, sharp]: 0,696.
- Theo quy tắc đặt trước: mọi nhóm ≥ 0,85 → M1 không chủ yếu dựa vào hai đặc trưng này; được xét trong bước kết hợp. Ghi nhận: nhóm ảnh nhỏ nhất / mờ nhất thấp hơn (0,88–0,89).

## 2026-11-28: Chấm điểm kiểm định đa miền cho bước kết hợp (viết trước khi chạy; người dùng: "ok chạy after_m2"; không chạm test)
- Mục đích: có điểm V-B, M1, M2, M3 trên cùng các video kiểm định của 5 miền (DeepSpeak val, FF++ val, V-B val, MAVOS val, LAV-DF dev) để chọn kết hợp theo quy tắc mục 24/11. Bước này chỉ chấm điểm, chưa chọn tập con hay ngưỡng.
- Lệch so với mục 24/11: video gốc của DeepSpeak kiểm định đã xóa sau tiền xử lý, nên mọi mô hình hình chấm trên khung cắt kiểu preprocess_ds (ffmpeg 20 s đầu, 25 fps, lề 0,3, khung làm mượt; 16 frame đều và track.mp4). Để nhất quán giữa các miền, 4 tập còn lại cũng được cắt lại đúng đường ống này (src/prep_val_tracks.py → /mnt/d/val_tracks; MAVOS và LAV-DF lấy thêm audio.flac 16 kHz 20 s đầu). Vì vậy V-B ở bước này chấm trên khung cắt đó, khác cách cắt từng frame của API; điểm V-B kiểu API đã có của các tập này chỉ để đối chiếu. Test cuối sẽ dùng cùng đường ống với bước này.
- Cách gộp: V-B và M1: trung bình xác suất 16 frame mỗi seed rồi trung bình 3 seed. M2: trung bình logit tối đa 4 đoạn mỗi seed rồi trung bình 3 seed. M3: checkpoints_ds_m3/m3.pkl trên đặc trưng SyncNet tính như src/sync_feats_ds.py (track.mp4 + audio.flac); FF++ val và V-B val không có tiếng nên M3 để trống; video không tính được đặc trưng nhận trung vị train (như mục M3). Video cắt mặt lỗi ghi status, không chấm.
- Đầu ra: reports/improve/combo_val_scores.csv (src/score_combo_val.py). Chạy tự động sau khi M2 xong 3 seed (scripts/after_m2.sh), mỗi bước qua guard.sh.

## Kết quả chấm điểm kiểm định đa miền (2026-11-29, reports/improve/combo_val_scores.csv; chỉ kiểm định, chưa chọn kết hợp, không chạm test)
- M2 xong 3 seed, AUC kiểm định DeepSpeak 0,9702 / 0,9840 / 0,9779 (trung bình 0,9774 ± 0,0069); ghép 3 seed 0,9836. Checkpoint chọn trên chính tập này nên số này lạc quan.
- AUC theo miền (V-B / M1 / M2 / M3): DeepSpeak val 0,613 / 0,951 / 0,984 / 0,799; FF++ val 0,980 / 0,524 / 0,500 / không có tiếng; MAVOS val 0,440 / 0,552 / 0,601 / 0,450; LAV-DF dev 0,455 / 0,571 / 0,487 / 0,541. V-B val chỉ có video giả nên không có AUC.
- 4.535 video, 50 video không thấy mặt, không chấm (FF++ 5, V-B 2, MAVOS 43: 35 thật và 8 giả). Video không chấm không được tính là đúng; cách tính vào tỉ lệ báo nhầm phải ghi trước khi chọn kết hợp.
- M1 chấm lại trên DeepSpeak val khớp lần chấm trước (lệch tối đa 7e-5).

## 2026-11-30: M3, kiểm tra codec, và quy tắc kết hợp còn thiếu (viết trước khi chạy; người dùng: "ok 1 và 2"; chỉ train/kiểm định, không chạm test)
Ghi rõ: khi viết mục này đã thấy AUC theo miền của V-B, M1, M2, M3 (mục 29/11), chưa xem tỉ lệ bắt hay báo nhầm ở bất kỳ ngưỡng nào của các mô hình mới. Kết hợp được chọn trên DeepSpeak val, cũng là tập đã chọn checkpoint M1, M2, nên số kiểm định lạc quan.

A. Kiểm tra codec của M3 (src/sync_feats_rc.py, src/m3_codec_check.py)
- Lý do: trong DeepSpeak tiếng video thật là Opus, video giả là AAC; đặc trưng SyncNet tính từ tiếng nên AUC 0,7994 của M3 chưa loại trừ ảnh hưởng codec.
- Mã hóa lại tiếng (audio.flac) của mọi video train và kiểm định, thật và giả như nhau, bằng đúng hàm chọn codec của audio v3 (SHA-256 tên file; Opus 24/32/48/64, AAC 64/96/128 kbps). Đo trước trên 59 file kiểm định, không dùng nhãn: AAC trễ đúng 1.024 mẫu (64 ms), Opus trễ 0. Vì SyncNet đo độ lệch tiếng và hình: bỏ 1.024 mẫu đầu của bản AAC, rồi cắt hoặc đệm 0 về đúng độ dài tiếng gốc. Hình (track.mp4) và sync_core.score không đổi. File mã hóa lại lỗi: status rc_fail, xử lý như video không chấm được.
- M3rc: cùng 7 cột, cùng công thức M3, fit trên train đã mã hóa lại. Báo AUC kiểm định (tổng, theo loại): M3 cũ trên tiếng gốc và trên tiếng mã hóa lại; M3rc trên tiếng mã hóa lại và trên tiếng gốc; M3rc theo từng codec. Báo mô tả (không phải điều kiện): M3rc bỏ 3 cột phụ thuộc độ lệch 0 (abs_offset, conf0, f0_min), vì độ lệch tiếng và hình do cách đóng gói file thì mã hóa lại không xóa được.
- Quy tắc: M3rc được xét kết hợp (thay M3 cũ) nếu AUC tổng của M3rc trên kiểm định đã mã hóa lại ≥ 0,75 (giảm không quá khoảng 0,05 so với 0,7994). Nếu < 0,75: ghi M3 phụ thuộc codec, loại M3 khỏi kết hợp. M3 cũ không được dùng trong cả hai trường hợp.
- Giới hạn: mã hóa lại không chắc xóa hết dấu vết nén lần đầu, nên đạt điều kiện không chứng minh M3 hoàn toàn không dùng codec.

B. Điểm dùng khi kết hợp (src/select_combo.py, trên reports/improve/combo_val_scores.csv)
- M1: xác suất ghép 3 seed, cắt về [1e-6; 1 − 1e-6], đổi sang logit. M2: logit ghép 3 seed. M3rc: decision_function; DeepSpeak val dùng tiếng mã hóa lại, MAVOS val và LAV-DF dev dùng tiếng gốc (tính lại đặc trưng trên khung cắt val_tracks); video có tiếng nhưng không chấm được nhận trung vị train của M3rc.
- Chuẩn hóa từng mô hình: trừ trung bình, chia độ lệch chuẩn (mẫu) tính trên 1.154 video thật DeepSpeak val. Điểm mới của tập con S = trung bình điểm đã chuẩn hóa của các mô hình trong S có điểm; không mô hình nào có điểm thì nhánh mới không báo giả. V-B giữ xác suất ghép 3 seed trên khung cắt val_tracks.
- Video không thấy mặt (50 video): không báo giả ở cả hai nhánh, kể cả khi có điểm tiếng, vẫn nằm trong mẫu số; báo riêng số lượng.

C. Chọn tập con và ngưỡng
- Báo giả khi V-B ≥ T_vb hoặc điểm mới ≥ T_new. Tập con S là mọi tập của các thành phần được xét, kể cả rỗng (chỉ V-B, T_new = vô cực).
- Nhãn hình yv ở mọi miền. Báo nhầm gộp = trung bình đều báo nhầm của 5 miền. V-B val không có video thật nên dùng video thật FF++ val, đúng cách src/select_agg.py đã làm; vì vậy FF++ val có trọng số 2/5. Báo riêng báo nhầm từng miền.
- Ràng buộc: báo nhầm gộp ≤ 5%; tỉ lệ bắt V-B val ≥ tỉ lệ bắt của V-B ở ngưỡng API 0,7976 trên cùng khung cắt, trừ 3 điểm.
- Với mỗi S: duyệt T_vb qua mọi giá trị V-B quan sát được và vô cực; T_new là ngưỡng nhỏ nhất còn giữ báo nhầm gộp ≤ 5%. Chọn cặp có tỉ lệ bắt DeepSpeak val cao nhất; bằng nhau thì lấy báo nhầm gộp thấp hơn, rồi T_vb cao hơn.
- S hợp lệ khi với mọi thành phần c trong S, bỏ c (chọn lại ngưỡng tốt nhất cho S không có c) làm tỉ lệ bắt DeepSpeak val giảm ≥ 5 điểm. Trong các S hợp lệ, chọn S bắt cao nhất; bằng nhau thì ít thành phần hơn, rồi báo nhầm thấp hơn. Không có S khác rỗng nào hợp lệ: giữ V-B với ngưỡng API hiện tại.
- Bổ sung (30/11, trước khi chạy): tập con không có cặp ngưỡng nào đạt ràng buộc thì không được chọn; khi nó là mốc để tính mức tăng của tập con lớn hơn, dùng tỉ lệ bắt DeepSpeak val của V-B ở ngưỡng API 0,7976.
- Kết quả này chỉ là cấu hình ứng viên; chưa đưa vào API. Nếu giai đoạn 2 được duyệt và có mô hình mới, chọn lại trên kiểm định theo mục viết trước khi đó.

Kết quả (1/12, 01:33; reports/improve/ds_m3_codec.csv, combo_selection.csv, combo_chosen.json; tính lại cấu hình được chọn, API, V-B và V-B + M1 bằng code riêng: khớp)
- Trích đặc trưng: DeepSpeak val 1.959/1.961 và train 11.164/11.172 dùng được (2 và 8 quá ngắn), MAVOS val 757/757, LAV-DF dev 800/800; không có rc_fail. Dừng làm mát 13 lần, nóng nhất 85°C.
- A, codec: AUC kiểm định M3 cũ 0,7994 (tiếng gốc), 0,7998 (mã hóa lại); M3rc 0,7997 (mã hóa lại), 0,7992 (tiếng gốc); chỉ file Opus 0,785, chỉ file AAC 0,814. 0,7997 ≥ 0,75: ĐẠT, M3rc được xét kết hợp. Bỏ 3 cột phụ thuộc độ lệch 0 thì AUC còn 0,733 (mô tả, không phải điều kiện): một phần tín hiệu của M3 nằm ở độ lệch tiếng và hình, chưa loại trừ được ảnh hưởng của cách đóng gói file.
- B, C: chọn V-B + M1 + M2, T_vb = 0,8343, T_new = 2,3652 (giá trị đầy đủ trong combo_chosen.json). M3rc không có mặt trong tập con hợp lệ nào: thêm vào V-B tăng 0 điểm; thêm vào V-B + M1 giảm 10,3 điểm; thêm vào V-B + M1 + M2 giảm 17,3 điểm.

| Kiểm định | API (0,7976) | V-B, chọn lại ngưỡng | V-B + M1 | V-B + M1 + M2 (chọn) |
|---|---|---|---|---|
| Bắt DeepSpeak val (807 giả) | 31,5% | 29,9% | 53,3% | 61,1% |
| Bắt V-B val (274 giả) | 91,6% | 89,1% | 88,7% | 88,7% |
| Báo nhầm gộp (trọng số theo quy tắc) | 6,21% | 4,88% | 4,99% | 4,96% |
| Báo nhầm FF++ val (140 thật, dùng cả cho V-B val) | 2,1% | 1,4% | 1,4% | 1,4% |
| Báo nhầm MAVOS val (382 thật) | 1,8% | 1,0% | 1,3% | 1,3% |
| Báo nhầm LAV-DF dev (400 thật) | 13,8% | 12,0% | 11,8% | 12,5% |
| Báo nhầm DeepSpeak val (1.154 thật) | 11,2% | 8,5% | 9,0% | 8,1% |

- Theo loại trên DeepSpeak val, API → cấu hình chọn: face-swap 42,5% → 40,0%; lip-sync 54,6% → 81,8%; avatar 15,5% → 49,5%. Mức tăng khi thêm M2 vào V-B + M1: 7,8 điểm; khi thêm M1 vào V-B + M2: 31,2 điểm.
- Mô tả (không dùng để chọn), API → cấu hình chọn: bắt FF++ val 88,2% → 86,4%; MAVOS val 8,9% → 8,4%; LAV-DF dev 8,2% → 6,2%.
- Hạn chế phải báo kèm: (1) tăng tỉ lệ bắt chỉ thấy trên DeepSpeak val, tập đã dùng để chọn checkpoint M1, M2 và ngưỡng, nên số lạc quan; chưa có bằng chứng tổng quát hóa; (2) FF++, MAVOS, LAV-DF không tăng; trên LAV-DF tỉ lệ báo nhầm (12,5%) còn cao hơn tỉ lệ bắt (6,2%); (3) đạt 5% là số gộp có FF++ val nặng 2/5, riêng DeepSpeak và LAV-DF vượt 5%; (4) bắt V-B val giảm 2,9 điểm (8/274 video), sát giới hạn 3 điểm; (5) API trên cùng khung cắt có báo nhầm gộp 6,21%, không đạt ràng buộc 5%, nên mốc so ở cùng ràng buộc là V-B chọn lại ngưỡng.
- Chỉ là cấu hình ứng viên: không đổi API, không chạy test, không chỉnh thêm sau khi thấy kết quả.

## 2026-11-30: Audio v4, thêm ASVspoof 5 (viết trước khi mở bất kỳ file âm thanh nào của ASVspoof 5; mới đọc file nhãn; người dùng duyệt tải, trích đặc trưng, kiểm tra lối tắt và train nếu đạt; chạy đến 6h sáng 1/12, chưa xong thì chờ người dùng đồng ý rồi chạy tiếp theo đúng mục này)
- Lý do: audio v3 chỉ thấy 3 nhà cung cấp TTS của DeepSpeak, kiểm định cùng 3 nhà cung cấp đó; chưa có kiểm định trên kiểu giả giọng chưa từng train.
- Dữ liệu: ASVspoof 5 (Zenodo 14498691, ODC-By, ghi nguồn trong báo cáo): chỉ train (flac_T_aa–ae) và dev track 1 (flac_D_aa–ac), 57,6 GB. Không tải và không dùng phần eval (để dành cho test cuối). src/audio_v4_dl.py: 8 kết nối, đoạn 32 MB, chờ khi Zenodo báo 429/503, kiểm MD5 từng phần. Mỗi phần: đọc tar theo luồng (không giải nén ra đĩa), trích đặc trưng, kiểm tra bản lưu rồi xóa tar.
- Chọn file chỉ bằng nhãn và SHA-256 (không nghe, không tính đặc trưng), để số giả không lấn át các bộ cũ và kịp thời gian chạy:
  train: toàn bộ 18.797 thật + 4.699 file mỗi kiểu A01–A08 (37.592 giả, gấp đôi số thật), 400 người;
  dev chia theo người (SHA-256 của mã người, chẵn/lẻ) và theo kiểu tấn công: a5_sel = A09–A12, a5_cmp = A13–A16, mỗi phần 4.000 thật + 1.000 file mỗi kiểu. Ba phần không chung người nói và không chung kiểu tấn công. Tổng 72.389 file.
- Chỉ dùng file có ≥ 4 s lời nói sau cắt khoảng lặng (như v3, nên mọi file ASVspoof 5 đưa vào mô hình dài đúng 4 s), bản sạch, không mã hóa lại (train và dev của ASVspoof 5 không dùng codec: cột codec trống ở mọi file). Phạm vi áp dụng của v4 giống v3: file ≥ 4 s.
- Kiểm tra lối tắt trước khi train: logistic và random forest (cấu hình như audio v3), fit trên train, AUC trên a5_sel + a5_cmp. Điều kiện: cả 3 đặc trưng cùng lúc và từng đặc trưng (tỉ lệ năng lượng ≥ 4 kHz / < 4 kHz, rolloff 95%, độ phẳng phổ), tính trên đúng 4 s mô hình nghe, đều có AUC < 0,75. Nếu không đạt: không train, báo người dùng. Độ dài toàn file và độ dài chia dư 20 ms chỉ báo mô tả vì mô hình không thấy. Giới hạn: đặc trưng phổ cũng có thể là dấu vết tạo giọng thật sự, và phép kiểm tra không phủ mọi lối tắt.
- Train: đúng công thức v3 (ASVspoof 2019 train sạch + nhiễu, MAVOS train, LAV-DF train, DeepSpeak train mã hóa lại ≥ 4 s) cộng ASVspoof 5 train; MLP, số epoch, batch, lr, pos_weight, seed 42/43/44 như v3. Chọn tầng, epoch và ngưỡng theo EER trung bình trên 5 tập: ASVspoof 2019 dev, dev nhiễu, MAVOS val + LAV-DF dev, DeepSpeak val, a5_sel. a5_cmp không dùng để chọn gì trong v4.
- So v4 với v3 (src/audio_v4.py compare), trung bình EER 3 seed trên cùng file. v4 thay v3 làm ứng viên audio khi đạt cả hai:
  (1) EER trên a5_cmp thấp hơn v3 ít nhất 5 điểm phần trăm;
  (2) EER trên mỗi tập trong 4 tập kiểm định cũ tăng không quá 1 điểm phần trăm so với v3.
  Không đạt: giữ v3, ghi v4 là kết quả âm tính. Không chỉnh cách chọn file hay cách train sau khi thấy kết quả. a5_sel báo kèm nhưng không phải điều kiện (v4 được chọn trên tập này). Kết quả chỉ là ứng viên, chưa đưa vào API; điều kiện (a)(b)(c) của nhánh audio ở test cuối giữ nguyên.

Kết quả audio v4 (1/12, 02:52; reports/improve/a5_shortcut.csv, reports/audio_v4_layer_selection.csv, audio_v4_dev_results.csv, audio_v4_vs_v3.csv)
- Dữ liệu: tải đủ 8 phần train + dev, đều đúng MD5, đã xóa tar sau khi trích; không tải eval. File ≥ 4 s: train 56.389/56.389 (18.797 thật, 37.592 giả), a5_sel 7.718/8.000 (3.894 thật, 3.824 giả), a5_cmp 7.821/8.000 (3.889 thật, 3.932 giả). Đối chiếu lại với file nhãn: ba phần không chung người nói (400 / 340 / 416 người) và không chung kiểu tấn công. Không phải dừng làm mát, nóng nhất 60°C.
- Kiểm tra lối tắt: AUC cao nhất trong các đặc trưng điều kiện là 0,5613 (rolloff95, logistic) < 0,75: ĐẠT. Cả 3 đặc trưng cùng lúc: logistic 0,480, random forest 0,462. Mô tả: dur và mod20 từ 0,486 đến 0,500.
- Train 126.572 mẫu (38.739 thật, 87.833 giả; mẫu ASVspoof 2019 nhiễu tính riêng). Chọn tầng 4 (như v3). Epoch 13 / 19 / 8 cho seed 42 / 43 / 44. Khi chọn tầng bằng logistic có cảnh báo chưa hội tụ sau 300 vòng (v3 cũng có); giữ nguyên công thức, không chạy lại.

| EER kiểm định (trung bình 3 seed) | v3 | v4 | Thay đổi (điểm) |
|---|---|---|---|
| a5_cmp, A13–A16 (điều kiện 1) | 9,04% | 2,31% | −6,73 |
| ASVspoof 2019 dev | 2,04% | 1,93% | −0,11 |
| ASVspoof 2019 dev nhiễu | 7,58% | 7,87% | +0,29 |
| MAVOS val + LAV-DF dev | 3,73% | 4,02% | +0,28 |
| DeepSpeak val, mã hóa lại, ≥ 4 s (119 giả) | 7,07% | 7,23% | +0,15 |
| a5_sel, A09–A12 (dùng để chọn, không phải điều kiện) | 3,30% | 0,91% | −2,39 |

- Quy tắc: (1) giảm 6,73 ≥ 5 điểm: ĐẠT (từng seed giảm 7,29 / 6,88 / 6,04); (2) tăng nhiều nhất 0,29 ≤ 1 điểm: ĐẠT. v4 thay v3 làm ỨNG VIÊN audio; chưa đưa vào API, không chạy test.
- Chấm lại bằng code riêng (36 cặp mô hình và tập): AUC khớp tới mức làm tròn. EER lệch tối đa 0,82 điểm ở từng mô hình do cách lấy điểm EER; tính theo cách nào cũng đạt cả hai điều kiện (code riêng: a5_cmp 9,05% → 2,30%; tập cũ tăng nhiều nhất 0,29 điểm).
- Mô tả (code riêng, không dùng để chọn): EER a5_cmp theo kiểu tấn công, v3 → v4: A13 17,5% → 3,9%; A14 0,2% → 0,0%; A15 9,4% → 2,7%; A16 1,6% → 0,1%. AUC DeepSpeak val giảm 98,4% → 97,3%. Ở ngưỡng riêng của từng mô hình, báo nhầm tăng trên dev nhiễu 7,8% → 10,2% và MAVOS + LAV-DF 0,4% → 1,3%; tỉ lệ bắt a5_cmp 87,2% → 92,5%. EER không cho thấy thay đổi này.
- Hạn chế phải báo kèm: (1) a5_cmp có người nói và kiểu tấn công mới nhưng cùng bộ ASVspoof 5 với train của v4; v3 chưa học bộ này, nên mức giảm gồm cả phần làm quen với bộ dữ liệu và chưa chứng minh v4 tốt hơn trên nguồn khác; (2) bốn tập cũ không cải thiện rõ, 3/4 tập có EER tăng nhẹ; (3) ngưỡng của v4 được tính trên kiểm định có a5_sel, chưa phải ngưỡng để dùng; (4) a5_cmp đã dùng để chọn giữa v3 và v4 nên không còn là tập độc lập; (5) đạt kiểm tra lối tắt chỉ loại trừ các đặc trưng đã đo; (6) chỉ áp dụng cho file ≥ 4 s lời nói.

## 2026-12-01: M1 v2, thêm DF40 (viết trước khi tải hay xem bất kỳ ảnh, JSON nào của DF40; mới xem tên, dung lượng file trên Drive và README; người dùng duyệt kế hoạch docs/plan_m1v2_df40.md: "ok kế hoạch"; chỉ train/kiểm định, không chạm test)
Lý do: M1 chỉ học các kiểu giả của DeepSpeak; AUC kiểm định ghép 3 seed là 0,951 trên DeepSpeak nhưng 0,524 (FF++), 0,552 (MAVOS), 0,571 (LAV-DF). Đã thấy các số này và kết quả kết hợp 1/12 trước khi viết mục này. Giả thuyết: thêm kiểu giả giúp M1 bớt học riêng DeepSpeak; chưa có bằng chứng. V-B, M2, M3, audio v4 giữ nguyên.
Phạm vi đã duyệt: commit quy tắc và viết code. Tải thử, tải phần còn lại (kèm xóa zip) và mỗi đêm train phải được người dùng đồng ý riêng. Hạn cuối 13/12: chưa đủ 3 seed và kết quả kiểm định thì dừng, giữ V-B + M1 + M2.
Nếu bước thử (mục 4.1) cho thấy cần sửa quy tắc đọc dữ liệu (mục 3), ghi bổ sung và commit trước khi train. Mục 5–6 không sửa sau khi có kết quả mô hình.
Số mục giữ như trong bản kế hoạch.

### 2. Dữ liệu
| Phần | Số file | Dung lượng |
|---|---|---|
| Đổi mặt (FS): blendface, e4s, facedancer, faceswap, fsgan, inswap, mobileswap, simswap, uniface | 9 | 17,41 GB |
| Điều khiển khuôn mặt, sửa miệng (FR): danet, facevid2vid, fomm, hyperreenact, lia, mcnet, MRAA, one_shot_free, pirender, sadtalker, tpsm, wav2lip | 12 | 19,58 GB |
| Ảnh thật FF++ đi kèm DF40 | 1 | 2,76 GB |
| **Tổng phải tải** (thêm JSON, chưa biết dung lượng) | **22** | **39,75 GB** |

- Không dùng: 10 file tạo cả khuôn mặt (32,53 GB), DF40 test, ảnh Celeb-DF.
- Cách chia nhóm khớp số lượng trong README (README ghi 10 FS và 13 FR; thư mục train không có DeepFaceLab và HeyGen). Coi `danet` là DaGAN là suy đoán; kiểm lại bằng JSON.
- README ghi train chỉ gồm miền FF++ và khoảng 50 GB; Drive hiện có 31 file, tổng 69,52 GB. Chưa rõ vì sao khác nhau.
- Giấy phép theo README: CC BY-NC 4.0, có trích dẫn. Không phân phối lại, không công bố khuôn mặt, không đưa lên cloud, không ghi link vào repo hay báo cáo.
- Mỗi lần chỉ tải và xử lý một zip: kiểm tra zip, lấy ảnh được chọn, kiểm tra kết quả rồi xóa zip. Mọi thứ để trên D:. Dừng nếu D: còn dưới 15 GB hoặc C: còn dưới 15 GB.

### 3. Chia dữ liệu và tránh rò rỉ
1. Chỉ giữ ảnh giả mà **mọi ID FF++ trong tên hoặc JSON** đều thuộc FF++ train (configs/splits/train.json, 720 ID, không trùng val và test). Không xác định được ID thì bỏ; kiểu giả nào bị bỏ hơn 10% số video thì dừng, hỏi người dùng.
2. Chia 360 cặp FF++ train theo SHA-256 của `df40:<id nhỏ>_<id lớn>`, theo thứ tự tăng dần: 54 cặp đầu là `cmp`, 54 cặp tiếp là `sel`, 252 cặp còn lại là `train`. Video giả phải có mọi ID trong cùng một phần; lẫn phần thì bỏ.
3. Bốn kiểu giả **không bao giờ dùng để train hay chọn epoch**: `blendface`, `fsgan` (FS), `pirender`, `lia` (FR). Chọn bằng SHA-256 của `df40:<tên kiểu>`, hai giá trị nhỏ nhất mỗi nhóm, khi mới biết tên file.
4. Ba phần DF40:
   - `df40_train`: 17 kiểu còn lại, tối đa 120 video mỗi kiểu, và ảnh thật của 504 ID train.
   - `df40_sel`: 17 kiểu còn lại, tối đa 20 video mỗi kiểu, và ảnh thật của 108 ID. Chỉ để chọn epoch.
   - `df40_cmp`: 4 kiểu giữ riêng, tối đa 100 video mỗi kiểu, và ảnh thật của 108 ID khác. Chỉ để so M1 v2 với M1.
   - Trong mỗi phần, chọn video theo SHA-256 của đường dẫn; mỗi video lấy 16 ảnh cách đều, hoặc lấy hết nếu ít hơn. Nếu một kiểu có dưới 60 video train, hoặc một kiểu giữ riêng có dưới 50 video cmp: dừng, hỏi người dùng.
5. M1 v2 cũng bỏ ảnh thật FF++ cũ của 216 ID `sel` và `cmp`. M1 cũ đã học ảnh thật FF++ của các ID này; việc so sánh có thể có lợi cho M1 cũ, phải ghi rõ trong báo cáo.
6. Giới hạn: FF++ có thể có cùng một người ở nhiều ID; chia theo ID không bảo đảm tách hoàn toàn theo người. DF40 có thể dùng công cụ trùng với các tập test cũ (ví dụ inswapper và simswap ở Test-A); liệt kê trước test cuối và không gọi đó là công cụ chưa thấy.

### 4. Xử lý ảnh và kiểm tra lối tắt (trước khi train)
1. **Bước thử:** JSON, ảnh thật FF++ và `uniface.zip` (1,02 GB, zip nhỏ nhất trong các kiểu được chọn). Xem cấu trúc, định dạng, kích thước gốc, cách cắt mặt và cách ghi ID; không chạy mô hình.
2. Ảnh thật và giả của DF40 qua **cùng một hàm**: đổi về 224×224 (INTER_AREA), lưu JPEG 95. Không ghép ảnh giả DF40 với ảnh thật cắt theo cách khác mà thiếu ảnh thật DF40 đi kèm.
3. Nếu ảnh thật và ảnh giả dễ phân biệt chỉ bằng định dạng, kích thước gốc hoặc cách cắt: không train, báo người dùng. Với kích thước gốc, "dễ phân biệt" là AUC ≥ 0,75 (logistic hoặc random forest, fit trên df40_train, đo trên df40_sel + df40_cmp). Với định dạng: khác nhau giữa thật và giả là dừng. Với cách cắt: so kích thước vùng mặt do MediaPipe tìm được so với cạnh ảnh, cùng ngưỡng 0,75; báo cả tỉ lệ không tìm thấy mặt.
4. Kiểm tra thêm, cùng cách fit và đo: độ nét Laplacian và dung lượng JPEG sau xử lý, riêng và gộp, trung bình theo video. Bất kỳ AUC nào ≥ 0,75 thì **không train, báo người dùng**. Báo thêm theo từng kiểu giả (chỉ mô tả).
5. Giới hạn: ảnh giả mờ hơn có thể là dấu vết giả thật sự, nên bước này có thể loại cả dữ liệu dùng được; đạt cũng không loại hết mọi lối tắt.

### 5. Cách train
- Giữ công thức M1: EfficientNet-B0 ImageNet, 10 epoch, batch 64, AdamW lr 2e-4, weight decay 1e-4, cosine, cùng tăng cường, seed 42/43/44, `pos_weight` tính lại trên tập train mới.
- Train = dữ liệu M1 (trừ 216 ID ở mục 3.5) + `df40_train`. Để mô hình không học "ảnh kiểu DF40 là ảnh giả", danh sách ảnh thật DF40 được **lặp** tới khi bằng số ảnh giả DF40: lặp số nguyên lần, rồi lấy thêm phần còn thiếu theo thứ tự SHA-256 của đường dẫn. Không lặp ảnh giả.
- Chọn epoch: trung bình của AUC cấp video trên DeepSpeak val và `df40_sel`. Bằng nhau thì lấy epoch sớm hơn. FF++ val, MAVOS, LAV-DF và `df40_cmp` không dùng để chọn epoch.
- Chạy qua guard nhiệt, lưu cuối mỗi epoch, có thể tiếp tục bằng `--resume`.

### 6. Điều kiện chọn (đặt trước, chỉ dùng kiểm định)
So M1 v2 với M1, **cùng ghép 3 seed, cùng video và cùng cách chấm**. M1 v2 chỉ thay M1 khi đạt **cả bốn** điều kiện:

| # | Điều kiện | M1 hiện tại |
|---|---|---|
| 1 | AUC `df40_cmp` tăng ≥ 0,05 (kiểu giả và ID FF++ không dùng để train M1 v2) | chưa đo |
| 2 | Trung bình AUC của MAVOS val và LAV-DF dev tăng ≥ 0,02, và không tập nào giảm quá 0,01 | 0,552 và 0,571 |
| 3 | AUC DeepSpeak val giảm không quá 0,01 | 0,951 |
| 4 | Chạy lại quy tắc B và C của mục 30/11 với M1 v2 thay M1: cấu hình được chọn phải có M1 v2, giữ đúng mọi ràng buộc cũ (báo nhầm gộp ≤ 5%, bắt V-B val giảm ≤ 3 điểm so với API), và bắt DeepSpeak val ≥ 60,1% | V-B + M1 + M2: 61,1% |

- Điều kiện 1 chỉ cho biết M1 v2 tốt hơn trong DF40. Điều kiện 2 mới kiểm tra nguồn ngoài DF40. AUC tăng 0,02 có thể do ngẫu nhiên nên báo kèm khoảng tin cậy 95% bằng bootstrap theo video (1.000 lần, seed 0); khoảng này không phải điều kiện.
- Báo kèm AUC FF++ val, AUC theo từng kiểu của `df40_cmp`, kết quả từng seed, báo nhầm từng miền.
- Không đạt đủ bốn điều kiện: **giữ V-B + M1 + M2**, ghi M1 v2 là kết quả âm tính. Không đổi số video, kiểu giả, ngưỡng hay train lại để cố đạt.
- Đạt cũng chỉ là ứng viên. Các tập MAVOS, LAV-DF, DeepSpeak val đã được xem nhiều lần nên số kiểm định lạc quan. API không đổi; test chỉ chạy một lần ở cuối theo protocol riêng được người dùng duyệt.

Bổ sung cách cài đặt M1 v2 (4/12, khi commit code; trước khi tải hay xem dữ liệu DF40; không đổi quy tắc ở trên)
- Mức 10% ở mục 3.1 tính cả video không rõ ID lẫn video có ID ngoài FF++ train. Video có ID thuộc hai phần khác nhau (mục 3.2) bị bỏ nhưng không tính vào mức này.
- Đọc ID mặc định: tên thư mục chứa ảnh có dạng `071` hoặc `071_054`. Bỏ qua ảnh trong thư mục `cdf`, `landmarks`, `mask`, `masks`. Cùng tên video ở hai thư mục khác nhau thì dừng. Cách đọc này phải được xác nhận ở bước thử (mục 4.1); nếu phải sửa thì ghi bổ sung và commit trước khi xử lý các zip còn lại.
- Ảnh thật DF40: mỗi ID FF++ train đúng một video; thiếu ID nào trong 720 ID thì dừng, hỏi người dùng.
- Kiểm tra lối tắt (mục 4.3–4.4): nhóm đặc trưng nào không đủ cả ảnh thật lẫn ảnh giả để fit và đo (ví dụ không tìm thấy mặt) thì coi là không đạt. Khung mặt tính trên ảnh gốc trong zip, độ nét và dung lượng tính trên ảnh 224 JPEG 95 đã lưu.
- Chọn kết hợp (mục 6, điều kiện 4) dùng lại đúng mã của src/select_combo.py (tách thành hàm run, chạy lại khớp kết quả đã commit 1/12). Thêm một kiểm tra: điểm của mô hình nào không đổi trên 1.154 video thật DeepSpeak val thì dừng, vì không chuẩn hóa được.
- Code: src/df40.py, src/train_m1v2.py, src/compare_m1v2.py. Đã chạy thử trên CPU với dữ liệu giả lập (ảnh thật FF++ train gán nhãn ngẫu nhiên; mạng tí hon thay EfficientNet), không phải dữ liệu DF40 và không phải train M1 v2.

## 2026-12-04: CLIP cho nhánh hình (viết trước khi tải mô hình CLIP hay tính đặc trưng nào; người dùng: "làm M1 và M2 ... tự duyệt", chọn "M2" = đặc trưng CLIP; Claude tự duyệt theo ủy quyền của người dùng; chỉ train/kiểm định, không chạm test, không đổi API)
- Lý do: M1 (EfficientNet học lại toàn bộ) gần như ngẫu nhiên ngoài DeepSpeak (AUC kiểm định MAVOS 0,552, LAV-DF 0,571). Giả thuyết (theo hướng UnivFD, Ojha và cs., CVPR 2023): đặc trưng của mô hình CLIP đã huấn luyện sẵn, giữ nguyên không học lại, cộng một bộ phân loại tuyến tính, ít học riêng một bộ dữ liệu hơn. Chưa có bằng chứng trên dữ liệu của dự án. Đêm 4/12 làm CLIP vì DF40 bị Drive chặn ("Quota exceeded").
- Đã thấy trước khi viết: AUC kiểm định của V-B, M1, M2, M3 theo miền và kết quả kết hợp 1/12. Chưa chạy CLIP trên dữ liệu nào.
- Mô hình: openai/clip-vit-large-patch14 (Hugging Face, giấy phép MIT), chỉ phần ảnh, không học lại, fp16. Đặc trưng: vector ảnh sau chiếu (768 chiều), chuẩn hóa L2 từng ảnh, rồi trung bình 16 ảnh mặt của video (cùng ảnh mặt 224 mà M1 dùng; bộ tiền xử lý ảnh chuẩn của CLIP). Tải về /mnt/d.
- Dữ liệu train (như M1 nhưng thêm ảnh giả FF++, để có nhiều kiểu giả hơn): DeepSpeak train (11.172 video, mọi loại) + FF++ c23 train (720 thật + 4 × 720 giả). Không dùng dữ liệu kiểm định hay test để train.
- Bộ phân loại: hồi quy logistic (chuẩn hóa từng chiều trên train, class_weight balanced, max_iter 2000) trên vector trung bình của video. Chọn C trong {0,01; 0,1; 1; 10} theo trung bình AUC trên DeepSpeak val và FF++ val (ảnh FF++ val của preprocess_ffpp); bằng nhau thì C nhỏ hơn. Điểm CLIP = decision_function. Không thử thêm mô hình, tầng hay bộ phân loại khác.
- Chấm trên đúng các video và khung cắt của reports/improve/combo_val_scores.csv (DeepSpeak val, FF++ val, V-B val, MAVOS val, LAV-DF dev). Video không thấy mặt: không có điểm, như M1.
- Điều kiện (đặt trước, chỉ kiểm định). CLIP chỉ được thêm vào cấu hình ứng viên khi đạt CẢ HAI:
  (1) Ngoài DeepSpeak: trung bình AUC của MAVOS val và LAV-DF dev cao hơn của M1 (0,5613) ít nhất 0,05, và không tập nào thấp hơn M1 quá 0,01. Báo kèm khoảng tin cậy 95% bằng bootstrap theo video (1.000 lần, seed 0), không phải điều kiện.
  (2) Chạy lại quy tắc B và C mục 30/11 (src/select_combo.py, hàm run) với thành phần {M1, M2, M3rc, CLIP}: cấu hình được chọn phải có CLIP và bắt DeepSpeak val ≥ 60,1%, giữ đúng mọi ràng buộc cũ.
  Không đạt: giữ V-B + M1 + M2; ghi CLIP là kết quả âm tính (nếu đạt (1) mà không đạt (2), ghi riêng là CLIP tổng quát hóa tốt hơn M1 trên kiểm định nhưng không giúp cấu hình kết hợp). Không thử cấu hình CLIP khác sau khi thấy kết quả.
- Báo kèm: AUC từng miền của CLIP, M1, M2, V-B; AUC theo loại giả DeepSpeak; C được chọn.
- Giới hạn: MAVOS val, LAV-DF dev, DeepSpeak val đã được xem nhiều lần; số kiểm định lạc quan. Đạt cũng chỉ là ứng viên; API không đổi; test chỉ chạy một lần ở cuối theo protocol riêng.
- Nếu sau này có cả M1 v2 và CLIP: chọn lại kết hợp theo một mục viết trước khi chạy.
- Chạy: qua guard nhiệt; dừng đúng 8:00 sáng 5/12 (scripts/stop_night.sh, không tắt máy); chưa xong thì lần sau chạy tiếp, cần người dùng đồng ý.


### Kết quả CLIP (5/12 00:28; chạy đúng một lần theo mục 2026-12-04, không chỉnh gì sau khi thấy kết quả)
- Trích đặc trưng 19.922 video (DeepSpeak train + val 13.133, FF++ train + val 4.265, 4 tập kiểm định khác 2.524), không video nào thiếu ảnh; 23:28 → 00:25, guard tạm dừng làm mát 47 lần, nhiệt cao nhất 85°C (chưa đến mức dừng hẳn). Mô hình tải từ Hugging Face về /mnt/d/hf_cache (1,6 GB).
- Train 14.743 video (DeepSpeak 11.172 + FF++ 3.571). C được chọn 0,01 (trung bình AUC DS val và FF++ val: 0,9202; C = 0,1 / 1 / 10: 0,9179 / 0,9133 / 0,9142). C = 0,01 là đầu lưới; theo protocol không thử thêm.
- AUC kiểm định (CLIP / M1): DS val 0,9806 / 0,9512; FF++ val 0,8586 / 0,5241 (CLIP được train cả ảnh giả FF++, M1 chỉ ảnh thật FF++, nên đây không phải so sánh ngoài miền); MAVOS val 0,5563 / 0,5520; LAV-DF dev 0,4853 / 0,5705. DS val theo loại: face-swap 0,919 / 0,951; lip-sync 0,987 / 0,982; avatar 0,982 / 0,931.
- Điều kiện (1) KHÔNG ĐẠT: trung bình MAVOS + LAV-DF 0,5208 so với M1 0,5612 (−0,0404, khoảng 95% [−0,0774; −0,0004]); LAV-DF giảm 0,085 (> 0,01).
- Điều kiện (2) KHÔNG ĐẠT: với {M1, M2, M3rc, CLIP}, quy tắc B/C vẫn chọn V-B + M1 + M2 (bắt DS val 61,09%, như cũ). Chỉ để mô tả: V-B + CLIP + M1 + M2 bắt DS val 65,68%, báo nhầm gộp 4,97%, nhưng mức tăng nhỏ nhất khi bỏ một thành phần là 0,0458 < 0,05 nên không hợp lệ theo quy tắc C; không đổi quy tắc.
- Kết luận: CLIP là kết quả âm tính; giữ ứng viên V-B + M1 + M2. API không đổi, không chạy test. Kết quả: reports/improve/clip_probe_c.csv, clip_val_scores.csv, clip_compare.csv, clip_combo_selection.csv, clip_decision.json. Bộ phân loại: checkpoints_clip/clip_lr.pkl (không commit).

### Bổ sung M1 v2, 5/12 (người dùng duyệt "ok chấp nhận thiếu 281, tải tiếp đi"; trước khi tải hay xem ảnh giả DF40 nào)
- real.zip DF40 (2,97 GB, 32.952 mục, CRC đúng) có 999 thư mục video FF++ gốc (PNG 256×256, khoảng 32 ảnh/video), thiếu video 281. 281 thuộc phần sel. Ảnh thật DF40 còn: train 504/504, sel 107/108, cmp 108/108. Lý do thiếu chưa rõ; dữ liệu FF++ của dự án chỉ thấy mặt ở 3/16 khung của video 281 (đoán: DF40 bỏ vì không cắt được mặt).
- Quy tắc sửa: chỉ chấp nhận thiếu đúng ID 281 (src/df40.py MISSING_OK); thiếu ID khác vẫn dừng. Ảnh giả có ID 281 vẫn theo quy tắc chia như cũ. Không đổi điều kiện nào khác.
- scripts/df40_night.sh: ảnh thật gặp điều kiện dừng thì dừng hết như cũ; một kiểu giả gặp điều kiện dừng thì giữ zip, ghi lại, tải tiếp kiểu sau (để máy không đứng chờ); dừng nếu D: còn dưới 20 GB trước khi tải.
- Bổ sung 2 (5/12, người dùng duyệt "ok sửa quy tắc 10%"; quyết định chỉ dựa trên danh sách thư mục, chưa xem ảnh giả nào): uniface.zip có 372 video: 318 cặp FF++ train, 54 cặp FF++ val, 0 cặp test, 0 không rõ ID. Mức 10% vốn để bắt lỗi đọc ID nên sửa: chỉ tính video không rõ ID hoặc có ID FF++ test (hoặc ngoài 3 tập); video có ID FF++ val (không có ID test) vẫn bị bỏ (để không lẫn với FF++ val dùng kiểm định), ghi số lượng, không dừng. Các kiểu MRAA, blendface, danet, e4s xử lý trước khi sửa không có video ngoài train nên không đổi.
- Bổ sung 3 (5/12 tối, người dùng duyệt "ok dùng inswap, bỏ video val/test"; chỉ dựa trên danh sách thư mục): inswap.zip có 883 video: 664 cặp FF++ train (train 463, sel 101, cmp 100), 101 cặp FF++ val, 118 cặp FF++ test, 0 không rõ ID. Sửa: video có ID FF++ test cũng bị bỏ, ghi số lượng, không tính vào mức 10%; mức 10% chỉ còn tính video không rõ ID hoặc có ID ngoài cả 3 tập FF++. Không video val/test nào được dùng. Inswap vẫn lấy tối đa 120 train + 20 sel như mọi kiểu.
- Bổ sung 4 (6/12 ~01:10, người dùng duyệt "ok duyệt cách đọc ID mới, áp dụng cho tpsm và wav2lip"; chỉ dựa trên danh sách thư mục): sadtalker.zip có 715 thư mục dạng `<ID FF++>_<mã YouTube 11 ký tự>_<số>` (ví dụ 645_…_50008). Cách đọc thêm (src/df40.py YT_RE): tên khớp dạng này thì chỉ lấy 3 số đầu làm ID FF++; tên khác giữ cách đọc cũ. Sadtalker theo cách này: train 497, sel 107, cmp 103, không rõ ID 8 (1,1%, dạng `000##…`/`temp_000##…`, bị bỏ và tính vào mức 10%); không có ID FF++ val/test. Áp dụng cho tpsm và wav2lip nếu tên có cùng dạng.
- Dữ liệu và kiểm tra lối tắt (6/12 ~03:20): đủ 22 phần (ảnh thật 719 ID, 21 kiểu giả; train 504 thật / 2.040 giả video, sel 107 / 340, cmp 108 / 400). Mọi kiểu đều PNG. Simswap có 135 cặp FF++ val và 140 cặp test, bị bỏ theo bổ sung 2–3. Kiểm tra lối tắt ĐẠT: AUC cao nhất 0,642 (dung lượng JPEG + độ nét, logistic) < 0,75; định dạng giống nhau. Chưa train; train cần người dùng đồng ý giờ chạy.

### Kết quả M1 v2 (6/12 12:50; chạy đúng một lần theo mục 2026-12-01 và các bổ sung, không chỉnh gì sau khi thấy kết quả)
- Train 3 seed 03:25 → 12:44 (khoảng 1.050 giây mỗi epoch, gần gấp đôi M1), 251.835 lượt ảnh mỗi epoch; không lần nào dừng làm mát, nhiệt cao nhất 81°C. Epoch chọn: s42 ep1, s43 ep3, s44 ep4.
- AUC ghép 3 seed (M1 → M1 v2, khoảng 95% của mức thay đổi): DS val 0,9512 → 0,9506 (−0,0006 [−0,0047; 0,0036]); MAVOS val 0,5520 → 0,5907 (+0,0388 [0,0127; 0,0672]); LAV-DF dev 0,5705 → 0,5619 (−0,0085 [−0,0357; 0,0171]); FF++ val 0,5241 → 0,6635 (chỉ theo dõi); df40_cmp 0,5654 → 0,9627 (+0,3973 [0,3362; 0,4546]); từng kiểu giữ riêng: blendface 0,956, fsgan 0,929, pirender 0,975, lia 0,991.
- Điều kiện: (1) df40_cmp ĐẠT (+0,397 ≥ 0,05); (2) KHÔNG ĐẠT: trung bình MAVOS + LAV-DF +0,0151 < 0,02 (khoảng 95% [−0,0043; 0,0337]); không tập nào giảm quá 0,01; (3) ĐẠT (−0,0006); (4) KHÔNG ĐẠT: với M1 v2 thay M1, quy tắc B/C chọn V-B + M1 v2 (bắt DS val 51,2% < 60,1%); V-B + M1 v2 + M2 bắt 55,3% nhưng mức tăng nhỏ nhất 0,041 < 0,05 nên không hợp lệ.
- Kết luận: M1 v2 là kết quả âm tính; giữ ứng viên V-B + M1 + M2. M1 v2 tổng quát hóa rất tốt sang kiểu giả mới trong cùng miền FF++/DF40 nhưng gần như không giúp ngoài miền (MAVOS tăng ít, LAV-DF không tăng). API không đổi, không chạy test. Kết quả: reports/improve/m1v2_compare.csv, m1v2_combo_selection.csv, m1v2_decision.json, m1v2_val_scores.csv, m1v2_df40_cmp_scores.csv; lịch sử reports/train_m1v2_history_s{42,43,44}.csv.

## 2026-12-06: Kiểm tra lề cắt và độ phân giải trên MAVOS val (viết trước khi chạy; người dùng: "làm kiểm tra lề cắt trên MAVOS val trước đi"; không train, không chạm test, không đổi API)
- Câu hỏi: cách cắt mặt hiện tại (lề 0,3, thu về 224) có phải lý do V-B và M1 yếu trên MAVOS không.
- Tập: MAVOS validation 800 video (configs/mavos_validation_subset.csv), dùng lại hộp mặt theo đúng đường ống preprocess_ds (20 s đầu, 25 fps, BlazeFace mỗi 2 frame, nội suy, trung vị 5). 43 video cắt mặt lỗi ở /mnt/d/val_tracks/mavos_val_meta.csv bị bỏ như cũ.
- Mô tả trước khi chạy (đã đo 6/12): echomimic và memo đều 512×512; video thật 303/382 là 1920×1080. Báo thêm kích thước cạnh hộp mặt (px, lề 0,3, trung vị theo video) theo nhóm.
- Biến thể (chỉ lúc chấm, mô hình giữ nguyên): lề 0,1 / 0,3 (gốc) / 0,6 / 1,0 ở 224; lề 0,3 đưa thẳng vào mạng ở 320 và 448 (không thu về 224). Mọi ảnh qua JPEG 95 như khung đã lưu. 16 frame đều như cũ.
- Mô hình: V-B và M1, mỗi mô hình ghép 3 seed (trung bình xác suất 16 frame mỗi seed rồi trung bình 3 seed), như combo_val_scores. M2 (cần track) không chấm.
- Kiểm tra đúng code: biến thể gốc phải cho AUC lệch ≤ 0,005 so với combo_val_scores (V-B 0,4398; M1 0,5520).
- Chỉ số: AUC theo nhãn hình; chênh so với gốc, bootstrap ghép cặp 1.000 lần (seed 0), khoảng 95%. Báo thêm AUC theo phương pháp (giả của phương pháp đó so với toàn bộ video thật).
- Quy tắc kết luận: nếu có biến thể làm AUC của V-B hoặc M1 tăng ≥ 0,02 và khoảng 95% của mức tăng > 0, coi cách cắt là hướng đáng thử bằng train (cần protocol riêng). Nếu không: với mô hình hiện có, không thấy dấu hiệu cách cắt là nguyên nhân chính.
- Giới hạn ghi trước: mô hình được train ở lề 0,3 và 224, nên biến thể khác lúc chấm bị lệch so với lúc train; kết quả âm tính không chứng minh rằng train ở lề hoặc độ phân giải khác cũng vô ích. MAVOS val đã dùng để chọn cấu hình kết hợp (30/11).
- Code src/crop_check.py, kết quả reports/improve/crop_check_scores.csv, crop_check.csv, crop_check_facesize.csv. Chạy qua scripts/guard.sh; dừng nếu chưa xong lúc 23:00 6/12.

### Kết quả kiểm tra lề cắt MAVOS val (6/12 17:19; chạy đúng một lần theo mục trên)
- 757/757 video chấm được, 0 lần tạm dừng làm mát, nhiệt cao nhất 76°C. Kiểm tra code: biến thể gốc khớp combo_val_scores (V-B 0,4398, M1 0,5520; lệch điểm tối đa 0,0002).
- AUC (thay đổi so với gốc, khoảng 95%): V-B lề 0,1 0,409 (−0,031 [−0,047; −0,015]); lề 0,6 0,441 (+0,002); lề 1,0 0,388 (−0,052); 320 px 0,452 (+0,012 [−0,008; 0,032]); **448 px 0,527 (+0,087 [0,049; 0,128])**. M1 lề 0,1 0,503 (−0,049); **lề 0,6 0,582 (+0,030 [0,013; 0,046])**; lề 1,0 0,567 (+0,015 [−0,010; 0,041]); 320 px 0,473 (−0,079); 448 px 0,412 (−0,140).
- Cạnh hộp mặt (lề 0,3, trung vị px): thật 363, echomimic 378, inswapper 374, liveportrait 245, memo 398.
- Theo quy tắc: hai biến thể đạt (V-B 448 px, M1 lề 0,6). Đọc kèm: V-B 448 chỉ từ dưới mức ngẫu nhiên lên 0,53; độ phân giải làm V-B tăng nhưng M1 giảm mạnh (ngược chiều); 2/10 phép so có thể một phần do ngẫu nhiên. Kết luận: cách cắt có ảnh hưởng nhưng không phải nguyên nhân chính (AUC cao nhất 0,58). Video gốc DeepSpeak train đã xóa nên chưa train lại theo lề 0,6; không làm gì thêm theo hướng này nếu người dùng không yêu cầu.

## 2026-12-06: M1 v3 = M1 v2 + Celeb-DF++ train (viết trước khi giải nén hay cắt mặt video nào; người dùng: "Celeb-DF++ để train", "đã tải xong rồi giờ bắt đầu train đi"; không chạm test, không đổi API)
- Dữ liệu: Celeb-DF++ (CC BY-NC 4.0, "Terms to Use Celeb-DF++", trích dẫn arXiv 2507.18015), 1 zip 57.988.218.843 byte trên D:. Mục lục đã đọc (chưa giải nén): 890 video thật (590 Celeb-real, 300 YouTube-real), 22 kiểu giả + thư mục Celeb-DF-v2 (FaceSwap 9, FaceReenact 7, TalkingFace 7), danh sách test chính thức 5.418 video. Không công bố video, frame, ảnh mặt; dữ liệu chỉ ở /mnt/d.
- Thay đổi so với kế hoạch 28/11: Celeb-DF++ không còn là bộ test cuối chưa từng xem. Danh sách test chính thức phủ cả 59 ID (Celeb-DF v2 test phủ 56 trong số đó), tức bộ dữ liệu chia theo video, không theo người; train trên phần còn lại theo cách chia chính thức nghĩa là Celeb-DF v2 test và Celeb-DF++ test từ nay chỉ là test TRONG MIỀN (trùng người). Bộ test cuối chính vẫn là DeepSpeak test.
- Kiểu giả trùng MAVOS: EchoMimic, LivePortrait, InSwapper có trong Celeb-DF++ (memo thì không). MAVOS val từ nay là khác nguồn video nhưng ĐÃ THẤY kiểu giả với 3/4 kiểu; báo riêng AUC memo (kiểu chưa thấy).
- Chọn video (src/cdfpp.py plan, trước khi giải nén; ghi configs/cdfpp_plan.csv):
  1. Bỏ mọi video trong List_of_testing_videos.txt của Celeb-DF++ và của Celeb-DF v2 (data/celeb-df-v2).
  2. ID đọc từ tên: `idX_idY_NNNN` (đích idX, video idX_NNNN; mặt idY), `idX_NNNN[_...]` (đích idX, video idX_NNNN). Bỏ video giả có video đích idX_NNNN là video thật nằm trong một danh sách test. YouTube-real không có ID.
  3. Chia ID theo SHA-256 của `cdfpp:<ID>` tăng dần: 9 ID đầu là `sel`, còn lại `train`. Video phải có mọi ID trong cùng phần, lẫn thì bỏ. YouTube-real: SHA-256 của `cdfpp:yt:<tên>`, 15% đầu là `sel`.
  4. Mỗi kiểu giả (23 thư mục, tính cả Celeb-DF-v2): tối đa 150 video `train` và 20 video `sel`, lấy theo SHA-256 của đường dẫn trong zip. Video thật: lấy hết phần còn lại.
- Cắt mặt: đúng đường ống preprocess_ds (20 s đầu, 25 fps, lề 0,3, 224, khung làm mượt, 16 frame đều + track.mp4, JPEG 95). Đọc từng video từ zip ra file tạm rồi xóa; không giải nén cả zip. Dừng nếu D: < 2 GB hoặc C: < 8 GB. Video lỗi ghi lý do, không chọn bù.
- Kiểm tra lối tắt (trước khi train, src/cdfpp.py shortcut): như DF40 nhưng đặc trưng tính trên ảnh đã cắt (độ nét, dung lượng JPEG, tỉ lệ khung mặt, độ sáng), train trên `train`, đo AUC trên `sel`, logistic và random forest; điều kiện: AUC cao nhất < 0,75. Kích thước video gốc chỉ báo kèm (mô hình chỉ thấy ảnh 224). Không đạt: không train, báo người dùng.
- Train M1 v3 (src/train_m1v3.py): đúng công thức M1 v2 (src/train_m1v2.py: EfficientNet-B0, AdamW 2e-4, cosine, 10 epoch, batch 64, RandomDegrade 0,7 + RandomSocialDegrade 0,5, pos_weight) với dữ liệu M1 v2 + Celeb-DF++ `train` (ảnh thật Celeb-DF++ lặp cho bằng ảnh giả Celeb-DF++, như df40.balance). Chọn epoch: trung bình AUC cấp video của DeepSpeak val, df40_sel và cdfpp_sel (bằng nhau: epoch sớm hơn). Seed 42/43/44. Không đọc MAVOS, LAV-DF, df40_cmp khi train.
- So với M1 (ứng viên hiện tại), src/compare_m1v3.py, cùng cách chấm combo_val_scores:
  | # | Điều kiện |
  |---|---|
  | 1 | Trung bình AUC MAVOS val + LAV-DF dev tăng ≥ 0,02 và không tập nào giảm quá 0,01 |
  | 2 | AUC DeepSpeak val giảm ≤ 0,01 |
  | 3 | Quy tắc B, C mục 30/11 với M1 v3 thay M1 chọn cấu hình có M1 v3 và bắt DeepSpeak val ≥ 60,1% |
  Báo kèm (không là điều kiện): cdfpp_sel, df40_cmp, FF++ val, MAVOS theo kiểu (memo riêng).
  Đạt cả 3: M1 v3 thay M1 làm ứng viên (chưa đưa vào API). Không đạt: giữ V-B + M1 + M2, ghi M1 v3 là kết quả âm tính. Không chỉnh gì sau khi thấy kết quả.
- Zip chỉ xóa khi người dùng đồng ý. Chạy qua scripts/guard.sh; chạy tới khi xong trừ khi người dùng đặt giờ dừng.
- Bổ sung 1 (6/12 ~21:00, trước khi kiểm tra lối tắt hay train; người dùng chọn "Làm video thật giống giả"): chạy thử 24 video (mỗi kiểu 1) cho thấy video thật và 8 kiểu FaceSwap + LivePortrait giữ khung gốc 942×500 (mặt ≈ 30% cạnh ngắn), còn 13 kiểu (DaGAN, FSRT, HyperReenact, LIA, MCNET, TPSMM, AniTalker, EDTalk, IP_LAP, SadTalker: 256×256; EchoMimic, FLOAT, Real3DPortrait: 512×512) xuất video đã cắt quanh mặt (mặt ≈ 48–61%), H.264 bitrate thấp (256: 45–180 kbps; 512: 125–990 kbps), video thật MPEG-4 ≈ 1,2 Mbps. Đây là lối tắt "ảnh cắt sát/mờ = giả", và MAVOS val có cùng kiểu lệch (echomimic, memo 512×512, thật 1080p), nên MAVOS có thể tăng giả tạo. Xử lý: mỗi video thật được chọn có thêm 1 bản "thật cắt sát mặt" (kiểu `Celeb-real-crop`, `YouTube-real-crop`, cùng phần train/sel với video gốc): khung vuông cố định quanh mặt (trung vị cả video), mặt chiếm r cạnh khung, r đều trong [0,48; 0,61], thu về 512 (xác suất 3/13) hoặc 256, nén H.264 25 fps với bitrate chọn đều trong {60, 90, 180} kbps (256) hoặc {125, 330, 990} kbps (512); mọi tham số lấy theo SHA-256 của tên video. Sau đó cắt mặt như mọi video khác. Ảnh thật (gốc + bản cắt sát) được lặp cho bằng ảnh giả Celeb-DF++. Kiểm tra lối tắt tính trên tất cả, kể cả bản cắt sát; điều kiện giữ nguyên (< 0,75). Báo thêm (không là điều kiện) AUC lối tắt khi so riêng nhóm giả cắt sẵn với nhóm thật cắt sát.

### Kết quả M1 v3 (xong 2026-12-08 04:08)
- Train 3 seed (42/43/44), 10 epoch/seed; epoch tốt nhất theo TB (DS val, df40_sel, cdfpp_sel): s42 ep2 0,9510; s43 ep1 0,9532. Kiểm tra lối tắt Celeb-DF++ đạt (AUC max 0,6974 < 0,75), nhưng theo kiểu (chỉ xem) còn cao ở reenact/talking (RF tới 0,899).
- Ghép 3 seed so với M1 (AUC, thay đổi, khoảng 95%):
  DS val 0,9512 → 0,9440 (−0,0072 [−0,0122; −0,0022]); MAVOS val 0,5520 → 0,5405 (−0,0115 [−0,0441; 0,0224]);
  LAV-DF dev 0,5705 → 0,4817 (−0,0888 [−0,1345; −0,0451]); TB MAVOS + LAV-DF −0,0501 [−0,0784; −0,0223].
  Chỉ xem: FF++ val 0,5241 → 0,6925; df40_cmp 0,5654 → 0,9550; cdfpp_sel 0,5125 → 0,9611 (cùng nguồn train).
  MAVOS theo kiểu: echomimic 0,6834 → 0,4987; inswapper 0,6618 → 0,8241; liveportrait 0,4916 → 0,6042; memo (chưa thấy) 0,4220 → 0,3692.
- Kết hợp: chọn V-B + M1 v3 + M2 (T_vb 0,8682, T_new 2,2786), bắt DS val 59,73% < 60,1%.
- Điều kiện: (1) KHÔNG ĐẠT, (2) ĐẠT, (3) KHÔNG ĐẠT → **kết quả âm tính**; giữ V-B + M1 + M2, API không đổi, không test.
- Ghi chú: 7/12 pipeline đứng 12 giờ do lệnh chờ xóa zip tự khớp mẫu pgrep (lỗi script, không ảnh hưởng số); train dừng/chạy tiếp 2 lần bằng last.pt (scripts/m1v3_resume.sh). Zip Celeb-DF++ đã xóa 7/12 09:46.

## 2026-12-09: V-B 448 px trong bộ kết hợp (viết trước khi tải video DS val hay chấm biến thể nào; người dùng: "ok tải đi, chạy xong thì báo"; không train, không chạm test, không đổi API)
- Lý do: kiểm tra lề cắt 6/12, V-B 448 px là biến thể duy nhất của V-B có khoảng 95% dương trên MAVOS val (+0,087 [0,049; 0,128]). Chưa biết trên DeepSpeak.
- Dữ liệu: video gốc 1.961 video DS val (1.154 thật, 807 giả) đã xóa khi xử lý train. Lấy lại đúng các video này từ 25 zip `faridlab/deepspeak_v2` trên Hugging Face, đọc từng phần (không tải cả zip): 12,83 GB, lưu /mnt/d/datasets/deepspeak_v2/val_raw/<kiểu>/<tên>.mp4. Không tải video test hay train nào khác. Điều khoản DeepSpeak giữ nguyên (không phát tán).
- Biến thể: V-B (3 seed như API) chấm trên 16 frame đều, hộp mặt theo đúng đường ống preprocess_ds (lề 0,3), JPEG 95; chỉ đổi kích thước cắt 224 → 448 px (đưa thẳng 448 vào EfficientNet-B0, như kiểm tra lề cắt). M1, M2, M3 giữ nguyên điểm trong combo_val_scores.csv.
- Kiểm tra code: tính lại bản 224 px từ video gốc trên cả 5 tập; AUC V-B mỗi tập phải lệch ≤ 0,005 so với cột vb của combo_val_scores.csv, nếu không thì dừng, báo, không quyết định.
- Video không cắt được ở 448 mà status = ok: điểm V-B coi như không có (như video không thấy mặt), báo số lượng.
- Chọn kết hợp: đúng quy tắc 30/11 (select_combo.run, báo nhầm gộp ≤ 5%, V-B val bắt giảm ≤ 3 điểm so với API hiện tại, mỗi thành phần tăng ≥ 0,05) với cột vb thay bằng V-B 448; mốc "API" để tính ràng buộc V-B val vẫn là API hiện tại (V-B 224, ngưỡng 0,7976).
- Nhận V-B 448 (thay V-B 224 trong ứng viên) khi đủ cả hai:
  1. Bộ kết hợp được chọn với V-B 448 bắt DS val ≥ 61,09% (không kém ứng viên hiện tại V-B + M1 + M2).
  2. Và có ít nhất một cải thiện: (a) bắt DS val ≥ 62,09% (+1 điểm), hoặc (b) AUC V-B trung bình MAVOS val + LAV-DF dev tăng ≥ 0,02 so với V-B 224 với cận dưới khoảng 95% (bootstrap ghép cặp 1.000 lần) > 0 và không tập nào trong hai tập giảm quá 0,01.
  Báo thêm (không thuộc điều kiện): AUC V-B từng tập, FF++ val, V-B val, bắt theo kiểu giả, MAVOS theo kiểu.
- Nếu đạt: chỉ ghi ứng viên mới; đổi API (cắt 448 cho V-B) là bước riêng, chờ người dùng duyệt. Nếu không đạt: giữ V-B + M1 + M2.
- Chạy một lần (scripts/vb448_night.sh), không chỉnh gì sau khi thấy kết quả.

### Kết quả V-B 448 (9/12 18:42; chạy đúng một lần theo mục trên)
- Tải DS val: 1.961/1.961 video, 12,83 GB, 0 zip lỗi. Chấm 4.535 video, 0 lần tạm dừng, nhiệt cao nhất 76°C, 0 video status ok mà không cắt được.
- Kiểm tra code: bản 224 tính lại khớp combo_val_scores ở cả 5 tập (lệch AUC 0,0000, lệch điểm tối đa 0,0000).
- AUC V-B 224 → 448 (khoảng 95%): DS val 0,6128 → 0,6927 (+0,080 [0,057; 0,103]); MAVOS val 0,4398 → 0,5268 (+0,087 [0,049; 0,128]); LAV-DF dev 0,4552 → 0,4680 (+0,013 [−0,029; 0,053]); TB MAVOS + LAV-DF +0,050 [0,023; 0,077]; FF++ val 0,9795 → 0,9159 (−0,064 [−0,087; −0,042]).
  DS val theo kiểu: hellomeme +0,183, memo +0,110, liveportrait +0,094, diff2lip +0,044, facefusion +0,003, latentsync −0,007.
- Chọn kết hợp với V-B 448: KHÔNG có cặp ngưỡng nào giữ được cả báo nhầm gộp ≤ 5% và V-B val bắt ≥ 88,6% (API 91,6% − 3 điểm), ở mọi tập con → không có cấu hình hợp lệ. Lý do: V-B 448 kém hơn trên đúng miền nó được train (FF++ val −0,064), muốn bắt đủ V-B val phải hạ ngưỡng, báo nhầm vượt 5%.
- Điều kiện: (1) KHÔNG ĐẠT (không có bộ kết hợp hợp lệ), (2a) KHÔNG ĐẠT, (2b) ĐẠT → **không đạt**; giữ V-B + M1 + M2, API không đổi, không test.

## 2026-12-09 (tối): V-B 448 làm thành phần phụ trong bộ kết hợp (viết trước khi chạy; người dùng: "ok làm đi"; không train, không chạm test, không đổi API)
- Lưu ý: ý tưởng có SAU khi xem kết quả V-B 448 trên val (mục trên) → rủi ro chọn khớp val; đợt test cuối là xác nhận.
- Cách làm: V-B 224 giữ nguyên vai trò (cột vb, ngưỡng T_vb). Điểm V-B 448 (vb448_scores.csv, đã có, không chấm lại) thêm thành thành phần thứ 4 cạnh M1, M2, M3: logit điểm trung bình 3 seed, chuẩn hóa theo video thật DS val như M1. Chọn theo đúng select_combo.run (báo nhầm gộp ≤ 5%, V-B val bắt giảm ≤ 3 điểm so với API, mỗi thành phần tăng ≥ 0,05), duyệt cả 16 tập con.
- Nhận khi đủ cả hai: (1) cấu hình được chọn có V-B 448; (2) bắt DS val ≥ 62,09% (ứng viên hiện tại 61,09% + 1 điểm).
- Báo thêm: báo nhầm từng miền, bắt theo kiểu giả. Đạt thì chỉ ghi ứng viên mới; đổi API là bước riêng chờ người dùng duyệt. Không đạt: giữ V-B + M1 + M2. Chạy một lần (src/vb448_combo.py).

### Kết quả V-B 448 làm thành phần phụ (9/12; chạy đúng một lần)
- Cấu hình được chọn vẫn là V-B + M1 + M2 (bắt DS val 61,09%); không tập con nào có V-B 448 hợp lệ (mỗi thành phần tăng ≥ 0,05).
- Tốt nhất có V-B 448: V-B + M1 + M2 + V-B 448 bắt 57,99% (giảm 3,1 điểm; lip-sync 83,1%, avatar 43,2%, face-swap 40,0%); V-B + V-B 448 bắt 32,6% so với V-B 29,9% (+2,7 điểm).
- Điều kiện (1) KHÔNG ĐẠT, (2) KHÔNG ĐẠT → **không đạt**; giữ V-B + M1 + M2, API không đổi, không test.
- Đọc kèm: V-B 448 có AUC DS val 0,69, yếu hơn nhiều M1 (0,95); cộng trung bình điểm chuẩn hóa làm loãng tín hiệu M1, M2.

## 2026-12-09: Tích hợp V-B + M1 + M2 vào API và kiểm tra khớp trên val (viết trước khi viết code; người dùng: "ok làm đi"; không chạm test)
- Cấu hình đóng băng (configs/combo_api.json, lấy từ combo_chosen.json và combo_val_scores.csv, không chọn lại): T_vb 0,83425, T_new 2,36515; chuẩn hóa theo 1.154 video thật DS val: logit M1 TB −3,5575 / ĐLC 3,9566; M2 TB −3,0391 / ĐLC 4,4580.
- Đường ống trong API phải giống hệt lúc chấm val (preprocess_ds + score_combo_val): 20 s đầu, 25 fps, BlazeFace mỗi 2 frame, nội suy, trung vị 5, lề 0,3, 224 px; 16 frame đều JPEG 95 cho V-B và M1 (trung bình sigmoid 16 frame, rồi trung bình 3 seed); chuỗi mặt mã hóa H.264 crf 18 rồi đọc lại, nửa dưới 112 px cho M2 (4 đoạn 16 frame, trung bình 3 seed). Cờ giả = V-B ≥ T_vb HOẶC trung bình(z M1, z M2) ≥ T_new. Không thấy mặt/ít hơn 16 frame: no_reliable_face.
- Kiểm tra khớp (đạt mới coi là tích hợp xong): chạy đúng code API (GPU, autocast như lúc chấm val) trên 4.535 video val. Đạt khi: cờ API trùng cờ val ≥ 99,5% video; bắt DS val trong 61,09% ± 0,5 điểm; báo nhầm gộp ≤ 5,3%; status API trùng status val. Thêm: 40 video (8/tập) chạy CPU so với GPU, báo lệch điểm và cờ.
- Không đạt thì là lỗi code: sửa code cho khớp đường ống val, không đổi ngưỡng hay hằng số. Sau đó chạy pytest tests/test_api.py.
- Phản hồi API: verdict/label theo cờ kết hợp; giữ score (V-B), frame_scores, heatmap; thêm khối combo (điểm từng phần, z, ngưỡng, thành phần nào kích hoạt). Ngưỡng EER cũ (0,4952) thuộc đường ống cũ, bỏ.

### Kết quả kiểm tra khớp (2026-12-09, 19:50–21:56)

- GPU, 4.535 video val (5 tập), qua đúng `combo_core.inputs` + `Combo` của API: 0 lỗi.
  - Trùng cờ 100%, trùng status 100%. Lệch điểm tối đa so với lúc chấm val: vb 1e-16, m1 1e-16, m2 4e-15.
  - API: DS bắt 61,09%, V-B val bắt 88,69%, FPR gộp 4,96%, FPR DS val 8,15%. Giống hệt số val.
  - Cả 4 điều kiện viết trước đều đạt → **ĐẠT**.
- CPU so với GPU, 40 video (8 video/tập): trùng cờ 40/40. Lệch điểm tối đa vb 0,0043, m1 0,0025, m2 0,0085, điểm M1+M2 0,0046.
- `pytest tests/test_api.py` lần đầu: 2 lỗi.
  - `test_health` còn kiểm tên phiên bản cũ → sửa test.
  - File không phải video làm `decode` văng `ValueError` thay vì trả `unreadable` → sửa `combo_core.inputs` bắt lỗi này. Video hợp lệ đi đúng đường cũ nên kết quả khớp không đổi.
  - Chạy lại: 11/11 qua.
- Ngưỡng giữ nguyên: T_vb 0,8343; T_new 2,3652.

## 2026-12-11: Đưa audio v4 vào API và kiểm tra khớp trên val (viết trước khi chạy)

Người dùng đồng ý ngày 11/12, làm bản đầy đủ. Không train lại; dùng 3 checkpoint `checkpoints_audio_v4_s{42,43,44}` (cùng tầng 4, cùng mean/std).

**Quy tắc (chốt trước khi tính):**
- Điểm = trung bình logit 3 seed: một lần qua wav2vec2, ba MLP. Cách ghép giống V-B ens3.
- Ngưỡng nhãn = ngưỡng EER của logit ensemble trên 5 tập val gộp (ASVspoof dev sạch, dev nhiễu, MAVOS val + LAV-DF dev, DS val mã hóa lại, a5_sel). Đây là cách train v4 chọn ngưỡng cho từng seed.
- Ngưỡng nghi ngờ cao = phân vị 95 logit ensemble trên bona fide ASVspoof dev sạch gộp dev nhiễu (5.096 mẫu). Cách này giữ nguyên như mục 2026-11-09 và như v2c.
- Tính từ đặc trưng đã lưu (`/mnt/d/audio_feats_v2`), ghi vào `configs/audio_api.json`. Không chỉnh sau khi xem kết quả khớp hay test.

**Code:**
- Engine mới `src/audio_core.py` (`AudioEngineV4`, kế thừa phần đọc file của `api_core.AudioEngine`).
- `src/api.py` chỉ đổi import.
- `src/api_core.py` giữ nguyên vì đang khóa tại 2a7cb5d cho test video. `AudioEngine` v2c cũ vẫn còn trong đó để làm mốc so sánh.
- Đầu vào như cũ: đọc tối đa 60 s, cắt im lặng, lấy 4 s.
- Trên GPU, wav2vec2 chạy autocast fp16 như lúc trích đặc trưng; trên CPU chạy fp32.

**Kiểm tra khớp** (`scripts/audio_parity.py`, API trên GPU). Đưa vào API đúng tín hiệu mà lúc chấm val đã dùng:

| Tập | Đầu vào API | Số clip |
|---|---|---|
| ASVspoof 2019 dev sạch | file flac gốc | 24.844 |
| MAVOS val | video gốc | 800 |
| LAV-DF dev, video thật và video chỉ sửa hình | video gốc | 400 |
| DS val | âm thanh mã hóa lại bằng đúng `audio_v3_rc.recode` (seed theo tên), ghi WAV float32 rồi đưa vào API | 1.406 file có ≥ 4 s lời |

- Mốc so: logit ensemble tính từ đặc trưng đã lưu (fp16) của đúng các clip đó.

**Không kiểm tra được** (ghi rõ):
- ASVspoof dev nhiễu: bộ RIRS_NOISES đã xóa. Đường code giống hệt dev sạch.
- a5_sel: tar ASVspoof 5 đã xóa.
- 400 clip giả tiếng LAV-DF dev: lúc val lấy cửa sổ 4 s quanh đoạn giả và không cắt im lặng, còn API luôn lấy 4 s đầu sau cắt im lặng. Đây là khác biệt do định nghĩa chứ không phải lỗi code. Vẫn chạy qua API và báo riêng (tỷ lệ trùng cờ, EER), không tính vào điều kiện.

**Điều kiện đạt** (trên các clip được kiểm tra):
1. Trùng nhãn (ngưỡng EER) ≥ 99,5% và trùng kết luận nghi ngờ cao ≥ 99,5%.
2. EER của API trên từng tập lệch EER mốc ≤ 0,3 điểm.
3. Mọi clip đều có status ok.

Sau đó:
- 40 clip (10 mỗi tập), CPU so với GPU, báo độ lệch.
- `pytest tests/test_api.py`.
- Nếu không đạt thì là lỗi code: sửa code, không đổi ngưỡng.

### Kết quả kiểm tra khớp audio v4 (2026-12-12, 00:11–00:37)

- **Ngưỡng** (tính từ đặc trưng val, trước khi chấm lại):
  - Nhãn 4,5390; nghi ngờ cao 6,2065.
  - Kiểm tra cách tính: áp cùng cách cho v2c_s44 ra đúng 7,4202.
  - EER ensemble trên val: ASVspoof dev 1,79%, dev nhiễu 7,41%, MAVOS + LAV-DF 3,73%, DS val 8,24%, a5_sel 0,82%.
  - Tỷ lệ bắt ở ngưỡng nghi ngờ cao trên DS val: 60,5%, báo nhầm 0,39%.
- **GPU, 27.850 clip:** 27.450 clip kiểm tra cộng 400 clip báo riêng.
  - Trùng nhãn 100%, trùng kết luận nghi ngờ cao 100%, status ok 100%.
  - EER của API trùng mốc trên ASVspoof dev (1,79%), MAVOS val (1,92%) và DS val (8,24%).
  - Lệch logit tối đa:
    - ASVspoof dev 6e-5, LAV-DF dev 4e-5, DS val 5e-5.
    - MAVOS val 0,48, do đúng một clip dài 174 s. API đọc 60 s đầu (giới hạn có sẵn, đã ghi trước là giữ), còn val đọc cả file nên mốc cắt im lặng khác. Cờ vẫn trùng; 799 clip còn lại lệch dưới 0,001.
- **Điều kiện 2:**
  - Lần chạy đầu script báo "không đạt" vì tập LAV-DF dev phần kiểm tra chỉ gồm 400 clip tiếng thật, nên không có EER. Script đã đòi EER cho mọi tập.
  - Đã sửa script để ghi "không áp dụng" cho tập một lớp, rồi tính lại từ cùng kết quả, không chấm lại. Bản đầu lưu ở `reports/improve/audio_parity_lan1.json`.
  - Trên tập đó trùng cờ 100%, lệch tối đa 4e-5.
  - → **ĐẠT** cả 3 điều kiện.
- **400 clip giả tiếng LAV-DF** (báo riêng, không tính điều kiện): trùng nhãn 60%, trùng nghi ngờ cao 62%. Khi đoạn giả nằm ngoài 4 s đầu, API (lấy 4 s đầu) bỏ sót mà lúc val (cửa sổ đặt vào đoạn giả) bắt được. Đây là giới hạn thật của API với tiếng chỉ bị sửa một đoạn; ghi vào báo cáo.
- **CPU so với GPU**, 40 clip: trùng nhãn 40/40, trùng nghi ngờ cao 40/40, lệch logit tối đa 0,14 (GPU fp16, CPU fp32).
- **pytest** `tests/test_api.py`: 11/11 qua.
- `src/api_core.py` không sửa (vẫn khóa tại 2a7cb5d). Engine mới nằm ở `src/audio_core.py`; `src/api.py` đổi import.

## 2026-12-12: Gộp tiếng vào kết luận + M4 "cả mặt theo thời gian" (viết trước khi chạy; người dùng đồng ý làm cả hai)

Lý do: trên DS val, API hiện tại bắt sửa miệng 82%, nhưng chỉ bắt avatar 42–55% và facefusion 40% (40 video). DS test có 476/1.422 video giả dùng giọng TTS, và audio v4 bắt 60,5% giọng TTS DS val với báo nhầm 0,39%. Không chấm test.

**Phần A: điểm tiếng trên 5 miền val.**
- Cho `audio_core.AudioEngineV4` (GPU) chấm file video gốc của đúng 4.535 video trong `combo_parity_gpu.csv` → `reports/improve/audio_val_scores.csv`.
- Không có tiếng (`no_audio`) thì không gắn cờ tiếng.

**Phần B: M4.**
- Giống hệt M2 (`train_ds_m2.py`: R(2+1)D-18 Kinetics, 16 frame liên tiếp, tăng cường, 10 epoch, chọn epoch theo AUC DS val, 3 seed 42/43/44), chỉ khác vùng nhìn: **cả khuôn mặt** 224 → 112×112 thay vì nửa dưới.
- Train trên DS train, mọi loại giả.
- Không chạy kiểm tra lối tắt riêng vì cùng dữ liệu và đường ống với M2 (lối tắt DS nằm ở codec âm thanh, mục 2026-11-25).
- Code `src/train_ds_m4.py`. Điểm val 5 miền: `scripts/score_m4_val.py` → `combo_val_scores_m4.csv` (thêm cột m4, cách chấm như M2: tối đa 4 đoạn, trung bình logit, trung bình 3 seed).

**Quy tắc chọn** (`src/select_fusion.py`, mở rộng `select_combo.run`, các ràng buộc không đổi):
- Kết luận giả khi V-B ≥ T_vb **hoặc** TB(z các thành phần hình) ≥ T_new **hoặc** logit tiếng ≥ T_a.
- Ràng buộc:
  - Báo nhầm gộp 5 miền ≤ 5%.
  - Tỉ lệ bắt V-B val ≥ API − 3 điểm.
  - Mỗi thành phần (kể cả "tiếng") phải làm tỉ lệ bắt DS val tăng ≥ 5 điểm so với bỏ nó ra.
  - Mục tiêu: tỉ lệ bắt DS val cao nhất; hòa thì ít thành phần hơn, rồi báo nhầm thấp hơn.
- Thành phần hình: tập con của {m1, m2, m3} như `select_combo` (m3 là ứng viên theo `ds_m3_codec.json`) ở giai đoạn 1, thêm m4 ở giai đoạn 2. z chuẩn hóa trên 1.154 video thật DS val như cũ.
- Lưới T_a: ngưỡng nhỏ nhất để báo nhầm gộp của riêng tiếng ≤ q, với q = 0; 0,25%; …; 5% (21 giá trị), cộng thêm "không dùng tiếng".
- Giai đoạn 1 (ngay, chưa có M4): có nên thêm tiếng không.
- Giai đoạn 2 (sau khi M4 xong 3 seed): chọn lại trên tất cả.
- Cấu hình chọn ở giai đoạn 2 là ứng viên cuối. Nếu khác API hiện tại thì phải đưa vào API, kiểm tra khớp như 9/12, và **người dùng duyệt lại protocol test video** (khóa ở commit mới) trước 21/12.
- Lưu ý: audio v4 đã dùng MAVOS val, LAV-DF dev và DS val để chọn epoch/ngưỡng, nên báo nhầm tiếng trên các miền đó có thể lạc quan. Ghi kèm kết quả.
- Bổ sung trước khi chọn (12/12, sau khi xem nhãn, chưa xem điểm tiếng):
  - MAVOS val có 43 và LAV-DF dev có 200 video hình thật nhưng tiếng giả (ya = 1). Kết luận gộp coi đây là video bị chỉnh sửa, nên không tính chúng vào báo nhầm.
  - Trong `select_fusion`, tập "thật" để tính báo nhầm = yv = 0 và ya ≠ 1, áp dụng cho **mọi** cấu hình trong bảng, kể cả cấu hình không có tiếng. Vì vậy báo nhầm của cấu hình hiện tại có thể khác 5,0% đã ghi.
  - Tỉ lệ bắt nhóm "chỉ tiếng giả" báo riêng, không quyết định.

### Kết quả giai đoạn 1 (12/12): gộp tiếng, chưa có M4
- Điểm tiếng 4.535 video val: 3.561 ok, 974 không có tiếng (đúng bằng FF++ val 700 + V-B val 274). Kiểm tra bộ chọn: với định nghĩa thật cũ (yv = 0) và không dùng tiếng, `select_fusion` ra lại đúng T_vb 0,83425, T_new 2,36515, bắt DS 61,09%, báo nhầm 4,96%.
- **Theo đúng quy tắc viết trước** (thật = yv = 0 và ya ≠ 1):
  - Chọn V-B + m2 + m3 + tiếng (T_a 5,697). Bắt DS 39,41%, báo nhầm gộp 4,99%. Tiếng làm tăng 7,9 điểm so với V-B + m2 + m3.
  - Nhưng **API hiện tại theo định nghĩa này có báo nhầm gộp 5,94%**: video LAV-DF dev hoàn toàn thật (200 video) bị báo nhầm 17,5%. Vì vậy mọi cấu hình có m1 đều không đạt ràng buộc.
  - Cấu hình được chọn bắt kém API hiện tại 21,7 điểm, nên **không đưa vào API**. Đây là hệ quả của định nghĩa "thật" mới, không phải giá trị của việc gộp tiếng.
- **Phân tích độ nhạy** (làm SAU khi thấy kết quả trên, chỉ để tham khảo; định nghĩa cũ yv = 0 như lần chọn 30/11):
  - Chọn lại đúng V-B + m1 + m2, không dùng tiếng (mọi T_a > 0 đều làm bắt DS giảm).
  - Lý do: ngân sách báo nhầm 5% đã dùng hết cho hình. Thêm vào đó, cờ tiếng trên 200 video LAV-DF tiếng giả bị tính là báo nhầm.
  - File: `reports/improve/fusion_*_stage1_dinhnghiacu.*`.
- **Mô tả** (giữ nguyên ngưỡng hình hiện tại, chỉ OR thêm tiếng):
  - DS val có 807 video giả, 321 dùng giọng TTS. API hiện tại bỏ sót 314, trong đó 83 dùng giọng TTS.
  - Ở T_a 6,2065 (ngưỡng API audio): bắt thêm 32 video (+4,0 điểm), báo nhầm thêm trên video hoàn toàn thật DS 6/1.154, MAVOS 0/339, LAV-DF 0/200.
  - Ở 4,539: +41 video (+5,1 điểm), báo nhầm thêm 9 / 0 / 1.
  - Đây là số mô tả, không phải quy tắc chọn.
- **Kết luận phần A:** theo quy tắc viết trước, gộp tiếng **không** được đưa vào API (âm tính). Kèm phát hiện: báo nhầm gộp của API hiện tại trên video hoàn toàn thật là 5,94%, không phải 4,96%.
- **Người dùng quyết định (12/12, trước khi có điểm M4):**
  - Giai đoạn 2 dùng định nghĩa thật cũ yv = 0, giống lần chọn 30/11, để M4 được xét cùng chuẩn với m1, m2. Đây là đổi quy tắc buổi sáng, ghi rõ.
  - Gộp tiếng không đưa vào API. Chỉ thêm một dòng mô tả "hình (API hiện tại) HOẶC tiếng v4 ≥ 6,2065" vào protocol test audio, không dùng để quyết định.

### Kết quả giai đoạn 2 (13/12): M4 + chọn lại, định nghĩa thật yv = 0
- **Train M4:** 12/12 16:41 → 13/12 09:24, 3 seed. Guard tạm dừng làm mát 480 / 464 / 360 lần, nhiệt cao nhất 87°C.
  - AUC DS val tốt nhất từng seed: 0,9522 / 0,9683 / 0,9642 (trung bình 0,9616 ± 0,0084).
  - Checkpoint chọn trên chính tập này nên số lạc quan.
- **AUC ghép 3 seed, M4 so với M2** (`reports/m4_score.log`, `reports/improve/combo_val_scores_m4.csv`):
  - DS val 0,9680 / 0,9836 (face-swap 0,920 / 0,930; lip-sync 0,991 / 0,998; avatar 0,957 / 0,979).
  - MAVOS val 0,461 / 0,601; LAV-DF dev 0,464 / 0,487; FF++ val 0,499 / 0,500.
  - M4 thấp hơn M2 ở mọi tập, kể cả avatar, nhóm M4 được thiết kế để cải thiện.
- **Chọn lại** (`reports/fusion_stage2.log`, `reports/improve/fusion_selection_stage2.csv`, `fusion_chosen_stage2.json`):
  - Kết quả: V-B + m1 + m2, không dùng tiếng, T_vb 0,83425, T_new 2,36515. Trùng hệt API hiện tại (bắt DS 61,09%, báo nhầm gộp 4,96%).
  - Không tập con nào có m4 hợp lệ: tốt nhất là V-B + m1 + m4 (51,05%), mức tăng nhỏ nhất −2,2 điểm; V-B + m1 + m2 + m4 bắt 41,64%. Thêm M4 làm giảm tỉ lệ bắt.
  - Thêm tiếng không làm tăng ở cấu hình nào (T_a chọn ra 40,24, tức không gắn cờ).
- **Kết luận:** M4 là kết quả **âm tính**. Cấu hình ứng viên cuối = API hiện tại. Không đổi API, không phải kiểm tra khớp lại; protocol test video (khóa tại 2a7cb5d) giữ nguyên. Không chạy test.

## 2026-12-18: Thử nghiệm phụ, kết hợp mô hình tự train với Gemini (viết trước khi gửi video nào cho Gemini; người dùng: "kết hợp mô hình tự train với AI đa năng và tổng hợp 2 ý lại")
Mục đích: đo xem một mô hình AI đa năng (Gemini, Google) có giúp hệ thống phát hiện deepfake không. Đây là thử nghiệm **phụ, công khai, chỉ để mô tả**. Không đổi API, không thuộc test cuối 21–27/12, không chỉnh gì sau khi xem kết quả. Báo cáo luôn tách số của mô hình tự train, của Gemini và của bản kết hợp.

**Dữ liệu** (chỉ dữ liệu có giấy phép cho phép gửi lên dịch vụ bên ngoài):
- Thật (150): 149 clip R1 (Wikimedia Commons, CC0/CC BY/CC BY-SA/PD, `/mnt/d/realworld/R1`) + `fs2_raw.webm` (video gốc trước khi đổi mặt, CC0).
- Giả (11): `/mnt/d/datasets/commons_ai` c1–c8, fs1, fs2_after, caragiale (nguồn và giấy phép ở `reports/commons_ai_sources.tsv`; CC0, CC BY 3.0 hoặc PD).
- **Không gửi**: DeepSpeak, FF++ và mọi video tạo từ FF++ (V-B, inswapper, simswap…), Celeb-DF/Celeb-DF++, DF40, TalkingHeadBench, SocialDF, MAVOS-DD, LAV-DF, clip riêng của người dùng.
- Gói miễn phí Gemini API: Google có thể dùng và cho người đọc nội dung gửi lên; chỉ dữ liệu công khai ở trên được gửi.

**Gemini:**
- Mô hình mạnh nhất có trong gói miễn phí lúc chạy (ghi ID chính xác và ngày chạy vào kết quả). Thư viện `google-genai` trong môi trường riêng `.venv_gemini`; key ở `.env_gemini` (git bỏ qua, không in ra).
- Gửi nguyên file video (có tiếng) qua Files API. Câu hỏi cố định (tiếng Anh), yêu cầu trả JSON `{"p_fake": số 0–1, "reason": "…"}`: xác suất video bị tạo hoặc chỉnh sửa bằng AI (khuôn mặt, khẩu hình hoặc giọng). Nhiệt độ 0 nếu mô hình cho phép. Không nói cho Gemini tên tập, nhãn hay nguồn.
- Mỗi video gọi đúng một lần. Lỗi mạng/giới hạn lượt: chờ rồi thử lại tối đa 3 lần; vẫn lỗi hoặc JSON hỏng thì ghi `loi`, không tính là gắn cờ, báo số lượng.
- Cờ Gemini: `p_fake ≥ 0,5` (chốt trước).

**Mô hình tự train:** phần hình của API hiện tại (`combo_core`, commit khóa `2a7cb5d`, V-B ≥ 0,83425 hoặc TB(z M1, z M2) ≥ 2,36515) chạy trên chính các file trên. Không dùng phần tiếng, vì tiếng R1 thuộc protocol test audio đang chờ duyệt. Video không chấm được: không gắn cờ.

**Kết hợp (chốt trước, không chỉnh):** (a) HOẶC: giả khi một trong hai gắn cờ; (b) VÀ: giả khi cả hai gắn cờ.

**Báo:** với API, Gemini, (a), (b): tỉ lệ báo nhầm trên 150 thật và tỉ lệ bắt trên 11 giả, khoảng Wilson 95%; AUC của p_fake; số video lỗi; thời gian; lý do Gemini đưa ra cho các video giả.

**Hạn chế ghi trước:**
- n giả = 11, khoảng tin cậy rất rộng; không dùng kết quả này để chọn đưa Gemini vào hệ thống.
- Nhiều video giả trên Commons nổi tiếng (Will Smith ăn mì, RepresentUs…) và có thể đã nằm trong dữ liệu train của Gemini hoặc kèm thông tin trên mạng, nên Gemini có thể "nhớ" thay vì phát hiện. Kết quả của Gemini có thể lạc quan.
- R1 và các video Commons đã được dùng mô tả nhiều lần trước đây (không phải dữ liệu mới).
- Kết quả phụ thuộc phiên bản Gemini tại thời điểm chạy, có thể không lặp lại được về sau.
- Ghi chú cài đặt (18/12, trước khi gửi video nào): mô hình `gemini-4-hydrogen` (Gemini 4 Hydrogen). Đây là mô hình Gemini 4 duy nhất gói miễn phí gọi được: Carbon và Neon trả 429 (hết hạn mức) ngay lần gọi chữ đầu tiên, Argon đã ngừng cho người dùng mới. Kiểm tra bằng câu hỏi chữ, không gửi video. Trang mô tả của Google ghi Hydrogen hỗ trợ hiểu video. Gemini 3.8 Flash cũng gọi được nhưng thuộc đời cũ hơn.
- Lỗi 429 (hết lượt) không tính vào 3 lần thử: chờ 60 s rồi gọi lại; quá 30 lần chờ thì dừng, chạy tiếp hôm sau. Tên file tải lên là mã trung tính g000…g160 (thứ tự xáo, seed 42; `configs/gemini_pilot_manifest.csv`), không lộ nhãn hay nguồn. File tải lên được xóa khỏi Google ngay sau mỗi lần hỏi. Nếu mô hình không nhận `temperature`, bỏ tham số và ghi lại.
- Code: `scripts/gemini_pilot.py` (gọi Gemini, `.venv_gemini`), `scripts/gemini_pilot_api.py` (manifest, chấm phần hình API, tổng hợp; `.venv`).
- Bổ sung (18/12, trước khi xem điểm API nào trên các video này): lần chấm phần hình API đầu tiên bị hệ thống dừng vì hết RAM. 6 video Commons 1080p dài hơn 20 s; `preprocess_ds.decode` giải mã 20 s × 25 fps ảnh gốc 1080p (khoảng 3 GB, nhân đôi khi đọc từ ffmpeg) trên WSL 9,9 GB. Đây là giới hạn thật của API khóa (video 1080p dài có thể làm API hết RAM), ghi vào hạn chế; không sửa code khóa trước test. DeepSpeak test (tối đa 1280×720) không bị ảnh hưởng. Cách xử lý trong thử nghiệm này: mỗi video giải mã trong một process con. Nếu process con bị dừng vì hết RAM, ghi `het_ram`, rồi chấm lại trên bản thu nhỏ còn 720 px chiều cao (ffmpeg, 20 s đầu, crf 18), đánh dấu `thu_nho`. Báo riêng số video phải thu nhỏ và kết quả khi tính chúng là "không chấm được".
- Bổ sung (18/12 17:40, sau khi có 15 kết quả Gemini, đều là video thật; chưa xem kết quả nào của video giả và chưa xem điểm API): gói miễn phí `gemini-4-hydrogen` chỉ cho **20 lượt/ngày** (lỗi 429 `generate_content_free_tier_requests`, limit 20). Người dùng chọn giữ gói miễn phí và **chạy 11 video giả trước**, sau đó 20 video mỗi ngày đến khi đủ 161 (dự kiến khoảng 26/12). Chỉ đổi thứ tự gọi (`--gia_truoc`); mỗi video vẫn hỏi một lần, cùng câu hỏi, nhiệt độ 0, Gemini không thấy nhãn. Script `scripts/gemini_pilot_daily.sh` chạy lại mỗi ngày lúc 15:10 (giờ lượt mở lại).
- Bổ sung (18/12 23:00; đã xem điểm API trên cả 161 video và 15 kết quả Gemini của video thật theo yêu cầu người dùng; **chưa có kết quả Gemini nào của video giả**): người dùng không còn thời gian nên **chỉ chạy thêm một lượt ngày 19/12 rồi dừng**. Dừng vòng lặp hằng ngày; thay bằng một lần `gemini_pilot.py --gia_truoc --limit 20` lúc 15:10 ngày 19/12. Mẫu Gemini cuối cùng: 35 video (11 giả + 24 thật đầu tiên theo thứ tự xáo seed 42). Báo cáo: tỉ lệ bắt trên 11 giả cho API, Gemini, HOẶC, VÀ; tỉ lệ báo nhầm của Gemini và bản kết hợp chỉ tính trên 24 thật đã có (khoảng tin cậy rất rộng); API báo thêm trên đủ 150 thật. Quyết định dừng là vì thời gian, không dựa trên kết quả. 126 video thật còn lại không gửi cho Gemini.

## 2026-12-18 23:30: Phân tích lỗi trên video mạng xã hội (người dùng yêu cầu; không phải test, không chỉnh gì theo kết quả)
- 8 video YouTube có nhãn đã được xác nhận (tải bằng yt-dlp trong `.venv_dl`, tối đa 720p, để ở `/mnt/d/datasets/mxh_loi`, chỉ dùng trên máy, không gửi Gemini, không chia sẻ lại). Giả (4): Obama/Jordan Peele (BuzzFeed 2018), DeepTomCruise (Chris Umé), "This is not Morgan Freeman" (Diep Nep), Zelensky đầu hàng (bản tin The Telegraph). Thật (4): Obama (The Obama White House), Zelensky (USA TODAY), Morgan Freeman (Tonight Show), Tom Cruise (Graham Norton Show). Video Bill Hader/Tom Cruise (Ctrl Shift Face) bị YouTube chặn 403, bỏ. Nhãn và nguồn: `nhan.csv` trong thư mục đó.
- Chạy đúng ba engine của web (`Engine`, `AudioEngineV4`, `SyncEngine`), kết quả `reports/improve/mxh_loi_ket_qua.csv`.
- Kết quả: phần hình gọi cả 8 là thật, tức bỏ sót 4/4 video giả, đúng 4/4 video thật. Điểm V-B của video giả: Obama 0,810 (ngưỡng 0,834), Zelensky 0,700, Tom Cruise 0,384, Morgan Freeman 0,0002; điểm kết hợp đều dưới ngưỡng 2,365. Phần tiếng: không gắn cờ video giả nào (giọng trong 3 video là người thật đóng giả nên không phải lỗi của bộ tiếng); báo nhầm 1/4 video thật (Zelensky USA TODAY, logit 7,53). Khớp môi: không bắt video giả nào; báo nhầm Morgan Freeman thật (Tonight Show, nhiều người trong khung).
- Giới hạn: n = 8, chọn theo độ nổi tiếng; deepfake 2018–2022 chất lượng cao, làm thủ công; video được YouTube nén lại; phần hình chỉ đọc 20 s đầu.

## 2026-12-19: Kết quả thử nghiệm phụ Gemini (dừng theo quyết định ngày 18/12; không chỉnh gì, không chạy lại video lỗi)
- Lượt 15:10 không chạy vì WSL khởi động lại lúc 18:05; chạy bù 20:04–21:02 cùng ngày, cùng lệnh. Đi qua 12 video thì hết lượt. **Lệch so với dự kiến:** có 27 video (11 giả + 16 thật) thay vì 35 (11 + 24). 23 video có điểm, 4 video lỗi 503 "high demand" sau 3 lần thử (giả c2, c3, caragiale; thật r1_030), theo luật đã chốt ghi `loi` và không tính là gắn cờ.
- Bắt video giả (n = 11, Wilson 95%): API 2/11 = 18% (5–48%); Gemini 6/11 = 55% (28–79%); **HOẶC 8/11 = 73% (43–90%)**; VÀ 0/11 (0–26%).
- Báo nhầm (n = 16 thật): API 1/16 = 6% (1–28%); Gemini 0/16 (0–19%); HOẶC 1/16; VÀ 0/16. API trên đủ 150 thật: 7/150 = 4,7%. AUC p_fake 0,95 (chỉ 23 video có điểm).
- Hai bên bù nhau: API bắt đúng 2 video ghép mặt (fs1, fs2_after) mà Gemini cho 0,05 và 0,08; Gemini bắt c1, c4, c5, c6, c7, c8 mà API bỏ sót (c5 API không chấm được mặt).
- **Hạn chế quan trọng:** theo chính lý do Gemini đưa ra, 4/6 video Gemini bắt được có dấu hiệu tự khai là AI trong nội dung (c4, c7: dòng chữ "not real" cuối video; c5: watermark Runway; c1: người nói tự nói là AI). Chỉ c6 và c8 có lý do hoàn toàn dựa trên lỗi hình/tiếng. Vì vậy 6/11 có thể lạc quan so với deepfake không tự khai. Thêm vào đó là các hạn chế đã ghi ngày 18/12 (n nhỏ, video nổi tiếng, phụ thuộc phiên bản và tình trạng quá tải).
- Kết luận: có dấu hiệu bổ sung cho nhau theo cách HOẶC, chưa đủ bằng chứng để đưa vào hệ thống. API và protocol test cuối giữ nguyên. Chi tiết: `reports/improve/gemini_pilot_ket_qua.json`.
