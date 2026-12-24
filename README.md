# Deepfake Video and Audio Detection

Undergraduate thesis project: a deepfake detector with a **face branch** (V-B and M1: EfficientNet-B0; M2: R(2+1)D-18 on the mouth region), a **voice branch** (frozen wav2vec2-base features + small MLP) and a reference-only **lip-sync check** (SyncNet), evaluated with a protocol that was frozen before any test results were seen (and amended, with dates and reasons, whenever later experiments were added), and served through a FastAPI/Docker demo.

The evaluation protocol, every amendment to it, and the reasons for each change are in [`docs/protocol.md`](docs/protocol.md). Each test set is evaluated once per checkpoint; the log is [`reports/eval_ledger.csv`](reports/eval_ledger.csv).

## Final test (23 December 2026)

Run once, with the conditions written down beforehand, on the DeepSpeak v2 test split: 3,285 videos (1,422 fake, 1,863 real) of 56 people who do not appear in training or validation. Protocols: [`docs/protocol_test_cuoi.md`](docs/protocol_test_cuoi.md) (face) and [`docs/protocol_test_cuoi_audio.md`](docs/protocol_test_cuoi_audio.md) (voice). Aggregate results: [`reports/final/ket_qua.json`](reports/final/ket_qua.json).

**Face: passed.** The API flags a video when V-B or the mean of standardised M1 and M2 scores passes its threshold (`configs/combo_api.json`).

| | Previous API (V-B only) | Current API (V-B + M1 + M2) | Difference [95% CI, bootstrap over people] |
|---|---|---|---|
| Fake videos detected | 37.8% | **67.8%** | +30.0 points [+22.3; +37.9] |
| Real videos flagged (false alarm) | 16.6% | **13.9%** | −2.7 points [−4.4; −1.3] |

Detection by tool (current API): diff2lip 90.1%, latentsync 82.3%, facefusion 62.4%, memo 62.2%, hellomeme 60.4%, liveportrait 52.0%.

**Voice: not passed.** Audio v4 had to meet all three conditions to replace v2c. It failed the third one, so the API stays on v2c.

| Condition | v2c (in use) | v4 | Met |
|---|---|---|---|
| (a) Commercial TTS detected on DeepSpeak test: at least +10 points | 2.9% | 48.9% | Yes |
| (b) False alarm on real voices (R1 / R2 / DeepSpeak): at most +3 points each | 3.4% / 6.7% / 4.5% | 1.3% / 5.4% / 0.3% | Yes |
| (c) In-the-Wild EER: at most +1 point | 19.88% | 22.42% | **No** (+2.54) |

What this does not show: the six tools in the test set were also in the training data, so the result covers new people, not new tools. The test set had been scored once before with the previous system to get a starting point; it was not used to choose anything. 258 of the 259 false alarms come from V-B, and they fall on 18 of the 56 people.

## Earlier results

All numbers are measured; mean ± sample SD over seeds 42/43/44 unless a single checkpoint is named. An older write-up (Vietnamese, November) is [`docs/BAO_CAO_v2_draft.md`](docs/BAO_CAO_v2_draft.md).

### Video models

| Name | Training data |
|---|---|
| Baseline | FaceForensics++ c23 (official splits), 16 frames per video, MediaPipe face crops |
| Aug | Baseline + compression augmentation |
| V-A | Aug + social-media degradation |
| V-B | V-A data + face swaps made between FF++ identities with inswapper and simswap (`configs/manifest_vb.csv`) — **used by the API (mean of 3 seeds), together with M1 and M2** |
| V-SBI | V-B + Self-Blended Images (negative result) |
| V-C | V-B + MAVOS-DD train and LAV-DF train subsets |
| M1 | EfficientNet-B0 on DeepSpeak v2 train + real FF++ c23 frames — **used by the API** |
| M2 | R(2+1)D-18 on 16-frame clips of the lower half of the face, DeepSpeak v2 train — **used by the API** |

Thresholds are chosen on FF++ validation and never re-chosen on a test set. V-A, V-SBI and V-C were designed after some test sets had been seen; this is recorded in the protocol, and their numbers on those sets are reported only.

**Original test sets (video-level AUC)**

| Test set | Baseline | Aug | V-A | V-B | V-SBI | V-C |
|---|---|---|---|---|---|---|
| FF++ c23 test | 0.9889 ± 0.0042 | 0.9807 ± 0.0015 | 0.9788 ± 0.0009 | 0.9683 ± 0.0017 | 0.9709 ± 0.0028 | 0.9523 ± 0.0020 |
| FF++ c40 test | 0.7987 ± 0.0163 | 0.8714 ± 0.0113 | 0.8832 ± 0.0075 | 0.8866 ± 0.0070 | 0.8730 ± 0.0041 | 0.8346 ± 0.0128 |
| Celeb-DF v2, fixed 200-video subset | 0.7807 ± 0.0214 | 0.8373 ± 0.0111 | 0.8422 ± 0.0154 | 0.8257 ± 0.0203 | 0.8491 ± 0.0140 | 0.6821 ± 0.0159 |
| Celeb-DF subset, H.264 CRF 30 | 0.7176 ± 0.0183 | 0.7649 ± 0.0161 | 0.7929 ± 0.0263 | 0.7714 ± 0.0055 | 0.7764 ± 0.0175 | 0.6250 ± 0.0228 |

**Newer face-swap tools** (`reports/eval_vb/`; detection rate at a 5% false-alarm threshold on FF++ validation; 140 real FF++ test videos)

| Test set | Fake videos | Baseline | Aug | V-A | V-B |
|---|---|---|---|---|---|
| Test-A: inswapper + simswap (tools seen in training, unseen identities) | 268 | 61.2% | 29.2% | 30.1% | 94.0% |
| Test-B: ghost + hyperswap (unseen tools) | 268 | 44.5% | 22.2% | 28.3% | 78.7% |
| Test-C: roop (unseen tool) | 133 | 75.5% | 34.9% | 32.6% | 85.6% |
| Test-A-enh: inswapper + GFPGAN | 134 | 23.0% | 10.4% | 10.6% | 48.0% |
| False alarm on real FF++ test | 140 | 7.7% | 4.6% | 5.3% | 6.2% |

After video-call compression, V-B's false alarm on real videos rises to 17.2%. V-SBI gave no clear gain (Test-B 79.8%) and V-C was lower on every fake set except Test-A-enh (`reports/eval_vb_V-SBI/`, `reports/eval_vb_V-C/`).

### Audio models (EER)

| Model | ASVspoof 2019 LA eval | In-the-Wild (31,779 files) |
|---|---|---|
| Original (layer 2, first 4 s) | 1.57% ± 0.03% | 30.03% ± 0.21% (AUC 0.7695) |
| v2a: silence trimmed | 8.89% ± 1.02% | 21.83% ± 1.58% (AUC 0.8579) |
| v2b: v2a + noise/reverb/codec augmentation | 10.93% ± 0.27% | 22.56% ± 0.50% (AUC 0.8620) |
| v2c: v2b + MAVOS-DD train and LAV-DF train audio — **used by the API (seed 44)** | 10.50% ± 0.02% | 20.00% ± 0.24% (AUC 0.8777) |

Frozen wav2vec2-base, mean-pooled hidden layer, MLP 768-256-1. Trimming leading/trailing silence explains most of the In-the-Wild gain and raises ASVspoof EER, which indicates the original 1.57% partly relied on a silence shortcut.

### Out-of-domain test sets (AUC)

MAVOS-DD test (6,800 videos, 8 languages), AV-Deepfake1M validation subset (6,000), LAV-DF test subset (6,000), SocialDF (991 Instagram videos that could still be downloaded). Video uses the visual label, audio the audio label; SocialDF only has one overall label. Each checkpoint was run once (`reports/eval_ood/`, `reports/eval_ood_vc/`).

| Model | MAVOS-DD | AV-Deepfake1M | LAV-DF | SocialDF |
|---|---|---|---|---|
| Video V-B | 0.512 ± 0.008 | 0.568 ± 0.006 | 0.449 ± 0.008 | 0.651 ± 0.017 |
| Video V-C | 0.885 ± 0.004 (partly in-domain) | 0.527 ± 0.002 | 0.748 ± 0.007 (in-domain) | 0.507 ± 0.050 |
| Audio v2b | 0.604 ± 0.007 | 0.603 ± 0.006 | 0.601 ± 0.007 | 0.464 ± 0.008 |
| Audio v2c (API) | 0.969 ± 0.004 (in-domain) | 0.773 ± 0.007 | 0.782 ± 0.001 (in-domain) | 0.419 ± 0.004 |

- Models trained on FF++ and ASVspoof hardly generalise to these newer deepfakes. Whole-face generators in MAVOS-DD (echomimic, memo, sonic) are almost never detected by V-B (AUC 0.21–0.31).
- V-C improves strongly inside MAVOS-DD and LAV-DF but is worse than V-B on every source it was not trained on (AV-Deepfake1M, SocialDF, Celeb-DF), so the API keeps V-B.
- v2c also improves on AV-Deepfake1M, which it was not trained on, so the API audio branch moved to v2c. Its threshold is conservative out of domain: at the EER threshold it detects only 3.4% of AV-Deepfake1M audio fakes.
- AV-Deepfake1M and LAV-DF edit very short segments (median 0.36 s and 0.69 s); averaging 16 frames / the first 4 s of audio is a design limit for them.

**Untrained fusion** (mean of the two API branches; `reports/eval_ood_vc/fusion_v2c.csv`): AUC 0.687 / 0.648 / 0.639 / 0.641 on the four sets. It is not better than the best single branch on any set.

### Realistic test sets (test-only, defined in the protocol before evaluation)

| Set | Contents | Result |
|---|---|---|
| R1 | 149 real clips from Wikimedia Commons (free licenses), 15 s each | False alarm, API at 5% threshold: video V-B 10.8% [6.3–18.0] (111 clips with enough faces); audio v2c 3.5% [1.5–7.9] (144 clips) |
| R2 | R1 compressed like a video call (≤640×360, 15 fps, H.264 300 kbps, Opus 16 kbps) | Video V-B 10.8% [6.3–18.0]; audio v2c 7.0% [3.8–12.4] (143 clips) |
| R3 | Celeb-DF 200 subset, call-compressed | Video AUC: baseline 0.7816, aug 0.8319, V-A 0.8347 |
| R4 | 5,000 In-the-Wild files, Opus 16 kbps | Audio EER: original 33.5%, v2a 26.0%, v2b 25.3%, v2c 22.6% (AUC 0.851). API v2c: false alarm 12.0% [10.9–13.2], detects 59.2% [56.9–61.4] |

Brackets are Wilson 95% intervals. The previous audio model (v2b) flagged 45.8% (R1) and 55.9% (R2) of real clips at the same kind of threshold; v2c flags far fewer real clips but is also more conservative on fakes, so this shows fewer false alarms, not better real-world detection. Per-file scores are in `reports/eval_realworld/` and `reports/eval_realworld_v2c/`.

### Negative results since November

V-D, CLIP features, M1 with DF40 or Celeb-DF++ added, V-B at 448 px, a full-face R(2+1)D (M4), merging audio into the face decision, and audio v4 were all tried against conditions written beforehand and not adopted. Adding data usually helped a lot inside the added domain and little or not at all elsewhere. Details and dates are in `docs/protocol.md`.

### Known limitations

- On TalkingHeadBench (talking heads generated from one image; scored with V-B only, before M1 and M2) 5.4% of fakes were flagged, about the false-alarm rate. Four well-known deepfakes from YouTube were all missed by the current face branch.
- The voice branch detects almost no commercial text-to-speech on DeepSpeak (2.9%).
- Cross-dataset results are far below in-domain results; on the newer out-of-domain sets the API video model is close to chance.
- The video models target face swap / reenactment. They are not designed for fully AI-generated (diffusion) video.
- V-B fakes are face swaps between FF++ identities only; detection drops on unseen tools (78.7%) and after GFPGAN enhancement (48.0%), and call compression nearly triples false alarms on real video.
- The audio branch's conservative threshold misses many out-of-domain fakes. Treat both branches as indicators, not proof; "no sign detected" does not mean a file is real.
- R1/R2 contain real clips only, and their realness cannot be verified absolutely. SocialDF labels come from the dataset authors; whether the audio was manipulated is unknown.
- Deepfake-Eval-2024 access was refused, so it was dropped.
- The inswapper and simswap models are marked non-commercial; V-B was trained on their outputs.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Preprocessing, training (`train*.py`, `audio_v2*.py`), evaluation (`evaluate.py`, `eval_vb.py`, `eval_ood.py`, `eval_realworld.py`), Grad-CAM, API (`api.py`, `api_core.py`), demo page (`static/index.html`) |
| `scripts/` | Manifest and subset building, face-swap generation for V-B, dataset download helpers, call-compression, API parity, latency, UI tests (Playwright) |
| `configs/` | Manifests and fixed test/train subsets (file names only), the R1–R4 lists (Commons titles, URLs and licenses) |
| `docs/protocol.md` | Frozen evaluation protocol and dated amendments |
| `reports/` | Per-video predictions, evaluation ledger, summaries, latency, training histories and logs |

Run any script with `--help` for its arguments.

## Not included

- **Datasets.** FaceForensics++, Celeb-DF v2, ASVspoof 2019 LA, In-the-Wild, MAVOS-DD, AV-Deepfake1M, LAV-DF, SocialDF, DeepSpeak v2, ASVspoof 5, DF40, Celeb-DF++, TalkingHeadBench and RIRS_NOISES must be obtained from their owners under their own terms. Commons clips can be re-downloaded with `scripts/collect_commons.py`. No videos, audio, face crops, generated face swaps, heatmaps or other derived images are in this repository.
- **Per-file lists and scores for AV-Deepfake1M, SocialDF, DeepSpeak v2, DF40 and Celeb-DF++**, and the scripts that download gated datasets, are kept private; only aggregate results are published.
- **Model weights.** Trained checkpoints (`*.pt`) are not published.
- **Third-party model files** expected under `models/`: MediaPipe `blaze_face_short_range.tflite` and `face_landmarker.task`, and `facebook/wav2vec2-base` (config + weights) in `models/wav2vec2-base/`, and the SyncNet weights from VGG Oxford.

## Running the API

Requires the checkpoints and model files above.

```bash
uvicorn api:app --app-dir src --port 8000
```

Open `http://localhost:8000/` for the demo page (Vietnamese) or `http://localhost:8000/docs` for the API.

- `POST /predict`: video file, first 20 seconds; uses V-B, M1 and M2 (3 seeds each). Returns the component scores, the verdict, per-frame scores and an optional Grad-CAM heatmap.
- `POST /predict_audio`: `.wav`/`.flac` or a video (audio extracted with ffmpeg); uses audio v2c seed 44 (layer 4), trims silence, returns a logit, spoof probability and label (EER threshold 6.8268), or `no_audio`.
- `POST /predict_sync`: lip-sync check with SyncNet, reference only.
- Every face and voice result also has a three-level `verdict`: `high_suspicion` (face: V-B ≥ 0.83425 or combined M1 + M2 score ≥ 2.36515; voice: logit ≥ 7.4202), `no_sign_detected`, or `inconclusive`.
- Files over 100 MB are rejected (HTTP 413).

Mean CPU time per video (23 December, 4 cores, 20 videos, outside Docker): face with Grad-CAM 12.2 s, lip sync 9.3 s, voice 0.5 s; peak memory about 4.8 GB. **The Dockerfile has not been updated for M1, M2 and SyncNet**, so run the API directly with `uvicorn api:app --app-dir src`. Results are for reference only and are not a forensic judgement.

## Environment

Python 3.14, PyTorch 2.11 (CUDA 12.8 for training, CPU in Docker). Pinned versions in `requirements.txt` (includes the PyTorch cu128 index), `requirements-api.txt` and `requirements-dev.txt`.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
```

## Use of AI tools

Claude (Anthropic) helped write part of the code. Gemini (Google) was only tested in a small side experiment (`scripts/gemini_pilot.py`) and is not part of the API here.

## Tests

```bash
python -m pytest tests -q
```

`tests/test_splits.py` needs no data: it checks that FF++ train/val/test identities are disjoint, that the manifests follow the official splits, and that the Celeb-DF test subset is fixed at 100 real + 100 fake. The API and regression tests are skipped automatically when the checkpoints, model files or datasets are not present.

## License

Code: MIT (see `LICENSE`). `src/syncnet_model.py` is taken from [syncnet_python](https://github.com/joonson/syncnet_python), Copyright (c) 2016-present Joon Son Chung, MIT License. Datasets and third-party models keep their own licenses.
