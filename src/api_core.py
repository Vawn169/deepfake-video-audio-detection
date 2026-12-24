import base64, os, subprocess, sys, time
import cv2, numpy as np, soundfile as sf, torch, torch.nn as nn
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from preprocess import make_detector, crop_face
from dataset import get_transforms
from model import build_model
from audio_common import SR, MAXLEN, trim

# 19/11: video = trung binh 3 seed V-B (mean16|ens), chon tren val da mien (reports/improve/chosen.json, docs/protocol.md muc 2026-11-18/19)
CKPTS = [os.path.join(ROOT, f'checkpoints_video_vb_s{s}', 'best_effnet_b0.pt') for s in (42, 43, 44)]
CKPT = CKPTS[-1]         # vb_s44: dung cho Grad-CAM (CAM_SCALE hieu chinh tren s44)
THRESH = 0.4952          # EER da mien tren val cua ensemble (chosen.json thr_eer; cu vb_s44: 0.6697)
THRESH_FPR5 = 0.7976     # bao nham 5% da mien tren val cua ensemble (chosen.json thr_fpr5; cu vb_s44: 0.7163)
CAM_SCALE = 1.4794        # Grad-CAM: phan vi 95 max CAM tho, frame gia nghi ngo cao FF++ Val (scripts/calib_cam.py, reports/cam_scale.json)
N_FRAMES, MARGIN, SIZE = 16, 0.3, 224
MIN_FRAMES = 4           # so frame co mat toi thieu de cham diem (lua chon cua nguoi viet, chua kiem chung)

AUDIO_CKPT = os.path.join(ROOT, 'checkpoints_audio_v2c_s44', 'best_mlp.pt')   # chon theo validation (docs/protocol.md, muc 2026-11-17)
AUDIO_THRESH_FPR5 = 7.4202   # logit bao nham 5% tren bona fide ASVspoof dev sach + dev nhieu (v2c_s44)
W2V_DIR = os.path.join(ROOT, 'models', 'wav2vec2-base')                   # chep tu cache HF, khong tai khi chay
MIN_SAMPLES = 400           # wav2vec2 can toi thieu 400 mau (25 ms) de ra 1 frame
READ_SECONDS = 60           # doc toi da 60 giay de cat im lang tren ca doan, roi moi lay 4 giay (nhu audio_v2.py)
SYNC_CKPT = os.path.join(ROOT, 'models', 'syncnet', 'syncnet_v2.model')   # VGG Oxford, nghien cuu (docs/protocol.md buoc 3)
SYNC_THRESH = -5.2003       # fconf_min <= nguong: khop moi kem bat thuong (phan vi 5% video that kiem dinh, protocol 2026-11-20)
AUDIO_EXT = {'.wav', '.flac'}
VIDEO_EXT = {'.mp4', '.mov', '.avi', '.mkv', '.webm'}


class Engine:
    # 9/12: video = bo ket hop V-B + M1 + M2 (src/combo_core.py, configs/combo_api.json; docs/protocol.md muc 2026-12-09 "Tich hop").
    # extract_frames/THRESH/THRESH_FPR5 cu giu lai cho script cu, predict khong dung nua.
    def __init__(self, num_threads=4, device='cpu'):
        from combo_core import Combo
        torch.set_num_threads(num_threads)
        self.combo = Combo(device)
        self.models = self.combo.vb
        self.model = self.models[-1]   # V-B s44 cho Grad-CAM (CAM_SCALE hieu chinh tren s44)
        if device != 'cpu':
            self.model = build_model(pretrained=False)
            self.model.load_state_dict(torch.load(CKPT, map_location='cpu', weights_only=False)['model_state_dict']); self.model.eval()
        self.version = 'combo-vb_ens3+m1_ens3+m2_ens3-chon30.11'
        self.tf = get_transforms(train=False)
        self.detector = make_detector(os.path.join(ROOT, 'models', 'blaze_face_short_range.tflite'))
        self.landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=os.path.join(ROOT, 'models', 'face_landmarker.task')),
            num_faces=1))

    def extract_frames(self, path):
        """Giong preprocess.process_video nhung giu trong bo nho; JPEG 95 de khop anh luc huan luyen."""
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            return [], 0
        idxs = [int(i * (total - 1) / (N_FRAMES - 1)) for i in range(N_FRAMES)]
        out, read = [], 0
        for k, idx in enumerate(idxs):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            read += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = self.detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if not res.detections:
                continue
            best = max(res.detections, key=lambda d: d.categories[0].score)
            face = crop_face(frame, best, MARGIN, SIZE)
            if face is None:
                continue
            _, buf = cv2.imencode('.jpg', face, [cv2.IMWRITE_JPEG_QUALITY, 95])
            out.append((k, cv2.imdecode(buf, cv2.IMREAD_COLOR)))
        cap.release()
        return out, read

    def has_face(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        r = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        return bool(r.face_landmarks)

    def _tensor(self, bgr):
        return self.tf(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

    def gradcam(self, bgr):
        store = {}
        h = self.model.features[-1].register_forward_hook(lambda m, i, o: store.update(act=o))
        x = self._tensor(bgr).unsqueeze(0)
        with torch.enable_grad():
            logit = self.model(x).squeeze(1)
            act = store['act']
            grad = torch.autograd.grad(logit[0], act)[0][0]
        h.remove()
        w = grad.mean(dim=(1, 2))
        cam = torch.relu((w[:, None, None] * act[0].detach()).sum(0)).numpy()
        # 19/11: thang co dinh thay cho cam/cam.max() (docs/protocol.md): tin hieu yeu thi gan trong suot, khong bi keo len do dam
        cam = np.clip(cv2.resize(cam / CAM_SCALE, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR), 0, 1)
        heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(cv2.resize(bgr, (SIZE, SIZE)), 0.55, heat, 0.45, 0)   # phu mau kieu cu (nen xanh tim), nguoi dung chon
        _, buf = cv2.imencode('.jpg', overlay, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return base64.b64encode(buf.tobytes()).decode()

    def predict(self, path, verify_face=True, heatmap=True):
        """verify_face giu cho tuong thich; duong ong ket hop khong loc frame bang landmark (giong luc cham val)."""
        from combo_core import inputs, to_bgr, Combo
        t0 = time.time()
        faces, mouth, info = inputs(path, self.detector)
        cfg = Combo.decide
        base = {'model_version': self.version, 'threshold': None, 'threshold_fpr5': None,
                'frames_read': info['frames_read'], 'frames_with_detection': info['frames_with_detection'], 'frames_used': 0}
        if info['status'] == 'unreadable':   # 17/11: file hong / khong giai ma duoc thi bao rieng, khong nham la 'it mat'
            base.update(status='unreadable', score=None, label=None, verdict='inconclusive',
                        note='Khong doc duoc frame nao tu file (file hong hoac dinh dang khong ho tro), khong cham diem.',
                        processing_seconds=round(time.time() - t0, 3))
            return base
        if info['status'] != 'ok':
            base.update(status='no_reliable_face', score=None, label=None, verdict='inconclusive',
                        note=f"Khong tim duoc khuon mat on dinh ({info.get('reason', '')}), khong cham diem.",
                        processing_seconds=round(time.time() - t0, 3))
            return base
        s = self.combo.score(faces, mouth); c = cfg(s)
        probs = s['vb_frames']; best = int(np.argmax(probs))
        base.update(status='ok', score=round(s['vb'], 4), threshold=round(c['T_vb'], 4), threshold_fpr5=round(c['T_vb'], 4),
                    frames_used=len(faces), label='fake' if c['fake'] else 'real',
                    verdict='high_suspicion' if c['fake'] else 'no_sign_detected',
                    combo={'vb': round(s['vb'], 4), 'm1': round(s['m1'], 6), 'm2': round(s['m2'], 4), 'z_m1': round(c['z_m1'], 4),
                           'z_m2': round(c['z_m2'], 4), 'new_score': round(c['new_score'], 4), 'T_vb': round(c['T_vb'], 4),
                           'T_new': round(c['T_new'], 4), 'triggered_by': c['triggered_by']},
                    frame_scores=[{'frame': k, 'time_s': round(i / 25, 2), 'prob_fake': round(float(p), 4)} for k, (i, p) in enumerate(zip(info['frame_index'], probs))],
                    best_frame=best,
                    note='Bo ket hop V-B + M1 + M2 (nguong chon tren val, bao nham ~5%). Ket qua chi mang tinh tham khao.')
        if heatmap:   # 19/11: hien cho moi video duoc cham (nguoi dung yeu cau); thang co dinh nen diem thap gan nhu trong suot
            base['heatmap_jpeg_base64'] = self.gradcam(to_bgr(faces[best]))
        base['processing_seconds'] = round(time.time() - t0, 3)
        return base


class AudioEngine:
    def __init__(self):
        from transformers import Wav2Vec2Model
        c = torch.load(AUDIO_CKPT, map_location='cpu', weights_only=False)
        self.mlp = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 1))
        self.mlp.load_state_dict(c['state'])
        self.mlp.eval()
        self.layer, self.thresh = int(c['layer']), float(c['threshold'])   # nguong EER tren dev, tinh tren logit
        self.mean, self.std = c['mean'].astype(np.float32), c['std'].astype(np.float32)
        self.w2v = Wav2Vec2Model.from_pretrained(W2V_DIR).eval()
        self.trim = bool(c.get('trim'))   # checkpoint v2 hoc tren am thanh da cat im lang
        self.version = f"w2v2base-L{self.layer}-mlp-{os.path.basename(os.path.dirname(AUDIO_CKPT)).replace('checkpoints_', '')}-epoch{c['epoch']}"

    @staticmethod
    def _ffmpeg(path):
        """Tach/chuyen ve mono 16 kHz float32. Tra None neu file khong co track am thanh."""
        probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a', '-show_entries', 'stream=index',
                                '-of', 'csv=p=0', path], capture_output=True, text=True)
        if probe.returncode != 0:
            raise ValueError('ffprobe khong doc duoc file')
        if not probe.stdout.strip():
            return None
        r = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vn', '-ac', '1', '-ar', str(SR),
                            '-t', str(READ_SECONDS), '-f', 'f32le', 'pipe:1'], capture_output=True)
        if r.returncode != 0:
            raise ValueError('ffmpeg khong tach duoc am thanh')
        return np.frombuffer(r.stdout, dtype=np.float32)

    def load_wave(self, path, ext):
        """File wav/flac mono 16 kHz doc truc tiep nhu luc danh gia; con lai qua ffmpeg."""
        if ext in AUDIO_EXT:
            info = sf.info(path)
            if info.samplerate == SR and info.channels == 1:
                w, _ = sf.read(path, dtype='float32', frames=READ_SECONDS * SR)
                return w, 'audio_file', False
            return self._ffmpeg(path), 'audio_file', True
        return self._ffmpeg(path), 'video', True

    def predict(self, path, ext):
        t0 = time.time()
        w, source, converted = self.load_wave(path, ext)
        base = {'model_version': self.version, 'threshold_logit': round(self.thresh, 4),
                'threshold_logit_fpr5': AUDIO_THRESH_FPR5, 'silence_trimmed': self.trim,
                'source': source, 'converted_by_ffmpeg': converted}
        if w is not None and self.trim:
            w = trim(w)
        if w is None or len(w) < MIN_SAMPLES:
            base.update(status='no_audio', score=None, label=None, verdict='inconclusive',
                        audio_seconds_used=0.0 if w is None else round(len(w) / SR, 3),
                        note='Khong co am thanh (hoac qua ngan), khong cham diem.',
                        processing_seconds=round(time.time() - t0, 3))
            return base
        w = w[:MAXLEN]
        w = (w - w.mean()) / np.sqrt(w.var() + 1e-7)
        with torch.inference_mode():
            hs = self.w2v(torch.from_numpy(w).unsqueeze(0), output_hidden_states=True).hidden_states
            x = (hs[self.layer][0].mean(0).numpy() - self.mean) / self.std
            logit = float(self.mlp(torch.from_numpy(x).unsqueeze(0)).squeeze())
        base.update(status='ok', score=round(float(1 / (1 + np.exp(-logit))), 4), logit=round(logit, 4),
                    label='spoof' if logit >= self.thresh else 'bonafide',
                    verdict='high_suspicion' if logit >= AUDIO_THRESH_FPR5 else 'no_sign_detected',
                    audio_seconds_used=round(len(w) / SR, 3),
                    note=('Train tren ASVspoof 2019 LA, MAVOS-DD, LAV-DF. Nguong de dat: it bao nham giong that nhung bo sot nhieu giong gia '
                          'ngoai mien; chi mang tinh tham khao.'),
                    processing_seconds=round(time.time() - t0, 3))
        return base


class SyncEngine:
    """The "Khop moi" (20/11): SyncNet fconf_min nhu sync_scores.py, chi tham khao, khong doi ket luan hinh/tieng."""
    def __init__(self):
        from syncnet_model import S
        self.net = S(); self.net.load_state_dict(torch.load(SYNC_CKPT, map_location='cpu', weights_only=True)); self.net.eval()
        self.detector = make_detector(os.path.join(ROOT, 'models', 'blaze_face_short_range.tflite'))
        self.version = 'syncnet_v2-fconf_min'

    def predict(self, path):
        from sync_core import load, score, MAX_S
        t0 = time.time()
        base = {'model_version': self.version, 'threshold': SYNC_THRESH, 'seconds_analysed_max': MAX_S}
        data, info = load(self.detector, path)
        s = score(self.net, *data, 'cpu') if data is not None else None
        if s is None:
            st = info if data is None else 'short'
            base.update(status=st, verdict='inconclusive', fconf_min=None)
        else:
            base.update(status='ok', fconf_min=round(s['fconf_min'], 4), worst_time_s=s['fconf_min_t'], offset_frames=s['offset'],
                        confidence=round(s['conf'], 4), frames=s['n_frames'], face_fraction=round(info, 3),
                        verdict='poor_sync' if s['fconf_min'] <= SYNC_THRESH else 'no_anomaly')
        base['processing_seconds'] = round(time.time() - t0, 2)
        return base
