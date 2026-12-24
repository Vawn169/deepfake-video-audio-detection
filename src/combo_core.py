"""Bo ket hop V-B + M1 + M2 cho API (docs/protocol.md muc 2026-12-09 "Tich hop ..."). Duong ong giong het luc cham val:
preprocess_ds (cat mat) + score_combo_val (cham). Nguong va hang so chuan hoa doc tu configs/combo_api.json, khong chon lai."""
import io, json, os, subprocess, sys, tempfile
import cv2, numpy as np, torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import preprocess_ds as P
import train_ds_m2 as M2
from dataset import get_transforms
from model import build_model

CFG = json.load(open(os.path.join(ROOT, 'configs', 'combo_api.json')))
SEEDS = (42, 43, 44)
VB = 'checkpoints_video_vb_s{s}/best_effnet_b0.pt'
M1 = 'checkpoints_ds_m1_s{s}/best_effnet_b0.pt'
M2C = 'checkpoints_ds_m2_s{s}/best_r2p1d.pt'


def inputs(path, det):
    """Video -> (16 anh mat JPEG 95 (bytes), chuoi mieng (T,112,112,3) sau H.264, info). Ham thuan, chay duoc trong process con.
    Giong preprocess_ds.work: 20 s dau, 25 fps, hop mat lam muot, le 0,3, 224 px; track crf 18 roi doc lai nhu M2.read_mouth."""
    try:
        frames = P.decode(path)
    except (ValueError, IndexError):   # ffprobe khong doc duoc kich thuoc (file hong / khong phai video)
        return None, None, dict(frames_read=0, frames_with_detection=0, status='unreadable')
    n = len(frames)
    info = dict(frames_read=int(n), frames_with_detection=0)
    if n == 0:
        return None, None, dict(info, status='unreadable')
    if n < P.N:
        return None, None, dict(info, status='no_reliable_face', reason=f'qua it frame ({n})')
    bx, ndet = P.boxes(frames, det); info['frames_with_detection'] = int(ndet)
    if bx is None:
        return None, None, dict(info, status='no_reliable_face', reason='khong thay mat')
    blank = np.zeros((P.SIZE, P.SIZE, 3), np.uint8)
    crops = [c if c is not None else blank for c in (P.crop(f, b) for f, b in zip(frames, bx))]
    del frames
    idx = [int(k * (n - 1) / (P.N - 1)) for k in range(P.N)]
    faces = [cv2.imencode('.jpg', crops[i], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes() for i in idx]   # JPEG bytes, giai ma bang PIL nhu luc cham val
    with tempfile.TemporaryDirectory() as td:
        tp = os.path.join(td, 'track.mp4')
        enc = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{P.SIZE}x{P.SIZE}',
                              '-r', str(P.FPS), '-i', '-', '-c:v', 'libx264', '-crf', '18', '-preset', 'veryfast',
                              '-pix_fmt', 'yuv420p', tp], input=np.stack(crops).tobytes(), capture_output=True)
        if enc.returncode:
            raise RuntimeError('ghi track loi: ' + enc.stderr.decode()[:100])
        mouth = M2._read_mouth(tp)
    return faces, mouth, dict(info, status='ok', frame_index=idx)


class Combo:
    def __init__(self, device='cpu'):
        self.dev = device; self.tf = get_transforms(train=False)
        self.vb, self.m1 = self._effnets(VB), self._effnets(M1)
        self.m2 = []
        for s in SEEDS:
            m = M2.build(); m.load_state_dict(torch.load(os.path.join(ROOT, M2C.format(s=s)), map_location='cpu', weights_only=False)['model_state_dict'])
            self.m2.append(m.to(device).eval())

    def _effnets(self, pat):
        nets = []
        for s in SEEDS:
            m = build_model(pretrained=False)
            m.load_state_dict(torch.load(os.path.join(ROOT, pat.format(s=s)), map_location='cpu', weights_only=False)['model_state_dict'])
            nets.append(m.to(self.dev).eval())
        return nets

    @torch.no_grad()
    def score(self, faces, mouth):
        """-> dict diem nhu score_combo_val (vb, m1: TB sigmoid 16 frame roi TB 3 seed; m2: TB logit 4 doan roi TB 3 seed),
        kem xac suat V-B tung frame (TB 3 seed) cho bieu do va Grad-CAM."""
        ac = torch.autocast(self.dev) if self.dev == 'cuda' else torch.autocast('cpu', enabled=False)
        x = torch.stack([self.tf(Image.open(io.BytesIO(b)).convert('RGB')) for b in faces]).to(self.dev)
        out = {}
        with ac:
            pv = torch.stack([torch.sigmoid(n(x).squeeze(1)).float() for n in self.vb])        # (3, 16)
            pm = torch.stack([torch.sigmoid(n(x).squeeze(1)).float() for n in self.m1])
        out['vb_seeds'] = [float(v) for v in pv.mean(1)]; out['vb'] = float(np.mean(out['vb_seeds']))
        out['m1_seeds'] = [float(v) for v in pm.mean(1)]; out['m1'] = float(np.mean(out['m1_seeds']))
        out['vb_frames'] = pv.mean(0).cpu().numpy()
        if len(mouth):
            cl = torch.stack([M2.to_tensor(M2.pad(mouth[s0:s0 + M2.T])) for s0 in M2.starts(len(mouth), M2.NCLIP)]).to(self.dev)
            with ac:
                z = [float(n(cl).float().mean()) for n in self.m2]
            out['m2_seeds'] = z; out['m2'] = float(np.mean(z))
        else:
            out['m2'] = float('nan')
        return out

    @staticmethod
    def decide(s):
        """Co gia theo cau hinh dong bang: V-B >= T_vb HOAC TB(z M1, z M2) >= T_new (z chuan hoa theo video that DS val)."""
        p = min(max(s['m1'], 1e-6), 1 - 1e-6)
        z1 = (np.log(p / (1 - p)) - CFG['m1_logit_mean']) / CFG['m1_logit_std']
        z2 = (s['m2'] - CFG['m2_mean']) / CFG['m2_std']
        zs = [z for z in (z1, z2) if np.isfinite(z)]
        new = float(np.mean(zs)) if zs else float('-inf')
        hit_vb, hit_new = s['vb'] >= CFG['T_vb'], new >= CFG['T_new']
        return dict(z_m1=float(z1), z_m2=float(z2), new_score=new, T_vb=CFG['T_vb'], T_new=CFG['T_new'],
                    triggered_by=[k for k, h in (('vb', hit_vb), ('m1+m2', hit_new)) if h], fake=bool(hit_vb or hit_new))


def to_bgr(jpeg):
    return cv2.cvtColor(np.array(Image.open(io.BytesIO(jpeg)).convert('RGB')), cv2.COLOR_RGB2BGR)
