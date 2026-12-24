"""Audio v4 trong API (docs/protocol.md muc 2026-12-11): trung binh logit 3 seed checkpoints_audio_v4_s{42,43,44},
nguong trong configs/audio_api.json (tinh tren val bang scripts/audio_parity.py thr). Doc file giong api_core.AudioEngine (v2c)."""
import json, os, time
import numpy as np, torch, torch.nn as nn

from api_core import ROOT, W2V_DIR, MIN_SAMPLES, AudioEngine
from audio_common import SR, MAXLEN, trim

CKPTS = [os.path.join(ROOT, f'checkpoints_audio_v4_s{s}', 'best_mlp.pt') for s in (42, 43, 44)]
CFG = os.path.join(ROOT, 'configs', 'audio_api.json')


def load_mlps():
    cs = [torch.load(p, map_location='cpu', weights_only=False) for p in CKPTS]
    assert len({int(c['layer']) for c in cs}) == 1 and all(np.array_equal(c['mean'], cs[0]['mean']) and np.array_equal(c['std'], cs[0]['std']) for c in cs)
    nets = []
    for c in cs:
        n = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 1)); n.load_state_dict(c['state']); n.eval(); nets.append(n)
    return cs, nets


class AudioEngineV4(AudioEngine):
    def __init__(self, device='cpu'):
        from transformers import Wav2Vec2Model
        cs, self.mlps = load_mlps()
        self.layer = int(cs[0]['layer']); self.trim = all(bool(c.get('trim')) for c in cs)
        self.mean, self.std = cs[0]['mean'].astype(np.float32), cs[0]['std'].astype(np.float32)
        cfg = json.load(open(CFG)); self.thresh, self.thresh_fpr5 = float(cfg['T_label']), float(cfg['T_fpr5'])
        self.device = device
        self.w2v = Wav2Vec2Model.from_pretrained(W2V_DIR).to(device).eval()
        self.version = f"w2v2base-L{self.layer}-mlp-audio_v4_ens3-epoch{'.'.join(str(c['epoch']) for c in cs)}"

    def score_wave(self, w):
        """w da cat im lang -> (logit ensemble, logit tung seed). Giong eval_de24.w2v_layers + mlp_logit."""
        w = w[:MAXLEN]; w = (w - w.mean()) / np.sqrt(w.var() + 1e-7)
        cuda = self.device != 'cpu'
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled=cuda):
            hs = self.w2v(torch.from_numpy(w.astype(np.float32)).unsqueeze(0).to(self.device), output_hidden_states=True).hidden_states
        f = hs[self.layer][0].float().mean(0).cpu().numpy()
        if cuda:
            f = f.astype(np.float16).astype(np.float32)   # dac trung val luu fp16
        x = torch.from_numpy((f - self.mean) / self.std).float().unsqueeze(0)
        with torch.no_grad():
            per = [float(n(x).squeeze()) for n in self.mlps]
        return float(np.mean(per)), per

    def predict(self, path, ext):
        t0 = time.time()
        w, source, converted = self.load_wave(path, ext)
        base = {'model_version': self.version, 'threshold_logit': round(self.thresh, 4),
                'threshold_logit_fpr5': round(self.thresh_fpr5, 4), 'silence_trimmed': self.trim,
                'source': source, 'converted_by_ffmpeg': converted}
        if w is not None and self.trim:
            w = trim(w)
        if w is None or len(w) < MIN_SAMPLES:
            base.update(status='no_audio', score=None, label=None, verdict='inconclusive',
                        audio_seconds_used=0.0 if w is None else round(len(w) / SR, 3),
                        note='Khong co am thanh (hoac qua ngan), khong cham diem.',
                        processing_seconds=round(time.time() - t0, 3))
            return base
        logit, per = self.score_wave(w)
        base.update(status='ok', score=round(float(1 / (1 + np.exp(-logit))), 4), logit=round(logit, 4),
                    logit_seeds=[round(p, 4) for p in per],
                    label='spoof' if logit >= self.thresh else 'bonafide',
                    verdict='high_suspicion' if logit >= self.thresh_fpr5 else 'no_sign_detected',
                    audio_seconds_used=round(min(len(w), MAXLEN) / SR, 3),
                    note=('Trung binh 3 seed audio v4. Train tren ASVspoof 2019 LA, ASVspoof 5, MAVOS-DD, LAV-DF, DeepSpeak (ma hoa lai). '
                          'Nguong bao nham 5% tren giong that ASVspoof dev; chi mang tinh tham khao.'),
                    processing_seconds=round(time.time() - t0, 3))
        return base
