"""Audio v3, xu ly loi tat codec (docs/protocol.md muc 2026-11-26): ma hoa lai ngau nhien moi file am thanh DeepSpeak
train va kiem dinh qua dung mot codec (Opus 24/32/48/64 kbps hoac AAC 64/96/128 kbps, moi loai 50%, seed co dinh theo ten file),
giai ma ve 16 kHz mono, roi:
  feats    -> /mnt/d/audio_feats_v2/vc_ds_rc_<role>.npz (dac trung wav2vec2 nhu v2c) + reports/improve/ds_rc_stats_<role>.csv
  shortcut -> reports/improve/ds_rc_shortcut.csv: AUC kiem dinh cua mo hinh chi dung dac trung khong phai noi dung.
              Chi train audio v3 khi moi AUC < 0,75.
Khong cham test."""
import argparse, hashlib, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audio_v2 import ROOT, FD
from audio_common import trim
from eval_de24 import w2v_layers, SR
from ds_data import ds_videos, bounded_map

OPUS, AAC = [24, 32, 48, 64], [64, 96, 128]
SC_COLS = ['dur_trim', 'mod20', 'hf_ratio', 'rolloff95', 'flatness']


def pick(stem):
    h = int(hashlib.sha256(stem.encode()).hexdigest(), 16)
    return ('opus', OPUS[(h >> 1) % 4]) if h % 2 == 0 else ('aac', AAC[(h >> 1) % 3])


def recode(path, stem):
    codec, kb = pick(stem)
    enc = ['-c:a', 'libopus', '-b:a', f'{kb}k', '-f', 'ogg'] if codec == 'opus' else ['-c:a', 'aac', '-b:a', f'{kb}k', '-f', 'adts']
    a = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-ac', '1', '-ar', '48000' if codec == 'opus' else '16000', *enc, 'pipe:1'],
                       capture_output=True)
    if a.returncode or not a.stdout:
        return None, codec, kb
    b = subprocess.run(['ffmpeg', '-v', 'error', '-i', 'pipe:0', '-ac', '1', '-ar', str(SR), '-f', 'f32le', 'pipe:1'],
                       input=a.stdout, capture_output=True)
    w = np.frombuffer(b.stdout, np.float32).copy()
    return (w if b.returncode == 0 and len(w) >= 400 else None), codec, kb


def stats(w):
    t = trim(w); spec = np.abs(np.fft.rfft(w[:SR * 20] * np.hanning(min(len(w), SR * 20)))) ** 2
    f = np.fft.rfftfreq(min(len(w), SR * 20), 1 / SR)
    lo, hi = spec[f < 4000].sum() + 1e-12, spec[f >= 4000].sum()
    c = np.cumsum(spec) / (spec.sum() + 1e-12)
    n = min(len(w), SR * 20) // 512
    fr = np.abs(np.fft.rfft(w[:n * 512].reshape(n, 512) * np.hanning(512), axis=1)) ** 2 + 1e-12 if n else np.ones((1, 257))
    flat = float(np.mean(np.exp(np.mean(np.log(fr), axis=1)) / np.mean(fr, axis=1)))   # do phang pho trung binh theo khung
    ms = int(round(len(w) / SR * 1000))
    return dict(dur_trim=min(len(t) / SR, 4.0), mod20=ms % 20, hf_ratio=float(hi / lo),
                rolloff95=float(f[np.searchsorted(c, 0.95)]), flatness=float(flat))


def feats(role, limit=0):
    import torch
    from transformers import Wav2Vec2Model
    d = ds_videos(); d = d[d.role == role].sort_values('stem')
    if limit:
        d = d.head(limit)
    its = [(os.path.join(r.dir, 'audio.flac'), r.stem, int(r.acfg != 'real')) for r in d.itertuples()]
    m = Wav2Vec2Model.from_pretrained(os.path.join(ROOT, 'models', 'wav2vec2-base')).to('cuda').eval()
    X, y, ids, rows, t0 = [], [], [], [], time.time()
    with ThreadPoolExecutor(6) as ex:
        for i, (it, (w, codec, kb)) in enumerate(zip(its, bounded_map(ex, lambda t: recode(t[0], t[1]), its))):
            if w is None:
                continue
            X.append(w2v_layers(m, w, True, 'cuda').astype(np.float16)); y.append(it[2]); ids.append(it[1])
            rows.append(dict(stem=it[1], label=it[2], codec=codec, kbps=kb, **stats(w)))
            if (i + 1) % 1000 == 0:
                print(f'{role}: {i + 1}/{len(its)}  {(i + 1) / (time.time() - t0):.1f} file/s', flush=True)
    sfx = '_try' if limit else ''
    np.savez(os.path.join(FD, f'vc_ds_rc_{role}{sfx}.npz'), X=np.stack(X), y=np.array(y, np.int8), ids=np.array(ids))
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, 'reports', 'improve', f'ds_rc_stats_{role}{sfx}.csv'), index=False)
    print(f'XONG {role}: {len(X)}/{len(its)} file (gia {int(np.sum(y))}), {time.time() - t0:.0f}s', flush=True)


def shortcut(min4=False):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    tr = pd.read_csv(os.path.join(ROOT, 'reports', 'improve', 'ds_rc_stats_train.csv'))
    va = pd.read_csv(os.path.join(ROOT, 'reports', 'improve', 'ds_rc_stats_val.csv'))
    if min4:   # protocol 28/11: chi file co >= 4 s loi noi sau cat khoang lang
        tr, va = tr[tr.dur_trim >= 4.0], va[va.dur_trim >= 4.0]
    rows = []
    for name, mk in [('logistic', lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
                     ('random_forest', lambda: RandomForestClassifier(300, min_samples_leaf=5, random_state=0, n_jobs=4))]:
        for cols in [SC_COLS] + [[c] for c in SC_COLS]:
            clf = mk().fit(tr[cols], tr.label)
            rows.append(dict(model=name, features='+'.join(cols), val_auc=round(roc_auc_score(va.label, clf.predict_proba(va[cols])[:, 1]), 4)))
    out = pd.DataFrame(rows); out.to_csv(os.path.join(ROOT, 'reports', 'improve', f'ds_rc_shortcut{"_min4" if min4 else ""}.csv'), index=False)
    print(f'train {len(tr)} (gia {int(tr.label.sum())}), val {len(va)} (gia {int(va.label.sum())})'); print(out.to_string(index=False))
    print('KET LUAN:', 'AUC >= 0,75 -> KHONG train, hoi nguoi dung' if out.val_auc.max() >= 0.75 else 'moi AUC < 0,75 -> duoc train audio v3')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['feats', 'shortcut'])
    ap.add_argument('--roles', nargs='+', default=['train', 'val']); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--min4', action='store_true', help='protocol 28/11: chi file >= 4 s loi noi')
    a = ap.parse_args()
    if a.cmd == 'feats':
        for r in a.roles:
            feats(r, a.limit)
    else:
        shortcut(a.min4)
