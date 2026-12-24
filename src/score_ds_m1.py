"""Cham M1 (3 seed) tren DeepSpeak theo video + kiem tra loi tat hinh (docs/protocol.md muc 2026-11-28). Chi kiem dinh.
  .venv/bin/python src/score_ds_m1.py   -> reports/improve/ds_m1_val_scores.csv, ds_m1_shortcut.csv"""
import os, sys
import cv2, numpy as np, pandas as pd, torch
from PIL import Image
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import get_transforms
from model import build_model
from ds_data import ds_videos
from check_shortcut_ds import stats as sc_stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def frames(d):
    for k in range(6):
        try:
            return [Image.open(os.path.join(d, f'f{i:02d}.jpg')).convert('RGB') for i in range(16) if os.path.exists(os.path.join(d, f'f{i:02d}.jpg'))]
        except OSError:
            import time; time.sleep(2 ** k)
    raise OSError(d)


@torch.no_grad()
def main():
    dev = 'cuda'; tf = get_transforms(train=False)
    va = ds_videos(); va = va[va.role == 'val'].sort_values('stem').reset_index(drop=True)
    nets = []
    for s in (42, 43, 44):
        m = build_model(pretrained=False); ck = torch.load(f'checkpoints_ds_m1_s{s}/best_effnet_b0.pt', map_location='cpu', weights_only=False)
        m.load_state_dict(ck['model_state_dict']); nets.append(m.to(dev).eval())
    P = []
    for i, d in enumerate(va.dir):
        x = torch.stack([tf(f) for f in frames(d)]).to(dev)
        with torch.amp.autocast('cuda'):
            P.append([torch.sigmoid(n(x).float().squeeze(1)).mean().item() for n in nets])
        if (i + 1) % 500 == 0:
            print(f'{i + 1}/{len(va)}', flush=True)
    P = np.array(P); va[['m1_s42', 'm1_s43', 'm1_s44']] = P; va['m1'] = P.mean(1)
    va[['jpeg_kb', 'sharp']] = [sc_stats(d)[3:1:-1] for d in va.dir]   # stats -> (frames, audio_s, sharp, jpeg_kb)
    va.drop(columns=['dir']).to_csv(os.path.join(ROOT, 'reports', 'improve', 'ds_m1_val_scores.csv'), index=False)
    rows = [dict(test='AUC M1 (ghep 3 seed)', value=roc_auc_score(va.label, va.m1))]
    for s in (42, 43, 44):
        rows.append(dict(test=f'AUC M1 s{s}', value=roc_auc_score(va.label, va[f'm1_s{s}'])))
    for c in ['jpeg_kb', 'sharp']:
        for lab, nm in [(0, 'that'), (1, 'gia')]:
            g = va[va.label == lab]; rows.append(dict(test=f'Spearman m1~{c} ({nm})', value=spearmanr(g.m1, g[c]).correlation))
        q = pd.qcut(va[c], 5, labels=False, duplicates='drop')
        for b in sorted(q.unique()):
            g = va[q == b]
            if g.label.nunique() == 2:
                rows.append(dict(test=f'AUC M1 trong nhom {c} phan vi {b + 1}/5 (n={len(g)}, gia {int(g.label.sum())})', value=roc_auc_score(g.label, g.m1)))
    tr = ds_videos(); tr = tr[tr.role == 'train']
    sc = pd.read_csv(os.path.join(ROOT, 'reports', 'improve', 'ds_m1_train_sc.csv')) if os.path.exists(os.path.join(ROOT, 'reports', 'improve', 'ds_m1_train_sc.csv')) else None
    if sc is None:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(8) as ex:
            st = list(ex.map(sc_stats, tr.dir))
        sc = pd.DataFrame({'label': tr.label.values, 'sharp': [s[2] for s in st], 'jpeg_kb': [s[3] for s in st]})
        sc.to_csv(os.path.join(ROOT, 'reports', 'improve', 'ds_m1_train_sc.csv'), index=False)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(sc[['jpeg_kb', 'sharp']], sc.label)
    rows.append(dict(test='AUC chi [jpeg_kb, sharp] (logistic, fit train)', value=roc_auc_score(va.label, clf.predict_proba(va[['jpeg_kb', 'sharp']])[:, 1])))
    out = pd.DataFrame(rows); out['value'] = out.value.round(4)
    out.to_csv(os.path.join(ROOT, 'reports', 'improve', 'ds_m1_shortcut.csv'), index=False); print(out.to_string(index=False))


if __name__ == '__main__':
    main()
