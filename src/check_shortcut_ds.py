"""Kiem tra loi tat tren DeepSpeak da xu ly (docs/protocol.md muc 2026-11-24): chi dung dac trung KHONG phai noi dung
(so frame, do dai am thanh, do net Laplacian trung binh, dung luong JPEG trung binh cua 16 frame), train tren train, AUC tren kiem dinh.
Neu AUC >= 0,75: them tang cuong thu nho/phong to + nen JPEG (M1 va M2 da co san tang cuong nay tu dau).
  .venv/bin/python src/check_shortcut_ds.py   -> reports/improve/ds_shortcut.csv"""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
from ds_data import ds_videos

COLS = ['frames', 'audio_s', 'sharp', 'jpeg_kb']


def stats(d):
    jp = [os.path.join(d, f'f{k:02d}.jpg') for k in range(16)]
    sh = [cv2.Laplacian(cv2.imread(p, 0), cv2.CV_64F).var() for p in jp if os.path.exists(p)]
    kb = [os.path.getsize(p) / 1024 for p in jp if os.path.exists(p)]
    fr = int(cv2.VideoCapture(os.path.join(d, 'track.mp4')).get(cv2.CAP_PROP_FRAME_COUNT))
    a = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', os.path.join(d, 'audio.flac')],
                       capture_output=True, text=True).stdout.strip()
    return fr, float(a) if a else 0.0, float(np.mean(sh)), float(np.mean(kb))


def main():
    d = ds_videos(); d = d[d.role.isin(['train', 'val'])].reset_index(drop=True)
    with ThreadPoolExecutor(8) as ex:
        d[COLS] = list(ex.map(stats, d.dir))
    tr, va = d[d.role == 'train'], d[d.role == 'val']
    rows = []
    for name, clf in [('logistic', make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
                      ('random_forest', RandomForestClassifier(300, min_samples_leaf=5, random_state=0, n_jobs=4))]:
        for cols in [COLS] + [[c] for c in COLS]:
            clf.fit(tr[cols], tr.label); auc = roc_auc_score(va.label, clf.predict_proba(va[cols])[:, 1])
            rows.append(dict(model=name, features='+'.join(cols), val_auc=round(auc, 4)))
    out = pd.DataFrame(rows); out.to_csv(os.path.join(ROOT, 'reports', 'improve', 'ds_shortcut.csv'), index=False)
    print(f'train {len(tr)} video, val {len(va)} video'); print(out.to_string())
    print(d.groupby('engine')[COLS].median().round(2).to_string())
    print('KET LUAN:', 'AUC >= 0,75 -> co loi tat, can tang cuong' if out.val_auc.max() >= 0.75 else 'AUC < 0,75 -> khong dang ke')


if __name__ == '__main__':
    main()
