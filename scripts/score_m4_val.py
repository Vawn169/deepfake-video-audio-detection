"""Phan B muc 2026-12-12: diem M4 (3 seed) tren 5 mien val, cung track.mp4 va cach cham nhu M2 trong score_combo_val.py
(toi da 4 doan deu, trung binh logit doan, trung binh 3 seed). Khong cham test.
  .venv/bin/python scripts/score_m4_val.py [--limit N] -> reports/improve/combo_val_scores_m4.csv (= combo_val_scores.csv + cot m4)"""
import argparse, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src'))
import train_ds_m2 as M2
import train_ds_m4 as M4
from ds_data import bounded_map
from train_ds_m3 import KIND

IMP = os.path.join(ROOT, 'reports', 'improve'); SEEDS = (42, 43, 44)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    seeds = [s for s in SEEDS if os.path.exists(os.path.join(ROOT, f'checkpoints_ds_m4_s{s}', 'DONE'))] if not a.limit else \
            [s for s in SEEDS if os.path.exists(os.path.join(ROOT, f'checkpoints_ds_m4_s{s}', 'best_r2p1d.pt'))]
    assert a.limit or len(seeds) == 3, f'M4 chua xong 3 seed: {seeds}'
    d = pd.read_csv(os.path.join(IMP, 'combo_val_scores.csv'), dtype={'key': str})
    if a.limit:
        d = d.groupby('set', sort=False).head(a.limit).reset_index(drop=True)
    nets = []
    for s in seeds:
        m = M2.build(); m.load_state_dict(torch.load(os.path.join(ROOT, f'checkpoints_ds_m4_s{s}', 'best_r2p1d.pt'), map_location='cpu', weights_only=False)['model_state_dict'])
        nets.append(m.to('cuda').eval())
    cols = {c: np.full(len(d), np.nan) for c in ['m4'] + [f'm4_s{s}' for s in SEEDS]}
    idx = list(d.index[d.status == 'ok']); t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        for j, (i, face) in enumerate(zip(idx, bounded_map(ex, M4.read_face, [os.path.join(d.dir[i], 'track.mp4') for i in idx]))):
            if len(face):
                cl = torch.stack([M2.to_tensor(M2.pad(face[s0:s0 + M2.T])) for s0 in M2.starts(len(face), M2.NCLIP)]).to('cuda')
                with torch.autocast('cuda'):
                    z = [float(n(cl).float().mean()) for n in nets]
                for s, v in zip(seeds, z):
                    cols[f'm4_s{s}'][i] = v
                cols['m4'][i] = float(np.mean(z))
            if (j + 1) % 500 == 0:
                print(f'm4: {j + 1}/{len(idx)}  {(j + 1) / (time.time() - t0):.1f} video/s', flush=True)
    for c, v in cols.items():
        d[c] = v
    dst = os.path.join(IMP, f'combo_val_scores_m4{"_try" if a.limit else ""}.csv'); d.to_csv(dst, index=False)
    print(f'XONG {len(d)} video, {time.time() - t0:.0f}s -> {dst}')
    for n, g in d.groupby('set'):
        h = g[g.m4.notna()]
        if h.yv.nunique() == 2:
            print(f'{n}: AUC m4 {roc_auc_score(h.yv, h.m4):.4f} | m2 {roc_auc_score(h.yv, h.m2):.4f}')
    g = d[(d.set == 'ds_val') & d.m4.notna()]; real = g[g.yv == 0]
    for k in ('face-swap', 'lip-sync', 'avatar'):
        f = g[(g.yv == 1) & (g.group.map(KIND) == k)]
        if len(f):
            y = np.r_[np.ones(len(f)), np.zeros(len(real))]
            print(f'DS val {k}: AUC m4 {roc_auc_score(y, np.r_[f.m4, real.m4]):.4f} | m2 {roc_auc_score(y, np.r_[f.m2, real.m2]):.4f}')


if __name__ == '__main__':
    main()
