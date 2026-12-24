"""Audio v3 (docs/protocol.md muc 2026-11-24): cong thuc v2c (src/audio_v2c.py: chon tang, MLP 3 seed, chon epoch + nguong tren
kiem dinh gop) + am thanh DeepSpeak train (audio.flac da xu ly, 16 kHz, 20 s dau). Nhan: gia khi audio-config la giong TTS
(elevenlabs, playht, speechify); that khi video that hoac audio-config = real. Kiem dinh them DeepSpeak val (34 nguoi).
Doc nhu luc test (cat im lang, 4 giay dau), khong augmentation cho dac trung moi (nhu v2c).
  feats   -> /mnt/d/audio_feats_v2/vc_ds_train.npz, vc_ds_val.npz
  train   -> checkpoints_audio_v3_s{42,43,44}/best_mlp.pt, reports/audio_v3_*.csv"""
import argparse, collections, csv, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, torch.nn as nn
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audio_v2 import ROOT, FD, EPOCHS, BATCH, LR, load, eer_thr
from audio_v2c import loadvc
from eval_de24 import load_audio, w2v_layers
from ds_data import ds_videos, bounded_map


def feats(role, limit=0):
    from transformers import Wav2Vec2Model
    d = ds_videos(); d = d[d.role == role].sort_values('stem')
    if limit:
        d = d.head(limit)
    its = [(os.path.join(r.dir, 'audio.flac'), r.stem, int(r.acfg != 'real')) for r in d.itertuples()]
    m = Wav2Vec2Model.from_pretrained(os.path.join(ROOT, 'models', 'wav2vec2-base')).to('cuda').eval()
    X, y, ids, skip, t0 = [], [], [], [], time.time()
    with ThreadPoolExecutor(6) as ex:
        for i, (it, w) in enumerate(zip(its, bounded_map(ex, lambda t: load_audio(t[0]), its))):
            if w is None:
                skip.append(it[1]); continue
            X.append(w2v_layers(m, w, True, 'cuda').astype(np.float16)); y.append(it[2]); ids.append(it[1])
            if (i + 1) % 1000 == 0:
                print(f'{role}: {i + 1}/{len(its)}  {(i + 1) / (time.time() - t0):.1f} file/s', flush=True)
    out = os.path.join(FD, f'vc_ds_{role}{"_try" if limit else ""}.npz')
    np.savez(out, X=np.stack(X), y=np.array(y, np.int8), ids=np.array(ids))
    print(f'XONG {role}: {len(X)} file (gia {int(np.sum(y))}), bo {len(skip)} khong co tieng {skip[:3]}, {time.time() - t0:.0f}s -> {out}', flush=True)


def load_ds_rc(role):
    """Protocol 26/11 + 28/11: dac trung DeepSpeak da ma hoa lai Opus/AAC, chi file >= 4 s loi noi sau cat khoang lang."""
    import pandas as pd
    z = np.load(os.path.join(FD, f'vc_ds_rc_{role}.npz')); st = pd.read_csv(os.path.join(ROOT, 'reports', 'improve', f'ds_rc_stats_{role}.csv'))
    assert list(st.stem.astype(str)) == [str(i) for i in z['ids']]
    m = (st.dur_trim >= 4.0).to_numpy()
    return z['X'][m].astype('float32'), z['y'][m]


def train():
    parts = [load('train', False), load('train', True), loadvc('mavos_train'), loadvc('lavdf_train'), load_ds_rc('train')]
    Xa, ya = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    vals = [load('dev', False), load('dev', True)]
    nv = [loadvc('mavos_val'), loadvc('lavdf_dev')]
    vals.append((np.concatenate([p[0] for p in nv]), np.concatenate([p[1] for p in nv])))
    vals.append(load_ds_rc('val'))
    print(f'v3: train {Xa.shape} (that {int((ya == 0).sum())}, gia {int(ya.sum())}); val {[v[0].shape[0] for v in vals]}', flush=True)
    rows = []
    for l in range(Xa.shape[1]):
        mu, sd = Xa[:, l].mean(0), Xa[:, l].std(0) + 1e-6
        clf = LogisticRegression(class_weight='balanced', max_iter=300).fit((Xa[:, l] - mu) / sd, ya)
        es = [eer_thr(yv, clf.decision_function((Xv[:, l] - mu) / sd))[0] for Xv, yv in vals]
        rows.append((l, *es, float(np.mean(es)))); print(f'tang {l:2d}: ' + '  '.join(f'{e * 100:.2f}%' for e in es), flush=True)
    with open(os.path.join(ROOT, 'reports', 'audio_v3_layer_selection.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['layer', 'asv_dev_eer', 'asv_dev_aug_eer', 'new_val_eer', 'ds_val_eer', 'mean']); w.writerows(rows)
    L = min(rows, key=lambda r: r[-1])[0]; print('=> chon tang', L, flush=True)
    mean, std = Xa[:, L].mean(0), Xa[:, L].std(0) + 1e-6
    A, B = torch.from_numpy((Xa[:, L] - mean) / std), torch.from_numpy(ya.astype('float32'))
    V = [(torch.from_numpy((Xv[:, L] - mean) / std), yv) for Xv, yv in vals]
    pw = torch.tensor((ya == 0).sum() / (ya == 1).sum(), dtype=torch.float32)
    res = []
    for seed in (42, 43, 44):
        torch.manual_seed(seed); np.random.seed(seed)
        net = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 1))
        opt = torch.optim.Adam(net.parameters(), lr=LR); lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
        g = torch.Generator().manual_seed(seed); best = None
        for ep in range(1, EPOCHS + 1):
            net.train(); perm = torch.randperm(len(A), generator=g)
            for i in range(0, len(A), BATCH):
                idx = perm[i:i + BATCH]
                opt.zero_grad(); lossf(net(A[idx]).squeeze(1), B[idx]).backward(); opt.step()
            net.eval()
            with torch.no_grad():
                ss = [net(Xv).squeeze(1).numpy() for Xv, _ in V]
            es = [eer_thr(yv, s)[0] for (_, yv), s in zip(V, ss)]
            if best is None or np.mean(es) < best[0]:
                _, thr = eer_thr(np.concatenate([yv for _, yv in V]), np.concatenate(ss))
                best = (float(np.mean(es)), thr, ep, es, {k: v.clone() for k, v in net.state_dict().items()})
        d = os.path.join(ROOT, f'checkpoints_audio_v3_s{seed}'); os.makedirs(d, exist_ok=True)
        torch.save({'state': best[4], 'layer': L, 'mean': mean, 'std': std, 'threshold': best[1], 'epoch': best[2],
                    'trim': True, 'config': 'v3'}, os.path.join(d, 'best_mlp.pt'))
        res.append((seed, best[2], *best[3], best[1]))
        print(f'seed {seed}: epoch {best[2]}, EER ' + ' / '.join(f'{e * 100:.2f}%' for e in best[3]) + f', nguong {best[1]:.4f}', flush=True)
    with open(os.path.join(ROOT, 'reports', 'audio_v3_dev_results.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['seed', 'epoch', 'asv_dev_eer', 'asv_dev_aug_eer', 'new_val_eer', 'ds_val_eer', 'threshold']); w.writerows(res)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['feats', 'train']); ap.add_argument('--roles', nargs='+', default=['train', 'val'])
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    if a.cmd == 'feats':
        for r in a.roles:
            feats(r, a.limit)
    else:
        train()
