"""Buoc ket hop (docs/protocol.md muc 2026-11-28 "cham diem kiem dinh da mien"): diem V-B, M1, M2, M3 tren kiem dinh 5 mien,
cung khung cat kieu preprocess_ds. Chi cham diem, khong chon nguong. Khong cham test.
Can truoc: M2 xong 3 seed; src/prep_val_tracks.py --sets ffpp_val vb_val mavos_val lavdf_dev
  .venv/bin/python src/score_combo_val.py [--limit N]   -> reports/improve/combo_val_scores.csv"""
import argparse, os, pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import get_transforms
from model import build_model
from ds_data import ds_videos, bounded_map
import train_ds_m2 as M2
import sync_feats_ds as SF

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VT = '/mnt/d/val_tracks'
OTHER = ['ffpp_val', 'vb_val', 'mavos_val', 'lavdf_dev']
SEEDS = (42, 43, 44)


def video_sets(limit):
    d = ds_videos(); d = d[d.role == 'val'].sort_values('stem').reset_index(drop=True)
    out = [pd.DataFrame(dict(set='ds_val', key=d.stem, dir=d.dir, yv=d.label, group=d.engine, status='ok'))]
    for n in OTHER:
        m = pd.read_csv(os.path.join(VT, f'{n}{"_try" if limit else ""}_meta.csv'))
        out.append(pd.DataFrame(dict(set=n, key=m.path, dir=m.dir, yv=m.yv, group=m.group, status=m.status)))
    out = [o.head(limit) if limit else o for o in out]
    return pd.concat(out, ignore_index=True)


def retry(fn, *a):
    for k in range(6):   # doc /mnt/d qua WSL doi khi loi tam thoi (nhu M1, M2)
        try:
            return fn(*a)
        except OSError:
            if k == 5:
                raise
            time.sleep(2 ** k)


def frames(d):
    return [Image.open(os.path.join(d, f'f{i:02d}.jpg')).convert('RGB') for i in range(16) if os.path.exists(os.path.join(d, f'f{i:02d}.jpg'))]


def load(d):
    return retry(frames, d), retry(M2.read_mouth, os.path.join(d, 'track.mp4'))


def effnets(pattern):
    nets = []
    for s in SEEDS:
        m = build_model(pretrained=False); ck = torch.load(pattern.format(s=s), map_location='cpu', weights_only=False)
        m.load_state_dict(ck['model_state_dict']); nets.append(m.to('cuda').eval())
    return nets


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    dev = 'cuda'; tf = get_transforms(train=False)
    m2_seeds = SEEDS if not a.limit else [s for s in SEEDS if os.path.exists(f'checkpoints_ds_m2_s{s}/best_r2p1d.pt')]   # --limit: chi thu code
    for s in m2_seeds if not a.limit else []:
        assert os.path.exists(f'checkpoints_ds_m2_s{s}/DONE'), f'M2 s{s} chua xong'
    df = video_sets(a.limit); ok = df.status == 'ok'
    vb, m1 = effnets('checkpoints_video_vb_s{s}/best_effnet_b0.pt'), effnets('checkpoints_ds_m1_s{s}/best_effnet_b0.pt')
    m2 = []
    for s in m2_seeds:
        m = M2.build(); m.load_state_dict(torch.load(f'checkpoints_ds_m2_s{s}/best_r2p1d.pt', map_location='cpu', weights_only=False)['model_state_dict'])
        m2.append(m.to(dev).eval())
    cols = {c: np.full(len(df), np.nan) for c in ['vb', 'm1', 'm2'] + [f'{c}_s{s}' for c in ('vb', 'm1', 'm2') for s in SEEDS]}
    idx = list(df.index[ok]); t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        for j, (i, (fr, mouth)) in enumerate(zip(idx, bounded_map(ex, load, [df.dir[i] for i in idx]))):
            if fr:
                x = torch.stack([tf(f) for f in fr]).to(dev)
                with torch.autocast(dev):
                    for name, nets in (('vb', vb), ('m1', m1)):
                        p = [float(torch.sigmoid(n(x).squeeze(1)).float().mean()) for n in nets]
                        for s, v in zip(SEEDS, p):
                            cols[f'{name}_s{s}'][i] = v
                        cols[name][i] = float(np.mean(p))
            if len(mouth):
                cl = torch.stack([M2.to_tensor(M2.pad(mouth[s0:s0 + M2.T])) for s0 in M2.starts(len(mouth), M2.NCLIP)]).to(dev)
                with torch.autocast(dev):
                    z = [float(n(cl).float().mean()) for n in m2]
                for s, v in zip(m2_seeds, z):
                    cols[f'm2_s{s}'][i] = v
                cols['m2'][i] = float(np.mean(z))
            if (j + 1) % 500 == 0:
                print(f'hinh: {j + 1}/{len(idx)}  {(j + 1) / (time.time() - t0):.1f} video/s', flush=True)
    for c, v in cols.items():
        df[c] = v
    # M3: DeepSpeak val dung dac trung da co (cung duong ong); MAVOS, LAV-DF tinh moi tren track + audio.flac; FF++, V-B khong co tieng
    M3 = pickle.load(open('checkpoints_ds_m3/m3.pkl', 'rb'))
    sy = pd.read_csv('reports/improve/ds_sync_val.csv').set_index('stem')
    rows = {i: sy.loc[df.key[i]].to_dict() for i in df.index[df.set == 'ds_val']}
    net = SF.S(); net.load_state_dict(torch.load(os.path.join(ROOT, 'models', 'syncnet', 'syncnet_v2.model'), map_location='cpu', weights_only=True))
    net = net.to(dev).eval()
    aud = [i for i in df.index[ok & df.set.isin(['mavos_val', 'lavdf_dev'])]]
    with ThreadPoolExecutor(4) as ex:
        for i, (crops, au) in zip(aud, bounded_map(ex, lambda d: retry(SF.load, d), [df.dir[i] for i in aud])):
            s = SF.score(net, crops, au, dev) if crops is not None and len(crops) >= 25 and len(au) >= 16000 else None
            rows[i] = dict(status='ok', **s) if s else dict(status='short')
    df['m3'] = np.nan; df['m3_status'] = ''
    for i, r in rows.items():
        df.loc[i, 'm3_status'] = r['status']
        if r['status'] == 'ok':
            x = pd.DataFrame([{**r, 'abs_offset': abs(r['offset'])}])[M3['cols']]
            df.loc[i, 'm3'] = float(M3['model'].decision_function(x)[0])
        else:
            df.loc[i, 'm3'] = M3['median_fill']
    dst = os.path.join(ROOT, 'reports', 'improve', f'combo_val_scores{"_try" if a.limit else ""}.csv')
    df.to_csv(dst, index=False)
    from sklearn.metrics import roc_auc_score
    print(f'XONG {len(df)} video ({ok.sum()} cat mat ok), {time.time() - t0:.0f}s -> {dst}')
    for n, g in df.groupby('set'):
        line = [f'{n}: n={len(g)}, gia {int(g.yv.sum())}']
        for c in ('vb', 'm1', 'm2', 'm3'):
            h = g[g[c].notna()]
            if h.yv.nunique() == 2:
                line.append(f'AUC {c} {roc_auc_score(h.yv, h[c]):.4f}')
        print(' | '.join(line), flush=True)


if __name__ == '__main__':
    main()
