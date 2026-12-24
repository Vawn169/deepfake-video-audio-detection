"""M3 "khop moi co hoc" (docs/protocol.md muc 2026-11-24), buoc 1: dac trung SyncNet tren DeepSpeak da xu ly (track.mp4 + audio.flac).
Video goc phan train da xoa nen dung chuoi mat track.mp4 (le 0,3 quanh hop mat, 224) va dua ve khung cat cua SyncNet
(tu tam hop: tren 1·bs, duoi 1,8·bs, ngang 1,4·bs; phan thieu to xam 110 nhu sync_core). Cach tinh diem: sync_core.score (khong doi).
  .venv/bin/python src/sync_feats_ds.py --roles train val      -> reports/improve/ds_sync_<role>.csv
(phan test chi chay o lan danh gia cuoi)"""
import argparse, os, subprocess, sys, time
import cv2, numpy as np, pandas as pd, torch
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
from syncnet_model import S
from sync_core import score, CS
from ds_data import ds_videos, bounded_map

MARGIN = 0.3   # nhu preprocess_ds.py


def to_sync_crop(f):
    """track frame (224, canh = 2·bs·(1+MARGIN)) -> khung SyncNet 224."""
    bs = 224 / (2 * (1 + MARGIN)); c = 112.0; p = 120
    g = np.pad(f, ((p, p), (p, p), (0, 0)), 'constant', constant_values=110)
    y0, y1 = int(c - bs + p), int(c + bs * (1 + 2 * CS) + p); x0, x1 = int(c - bs * (1 + CS) + p), int(c + bs * (1 + CS) + p)
    return cv2.resize(g[y0:y1, x0:x1], (224, 224))


def load(d):
    cap = cv2.VideoCapture(os.path.join(d, 'track.mp4')); fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(to_sync_crop(f))
    a = subprocess.run(['ffmpeg', '-v', 'error', '-i', os.path.join(d, 'audio.flac'), '-f', 's16le', '-ac', '1', '-ar', '16000', 'pipe:1'],
                       capture_output=True).stdout
    return (np.stack(fr) if fr else None), np.frombuffer(a, np.int16)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--roles', nargs='+', required=True); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(); dev = 'cuda'
    net = S(); net.load_state_dict(torch.load(os.path.join(ROOT, 'models', 'syncnet', 'syncnet_v2.model'), map_location='cpu', weights_only=True))
    net = net.to(dev).eval(); d = ds_videos()
    for role in a.roles:
        df = d[d.role == role].sort_values('stem').reset_index(drop=True)
        if a.limit:
            df = df.head(a.limit)
        dst = os.path.join(ROOT, 'reports', 'improve', f'ds_sync_{role}{"_try" if a.limit else ""}.csv')
        rows, t0 = [], time.time()
        with ThreadPoolExecutor(4) as ex:
            for i, (crops, aud) in enumerate(bounded_map(ex, load, df.dir)):
                r = dict(stem=df.stem[i], engine=df.engine[i], label=df.label[i], acfg=df.acfg[i])
                s = score(net, crops, aud, dev) if crops is not None and len(crops) >= 25 and len(aud) >= 16000 else None
                r.update(status='ok' if s else 'short', **(s or {})); rows.append(r)
                if (i + 1) % 500 == 0:
                    print(f'{role}: {i + 1}/{len(df)} ({(i + 1) / (time.time() - t0):.1f} video/s)', flush=True)
        pd.DataFrame(rows).to_csv(dst, index=False)
        print(f'XONG {role}: {len(rows)} video, ok {sum(r["status"] == "ok" for r in rows)}, {time.time() - t0:.0f}s -> {dst}', flush=True)


if __name__ == '__main__':
    main()
