"""Buoc 3 cai thien (docs/protocol.md, muc 2026-11-18 buoc 3): do khop moi - giong bang SyncNet (syncnet_v2, VGG Oxford).
Cach tinh theo github.com/joonson/syncnet_python (MIT): video 25 fps, mat cat vuong quanh hop mat (crop_scale 0,4, lam muot median 13),
224x224 BGR; MFCC 13 he so; khoang cach giua 5 frame hinh va 0,2 s tieng, do lech +-15 frame. Phat hien mat bang MediaPipe (thay S3FD).
  .venv/bin/python src/sync_scores.py --sets mavos_val lavdf_dev
Ket qua: /mnt/d/seg_scores/<tap>_sync.csv (moi video mot dong)."""
import argparse, collections, os, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from syncnet_model import S
from segment_scores import sets, OUT
from eval_de24 import make_detector
from sync_core import load, score


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--sets', nargs='+', required=True); ap.add_argument('--limit', type=int)
    a = ap.parse_args(); dev = 'cuda'
    net = S(); net.load_state_dict(torch.load(os.path.join(ROOT, 'models', 'syncnet', 'syncnet_v2.model'), map_location='cpu', weights_only=True))
    net = net.to(dev).eval(); local = threading.local()

    def job(p):
        if not hasattr(local, 'det'):
            local.det = make_detector(os.path.join(ROOT, 'models', 'blaze_face_short_range.tflite'))
        return load(local.det, p)

    for name in a.sets:
        df = sets(name)
        if a.limit:
            df = df.head(a.limit)
        suf = '_try' if a.limit else ''
        dst = os.path.join(OUT, f'{name}{suf}_sync.csv')
        if os.path.exists(dst) and not a.limit:
            sys.exit(f'{name}: da co ket qua, khong chay lai')
        part = dst + '.part'   # 20/11: luu tam moi 200 video, chay lai thi tiep tu cho dung
        rows = pd.read_csv(part).to_dict('records') if os.path.exists(part) and not a.limit else []
        done = {int(r['i']) for r in rows}; t0 = time.time(); n0 = len(rows)
        print(f'{name}: {len(df)} video, da co {len(done)}', flush=True)
        with ThreadPoolExecutor(2) as ex:   # 18/11: 4 luong + hang doi 8 -> het RAM (OOM 5,5 GB) tren MAVOS 512x512
            q = collections.deque(); it = ((k, p) for k, p in enumerate(df.path) if k not in done)
            def fill():
                while len(q) < 2:   # 19/11: 3 -> 2 de bot RAM tren tap test (khong doi cach do)
                    try:
                        k, p = next(it)
                    except StopIteration:
                        return
                    q.append((k, ex.submit(job, p)))
            fill()
            while q:
                k, fut = q.popleft(); fill()
                data, info = fut.result()
                r = dict(i=k)
                if data is None:
                    r['status'] = info
                else:
                    s = score(net, *data, dev)
                    r.update(status='ok' if s else 'short', face_frac=round(info, 3), **(s or {}))
                rows.append(r)
                if len(rows) % 200 == 0:
                    if not a.limit:
                        pd.DataFrame(rows).to_csv(part + '.tmp', index=False); os.replace(part + '.tmp', part)
                    print(f'  {len(rows)}/{len(df)}  {(len(rows) - n0) / (time.time() - t0):.2f} video/s', flush=True)
        out = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows).set_index('i').sort_index().reset_index(drop=True)], axis=1)
        out.to_csv(dst, index=False)
        if os.path.exists(part):
            os.remove(part)
        print(f'XONG {name}: {len(out)} video, ok {int((out.status == "ok").sum())}, {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
