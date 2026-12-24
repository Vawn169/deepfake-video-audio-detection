"""Buoc ket hop (docs/protocol.md muc 2026-11-28 "cham diem kiem dinh da mien"): cat mat 4 tap kiem dinh ngoai DeepSpeak theo DUNG
duong ong preprocess_ds (20 s dau, 25 fps, le 0,3, khung lam muot) -> /mnt/d/val_tracks/<tap>/<i:05d>/f00..f15.jpg, track.mp4
(+ audio.flac neu tap co tieng). Khong xoa file goc. Chi kiem dinh.
  .venv/bin/python src/prep_val_tracks.py --sets ffpp_val vb_val mavos_val lavdf_dev [--limit N] [--workers 2]"""
import argparse, os, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preprocess_ds as P
from preprocess import make_detector
from segment_scores import sets

OUT = Path('/mnt/d/val_tracks')
AUDIO = {'mavos_val', 'lavdf_dev'}
det = None


def work(job):
    global det
    path, odir, audio = job; odir = Path(odir)
    if (odir / '_done').exists():
        return 'ok', -1, ''
    if det is None:
        det = make_detector(str(P.ROOT / 'models' / 'blaze_face_short_range.tflite'))
    try:
        frames = P.decode(path); n = len(frames)
        if n < P.N:
            raise RuntimeError(f'qua it frame ({n})')
        bx, _ = P.boxes(frames, det)
        if bx is None:
            raise RuntimeError('khong thay mat')
        odir.mkdir(parents=True, exist_ok=True)
        blank = np.zeros((P.SIZE, P.SIZE, 3), np.uint8)
        crops = [c if c is not None else blank for c in (P.crop(f, b) for f, b in zip(frames, bx))]
        del frames
        for k in range(P.N):
            cv2.imwrite(str(odir / f'f{k:02d}.jpg'), crops[int(k * (n - 1) / (P.N - 1))], [cv2.IMWRITE_JPEG_QUALITY, 95])
        enc = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{P.SIZE}x{P.SIZE}',
                              '-r', str(P.FPS), '-i', '-', '-c:v', 'libx264', '-crf', '18', '-preset', 'veryfast',
                              '-pix_fmt', 'yuv420p', str(odir / 'track.mp4')], input=np.stack(crops).tobytes(), capture_output=True)
        if enc.returncode:
            raise RuntimeError('ghi track loi: ' + enc.stderr.decode()[:100])
        if audio:
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-t', str(P.MAXSEC), '-i', path, '-vn', '-ac', '1', '-ar', '16000',
                            str(odir / 'audio.flac')], capture_output=True)
        (odir / '_done').touch()
        return 'ok', n, ''
    except Exception as e:
        return 'err', 0, repr(e)[:200]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--sets', nargs='+', required=True)
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()
    for name in a.sets:
        df = sets(name).reset_index(drop=True)
        if a.limit:
            df = df.head(a.limit)
        miss = [p for p in df.path if not os.path.exists(p)]
        if miss:
            sys.exit(f'{name}: thieu {len(miss)} file, vd {miss[:3]}')
        sfx = '_try' if a.limit else ''
        df['dir'] = [str(OUT / f'{name}{sfx}' / f'{i:05d}') for i in range(len(df))]
        jobs = [(p, d, name in AUDIO) for p, d in zip(df.path, df.dir)]
        t0, res = time.time(), []
        with Pool(a.workers, maxtasksperchild=50) as pool:   # 1 video 1080p x 20 s x 25 fps ~ 3 GB RAM: giu it worker
            for i, r in enumerate(pool.imap(work, jobs)):
                res.append(r)
                if (i + 1) % 200 == 0:
                    print(f'{name}: {i + 1}/{len(df)}  {(i + 1) / (time.time() - t0):.2f} video/s', flush=True)
        df['status'], df['frames'], df['error'] = zip(*res)
        OUT.mkdir(parents=True, exist_ok=True)
        df.to_csv(OUT / f'{name}{sfx}_meta.csv', index=False)
        print(f'XONG {name}: {len(df)} video, ok {(df.status == "ok").sum()}, {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
