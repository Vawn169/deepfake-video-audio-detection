"""Tien xu ly DeepSpeak v2 (docs/protocol.md muc DeepSpeak). Chay theo tung zip de tiet kiem o dia.

Video that (VP9/Opus, 640x480, VFR) va gia (H.264/AAC, 512x512 / 1280x720) co codec KHAC NHAU -> dua moi video ve
CUNG mot duong ong: ffmpeg giai ma 20 s dau, 25 fps -> cat mat (MediaPipe, le 0,3, khung lam muot) -> ghi lai.
Dau ra /mnt/d/datasets/deepspeak_v2/proc/<split>/<engine>/<stem>/:
  f00..f15.jpg  16 frame deu (224, JPEG 95, nhu preprocess.py)
  track.mp4     chuoi mat 224x224, 25 fps, H.264 crf 18 (cho mo hinh mieng / thoi gian / SyncNet)
  audio.flac    16 kHz mono, 20 s dau
Split theo annotations-split-def.csv (fake: identity-target; real: identity). Video TEST giu file goc trong test_raw/,
video TRAIN xoa file goc sau khi xu ly xong (--delete-train). Log reports/preprocess_ds.csv. Chay lai duoc.
  .venv/bin/python src/preprocess_ds.py --raw /mnt/d/datasets/deepspeak_v2/raw [--workers 6] [--limit N] [--delete-train]"""
import argparse, csv, os, shutil, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import make_detector

ROOT = Path(__file__).resolve().parent.parent
DS = Path('/mnt/d/datasets/deepspeak_v2')
PROC, TEST_RAW, LOG = DS / 'proc', DS / 'test_raw', ROOT / 'reports' / 'preprocess_ds.csv'
N, MARGIN, SIZE, FPS, MAXSEC, DET_EVERY = 16, 0.3, 224, 25, 20, 2


def split_map():
    from huggingface_hub import hf_hub_download
    g = lambda f: pd.read_csv(hf_hub_download('faridlab/deepspeak_v2', f, repo_type='dataset'))
    s = g('annotations-split-def.csv'); sp = dict(zip(s.identity, s.split))
    F, R = g('annotations-fake.csv'), g('annotations-real.csv')
    m = {}
    for f, i in zip(F['video-file'], F['identity-target']):
        m[f] = (sp.get(i), 1)
        if f.startswith('hellomeme-'):   # 25/11: vai file HelloMeme co duoi ten khac annotations -> ghep theo 3 phan dau
            m['-'.join(f.split('-')[:3])] = (sp.get(i), 1)
    for f, i in zip(R['video-file'], R['identity']):
        m[f] = (sp.get(i), 0)
    return m


def probe(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height',
                          '-of', 'csv=p=0', path], capture_output=True, text=True).stdout.strip().split(',')
    return int(out[0]), int(out[1])


def decode(path):
    w, h = probe(path)
    p = subprocess.run(['ffmpeg', '-v', 'error', '-t', str(MAXSEC), '-i', path, '-vf', f'fps={FPS}', '-f', 'rawvideo',
                        '-pix_fmt', 'bgr24', '-'], capture_output=True)
    fr = np.frombuffer(p.stdout, np.uint8)
    n = fr.size // (w * h * 3)
    return fr[:n * w * h * 3].reshape(n, h, w, 3)


def boxes(frames, det):
    """Hop mat (cx, cy, side) moi frame: phat hien moi DET_EVERY frame, noi suy, lam muot trung vi 5."""
    n = len(frames); pts = {}
    for i in range(0, n, DET_EVERY):
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB)))
        if res.detections:
            bb = max(res.detections, key=lambda d: d.categories[0].score).bounding_box
            pts[i] = (bb.origin_x + bb.width / 2, bb.origin_y + bb.height / 2, max(bb.width, bb.height) * (1 + MARGIN))
    if not pts:
        return None, 0
    ks = sorted(pts); arr = np.array([pts[k] for k in ks])
    full = np.stack([np.interp(np.arange(n), ks, arr[:, j]) for j in range(3)], 1)
    sm = np.stack([np.median(full[max(0, i - 2):i + 3], 0) for i in range(n)])
    return sm, len(pts)


def crop(frame, b):
    h, w = frame.shape[:2]; cx, cy, s = b
    x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2)); x1, y1 = int(min(w, cx + s / 2)), int(min(h, cy + s / 2))
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None
    return cv2.resize(frame[y0:y1, x0:x1], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


det = None


def work(r):
    global det
    path, engine, split, label, delete_train = r
    stem = Path(path).stem
    odir = PROC / split / engine / stem
    if (odir / '_done').exists():
        return None
    if det is None:
        det = make_detector(str(ROOT / 'models' / 'blaze_face_short_range.tflite'))
    t0, nfr, ndet, err = time.time(), 0, 0, ''
    try:
        frames = decode(path); nfr = len(frames)
        if nfr < N:
            raise RuntimeError(f'qua it frame ({nfr})')
        bx, ndet = boxes(frames, det)
        if bx is None:
            raise RuntimeError('khong thay mat')
        odir.mkdir(parents=True, exist_ok=True)
        crops = [crop(f, b) for f, b in zip(frames, bx)]
        blank = np.zeros((SIZE, SIZE, 3), np.uint8)
        crops = [c if c is not None else blank for c in crops]
        for k in range(N):
            cv2.imwrite(str(odir / f'f{k:02d}.jpg'), crops[int(k * (nfr - 1) / (N - 1))], [cv2.IMWRITE_JPEG_QUALITY, 95])
        enc = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{SIZE}x{SIZE}',
                              '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '18', '-preset', 'veryfast',
                              '-pix_fmt', 'yuv420p', str(odir / 'track.mp4')], input=np.stack(crops).tobytes(), capture_output=True)
        if enc.returncode:
            raise RuntimeError('ghi track loi: ' + enc.stderr.decode()[:100])
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-t', str(MAXSEC), '-i', path, '-vn', '-ac', '1', '-ar', '16000',
                        str(odir / 'audio.flac')], capture_output=True)
        (odir / '_done').touch()
    except Exception as e:
        err = repr(e)[:200]
    if split == 'test':
        dst = TEST_RAW / engine / Path(path).name; dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.move(path, dst)
    elif delete_train and not err:
        os.remove(path)
    return [split, engine, label, stem, nfr, ndet, f'{time.time() - t0:.2f}', err]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--raw', required=True); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--delete-train', action='store_true')
    a = ap.parse_args()
    sm = split_map(); rs, unk = [], []
    for p in sorted(Path(a.raw).glob('*/*.mp4')):
        sl = sm.get(p.name) or (sm.get('-'.join(p.stem.split('-')[:3])) if p.name.startswith('hellomeme-') else None)
        if sl is None or sl[0] not in ('train', 'test'):
            unk.append(p.name); continue
        rs.append((str(p), p.parent.name, sl[0], sl[1], a.delete_train))
    if unk:
        print(f'Khong co trong annotations: {len(unk)} file, vd {unk[:3]} (giu nguyen, khong xu ly)', flush=True)
    if a.limit:
        rs = rs[:a.limit]
    new = not LOG.exists(); fh = open(LOG, 'a', newline=''); w = csv.writer(fh)
    if new:
        w.writerow(['split', 'engine', 'label', 'stem', 'frames', 'frames_detected', 'seconds', 'error'])
    t0, n = time.time(), 0
    with Pool(a.workers) as p:
        for res in p.imap_unordered(work, rs, chunksize=2):
            if res is None:
                continue
            w.writerow(res); fh.flush(); n += 1
    print(f'Xong {n} video trong {time.time() - t0:.0f}s ({n / max(1, time.time() - t0):.2f} video/s)', flush=True)


if __name__ == '__main__':
    main()
