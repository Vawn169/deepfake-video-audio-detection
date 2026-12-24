"""Phan tinh khop moi SyncNet dung chung cho src/sync_scores.py (cham hang loat) va API (src/api_core.py).
Cach tinh theo github.com/joonson/syncnet_python (MIT), xem docs/protocol.md muc 2026-11-18 buoc 3."""
import subprocess
import cv2, numpy as np, torch
import mediapipe as mp
import python_speech_features
from scipy import signal

MAX_S, FPS, VSHIFT, CS = 20, 25, 15, 0.4


def probe(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', path],
                       capture_output=True, text=True)
    try:
        w, h = [int(x) for x in r.stdout.strip().split('\n')[0].split(',')[:2]]
        return w, h
    except Exception:
        return None


def frames(path, w, h):
    """Doc tung frame (BGR, 25 fps, toi da MAX_S giay) tu ffmpeg, khong giu ca video trong RAM."""
    pr = subprocess.Popen(['ffmpeg', '-v', 'error', '-t', str(MAX_S), '-i', path, '-r', str(FPS), '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                           'pipe:1'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    sz = w * h * 3
    try:
        while True:
            b = pr.stdout.read(sz)
            if len(b) < sz:
                break
            yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    finally:
        pr.stdout.close(); pr.kill(); pr.wait()


def load(det, path):
    """(crops uint8 T x 224 x 224 x 3 BGR, audio int16) hoac (None, ly do).
    20/11: doc 2 luot (luot 1 tim mat, luot 2 cat mat) thay vi giu ca 500 frame goc trong RAM (1080p ~3 GB/video -> OOM tren MAVOS test).
    Ket qua giong het cach cu: cung frame, cung hop mat, cung cach cat."""
    wh = probe(path)
    if wh is None:
        return None, 'no_video'
    w, h = wh
    box = []   # cx, cy, s
    for f in frames(path, w, h):
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
        if res.detections:
            b = max(res.detections, key=lambda d: d.categories[0].score).bounding_box
            box.append((b.origin_x + b.width / 2, b.origin_y + b.height / 2, max(b.width, b.height) / 2))
        else:
            box.append((np.nan, np.nan, np.nan))
    n = len(box)
    if n < FPS:
        return None, 'short'
    a = subprocess.run(['ffmpeg', '-v', 'error', '-t', str(MAX_S), '-i', path, '-vn', '-ac', '1', '-ar', '16000', '-f', 's16le', 'pipe:1'],
                       capture_output=True).stdout
    aud = np.frombuffer(a, np.int16)
    if len(aud) < 16000:
        return None, 'no_audio'
    box = np.array(box, float)
    ok = ~np.isnan(box[:, 0])
    if ok.mean() < 0.5:
        return None, 'few_faces'
    idx = np.arange(n)
    for c in range(3):   # dien frame thieu bang noi suy, roi lam muot nhu crop_video
        box[:, c] = signal.medfilt(np.interp(idx, idx[ok], box[ok, c]), kernel_size=13)
    crops = np.empty((n, 224, 224, 3), np.uint8); i = -1
    for i, fr in enumerate(frames(path, w, h)):   # luot 2: cat tung frame
        if i >= n:
            break
        mx, my, bs = box[i]; bsi = int(bs * (1 + 2 * CS))
        f = np.pad(fr, ((bsi, bsi), (bsi, bsi), (0, 0)), 'constant', constant_values=110)
        my, mx = my + bsi, mx + bsi
        face = f[int(my - bs):int(my + bs * (1 + 2 * CS)), int(mx - bs * (1 + CS)):int(mx + bs * (1 + CS))]
        crops[i] = cv2.resize(face, (224, 224))
    if i + 1 != n:
        return None, 'decode_mismatch'
    return (crops, aud), float(ok.mean())


def calc_pdist(feat1, feat2, vshift=VSHIFT):   # theo SyncNetInstance.calc_pdist
    win = vshift * 2 + 1
    feat2p = torch.nn.functional.pad(feat2, (0, 0, vshift, vshift))
    return [torch.nn.functional.pairwise_distance(feat1[[i], :].repeat(win, 1), feat2p[i:i + win, :]) for i in range(len(feat1))]


@torch.no_grad()
def score(net, crops, aud, dev, bsz=48):
    mfcc = np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(aud, 16000))])
    cct = torch.from_numpy(mfcc[None, None].astype(np.float32))
    n = min(len(crops), len(aud) // 640); last = n - 5
    if last < 10:
        return None
    imf, ccf = [], []
    for i in range(0, last, bsz):
        js = range(i, min(last, i + bsz))
        im = torch.from_numpy(np.stack([crops[j:j + 5] for j in js]).astype(np.float32)).permute(0, 4, 1, 2, 3)   # B,3,5,224,224
        imf.append(net.forward_lip(im.to(dev)).cpu())
        ccf.append(net.forward_aud(torch.cat([cct[:, :, :, j * 4:j * 4 + 20] for j in js], 0).to(dev)).cpu())
    imf, ccf = torch.cat(imf), torch.cat(ccf)
    dists = calc_pdist(imf, ccf); mdist = torch.stack(dists, 1).mean(1)
    minval, minidx = torch.min(mdist, 0); med = torch.median(mdist)
    fdist = np.stack([d[minidx].numpy() for d in dists]); fconfm = signal.medfilt(med.numpy() - fdist, kernel_size=9)
    f0 = np.stack([d[VSHIFT].numpy() for d in dists]); f0m = signal.medfilt(med.numpy() - f0, kernel_size=9)   # do lech 0
    return dict(offset=int(VSHIFT - minidx), conf=float(med - minval), minval=float(minval), conf0=float(med - mdist[VSHIFT]),
                fconf_min=float(fconfm.min()), fconf_p10=float(np.percentile(fconfm, 10)), f0_min=float(f0m.min()),
                f0_min_t=round(float(np.argmin(f0m)) / FPS, 2), fconf_min_t=round(float(np.argmin(fconfm)) / FPS, 2), n_frames=int(n))
