"""Kiem tra le cat / do phan giai tren MAVOS val (docs/protocol.md muc 2026-12-06). Chi cham, khong train, khong cham test.
Hop mat theo dung duong ong preprocess_ds (le 0,3), roi doi le/kich thuoc luc cat. V-B va M1 ghep 3 seed.
  .venv/bin/python src/crop_check.py [--limit N (moi nhom N video, chi thu code)] [--workers 2]
  -> reports/improve/crop_check_scores.csv, crop_check.csv, crop_check_facesize.csv"""
import argparse, io, os, sys, time
from multiprocessing import Pool
import cv2, numpy as np, pandas as pd, torch
from PIL import Image
from torchvision import transforms
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preprocess_ds as P
from preprocess import make_detector
from model import build_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'reports', 'improve')
VARIANTS = [('m0.1_224', 0.1, 224), ('m0.3_224', 0.3, 224), ('m0.6_224', 0.6, 224), ('m1.0_224', 1.0, 224),
            ('m0.3_320', 0.3, 320), ('m0.3_448', 0.3, 448)]
BASE = 'm0.3_224'
SEEDS = (42, 43, 44)
det = None


def crop(frame, b, size):
    h, w = frame.shape[:2]; cx, cy, s = b
    x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2)); x1, y1 = int(min(w, cx + s / 2)), int(min(h, cy + s / 2))
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None
    return cv2.resize(frame[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)


def work(path):
    """-> (path, {variant: [16 jpg bytes]}, canh hop mat le 0,3 (trung vi), loi)"""
    global det
    if det is None:
        det = make_detector(str(P.ROOT / 'models' / 'blaze_face_short_range.tflite'))
    try:
        frames = P.decode(path); n = len(frames)
        if n < P.N:
            return path, None, np.nan, f'qua it frame ({n})'
        bx, _ = P.boxes(frames, det)   # canh = max(w,h) * (1 + 0,3), da lam muot
        if bx is None:
            return path, None, np.nan, 'khong thay mat'
        idx = [int(k * (n - 1) / (P.N - 1)) for k in range(P.N)]
        out = {}
        for name, m, size in VARIANTS:
            jp = []
            for i in idx:
                cx, cy, s = bx[i]
                c = crop(frames[i], (cx, cy, s / (1 + P.MARGIN) * (1 + m)), size)
                if c is None:
                    c = np.zeros((size, size, 3), np.uint8)
                jp.append(cv2.imencode('.jpg', c, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
            out[name] = jp
        return path, out, float(np.median(bx[:, 2])), ''
    except Exception as e:
        return path, None, np.nan, repr(e)[:200]


def effnets(pattern):
    nets = []
    for s in SEEDS:
        m = build_model(pretrained=False); ck = torch.load(pattern.format(s=s), map_location='cpu', weights_only=False)
        m.load_state_dict(ck['model_state_dict']); nets.append(m.to('cuda').eval())
    return nets


def boot(y, a, b, n=1000, seed=0):
    rng = np.random.default_rng(seed); d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]))
    return np.percentile(d, [2.5, 97.5])


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()
    meta = pd.read_csv('/mnt/d/val_tracks/mavos_val_meta.csv')
    meta = meta[meta.status == 'ok'].reset_index(drop=True)
    if a.limit:
        meta = meta.groupby("group").head(a.limit).reset_index(drop=True)   # thu code: du ca 2 nhan
    norm = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    nets = {'vb': effnets('checkpoints_video_vb_s{s}/best_effnet_b0.pt'), 'm1': effnets('checkpoints_ds_m1_s{s}/best_effnet_b0.pt')}
    rows = []; t0 = time.time()
    with Pool(a.workers) as pool:
        for j, (path, crops, side, err) in enumerate(pool.imap(work, list(meta.path))):
            r = dict(path=path, face_side=side, error=err)
            if crops:
                for name, jp in crops.items():
                    x = torch.stack([norm(Image.open(io.BytesIO(b)).convert('RGB')) for b in jp]).to('cuda')
                    with torch.autocast('cuda'):
                        for mn, ns in nets.items():
                            r[f'{mn}_{name}'] = float(np.mean([float(torch.sigmoid(n(x).squeeze(1)).float().mean()) for n in ns]))
            rows.append(r)
            if (j + 1) % 50 == 0:
                print(f'{j + 1}/{len(meta)}  {(j + 1) / (time.time() - t0):.2f} video/s', flush=True)
    df = meta[['path', 'yv', 'group']].merge(pd.DataFrame(rows), on='path')
    sfx = '_try' if a.limit else ''
    df.to_csv(os.path.join(OUT, f'crop_check_scores{sfx}.csv'), index=False)
    ok = df.dropna(subset=[f'vb_{BASE}']).reset_index(drop=True)
    print(f'XONG {len(df)} video, cham duoc {len(ok)}, loi {int((df.error != "").sum())}, {time.time() - t0:.0f}s')

    # kiem tra dung code: bien the goc so voi combo_val_scores
    cv = pd.read_csv(os.path.join(OUT, 'combo_val_scores.csv')); cv = cv[cv.set == 'mavos_val'].set_index('key')
    chk = ok.join(cv[['vb', 'm1']], on='path')
    for mn in ('vb', 'm1'):
        print(f'kiem tra {mn}: AUC goc moi {roc_auc_score(chk.yv, chk[f"{mn}_{BASE}"]):.4f} vs combo {roc_auc_score(chk.yv, chk[mn]):.4f}, '
              f'lech diem max {np.abs(chk[f"{mn}_{BASE}"] - chk[mn]).max():.4f}')

    y = ok.yv.values; res = []
    for mn in ('vb', 'm1'):
        base = ok[f'{mn}_{BASE}'].values
        for name, m, size in VARIANTS:
            v = ok[f'{mn}_{name}'].values; auc = roc_auc_score(y, v)
            lo, hi = (np.nan, np.nan) if name == BASE else boot(y, base, v)
            r = dict(model=mn, variant=name, margin=m, size=size, n=len(y), auc=round(auc, 4),
                     d_auc=round(auc - roc_auc_score(y, base), 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4))
            for g in sorted(ok.group.unique()):
                if g == 'real':
                    continue
                s = ok[(ok.group == g) | (ok.yv == 0)]
                r[f'auc_{g}'] = round(roc_auc_score(s.yv, s[f'{mn}_{name}']), 4)
            res.append(r)
    res = pd.DataFrame(res); res.to_csv(os.path.join(OUT, f'crop_check{sfx}.csv'), index=False)
    print(res.to_string(index=False))
    fs = ok.groupby('group').face_side.describe()[['count', '25%', '50%', '75%']].round(0)
    fs.to_csv(os.path.join(OUT, f'crop_check_facesize{sfx}.csv')); print(fs.to_string())
    hit = res[(res.variant != BASE) & (res.d_auc >= 0.02) & (res.ci_lo > 0)]
    print('KET LUAN:', 'co bien the dat (>= +0,02, khoang 95% > 0): ' + ', '.join(hit.model + ':' + hit.variant) if len(hit)
          else 'khong bien the nao dat -> voi mo hinh hien co, khong thay dau hieu cach cat la nguyen nhan chinh')


if __name__ == '__main__':
    main()
