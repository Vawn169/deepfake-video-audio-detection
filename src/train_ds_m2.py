"""M2 "vung mieng theo thoi gian" (docs/protocol.md muc 2026-11-24): R(2+1)D-18 (torchvision, tien huan luyen Kinetics-400)
tren nua duoi mat tu track.mp4 (224 -> nua duoi 112x224 -> 112x112), 16 frame lien tiep (25 fps). Train: 1 doan ngau nhien moi video
moi lan; tang cuong theo doan (lat ngang, thu nho/phong to 0,5-1,0, nen JPEG 40-95, cung tham so cho ca 16 frame).
Danh gia: toi da 4 doan deu, diem video = trung binh logit doan. Chon checkpoint: AUC kiem dinh DeepSpeak.
Chi DeepSpeak (track.mp4 chi co o DeepSpeak).
  .venv/bin/python src/train_ds_m2.py --seed 42 --out_dir checkpoints_ds_m2_s42 [--max_batches N]"""
import argparse, os, random, sys, time
import cv2, numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import roc_auc_score
from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import seed_everything
from ds_data import ds_videos

T, S, NCLIP = 16, 112, 4
MEAN = np.array([0.43216, 0.394666, 0.37645], np.float32); STD = np.array([0.22803, 0.22145, 0.216989], np.float32)


def read_mouth(path):
    for k in range(6):   # doc /mnt/d qua WSL doi khi loi tam thoi (nhu M1): doc lai
        try:
            return _read_mouth(path)
        except OSError:
            if k == 5:
                raise
            time.sleep(2 ** k)


def _read_mouth(path):
    cap = cv2.VideoCapture(path); fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.resize(f[112:, :], (S, S), interpolation=cv2.INTER_AREA))
    cap.release()
    return np.stack(fr) if fr else np.zeros((0, S, S, 3), np.uint8)


def degrade(clip, rng):
    if rng.random() < 0.5:
        clip = clip[:, :, ::-1]
    if rng.random() < 0.5:
        s = rng.uniform(0.5, 1.0); w = max(16, int(S * s))
        clip = np.stack([cv2.resize(cv2.resize(c, (w, w), interpolation=cv2.INTER_AREA), (S, S)) for c in clip])
    if rng.random() < 0.5:
        q = rng.randint(40, 95)
        clip = np.stack([cv2.imdecode(cv2.imencode('.jpg', c, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1) for c in clip])
    return clip


def to_tensor(clip):   # (T,H,W,BGR uint8) -> (3,T,H,W) chuan hoa Kinetics
    x = (clip[..., ::-1].astype(np.float32) / 255. - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(3, 0, 1, 2)))


def starts(n, k):
    return [0] if n <= T else sorted({int(i) for i in np.linspace(0, n - T, k)})


def pad(clip):
    return clip if len(clip) >= T else np.concatenate([clip, np.repeat(clip[-1:], T - len(clip), 0)])


class Train(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]; m = read_mouth(os.path.join(r.dir, 'track.mp4')); rng = random.Random()
        if len(m) == 0:
            m = np.zeros((T, S, S, 3), np.uint8)
        s0 = rng.randint(0, max(0, len(m) - T)); c = pad(m[s0:s0 + T])
        return to_tensor(degrade(c, rng)), torch.tensor(float(r.label))


class Eval(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]; m = read_mouth(os.path.join(r.dir, 'track.mp4'))
        if len(m) == 0:
            m = np.zeros((T, S, S, 3), np.uint8)
        cl = [to_tensor(pad(m[s:s + T])) for s in starts(len(m), NCLIP)]
        cl += [cl[-1]] * (NCLIP - len(cl))
        return torch.stack(cl), torch.tensor(float(r.label)), len(starts(len(m), NCLIP))


def build():
    m = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1); m.fc = nn.Linear(m.fc.in_features, 1); return m


@torch.no_grad()
def video_logits(model, loader, dev):
    model.eval(); out, ys = [], []
    for x, y, k in loader:
        b = x.shape[0]
        with torch.amp.autocast('cuda'):
            z = model(x.flatten(0, 1).to(dev)).float().view(b, NCLIP)
        mask = torch.arange(NCLIP)[None] < k[:, None]
        out += ((z.cpu() * mask).sum(1) / k).tolist(); ys += y.tolist()
    return np.array(out), np.array(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=10); ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=42); ap.add_argument('--out_dir', required=True)
    ap.add_argument('--max_batches', type=int, default=0)
    ap.add_argument('--resume', action='store_true', help='chay tiep tu <out_dir>/last.pt (luu cuoi moi epoch)')
    a = ap.parse_args(); seed_everything(a.seed); os.makedirs(a.out_dir, exist_ok=True); dev = torch.device('cuda')
    d = ds_videos(); tr, va = d[d.role == 'train'], d[d.role == 'val']
    pw = float((tr.label == 0).sum()) / max(float((tr.label == 1).sum()), 1)
    print(f'Train {len(tr)} video, pos_weight {pw:.3f} | Val {len(va)} video', flush=True)
    tl = DataLoader(Train(tr), batch_size=a.batch_size, shuffle=True, num_workers=a.workers, drop_last=True, pin_memory=True)
    vl = DataLoader(Eval(va), batch_size=4, shuffle=False, num_workers=a.workers)
    model = build().to(dev)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], device=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda'); best, hist, start = -1.0, [], 1
    last = os.path.join(a.out_dir, 'last.pt')
    if a.resume and os.path.exists(last):
        ck = torch.load(last, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sch.load_state_dict(ck['sch']); scaler.load_state_dict(ck['scaler'])
        best, hist, start = ck['best'], ck['hist'], ck['epoch'] + 1
        torch.set_rng_state(ck['rng']); torch.cuda.set_rng_state(ck['cuda_rng'])
        print(f'Chay tiep tu epoch {start} (best {best:.4f})', flush=True)
    for ep in range(start, a.epochs + 1):
        t0 = time.time(); model.train(); losses = []
        for b, (x, y) in enumerate(tl):
            if a.max_batches and b >= a.max_batches:
                break
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True); opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda'):
                loss = crit(model(x).squeeze(1), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); losses.append(loss.item())
        sch.step()
        if a.max_batches:
            print(f'Chay thu: {len(losses)} batch, loss {np.mean(losses):.4f}, {time.time() - t0:.1f}s; '
                  f'GPU nho toi da {torch.cuda.max_memory_allocated() / 2**30:.2f} GB', flush=True); return
        z, y = video_logits(model, vl, dev); auc = roc_auc_score(y, z); isb = auc > best
        if isb:
            best = auc; torch.save({'epoch': ep, 'model_state_dict': model.state_dict(), 'val_ds_auc': auc, 'args': vars(a)},
                                   os.path.join(a.out_dir, 'best_r2p1d.pt'))
        print(f'Epoch {ep:02d} ({time.time() - t0:.0f}s) loss {np.mean(losses):.4f} | Val DS AUC {auc:.4f}{" [*BEST*]" if isb else ""}', flush=True)
        hist.append(dict(epoch=ep, loss=round(float(np.mean(losses)), 4), val_ds_auc=round(auc, 4), best=int(isb)))
        pd.DataFrame(hist).to_csv(f'reports/train_ds_m2_history_s{a.seed}.csv', index=False)
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sch': sch.state_dict(), 'scaler': scaler.state_dict(),
                    'epoch': ep, 'best': best, 'hist': hist, 'rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state()}, last + '.tmp')
        os.replace(last + '.tmp', last)
    open(os.path.join(a.out_dir, 'DONE'), 'w').write(f'{best:.4f}\n')
    print(f'Xong. Best Val DS AUC {best:.4f}')


if __name__ == '__main__':
    main()
