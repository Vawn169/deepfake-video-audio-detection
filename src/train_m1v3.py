"""M1 v3 (docs/protocol.md muc 2026-12-06 "M1 v3"): dung du lieu va cong thuc M1 v2 (src/train_m1v2.py) + Celeb-DF++ train
(anh that goc + ban cat sat mat, lap cho bang anh gia Celeb-DF++). Chon epoch: trung binh AUC cap video cua DeepSpeak val, df40_sel,
cdfpp_sel (bang nhau: epoch som hon). Khong doc df40_cmp, MAVOS, LAV-DF; FF++ val chi ghi de theo doi.
Chi chay khi ca df40.py shortcut va cdfpp.py shortcut da dat.
  .venv/bin/python src/train_m1v3.py --seed 42 --out_dir checkpoints_m1v3_s42 [--resume] [--max_batches N]"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import FFPPFrameDataset, get_transforms
from model import build_model
from train import evaluate_video_level, seed_everything
from augment import RandomDegrade, RandomSocialDegrade
from ds_data import ds_videos
from train_ds_m1 import DSFrames
import df40
import cdfpp

NORM = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


class Frames(DSFrames):
    """Nhu DSFrames nhung nhan san danh sach (duong dan, nhan, ten video)."""
    def __init__(self, samples, transform):
        self.samples, self.transform = samples, transform
        self.num_videos = len({s[2] for s in samples})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=10); ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=2e-4); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=42); ap.add_argument('--out_dir', required=True)
    ap.add_argument('--max_batches', type=int, default=0, help='chay thu code: dung sau N batch moi epoch, khong luu ket qua')
    ap.add_argument('--resume', action='store_true', help='chay tiep tu <out_dir>/last.pt neu co (luu cuoi moi epoch)')
    a = ap.parse_args()
    if not a.max_batches:
        assert json.load(open(os.path.join(df40.IMP, 'df40_shortcut.json')))['dat'], 'chua dat kiem tra loi tat, khong train'
        assert json.load(open(os.path.join(cdfpp.IMP, 'cdfpp_shortcut.json')))['dat'], 'Celeb-DF++ chua dat kiem tra loi tat, khong train'
    seed_everything(a.seed); os.makedirs(a.out_dir, exist_ok=True)
    cuda = torch.cuda.is_available(); assert cuda or a.max_batches, 'can GPU (CPU chi de chay thu code)'
    dev = torch.device('cuda' if cuda else 'cpu')
    aug = transforms.Compose([transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(0.5),
                              RandomDegrade(p=0.7), RandomSocialDegrade(p=0.5), transforms.ToTensor(), NORM])
    vtf = get_transforms(train=False)
    d = ds_videos()
    tr = DSFrames(d[d.role == 'train'], aug)
    ff = FFPPFrameDataset(split='train', transform=aug); roles = df40.id_roles()
    ff.samples = [s for s in ff.samples if s[1] == 0 and roles[s[2].split('_')[-1]] == 'train']
    meta = df40.load_meta(); dtr = df40.balance(df40.role_frames(meta, 'train'))
    assert not set(meta[meta.role == 'train'].method) & set(df40.HOLD)
    cm = cdfpp.load_meta(); ctr = df40.balance(cdfpp.role_frames(cm, 'train'))
    n_ds = len(tr); tr.samples += ff.samples + dtr + ctr
    sel = Frames(df40.role_frames(meta, 'sel'), vtf); csel = Frames(cdfpp.role_frames(cm, 'sel'), vtf)
    va = DSFrames(d[d.role == 'val'], vtf); ffv = FFPPFrameDataset(split='val', transform=vtf)
    lab = np.array([s[1] for s in tr.samples]); pw = float((lab == 0).sum()) / max(float((lab == 1).sum()), 1)
    print(f'Train frame {len(tr)} (DeepSpeak {n_ds}, FF++ that {len(ff.samples)}, DF40 gia {sum(s[1] == 1 for s in dtr)}, DF40 that (da lap) {sum(s[1] == 0 for s in dtr)}, Celeb-DF++ gia {sum(s[1] == 1 for s in ctr)}, Celeb-DF++ that (da lap) {sum(s[1] == 0 for s in ctr)}), pos_weight {pw:.3f} | '
          f'Val DeepSpeak {va.num_videos} video, df40_sel {sel.num_videos} video, cdfpp_sel {csel.num_videos} video, FF++ val {ffv.num_videos}', flush=True)
    mk = lambda ds, sh: DataLoader(ds, batch_size=a.batch_size, shuffle=sh, num_workers=a.workers, pin_memory=True, drop_last=sh)
    tl, vl, sl, cl, fl = mk(tr, True), mk(va, False), mk(sel, False), mk(csel, False), mk(ffv, False)
    model = build_model(pretrained=True).to(dev)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], device=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda', enabled=cuda); best, hist, start = -1.0, [], 1
    last = os.path.join(a.out_dir, 'last.pt')
    if a.resume and os.path.exists(last):
        ck = torch.load(last, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sch.load_state_dict(ck['sch']); scaler.load_state_dict(ck['scaler'])
        best, hist, start = ck['best'], ck['hist'], ck['epoch'] + 1
        torch.set_rng_state(ck['rng']); torch.cuda.set_rng_state(ck['cuda_rng'])
        print(f'Chay tiep tu epoch {start} (best {best:.4f})', flush=True)
    for ep in range(start, a.epochs + 1):
        t0 = time.time(); model.train(); losses = []
        for b, (x, y, _) in enumerate(tl):
            if a.max_batches and b >= a.max_batches:
                break
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True); opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=cuda):
                loss = crit(model(x).squeeze(1), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); losses.append(loss.item())
        sch.step()
        if a.max_batches:
            print(f'Chay thu ep{ep}: {len(losses)} batch, loss {np.mean(losses):.4f}, {time.time() - t0:.1f}s', flush=True); return
        vm = evaluate_video_level(model, vl, dev, crit); sm = evaluate_video_level(model, sl, dev, crit); cs = evaluate_video_level(model, cl, dev, crit); fm = evaluate_video_level(model, fl, dev, crit)
        score = (vm['auc'] + sm['auc'] + cs['auc']) / 3
        isb = score > best
        if isb:
            best = score
            torch.save({'epoch': ep, 'model_state_dict': model.state_dict(), 'score': score, 'val_ds_auc': vm['auc'], 'df40_sel_auc': sm['auc'], 'cdfpp_sel_auc': cs['auc'], 'val_ff_auc': fm['auc'],
                        'args': vars(a)}, os.path.join(a.out_dir, 'best_effnet_b0.pt'))
        print(f'Epoch {ep:02d} ({time.time() - t0:.0f}s) loss {np.mean(losses):.4f} | Val DS AUC {vm["auc"]:.4f} | df40_sel AUC {sm["auc"]:.4f} | cdfpp_sel AUC {cs["auc"]:.4f} | TB {score:.4f} | '
              f'FF++ val AUC {fm["auc"]:.4f}{" [*BEST*]" if isb else ""}', flush=True)
        hist.append(dict(epoch=ep, loss=round(float(np.mean(losses)), 4), val_ds_auc=round(vm['auc'], 4), df40_sel_auc=round(sm['auc'], 4), cdfpp_sel_auc=round(cs['auc'], 4), score=round(score, 4), val_ff_auc=round(fm['auc'], 4), best=int(isb)))
        pd.DataFrame(hist).to_csv(f'reports/train_m1v3_history_s{a.seed}.csv', index=False)
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sch': sch.state_dict(), 'scaler': scaler.state_dict(),
                    'epoch': ep, 'best': best, 'hist': hist, 'rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state()}, last + '.tmp')
        os.replace(last + '.tmp', last)   # ghi xong moi thay, dung giua chung khong hong file
    open(os.path.join(a.out_dir, 'DONE'), 'w').write(f'{best:.4f}\n')
    print(f'Xong. Trung binh AUC tot nhat (DeepSpeak val, df40_sel, cdfpp_sel) {best:.4f}')


if __name__ == '__main__':
    main()
