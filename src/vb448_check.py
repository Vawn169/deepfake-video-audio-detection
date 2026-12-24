"""V-B 448 px trong bo ket hop (docs/protocol.md muc 2026-12-09). Khong train, khong cham test, khong doi API.
  .venv/bin/python src/vb448_check.py score [--workers 2] [--limit N]  -> reports/improve/vb448_scores.csv (chay lai thi tiep tuc)
  .venv/bin/python src/vb448_check.py decide                           -> vb448_compare.csv, vb448_combo_selection.csv, vb448_decision.json"""
import argparse, io, json, os, sys, time
from multiprocessing import Pool
import cv2, numpy as np, pandas as pd, torch
from PIL import Image
from torchvision import transforms
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preprocess_ds as P

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMP = os.path.join(ROOT, 'reports', 'improve')
VAL_RAW = '/mnt/d/datasets/deepspeak_v2/val_raw'
SIZES = (224, 448)
SEEDS = (42, 43, 44)
CUR_DS = 0.6109045848822800   # bat DS val cua V-B + M1 + M2 (combo_selection.csv), kiem tra lai trong decide
det = None


def crop(frame, b, size):
    h, w = frame.shape[:2]; cx, cy, s = b
    x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2)); x1, y1 = int(min(w, cx + s / 2)), int(min(h, cy + s / 2))
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None
    return cv2.resize(frame[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)


def work(path):
    """-> (path, {size: [16 jpg bytes]} hoac None, loi). Hop mat dung duong ong preprocess_ds (le 0,3)."""
    global det
    if det is None:
        from preprocess import make_detector
        det = make_detector(str(P.ROOT / 'models' / 'blaze_face_short_range.tflite'))
    try:
        frames = P.decode(path); n = len(frames)
        if n < P.N:
            return path, None, f'qua it frame ({n})'
        bx, _ = P.boxes(frames, det)
        if bx is None:
            return path, None, 'khong thay mat'
        idx = [int(k * (n - 1) / (P.N - 1)) for k in range(P.N)]; out = {}
        for size in SIZES:
            jp = []
            for i in idx:
                c = crop(frames[i], bx[i], size)
                if c is None:
                    c = np.zeros((size, size, 3), np.uint8)
                jp.append(cv2.imencode('.jpg', c, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
            out[size] = jp
        del frames
        return path, out, ''
    except Exception as e:
        return path, None, repr(e)[:200]


def video_list():
    d = pd.read_csv(os.path.join(IMP, 'combo_val_scores.csv'), dtype={'key': str})
    mem = pd.read_csv(os.path.join(ROOT, 'configs', 'ds_val_members.csv'))
    mp = {(m.split('/')[0], os.path.splitext(m.split('/')[-1])[0]): os.path.join(VAL_RAW, m) for m in mem.member}
    ds = d.set == 'ds_val'
    d['path'] = d.key
    d.loc[ds, 'path'] = [mp[(dr.rstrip('/').split('/')[-2], k)] for dr, k in zip(d.dir[ds], d.key[ds])]
    return d


@torch.no_grad()
def score(a):
    from model import build_model
    d = video_list(); d = d[d.status == 'ok']
    ex = d.path.map(os.path.exists)
    if a.limit:
        d = d[ex].groupby('set').head(a.limit)   # thu code: chi video da co
    else:
        assert ex.all(), f'thieu {int((~ex).sum())} video goc (chua tai xong DS val?)'
    dst = os.path.join(IMP, f'vb448_scores{"_try" if a.limit else ""}.csv')
    done = pd.read_csv(dst) if os.path.exists(dst) and not a.limit else pd.DataFrame(columns=['path'])
    todo = [p for p in d.path if p not in set(done.path)]
    print(f'can cham {len(todo)} / {len(d)} video', flush=True)
    norm = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    nets = []
    for s in SEEDS:
        m = build_model(pretrained=False)
        m.load_state_dict(torch.load(f'checkpoints_video_vb_s{s}/best_effnet_b0.pt', map_location='cpu', weights_only=False)['model_state_dict'])
        nets.append(m.to('cuda').eval())
    rows = done.to_dict('records'); t0 = time.time()
    with Pool(a.workers, maxtasksperchild=20) as pool:
        for j, (path, crops, err) in enumerate(pool.imap(work, todo)):
            r = dict(path=path, error=err)
            if crops:
                for size, jp in crops.items():
                    x = torch.stack([norm(Image.open(io.BytesIO(b)).convert('RGB')) for b in jp]).to('cuda')
                    with torch.autocast('cuda'):
                        p = [float(torch.sigmoid(n(x).squeeze(1)).float().mean()) for n in nets]
                    for s, v in zip(SEEDS, p):
                        r[f'vb{size}_s{s}'] = v
                    r[f'vb{size}'] = float(np.mean(p))
            rows.append(r)
            if (j + 1) % 100 == 0 or j + 1 == len(todo):
                pd.DataFrame(rows).to_csv(dst + '.tmp', index=False); os.replace(dst + '.tmp', dst)
                print(f'{j + 1}/{len(todo)}  {(j + 1) / (time.time() - t0):.2f} video/s', flush=True)
    pd.DataFrame(rows).to_csv(dst + '.tmp', index=False); os.replace(dst + '.tmp', dst)
    out = pd.DataFrame(rows)
    print(f'XONG {len(out)} video, loi {int((out.error.fillna("") != "").sum())}, {time.time() - t0:.0f}s')


def boot_sets(parts, n=1000, seed=0):
    """parts: [(y, a, b)] tung tap; khoang 95% cua trung binh (AUC b - AUC a), lay mau lai tung tap rieng."""
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        dd = []
        for y, a, b in parts:
            i = rng.integers(0, len(y), len(y))
            if y[i].min() == y[i].max():
                break
            dd.append(roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]))
        if len(dd) == len(parts):
            out.append(np.mean(dd))
    return np.percentile(out, [2.5, 97.5])


def decide():
    import select_combo as SC
    d = video_list(); s = pd.read_csv(os.path.join(IMP, 'vb448_scores.csv'))
    d = d.merge(s, on='path', how='left')
    ok = d.status == 'ok'
    miss = d[ok & d.vb448.isna()].groupby('set').size().to_dict()
    print('status ok nhung khong cat duoc (V-B 448 coi nhu khong co diem):', miss)
    # kiem tra code: ban 224 tinh lai tu video goc khop cot vb
    chk = []
    for n, g in d[ok & d.vb224.notna() & d.vb.notna()].groupby('set'):
        if g.yv.nunique() < 2:
            continue
        a0, a1 = roc_auc_score(g.yv, g.vb), roc_auc_score(g.yv, g.vb224)
        chk.append(dict(set=n, n=len(g), auc_vb_combo=round(a0, 4), auc_vb224_moi=round(a1, 4), lech=round(a1 - a0, 4),
                        lech_diem_max=round(float(np.abs(g.vb - g.vb224).max()), 4)))
    chk = pd.DataFrame(chk); print(chk.to_string(index=False))
    if (chk.lech.abs() > 0.005).any():
        print('DUNG: ban 224 tinh lai lech > 0,005 AUC o', list(chk.set[chk.lech.abs() > 0.005]), '-> khong quyet dinh')
        raise SystemExit(3)
    # AUC V-B 224 (cot vb) vs V-B 448 tung tap
    rows = []; parts = {}
    for n, g in d[ok & d.vb.notna() & d.vb448.notna()].groupby('set'):
        if g.yv.nunique() < 2:
            rows.append(dict(tap=n, n=len(g), ghi_chu='chi co mot nhan')); continue
        y, a, b = g.yv.values, g.vb.values, g.vb448.values; parts[n] = (y, a, b)
        lo, hi = boot_sets([(y, a, b)])
        rows.append(dict(tap=n, n=len(g), gia=int(y.sum()), auc_vb224=round(roc_auc_score(y, a), 4), auc_vb448=round(roc_auc_score(y, b), 4),
                         thay_doi=round(roc_auc_score(y, b) - roc_auc_score(y, a), 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4)))
    for n in ('mavos_val', 'ds_val'):
        g = d[ok & d.vb.notna() & d.vb448.notna() & (d.set == n)]
        for k in sorted(g.group[g.yv == 1].unique()):
            h = g[(g.group == k) | (g.yv == 0)]
            rows.append(dict(tap=f'{n}/{k}', n=len(h), gia=int(h.yv.sum()), auc_vb224=round(roc_auc_score(h.yv, h.vb), 4),
                             auc_vb448=round(roc_auc_score(h.yv, h.vb448), 4), thay_doi=round(roc_auc_score(h.yv, h.vb448) - roc_auc_score(h.yv, h.vb), 4)))
    ood = [parts['mavos_val'], parts['lavdf_dev']]; lo, hi = boot_sets(ood)
    dm = {n: roc_auc_score(parts[n][0], parts[n][2]) - roc_auc_score(parts[n][0], parts[n][1]) for n in ('mavos_val', 'lavdf_dev')}
    mean_ood = float(np.mean(list(dm.values())))
    rows.append(dict(tap='TB mavos_val + lavdf_dev', thay_doi=round(mean_ood, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4)))
    cmp = pd.DataFrame(rows); cmp.to_csv(os.path.join(IMP, 'vb448_compare.csv'), index=False); print(cmp.to_string(index=False))
    # chon ket hop
    use_m3 = json.load(open(os.path.join(IMP, 'ds_m3_codec.json')))['m3_candidate']
    cur_out, cur = SC.run(d, use_m3)
    cur_ds = float(cur_out.set_index('config').loc['V-B' + ''.join(f'+{c}' for c in cur['components']), 'bat_ds'])
    print(f'kiem tra ung vien hien tai: {cur["components"]} bat DS val {cur_ds:.4f} (ghi nhan {CUR_DS:.4f})')
    assert abs(cur_ds - CUR_DS) < 1e-9, 'ung vien hien tai khac ghi nhan'
    d2 = d.copy(); d2['vb'] = d.vb448
    out, ch = SC.run(d2, use_m3, api_vb=d.vb)
    out.to_csv(os.path.join(IMP, 'vb448_combo_selection.csv'), index=False); print(out.round(4).T.to_string(header=False))
    new_ds = float(out.set_index('config').loc['V-B' + ''.join(f'+{c}' for c in ch['components']), 'bat_ds']) if ch['components'] else np.nan
    c1 = bool(new_ds >= CUR_DS - 1e-12)
    c2a = bool(new_ds >= CUR_DS + 0.01 - 1e-12)
    c2b = bool(mean_ood >= 0.02 and lo > 0 and min(dm.values()) >= -0.01)
    ok_all = c1 and (c2a or c2b)
    dec = dict(chon_vb448=ch, bat_ds_moi=new_ds, bat_ds_hien_tai=CUR_DS, tb_ood=mean_ood, tb_ood_ci=[float(lo), float(hi)], ood_tung_tap=dm,
               dk1_khong_kem=c1, dk2a_ds_them_1_diem=c2a, dk2b_ood=c2b, dat=ok_all, khong_cat_duoc=miss)
    json.dump(dec, open(os.path.join(IMP, 'vb448_decision.json'), 'w'), indent=1, default=float)
    print('CHON voi V-B 448:', json.dumps(ch), f'| bat DS val {new_ds:.4f}')
    print('DIEU KIEN:', dict(dk1=c1, dk2a=c2a, dk2b=c2b))
    print('KET LUAN:', 'DAT -> ung vien moi dung V-B 448 (doi API la buoc rieng, cho nguoi dung duyet)' if ok_all
          else 'KHONG DAT -> giu V-B + M1 + M2')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['score', 'decide'])
    ap.add_argument('--workers', type=int, default=2); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    score(a) if a.cmd == 'score' else decide()
