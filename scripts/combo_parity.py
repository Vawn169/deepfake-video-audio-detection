"""Kiem tra khop API ket hop tren val (docs/protocol.md muc 2026-12-09 "Tich hop"). Chay dung code API (combo_core.inputs + Combo.score
+ Combo.decide) tren 4.535 video val, so voi combo_val_scores.csv. Khong cham test.
  .venv/bin/python scripts/combo_parity.py gpu [--workers 2] | cpu (40 video, 8/tap, so CPU voi GPU)"""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import combo_core as C
import vb448_check as V
from preprocess import make_detector
from select_combo import DOMAINS

IMP = os.path.join(ROOT, 'reports', 'improve')
det = None


def prep(path):
    global det
    if det is None:
        det = make_detector(os.path.join(ROOT, 'models', 'blaze_face_short_range.tflite'))
    try:
        return path, C.inputs(path, det), ''
    except Exception as e:
        return path, None, repr(e)[:200]


def run(paths, device, workers, dst):
    cb = C.Combo(device); rows = []; t0 = time.time()
    with Pool(workers, maxtasksperchild=20) as pool:
        for j, (path, res, err) in enumerate(pool.imap(prep, paths)):
            r = dict(path=path, api_status='error' if res is None else res[2]['status'], error=err)
            if res is not None and res[2]['status'] == 'ok':
                s = cb.score(res[0], res[1]); c = C.Combo.decide(s)
                r.update(api_vb=s['vb'], api_m1=s['m1'], api_m2=s['m2'], api_new=c['new_score'], api_fake=c['fake'])
            rows.append(r)
            if (j + 1) % 200 == 0:
                print(f'{j + 1}/{len(paths)}  {(j + 1) / (time.time() - t0):.2f} video/s', flush=True)
    out = pd.DataFrame(rows); out.to_csv(dst, index=False)
    print(f'XONG {len(out)} video, {time.time() - t0:.0f}s')
    return out


def ref_flags(d):
    """Co theo diem val va cung cau hinh dong bang (de so voi co API)."""
    fake = np.zeros(len(d), bool)
    for i, r in enumerate(d.itertuples()):
        if r.status == 'ok' and np.isfinite(r.vb):
            fake[i] = C.Combo.decide(dict(vb=r.vb, m1=r.m1, m2=r.m2))['fake']
    return fake


def rates(d, flag):
    y, st = d.yv.values, d.set.values
    fpr = {k: float(flag[(st == s) & (y == 0)].mean()) for k, s in DOMAINS.items()}
    return dict(bat_ds=float(flag[(st == 'ds_val') & (y == 1)].mean()), bat_vb=float(flag[(st == 'vb_val') & (y == 1)].mean()),
                fpr_gop=float(np.mean(list(fpr.values()))), **{f'fpr_{k}': v for k, v in fpr.items()})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['gpu', 'cpu']); ap.add_argument('--workers', type=int, default=2); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    d = V.video_list().reset_index(drop=True)
    if a.mode == 'cpu':
        g = pd.read_csv(os.path.join(IMP, 'combo_parity_gpu.csv'))
        sel = d[d.status == 'ok'].groupby('set').head(8)
        c = run(list(sel.path), 'cpu', a.workers, os.path.join(IMP, 'combo_parity_cpu.csv')).merge(g, on='path', suffixes=('_cpu', '_gpu'))
        for k in ('vb', 'm1', 'm2', 'new'):
            print(f'CPU vs GPU {k}: lech max {np.abs(c[f"api_{k}_cpu"] - c[f"api_{k}_gpu"]).max():.4f}')
        print(f'co trung: {(c.api_fake_cpu == c.api_fake_gpu).mean():.4f} ({len(c)} video)')
        return
    if a.limit:   # thu code
        sel = d.groupby('set').head(a.limit); o = run(list(sel.path), 'cuda', a.workers, os.path.join(IMP, 'combo_parity_try.csv'))
        print(sel.merge(o, on='path')[['set', 'status', 'api_status', 'vb', 'api_vb', 'm1', 'api_m1', 'm2', 'api_m2']].round(5).to_string()); return
    g = run(list(d.path), 'cuda', a.workers, os.path.join(IMP, 'combo_parity_gpu.csv'))
    m = d.merge(g, on='path', how='left')
    api_flag = m.api_fake.fillna(False).astype(bool).values; ref = ref_flags(m)
    st_api = np.where(m.api_status == 'ok', 'ok', 'khong'); st_val = np.where(m.status == 'ok', 'ok', 'khong')
    ok = m.status == 'ok'
    diffs = {k: float(np.nanmax(np.abs(m[f'api_{k}'][ok] - m[k][ok]))) for k in ('vb', 'm1', 'm2')}
    ra, rv = rates(m, api_flag), rates(m, ref)
    agree = float((api_flag == ref).mean()); st_agree = float((st_api == st_val).mean())
    res = dict(n=len(m), co_trung=agree, status_trung=st_agree, lech_diem_max=diffs, api=ra, val=rv,
               loi=int((m.api_status == 'error').sum()), status_lech=m[st_api != st_val].groupby(['set', 'status', 'api_status']).size().astype(int).reset_index().values.tolist())
    c1, c2, c3, c4 = agree >= 0.995, abs(ra['bat_ds'] - 0.6109045848822800) <= 0.005, ra['fpr_gop'] <= 0.053, st_agree == 1.0
    res.update(dk_co=c1, dk_bat_ds=c2, dk_fpr=c3, dk_status=c4, dat=bool(c1 and c2 and c3 and c4))
    json.dump(res, open(os.path.join(IMP, 'combo_parity.json'), 'w'), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))
    print('KET LUAN:', 'DAT -> API khop duong ong val' if res['dat'] else 'KHONG DAT -> loi code, xem combo_parity.json')


if __name__ == '__main__':
    main()
