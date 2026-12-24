"""CLIP cho nhanh hinh (docs/protocol.md muc 2026-12-04): hoi quy logistic tren dac trung CLIP trung binh cua video, chon C theo
kiem dinh, cham tren cac video cua combo_val_scores.csv, ap dung 2 dieu kien dat truoc. Chi kiem dinh, khong cham test, khong doi API.
Can truoc: src/clip_feats.py
  .venv/bin/python src/clip_probe.py [--feats DIR]
  -> reports/improve/clip_probe_c.csv, clip_val_scores.csv, clip_compare.csv, clip_combo_selection.csv, clip_decision.json;
     checkpoints_clip/clip_lr.pkl"""
import argparse, glob, json, os, pickle, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ds_data import ds_videos
import clip_feats as CF
import select_combo as SC
from train_ds_m3 import KIND

ROOT = CF.ROOT; IMP = os.path.join(ROOT, 'reports', 'improve')
CS, MIN_OOD, MAX_DROP, MIN_DS_CATCH, EPS, NBOOT = (0.01, 0.1, 1, 10), 0.05, 0.01, 0.601, 1e-9, 1000


def feats(dr):
    D, F = [], []
    for f in sorted(glob.glob(os.path.join(dr, '*.npz'))):
        z = np.load(f); D += list(z['dirs']); F.append(z['feats'].astype(np.float32))
    F = np.concatenate(F); ok = np.isfinite(F).all(1)
    print(f'{len(D)} video co dac trung, {int((~ok).sum())} khong co anh', flush=True)
    return {d: f for d, f, k in zip(D, F, ok) if k}


def table(fe, dirs, y):
    i = [k for k, d in enumerate(dirs) if d in fe]
    assert len(i) == len(dirs), f'thieu dac trung {len(dirs) - len(i)}/{len(dirs)} video'
    return np.stack([fe[d] for d in dirs]), np.asarray(y)


def boot(groups, seed=0):
    """Khoang 95% cua trung binh (AUC CLIP - AUC M1) qua cac nhom, lay mau lai video trong tung nhom (nhu compare_m1v2.py)."""
    rng = np.random.default_rng(seed); out = []
    while len(out) < NBOOT:
        ds = []
        for y, a, b in groups:
            i = rng.integers(0, len(y), len(y))
            if y[i].min() == y[i].max():
                break
            ds.append(roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]))
        if len(ds) == len(groups):
            out.append(np.mean(ds))
    return np.percentile(out, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--feats', default=CF.OUT); a = ap.parse_args()
    fe = feats(a.feats); V = CF.videos()
    d = ds_videos(); dtr, dva = d[d.role == 'train'], d[d.role == 'val']
    f = pd.read_csv(os.path.join(ROOT, 'reports', 'preprocess_ffpp_c23.csv'), dtype={'video_id': str})
    f = f[f.frames_with_face > 0].assign(dir=lambda t: [os.path.join(CF.FF, s, m, v if '_' in v else v.zfill(3))
                                                        for s, m, v in zip(t.split, t.method, t.video_id.str.strip())])
    ftr, fva = f[f.split == 'train'], f[f.split == 'val']
    assert set(ftr.dir) | set(fva.dir) == set(V['ff'])
    Xtr, ytr = table(fe, list(dtr.dir) + list(ftr.dir), list(dtr.label) + list(ftr.label))
    Xds, yds = table(fe, list(dva.dir), dva.label); Xff, yff = table(fe, list(fva.dir), fva.label)
    print(f'train {len(ytr)} video ({int(ytr.sum())} gia): DeepSpeak {len(dtr)}, FF++ {len(ftr)} | chon C: DS val {len(yds)}, FF++ val {len(yff)}', flush=True)
    sc = StandardScaler().fit(Xtr); rows, M = [], {}
    for C in CS:
        m = LogisticRegression(C=C, class_weight='balanced', max_iter=2000).fit(sc.transform(Xtr), ytr); M[C] = m
        r = dict(C=C, auc_ds_val=roc_auc_score(yds, m.decision_function(sc.transform(Xds))),
                 auc_ffpp_val=roc_auc_score(yff, m.decision_function(sc.transform(Xff))), n_iter=int(m.n_iter_[0]))
        r['tb'] = (r['auc_ds_val'] + r['auc_ffpp_val']) / 2; rows.append(r); print(r, flush=True)
    pc = pd.DataFrame(rows); best = pc.tb.max(); C = float(pc.C[pc.tb >= best - 1e-12].min())   # bang nhau: C nho hon
    pc['chon'] = pc.C == C; pc.to_csv(os.path.join(IMP, 'clip_probe_c.csv'), index=False); m = M[C]
    os.makedirs(os.path.join(ROOT, 'checkpoints_clip'), exist_ok=True)
    pickle.dump(dict(scaler=sc, lr=m, C=C, model=CF.NAME), open(os.path.join(ROOT, 'checkpoints_clip', 'clip_lr.pkl'), 'wb'))

    # cham cac video cua combo_val_scores.csv (khong thay mat: khong co diem, nhu M1)
    d = pd.read_csv(os.path.join(IMP, 'combo_val_scores.csv'), dtype={'key': str}); ok = (d.status == 'ok').values
    X, _ = table(fe, list(d.dir[ok]), np.zeros(ok.sum())); s = np.full(len(d), np.nan); s[ok] = m.decision_function(sc.transform(X))
    d['clip'] = s; d[['set', 'key', 'clip']].to_csv(os.path.join(IMP, 'clip_val_scores.csv'), index=False)

    G, rows = {}, []
    def add(name, g, **kw):
        y = g.yv.values; r = dict(tap=name, n=len(y), gia=int(y.sum()), **kw)
        for c in ('clip', 'm1', 'm2', 'vb'):
            r[f'auc_{c}'] = roc_auc_score(y, g[c])
        r['clip_tru_m1'] = r['auc_clip'] - r['auc_m1']; G[name] = (y, g['m1'].values, g['clip'].values); rows.append(r); return r
    o = d[ok]; R = {n: add(n, o[o.set == n]) for n in ('ds_val', 'ffpp_val', 'mavos_val', 'lavdf_dev')}
    add('vb_val (gia) + ffpp_val (that)', o[((o.set == 'vb_val') & (o.yv == 1)) | ((o.set == 'ffpp_val') & (o.yv == 0))], ghi_chu='chi mo ta')
    kind = o.group.map(KIND)
    for t in ('face-swap', 'lip-sync', 'avatar'):
        add(f'ds_val/{t}', o[(o.set == 'ds_val') & ((o.yv == 0) | (kind == t))], ghi_chu='chi mo ta')
    ood_clip = np.mean([R[n]['auc_clip'] for n in ('mavos_val', 'lavdf_dev')]); ood_m1 = np.mean([R[n]['auc_m1'] for n in ('mavos_val', 'lavdf_dev')])
    lo, hi = boot([G['mavos_val'], G['lavdf_dev']])
    rows.append(dict(tap='TB mavos_val + lavdf_dev', auc_clip=ood_clip, auc_m1=ood_m1, clip_tru_m1=ood_clip - ood_m1, ci_lo=lo, ci_hi=hi))
    out = pd.DataFrame(rows); out.to_csv(os.path.join(IMP, 'clip_compare.csv'), index=False); print(out.round(4).to_string(index=False))

    # dieu kien 2: quy tac B, C muc 30/11 voi thanh phan {M1, M2, M3rc, CLIP}
    use_m3 = json.load(open(os.path.join(IMP, 'ds_m3_codec.json')))['m3_candidate']
    sel, ch = SC.run(d, use_m3); sel.to_csv(os.path.join(IMP, 'clip_combo_selection.csv'), index=False)
    print(sel.round(4).T.to_string(header=False))
    name = 'V-B' + ''.join(f'+{x}' for x in ch['components']) if ch['components'] else 'API (V-B 0,7976)'
    bat = float(sel.loc[sel.config == name, 'bat_ds'].iloc[0])
    cond = dict(dk1_ngoai_ds=bool(ood_clip - ood_m1 >= MIN_OOD - EPS and
                                  min(R[n]['clip_tru_m1'] for n in ('mavos_val', 'lavdf_dev')) >= -MAX_DROP - EPS),
                dk2_ket_hop=bool('clip' in ch['components'] and bat >= MIN_DS_CATCH - EPS))
    okk = all(cond.values())
    json.dump(dict(dat=okk, dieu_kien=cond, C=C, ket_hop=ch, bat_ds_val=bat, auc_tb_ood_clip=ood_clip, auc_tb_ood_m1=ood_m1),
              open(os.path.join(IMP, 'clip_decision.json'), 'w'), indent=1)
    print('C =', C, '| chon:', json.dumps(ch), f'| bat DeepSpeak val {bat:.4f}'); print('DIEU KIEN:', cond)
    print('KET LUAN:', 'them CLIP vao cau hinh UNG VIEN (chua dua vao API)' if okk else
          ('CLIP tong quat hoa tot hon M1 tren kiem dinh nhung khong giup ket hop; giu V-B + M1 + M2' if cond['dk1_ngoai_ds'] else
           'giu V-B + M1 + M2, ghi CLIP la ket qua am tinh'))


if __name__ == '__main__':
    main()
