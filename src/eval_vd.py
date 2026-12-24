"""V-D (docs/protocol.md muc 2026-11-21 V-D va 2026-11-22): nguong da mien cho V-D, danh gia test, so voi API hien tai, xet dieu kien (a)(b)(c).
Diem: trung binh xac suat 3 seed tren 16 frame (mean16|ens), video duoi 4 frame mat khong cham (bao do phu).
API hien tai = V-B ghep 3 seed, nguong 0,7976 (/mnt/d/seg_scores); V-D = /mnt/d/seg_scores_vd (segment_scores.py --family vd).
  .venv/bin/python src/eval_vd.py            -> reports/improve/vd_threshold.json, vd_test.csv, vd_criteria.csv, vd_commons12.csv
Chay mot lan; khong chinh gi sau khi thay ket qua."""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from select_agg import thresholds, rates, OUT, MIN_FACES

DIRS = {'api': '/mnt/d/seg_scores', 'vd': '/mnt/d/seg_scores_vd'}
API_THR = 0.7976073958333334
SIX = ['AniPortraitAudio', 'AniPortraitVideo', 'EmoPortrait', 'Hallo', 'Hallo2', 'LivePortrait']
TESTS = {'Test-A': ['inswapper', 'simswap'], 'Test-A-enh': ['inswapper_gfpgan'], 'Test-B': ['ghost', 'hyperswap'], 'Test-C': ['roop']}


def scores(cfg, name):
    """(meta, Series diem mean16|ens theo chi so meta) - chi video du >= 4 frame mat trong 16 frame."""
    m = pd.read_csv(f'{DIRS[cfg]}/{name}_meta.csv'); v = pd.read_csv(f'{DIRS[cfg]}/{name}_video.csv.gz')
    v = v[v.u16 == 1]; v['ens'] = v[['p42', 'p43', 'p44']].mean(axis=1)
    s = v.groupby('i').ens.mean()
    ok = m.index[m.n_face16 >= MIN_FACES]
    return m, s.reindex(ok).dropna()


def val_domains(cfg):
    fm, f = scores(cfg, 'ffpp_val'); yf = fm.yv.loc[f.index].values.astype(int)
    r = {'ffpp_val': (yf, f.values)}
    _, vb = scores(cfg, 'vb_val'); reals = f.values[yf == 0]
    r['vb_val'] = (np.r_[np.zeros(len(reals), int), np.ones(len(vb), int)], np.r_[reals, vb.values])
    for n in ('mavos_val', 'lavdf_dev'):
        m, s = scores(cfg, n); r[n] = (m.yv.loc[s.index].values.astype(int), s.values)
    return r


def main():
    os.makedirs(OUT, exist_ok=True)
    # 1. nguong V-D (chi tren kiem dinh)
    dv = val_domains('vd'); t5, te = thresholds(list(dv.values()))
    da = val_domains('api')
    th = dict(thr_fpr5=t5, thr_eer=te,
              val=dict(vd={n: dict(auc=round(roc_auc_score(y, s), 4), false_alarm=round(float((s[y == 0] >= t5).mean()), 4)) for n, (y, s) in dv.items()},
                       api={n: dict(auc=round(roc_auc_score(y, s), 4), false_alarm=round(float((s[y == 0] >= API_THR).mean()), 4)) for n, (y, s) in da.items()}))
    json.dump(th, open(os.path.join(OUT, 'vd_threshold.json'), 'w'), indent=1)
    print('nguong V-D:', round(t5, 4), 'EER', round(te, 4)); print(json.dumps(th['val'], indent=1))
    THR = {'api': API_THR, 'vd': t5}

    # 2. test
    rows = []
    def add(cfg, setname, sub, y, s, cov):
        rows.append(dict(set=setname, subset=sub, config=cfg, thr=round(THR[cfg], 4), coverage=cov, **rates(np.asarray(y, int), np.asarray(s), THR[cfg])))
    for cfg in ('api', 'vd'):
        # TalkingHeadBench: tung cong cu va tong 6 cong cu, so voi 140 that FF++ test
        m, s = scores(cfg, 'thb_test'); g = m.group.loc[s.index]
        real = s[g == 'ffpp_real']
        for sub in SIX + ['Hallo3', 'MAGI-1', 'TONG6']:
            fk = s[g.isin(SIX)] if sub == 'TONG6' else s[g == sub]
            n_all = int(m.group.isin(SIX).sum()) if sub == 'TONG6' else int((m.group == sub).sum())
            add(cfg, 'thb_test', sub, np.r_[np.ones(len(fk)), np.zeros(len(real))], np.r_[fk.values, real.values], round(len(fk) / max(n_all, 1), 4))
        # V-B test goc (that = FF++ test) va ban nen cuoc goi
        fm, fs = scores(cfg, 'ffpp_test'); freal = fs[fm.yv.loc[fs.index] == 0]
        for ver in ('vb_test', 'vb_call_test'):
            m, s = scores(cfg, ver); g = m.group.loc[s.index]
            real = freal if ver == 'vb_test' else s[g == 'ffpp_real']
            for sub, meth in TESTS.items():
                fk = s[g.isin(meth)]
                add(cfg, ver, sub, np.r_[np.ones(len(fk)), np.zeros(len(real))], np.r_[fk.values, real.values], round(len(fk) / int(m.group.isin(meth).sum()), 4))
        # tap co nhan hinh
        for n in ('ffpp_test', 'celebdf', 'R1', 'R2', 'ood_MAVOS-DD', 'ood_AV-Deepfake1M', 'ood_LAV-DF', 'ood_SocialDF'):
            m, s = scores(cfg, n); y = m.yv.loc[s.index].values.astype(int)
            add(cfg, n, 'all', y, s.values, round(len(s) / len(m), 4))
    r = pd.DataFrame(rows); r.to_csv(os.path.join(OUT, 'vd_test.csv'), index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(r.drop(columns=[c for c in r if c.endswith('_ci') or c.startswith('n_')]).to_string())

    # 3. dieu kien (a)(b)(c)
    def get(cfg, st, sub, k):
        x = r[(r.config == cfg) & (r.set == st) & (r.subset == sub)]; return float(x[k].iloc[0])
    cr = []
    cr.append(dict(cond='a', item='THB test 6 cong cu: bat >= 0,50', api=get('api', 'thb_test', 'TONG6', 'detected'), vd=get('vd', 'thb_test', 'TONG6', 'detected')))
    cr[-1]['ok'] = cr[-1]['vd'] >= 0.50
    cr.append(dict(cond='a', item='Test-A-enh: bat >= 0,70', api=get('api', 'vb_test', 'Test-A-enh', 'detected'), vd=get('vd', 'vb_test', 'Test-A-enh', 'detected')))
    cr[-1]['ok'] = cr[-1]['vd'] >= 0.70
    for st, sub, lab in (('R1', 'all', 'R1'), ('R2', 'all', 'R2'), ('celebdf', 'all', 'Celeb-DF that'), ('ood_SocialDF', 'all', 'SocialDF that'), ('ffpp_test', 'all', 'FF++ test that')):
        a_, v_ = get('api', st, sub, 'false_alarm'), get('vd', st, sub, 'false_alarm')
        cr.append(dict(cond='b', item=f'{lab}: bao nham tang <= 3 diem', api=a_, vd=v_, ok=v_ - a_ <= 0.03 + 1e-9))
    a_, v_ = get('api', 'ffpp_test', 'all', 'auc'), get('vd', 'ffpp_test', 'all', 'auc')
    cr.append(dict(cond='c', item='AUC FF++ c23 test giam <= 0,01', api=a_, vd=v_, ok=a_ - v_ <= 0.01 + 1e-9))
    for sub in ('Test-A', 'Test-B', 'Test-C'):
        a_, v_ = get('api', 'vb_test', sub, 'detected'), get('vd', 'vb_test', sub, 'detected')
        cr.append(dict(cond='c', item=f'{sub}: bat giam <= 5 diem', api=a_, vd=v_, ok=a_ - v_ <= 0.05 + 1e-9))
    c = pd.DataFrame(cr); c.to_csv(os.path.join(OUT, 'vd_criteria.csv'), index=False); print(c.to_string())
    print('DE XUAT DUA V-D VAO API' if c.ok.all() else 'KHONG DAT: giu API hien tai, V-D la ket qua am tinh')

    # 4. 12 clip Commons (minh hoa)
    out = []
    for cfg in ('api', 'vd'):
        m, s = scores(cfg, 'commons12')
        for i, f in enumerate(m.group):
            out.append(dict(clip=f, config=cfg, score=round(float(s[i]), 4) if i in s.index else np.nan, high=bool(i in s.index and s[i] >= THR[cfg])))
    o = pd.DataFrame(out).pivot(index='clip', columns='config', values=['score', 'high']); o.to_csv(os.path.join(OUT, 'vd_commons12.csv')); print(o.to_string())


if __name__ == '__main__':
    main()
