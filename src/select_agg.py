"""Buoc 1-2 cai thien (docs/protocol.md, muc 2026-11-18): chon cach gop diem, ngưỡng, fusion CHI tren tap kiem dinh.
  .venv/bin/python src/select_agg.py            -> reports/improve/select_video.csv, select_audio.csv, fusion_cv.csv, chosen.json
  .venv/bin/python src/select_agg.py --apply <tap> ...  -> cham tap test bang cau hinh da chon (reports/improve/test_<tap>.csv)"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
SEG = '/mnt/d/seg_scores'; OUT = os.path.join(ROOT, 'reports', 'improve')
MIN_FACES = 4
# thu tu don gian -> phuc tap (dung khi hoa trong 0,005)
VAGG = ['mean16', 'meanall', 'top5', 'top3', 'win2', 'win1', 'max']
AAGG = ['first', 'mean', 'top2', 'max']
SEEDS = ['s44', 'ens']


def load(name):
    m = pd.read_csv(f'{SEG}/{name}_meta.csv')
    v = pd.read_csv(f'{SEG}/{name}_video.csv.gz'); a = pd.read_csv(f'{SEG}/{name}_audio.csv.gz')
    v['ens'] = v[['p42', 'p43', 'p44']].mean(axis=1); v['s44'] = v.p44
    a['ens'] = a[['l42', 'l43', 'l44']].mean(axis=1); a['s44'] = a.l44
    return m, v, a


def topk(x, k):
    return float(np.sort(x)[-k:].mean()) if len(x) else np.nan


def win(t, x, w):
    t, x = np.asarray(t), np.asarray(x)
    return float(max(x[(t >= s) & (t < s + w)].mean() for s in t)) if len(x) else np.nan


def vagg(g, col, how):
    if how == 'mean16':
        return g.loc[g.u16 == 1, col].mean()
    x = g[col].values
    return {'meanall': lambda: x.mean(), 'max': lambda: x.max(), 'top3': lambda: topk(x, 3), 'top5': lambda: topk(x, 5),
            'win1': lambda: win(g.t, x, 1.0), 'win2': lambda: win(g.t, x, 2.0)}[how]()


def aagg(g, col, how):
    x = g.sort_values('t')[col].values
    return {'first': lambda: x[0], 'mean': lambda: x.mean(), 'max': lambda: x.max(), 'top2': lambda: topk(x, 2)}[how]()


def video_scores(m, v):
    ok = m.n_face16 >= MIN_FACES   # cung tap video chấm được nhu cach cu
    out = pd.DataFrame(index=m.index[ok])
    gb = v.groupby('i')
    for sd in SEEDS:
        for how in VAGG:
            out[f'{how}|{sd}'] = [vagg(gb.get_group(i), sd, how) for i in out.index]
    return out


def audio_scores(m, a):
    ok = m.has_audio & (m.n_win > 0)
    out = pd.DataFrame(index=m.index[ok]); gb = a.groupby('i')
    for sd in SEEDS:
        for how in AAGG:
            out[f'{how}|{sd}'] = [aagg(gb.get_group(i), sd, how) for i in out.index]
    return out


def eer(y, s):
    fpr, tpr, thr = roc_curve(y, s); fnr = 1 - tpr; i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2)


def wquant(vals, w, q):
    o = np.argsort(vals); c = np.cumsum(w[o]) / w.sum()
    return float(vals[o][np.searchsorted(c, q)])


def weer_thr(ys, ss):
    """Nguong EER gop nhieu tap, moi tap trong so bang nhau."""
    y = np.concatenate(ys); s = np.concatenate(ss)
    w = np.concatenate([np.full(len(a), 1 / len(a)) for a in ys])
    best = None
    for t in np.unique(s):
        fr = (w[(y == 0) & (s >= t)].sum() / w[y == 0].sum()); mr = (w[(y == 1) & (s < t)].sum() / w[y == 1].sum())
        if best is None or abs(fr - mr) < best[0]:
            best = (abs(fr - mr), t)
    return float(best[1])


def thresholds(doms):
    """doms: list of (y, s). Nguong bao nham 5% = phan vi 95 mau that gop, moi tap trong so bang nhau."""
    reals = [s[y == 0] for y, s in doms if (y == 0).any()]
    vals = np.concatenate(reals); w = np.concatenate([np.full(len(r), 1 / len(r)) for r in reals])
    return wquant(vals, w, 0.95), weer_thr([y for y, _ in doms], [s for _, s in doms])


def pick(df, metric, higher):
    best = df[metric].max() if higher else df[metric].min()
    for _, r in df.iterrows():   # df da xep theo do don gian
        if (higher and r[metric] >= best - 0.005) or (not higher and r[metric] <= best + 0.005):
            return r
    raise RuntimeError


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--apply', nargs='+'); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.apply:
        return apply(a.apply)
    M = {n: load(n) for n in ('ffpp_val', 'vb_val', 'mavos_val', 'lavdf_dev', 'asv_dev')}
    # ---- video
    VS = {n: video_scores(M[n][0], M[n][1]) for n in ('ffpp_val', 'vb_val', 'mavos_val', 'lavdf_dev')}
    fm = M['ffpp_val'][0]
    def vdom(col):
        r = {}
        f = VS['ffpp_val']; yf = fm.yv.loc[f.index].values.astype(int); r['ffpp_val'] = (yf, f[col].values)
        vb = VS['vb_val']; reals = f[col].values[yf == 0]
        r['vb_val'] = (np.r_[np.zeros(len(reals), int), np.ones(len(vb), int)], np.r_[reals, vb[col].values])
        for n in ('mavos_val', 'lavdf_dev'):
            s = VS[n]; r[n] = (M[n][0].yv.loc[s.index].values.astype(int), s[col].values)
        return r
    rows = []
    for how in VAGG:
        for sd in SEEDS:
            col = f'{how}|{sd}'; d = vdom(col)
            r = {'how': how, 'seed': sd, **{f'auc_{n}': round(roc_auc_score(*d[n]), 4) for n in d}}
            r['auc_mean'] = round(np.mean([r[f'auc_{n}'] for n in d]), 4); rows.append(r)
    sv = pd.DataFrame(rows); sv['rank'] = [VAGG.index(x) * 2 + SEEDS.index(y) for x, y in zip(sv['how'], sv.seed)]
    sv = sv.sort_values('rank').reset_index(drop=True)
    base_ff = sv.loc[(sv['how'] == 'mean16') & (sv.seed == 's44'), 'auc_ffpp_val'].iloc[0]
    sv['ok_ffpp'] = sv.auc_ffpp_val >= base_ff - 0.01
    sv.to_csv(os.path.join(OUT, 'select_video.csv'), index=False)
    cv_ = pick(sv[sv.ok_ffpp], 'auc_mean', True); vcol = f'{cv_['how']}|{cv_.seed}'
    vd = vdom(vcol); vt5, vte = thresholds(list(vd.values()))
    vfa = {n: round(float((s[y == 0] >= vt5).mean()), 4) for n, (y, s) in vd.items()}
    # ---- audio
    AS = {n: audio_scores(M[n][0], M[n][2]) for n in ('asv_dev', 'mavos_val', 'lavdf_dev')}
    def adom(col):
        return {n: (M[n][0].ya.loc[AS[n].index].values.astype(int), AS[n][col].values) for n in AS}
    rows = []
    for how in AAGG:
        for sd in SEEDS:
            col = f'{how}|{sd}'; d = adom(col)
            r = {'how': how, 'seed': sd, **{f'eer_{n}': round(eer(*d[n]), 4) for n in d}, **{f'auc_{n}': round(roc_auc_score(*d[n]), 4) for n in d}}
            r['eer_mean'] = round(np.mean([r[f'eer_{n}'] for n in d]), 4); rows.append(r)
    sa = pd.DataFrame(rows); sa['rank'] = [AAGG.index(x) * 2 + SEEDS.index(y) for x, y in zip(sa['how'], sa.seed)]
    sa = sa.sort_values('rank').reset_index(drop=True); sa.to_csv(os.path.join(OUT, 'select_audio.csv'), index=False)
    ca = pick(sa, 'eer_mean', False); acol = f'{ca['how']}|{ca.seed}'
    ad = adom(acol); at5, ate = thresholds(list(ad.values()))
    afa = {n: round(float((s[y == 0] >= at5).mean()), 4) for n, (y, s) in ad.items()}
    # ---- fusion co hoc (MAVOS val + LAV-DF dev, video du mat va co tieng)
    X, Y = [], []
    for n in ('mavos_val', 'lavdf_dev'):
        idx = VS[n].index.intersection(AS[n].index)
        pv = np.clip(VS[n].loc[idx, vcol].values, 1e-6, 1 - 1e-6)
        X.append(np.c_[np.log(pv / (1 - pv)), AS[n].loc[idx, acol].values]); Y.append(M[n][0].y.loc[idx].values.astype(int))
    X, Y = np.concatenate(X), np.concatenate(Y)
    oof = np.zeros(len(Y)); skf = StratifiedKFold(5, shuffle=True, random_state=0)
    for tr, te in skf.split(X, Y):
        mu, sd_ = X[tr].mean(0), X[tr].std(0)
        lr = LogisticRegression().fit((X[tr] - mu) / sd_, Y[tr]); oof[te] = lr.decision_function((X[te] - mu) / sd_)
    f_auc = roc_auc_score(Y, oof); bv, ba = roc_auc_score(Y, X[:, 0]), roc_auc_score(Y, X[:, 1])
    use_fusion = f_auc >= max(bv, ba) + 0.02
    mu, sd_ = X.mean(0), X.std(0); lr = LogisticRegression().fit((X - mu) / sd_, Y)
    pd.DataFrame([dict(n=len(Y), n_fake=int(Y.sum()), auc_fusion_cv=round(f_auc, 4), auc_video=round(bv, 4), auc_audio=round(ba, 4),
                       use_fusion=use_fusion)]).to_csv(os.path.join(OUT, 'fusion_cv.csv'), index=False)
    ch = dict(video=dict(agg=cv_['how'], seed=cv_.seed, thr_fpr5=vt5, thr_eer=vte, val_false_alarm=vfa, auc_mean=float(cv_.auc_mean)),
              audio=dict(agg=ca['how'], seed=ca.seed, thr_fpr5=at5, thr_eer=ate, val_false_alarm=afa, eer_mean=float(ca.eer_mean)),
              fusion=dict(use=bool(use_fusion), auc_cv=f_auc, mean=mu.tolist(), std=sd_.tolist(), coef=lr.coef_[0].tolist(),
                          intercept=float(lr.intercept_[0])))
    json.dump(ch, open(os.path.join(OUT, 'chosen.json'), 'w'), indent=1)
    pd.set_option('display.width', 250)
    print(sv.to_string()); print(sa.to_string()); print(json.dumps(ch, indent=1))


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def rates(y, s, thr):
    r = {}
    for lab, key in ((1, 'detected'), (0, 'false_alarm')):
        n = int((y == lab).sum())
        if n:
            k = int((s[y == lab] >= thr).sum()); lo, hi = wilson(k, n)
            r[key] = round(k / n, 4); r[key + '_ci'] = f'{lo:.3f}-{hi:.3f}'; r['n_' + key] = n
    if len(set(y)) == 2:
        r['auc'] = round(roc_auc_score(y, s), 4); r['eer'] = round(eer(y, s), 4)
    return r


OLD = dict(video=('mean16|s44', 0.7163), audio=('first|s44', 7.4202))   # cau hinh API hien tai


def apply(names):
    ch = json.load(open(os.path.join(OUT, 'chosen.json')))
    NEW = dict(video=(f"{ch['video']['agg']}|{ch['video']['seed']}", ch['video']['thr_fpr5']),
               audio=(f"{ch['audio']['agg']}|{ch['audio']['seed']}", ch['audio']['thr_fpr5']))
    rows = []
    ff = None
    for n in names:
        m, v, a = load(n)
        if m.yv.notna().any() and len(v):
            vs = video_scores(m, v); y = m.yv.loc[vs.index].values.astype(int)
            if n == 'vb_test':   # gia V-B + that FF++ test
                if ff is None:
                    fm, fv, _ = load('ffpp_test'); fs = video_scores(fm, fv); fy = fm.yv.loc[fs.index].values.astype(int); ff = fs[fy == 0]
                vs = pd.concat([ff, vs]); y = np.r_[np.zeros(len(ff), int), y]
            for tag, (col, thr) in (('cu', OLD['video']), ('moi', NEW['video'])):
                rows.append(dict(set=n, branch='video', config=tag, col=col, thr=round(thr, 4), coverage=round(len(vs) / len(m), 4) if n != 'vb_test' else np.nan,
                                 **rates(y, vs[col].values, thr)))
        if m.ya.notna().any() and len(a):
            as_ = audio_scores(m, a); y = m.ya.loc[as_.index].values.astype(int)
            for tag, (col, thr) in (('cu', OLD['audio']), ('moi', NEW['audio'])):
                rows.append(dict(set=n, branch='audio', config=tag, col=col, thr=round(thr, 4), coverage=round(len(as_) / len(m), 4),
                                 **rates(y, as_[col].values, thr)))
        print(n, 'xong', flush=True)
    r = pd.DataFrame(rows); r.to_csv(os.path.join(OUT, 'test_results.csv'), index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(r.drop(columns=[c for c in r if c.endswith('_ci') or c.startswith('n_')]).to_string())


if __name__ == '__main__':
    main()
