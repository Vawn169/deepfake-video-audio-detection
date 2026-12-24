"""Buoc 3 (docs/protocol.md, muc 2026-11-18 buoc 3): chon dac trung SyncNet va thu fusion CHI tren kiem dinh (MAVOS val + LAV-DF dev).
  .venv/bin/python src/select_sync.py   -> reports/improve/sync_select.csv, sync_fusion_cv.csv, sync_chosen.json
  .venv/bin/python src/select_sync.py --test   -> reports/improve/sync_test.csv (hoi quy fit tren toan bo kiem dinh, ap nguyen len test)"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from select_agg import load, video_scores, audio_scores, SEG, OUT

SETS = ('mavos_val', 'lavdf_dev')
FEATS = {'conf': -1, 'conf0': -1, 'fconf_min': -1, 'fconf_p10': -1, 'f0_min': -1, 'abs_offset': 1}   # dau: cao = nghi gia
VCOL, ACOL = 'mean16|ens', 'first|s44'   # cau hinh API hien tai (19/11)


def cv_auc(X, Y):
    oof = np.zeros(len(Y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, Y):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        oof[te] = LogisticRegression().fit((X[tr] - mu) / sd, Y[tr]).decision_function((X[te] - mu) / sd)
    return roc_auc_score(Y, oof)


def feats(n, feat, sign):
    """X = [logit video, audio, sign*feat], y; chi video du mat, co tieng, SyncNet cham duoc."""
    m, v, a = load(n); vs = video_scores(m, v); as_ = audio_scores(m, a)
    s = pd.read_csv(f'{SEG}/{n}_sync.csv')
    idx = vs.index.intersection(as_.index).intersection(s.index[s.status == 'ok'])
    pv = np.clip(vs.loc[idx, VCOL].values, 1e-6, 1 - 1e-6)
    X = np.c_[np.log(pv / (1 - pv)), as_.loc[idx, ACOL].values, sign * s.loc[idx, feat].values]
    return X, m.y.loc[idx].values.astype(int), len(m), len(s)


TEST = ('ood_SocialDF', 'ood_MAVOS-DD', 'ood_LAV-DF', 'ood_AV-Deepfake1M')


def test():
    ch = json.load(open(os.path.join(OUT, 'sync_chosen.json'))); f, sg = ch['feature'], ch['sign']
    V = [feats(n, f, sg) for n in SETS]
    X, Y = np.concatenate([v[0] for v in V]), np.concatenate([v[1] for v in V])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    m2 = LogisticRegression().fit(((X - mu) / sd)[:, :2], Y); m3 = LogisticRegression().fit((X - mu) / sd, Y)
    print('he so [v,a]:', m2.coef_.round(3), ' [v,a,sync]:', m3.coef_.round(3))
    rows = []
    for n in TEST:
        Xt, yt, nall, _ = feats(n, f, sg); Z = (Xt - mu) / sd
        r = dict(set=n, n_total=nall, n_eval=len(yt), n_fake=int(yt.sum()), n_real=int(len(yt) - yt.sum()))
        if 0 < yt.sum() < len(yt):
            r.update(auc_video=roc_auc_score(yt, Xt[:, 0]), auc_audio=roc_auc_score(yt, Xt[:, 1]), auc_sync=roc_auc_score(yt, Xt[:, 2]),
                     auc_va=roc_auc_score(yt, m2.decision_function(Z[:, :2])), auc_vas=roc_auc_score(yt, m3.decision_function(Z)))
            r['gain'] = r['auc_vas'] - r['auc_va']
        rows.append(r)
    out = pd.DataFrame(rows).round(4); out.to_csv(os.path.join(OUT, 'sync_test.csv'), index=False); print(out.to_string())


def main():
    if '--test' in sys.argv:
        return test()
    S, rows = {}, []
    for n in SETS:
        s = pd.read_csv(f'{SEG}/{n}_sync.csv'); s['abs_offset'] = s.offset.abs(); S[n] = s
        ok = s.status == 'ok'; y = s.y[ok].astype(int).values
        r = dict(set=n, n=len(s), n_ok=int(ok.sum()), coverage=round(ok.mean(), 4), n_fake_ok=int(y.sum()))
        for f, sg in FEATS.items():
            r[f] = round(roc_auc_score(y, sg * s.loc[ok, f].values), 4)
        rows.append(r)
        print(n, 'status:', s.status.value_counts().to_dict())
    sel = pd.DataFrame(rows)
    mean = {f: round(sel[f].mean(), 4) for f in FEATS}
    best = max(mean, key=mean.get)
    sel = pd.concat([sel, pd.DataFrame([dict(set='mean', **mean)])], ignore_index=True)
    sel.to_csv(os.path.join(OUT, 'sync_select.csv'), index=False)
    print(sel.to_string())
    # fusion [video, audio] vs [video, audio, sync] tren cung cac video (du mat, co tieng, SyncNet cham duoc)
    X, Y = [], []
    for n in SETS:
        m, v, a = load(n); vs = video_scores(m, v); as_ = audio_scores(m, a); s = S[n]
        idx = vs.index.intersection(as_.index).intersection(s.index[s.status == 'ok'])
        pv = np.clip(vs.loc[idx, VCOL].values, 1e-6, 1 - 1e-6)
        X.append(np.c_[np.log(pv / (1 - pv)), as_.loc[idx, ACOL].values, FEATS[best] * s.loc[idx, best].values])
        Y.append(m.y.loc[idx].values.astype(int))
    X, Y = np.concatenate(X), np.concatenate(Y)
    a2, a3 = cv_auc(X[:, :2], Y), cv_auc(X, Y)
    use = a3 >= a2 + 0.02
    fu = dict(n=len(Y), n_fake=int(Y.sum()), feature=best, auc_sync_alone=round(roc_auc_score(Y, X[:, 2]), 4),
              auc_va_cv=round(a2, 4), auc_vas_cv=round(a3, 4), gain=round(a3 - a2, 4), use_fusion=bool(use),
              show_card=bool(mean[best] >= 0.60))
    pd.DataFrame([fu]).to_csv(os.path.join(OUT, 'sync_fusion_cv.csv'), index=False)
    json.dump(dict(sign=FEATS[best], val_auc_mean=mean[best], **fu), open(os.path.join(OUT, 'sync_chosen.json'), 'w'), indent=1)
    print(json.dumps(fu, indent=1))


if __name__ == '__main__':
    main()
