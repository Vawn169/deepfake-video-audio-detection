"""M3 "khop moi co hoc" (docs/protocol.md muc 2026-11-24 va 2026-11-28): hoi quy logistic tren dac trung SyncNet da trich
(reports/improve/ds_sync_<role>.csv). Fit tren train, bao AUC kiem dinh. Khong cham test.
  .venv/bin/python src/train_ds_m3.py   -> checkpoints_ds_m3/m3.pkl, reports/improve/ds_m3_val.csv"""
import os, pickle
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLS = ['conf', 'conf0', 'minval', 'fconf_min', 'fconf_p10', 'f0_min', 'abs_offset']
KIND = {'facefusion': 'face-swap', 'diff2lip': 'lip-sync', 'latentsync': 'lip-sync',
        'hellomeme': 'avatar', 'liveportrait': 'avatar', 'memo': 'avatar'}


def load(role):
    d = pd.read_csv(os.path.join(ROOT, 'reports', 'improve', f'ds_sync_{role}.csv'))
    d['abs_offset'] = d['offset'].abs(); return d


def main():
    tr, va = load('train'), load('val')
    tro = tr[tr.status == 'ok']
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(tro[COLS], tro.label)
    med = float(np.median(clf.decision_function(tro[COLS])))
    ok = va.status == 'ok'
    va['m3'] = med; va.loc[ok, 'm3'] = clf.decision_function(va.loc[ok, COLS])
    rows = [dict(group='TONG', n=len(va), auc=roc_auc_score(va.label, va.m3))]
    real = va[va.label == 0]
    for k in ['face-swap', 'lip-sync', 'avatar']:
        f = va[va.engine.map(KIND) == k]; s = pd.concat([f, real])
        rows.append(dict(group=f'kind={k}', n=len(f), auc=roc_auc_score(s.label, s.m3)))
    for e in sorted(KIND):
        f = va[va.engine == e]; s = pd.concat([f, real])
        rows.append(dict(group=f'engine={e}', n=len(f), auc=roc_auc_score(s.label, s.m3)))
    rows.append(dict(group='fconf_min (khong hoc, dao dau)', n=int(ok.sum()), auc=roc_auc_score(va.label[ok], -va.fconf_min[ok])))
    out = pd.DataFrame(rows); out['auc'] = out.auc.round(4)
    os.makedirs(os.path.join(ROOT, 'checkpoints_ds_m3'), exist_ok=True)
    pickle.dump({'model': clf, 'cols': COLS, 'median_fill': med}, open(os.path.join(ROOT, 'checkpoints_ds_m3', 'm3.pkl'), 'wb'))
    out.to_csv(os.path.join(ROOT, 'reports', 'improve', 'ds_m3_val.csv'), index=False)
    va[['stem', 'engine', 'label', 'status', 'm3']].to_csv(os.path.join(ROOT, 'reports', 'improve', 'ds_m3_val_scores.csv'), index=False)
    print(f'train ok {len(tro)}/{len(tr)} | val ok {int(ok.sum())}/{len(va)}')
    print('he so:', dict(zip(COLS, np.round(clf[-1].coef_[0], 3))))
    print(out.to_string(index=False))


if __name__ == '__main__':
    main()
