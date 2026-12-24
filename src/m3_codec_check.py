"""M3, kiem tra codec (docs/protocol.md muc 2026-11-30, phan A). Chi train/kiem dinh DeepSpeak.
Can truoc: src/sync_feats_rc.py --sets train val
  .venv/bin/python src/m3_codec_check.py -> reports/improve/ds_m3_codec.csv, ds_m3_codec.json; checkpoints_ds_m3/m3_rc.pkl"""
import json, os, pickle, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_ds_m3 import COLS, KIND, ROOT

IMP = os.path.join(ROOT, 'reports', 'improve')
MIN_AUC = 0.75
NO_OFFSET = [c for c in COLS if c not in ('abs_offset', 'conf0', 'f0_min')]


def load(f, key):
    d = pd.read_csv(os.path.join(IMP, f), dtype={key: str}).rename(columns={key: 'key'})
    d['abs_offset'] = d['offset'].abs(); return d


def fit(tr, cols):
    t = tr[tr.status == 'ok']
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(t[cols], t.label)
    return dict(model=clf, cols=cols, median_fill=float(np.median(clf.decision_function(t[cols]))))


def predict(m, d):
    s = np.full(len(d), m['median_fill']); ok = (d.status == 'ok').values
    s[ok] = m['model'].decision_function(d.loc[ok, m['cols']]); return s


def main():
    tr, va = load('ds_sync_rc_train.csv', 'key'), load('ds_sync_rc_val.csv', 'key')
    vo, to = load('ds_sync_val.csv', 'stem'), load('ds_sync_train.csv', 'stem')
    assert set(tr.key) == set(to.key) and set(va.key) == set(vo.key), 'tap video khac ban goc'
    old = pickle.load(open(os.path.join(ROOT, 'checkpoints_ds_m3', 'm3.pkl'), 'rb'))
    rc, rc_no = fit(tr, COLS), fit(tr, NO_OFFSET)
    rows = []
    for name, m, d in [('M3 cu, tieng goc', old, vo), ('M3 cu, tieng ma hoa lai', old, va), ('M3rc, tieng ma hoa lai', rc, va),
                       ('M3rc, tieng goc', rc, vo), ('M3rc bo cot do lech, tieng ma hoa lai', rc_no, va)]:
        s = predict(m, d); y = d.label.values; kind = d.engine.map(KIND).values
        r = dict(config=name, n=len(d), auc=roc_auc_score(y, s))
        for k in ('face-swap', 'lip-sync', 'avatar'):
            i = (y == 0) | (kind == k); r[k] = roc_auc_score(y[i], s[i])
        rows.append(r)
    s = predict(rc, va)
    for c in ('opus', 'aac'):
        i = (va.codec == c).values; rows.append(dict(config=f'M3rc, chi file ma hoa lai {c}', n=int(i.sum()), auc=roc_auc_score(va.label[i], s[i])))
    out = pd.DataFrame(rows).round(4); out.to_csv(os.path.join(IMP, 'ds_m3_codec.csv'), index=False)
    auc = float(roc_auc_score(va.label, s)); ok = auc >= MIN_AUC   # quy tac dat truoc, so voi AUC chua lam tron
    pickle.dump(rc, open(os.path.join(ROOT, 'checkpoints_ds_m3', 'm3_rc.pkl'), 'wb'))
    json.dump(dict(auc_m3rc_val_rc=auc, min_auc=MIN_AUC, m3_candidate=bool(ok)), open(os.path.join(IMP, 'ds_m3_codec.json'), 'w'), indent=1)
    print('train', tr.status.value_counts().to_dict(), '| val', va.status.value_counts().to_dict())
    print(out.to_string(index=False))
    print('KET LUAN:', f'AUC {auc:.4f}', '-> M3rc DUOC XET ket hop' if ok else '-> M3 PHU THUOC CODEC, loai khoi ket hop')


if __name__ == '__main__':
    main()
