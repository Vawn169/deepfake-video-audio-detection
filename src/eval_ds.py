"""DeepSpeak v2 test, buoc 0 (docs/protocol.md muc 2026-11-24): cau hinh API hien tai tren file goc test_raw, chay mot lan.
Can truoc: segment_scores.py --sets ds_test ; sync_scores.py --sets ds_test
  .venv/bin/python src/eval_ds.py   -> reports/improve/ds_test_api.csv"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from select_agg import load, video_scores, audio_scores, wilson, SEG, OUT
from segment_scores import ds_annotations

V_THR, A_THR, S_THR = 0.7976, 7.4202, -5.2003   # API (api_core.py)
KIND = {'facefusion': 'face-swap', 'diff2lip': 'lip-sync', 'latentsync': 'lip-sync',
        'hellomeme': 'avatar', 'liveportrait': 'avatar', 'memo': 'avatar'}


def rate(x, thr, le=False):
    k = int((x <= thr).sum() if le else (x >= thr).sum()); n = len(x)
    lo, hi = wilson(k, n) if n else (np.nan, np.nan)
    return round(k / n, 4) if n else np.nan, f'{lo:.3f}-{hi:.3f}' if n else ''


def auc(pos, neg, flip=False):
    if not len(pos) or not len(neg):
        return np.nan
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]; s = np.r_[pos, neg]
    return round(roc_auc_score(y, -s if flip else s), 4)


def main():
    m, v, a = load('ds_test'); vs = video_scores(m, v)['mean16|ens']; as_ = audio_scores(m, a)['first|s44']
    s = pd.read_csv(f'{SEG}/ds_test_sync.csv'); s = s[s.status == 'ok'].fconf_min   # chi so dong = thu tu video nhu meta (nhu eval_thb.py)
    m['kind'] = m.group.map(KIND).fillna('real')
    real = m.index[m.group == 'real']
    rows = []
    groups = [(f'engine={g}', m.index[m.group == g]) for g in KIND] + \
             [(f'kind={k}', m.index[m.kind == k]) for k in ('face-swap', 'lip-sync', 'avatar')] + \
             [('TONG gia', m.index[m.yv == 1]), ('real (bao nham)', real)]
    for name, idx in groups:
        r = dict(group=name, n=len(idx))
        x = vs.reindex(idx).dropna(); r['video_n'] = len(x); r['video_flag'], r['video_ci'] = rate(x, V_THR)
        if 'real' not in name:
            r['video_auc'] = auc(x, vs.reindex(real).dropna())
        y = s.reindex(idx).dropna(); r['sync_n'] = len(y); r['sync_flag'], r['sync_ci'] = rate(y, S_THR, le=True)
        if 'real' not in name:
            r['sync_auc'] = auc(y, s.reindex(real).dropna(), flip=True)
        rows.append(r)
    # audio theo nha cung cap giong (ya=1) va tieng that (ya=0)
    F, _ = ds_annotations(); cfg = dict(zip(F.file, F['audio-config']))
    m['acfg'] = [cfg.get(os.path.basename(p), 'real') for p in m.path]
    areal = m.index[m.ya == 0]
    for c in ('elevenlabs', 'playht', 'speechify'):
        idx = m.index[m.acfg == c]; x = as_.reindex(idx).dropna()
        f, ci = rate(x, A_THR); rows.append(dict(group=f'audio={c}', n=len(idx), audio_n=len(x), audio_flag=f, audio_ci=ci,
                                                 audio_auc=auc(x, as_.reindex(areal).dropna())))
    idx = m.index[m.ya == 1]; x = as_.reindex(idx).dropna(); f, ci = rate(x, A_THR)
    rows.append(dict(group='audio TONG giong TTS', n=len(idx), audio_n=len(x), audio_flag=f, audio_ci=ci, audio_auc=auc(x, as_.reindex(areal).dropna())))
    x = as_.reindex(areal).dropna(); f, ci = rate(x, A_THR)
    rows.append(dict(group='audio tieng that (bao nham)', n=len(areal), audio_n=len(x), audio_flag=f, audio_ci=ci))
    xr = as_.reindex(m.index[(m.ya == 0) & (m.yv == 0)]).dropna(); f, ci = rate(xr, A_THR)
    rows.append(dict(group='audio video that (bao nham)', n=int(((m.ya == 0) & (m.yv == 0)).sum()), audio_n=len(xr), audio_flag=f, audio_ci=ci))
    out = pd.DataFrame(rows); out.to_csv(os.path.join(OUT, 'ds_test_api.csv'), index=False)
    pd.set_option('display.width', 250); print(out.to_string())
    print('video khong cham duoc (it mat):', int(len(m) - len(vs)), '| audio khong cham duoc:', int(len(m) - len(as_)))


if __name__ == '__main__':
    main()
