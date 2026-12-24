"""Buoc 5 (docs/protocol.md muc 2026-11-20): danh gia TalkingHeadBench test voi dung cau hinh API, khong chinh gi.
  .venv/bin/python src/eval_thb.py   -> reports/improve/thb_test.csv"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from select_agg import load, video_scores, audio_scores, wilson, SEG, OUT

V_THR, A_THR, S_THR = 0.7976, 7.4202, -5.2003   # API 20/11 (api_core.py)


def ci(k, n):
    lo, hi = wilson(k, n); return f'{lo:.3f}-{hi:.3f}'


def main():
    m, v, a = load('thb_test'); vs = video_scores(m, v)['mean16|ens']; as_ = audio_scores(m, a)['first|s44']
    s = pd.read_csv(f'{SEG}/thb_test_sync.csv'); s = s[s.status == 'ok'].fconf_min
    real = m.index[m.group == 'ffpp_real']
    rows = []
    groups = [g for g in m.group.unique() if g != 'ffpp_real']
    main6 = ['AniPortraitAudio', 'AniPortraitVideo', 'EmoPortrait', 'Hallo', 'Hallo2', 'LivePortrait']
    for g in groups + ['TONG 6 cong cu (test)', 'ffpp_real']:
        idx = m.index[m.group.isin(main6)] if g.startswith('TONG') else m.index[m.group == g]
        r = dict(group=g, n=len(idx))
        x = vs.reindex(idx).dropna(); k = int((x >= V_THR).sum())
        r.update(video_n=len(x), video_flag=round(k / max(len(x), 1), 4), video_flag_ci=ci(k, len(x)))
        if g != 'ffpp_real':
            xr = vs.reindex(real).dropna(); r['video_auc_vs_ffreal'] = round(roc_auc_score(np.r_[np.ones(len(x)), np.zeros(len(xr))], np.r_[x, xr]), 4)
        xa = as_.reindex(idx).dropna(); r.update(audio_n=len(xa), audio_flag=round(float((xa >= A_THR).mean()), 4) if len(xa) else np.nan)
        xs = s.reindex(idx).dropna(); r.update(sync_n=len(xs), sync_flag=round(float((xs <= S_THR).mean()), 4) if len(xs) else np.nan)
        rows.append(r)
    out = pd.DataFrame(rows); out.to_csv(os.path.join(OUT, 'thb_test.csv'), index=False); print(out.to_string())
    print('video khong cham duoc (it mat):', int(len(m) - len(vs)))


if __name__ == '__main__':
    main()
