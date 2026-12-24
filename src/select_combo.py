"""Chon cach ket hop tren kiem dinh (docs/protocol.md muc 2026-11-30, phan B va C). Khong cham test, khong doi API.
Can truoc: combo_val_scores.csv, src/sync_feats_rc.py (4 tap), src/m3_codec_check.py
  .venv/bin/python src/select_combo.py -> reports/improve/combo_selection.csv, combo_chosen.json"""
import itertools, json, os, pickle, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m3_codec_check import load, predict
from train_ds_m3 import KIND, ROOT

IMP = os.path.join(ROOT, 'reports', 'improve')
API_THR, MAX_FPR, MAX_DROP, MIN_GAIN, EPS = 0.7976, 0.05, 0.03, 0.05, 1e-12
# mien -> tap chua video that; V-B val khong co video that nen dung FF++ val (nhu select_agg.py)
DOMAINS = dict(ffpp_val='ffpp_val', vb_val='ffpp_val', mavos_val='mavos_val', lavdf_dev='lavdf_dev', ds_val='ds_val')


def scores(d, use_m3):
    face = (d.status == 'ok').values
    p = d.m1.clip(1e-6, 1 - 1e-6); raw = dict(m1=np.log(p / (1 - p)).values, m2=d.m2.values.copy())
    if use_m3:
        m3 = pickle.load(open(os.path.join(ROOT, 'checkpoints_ds_m3', 'm3_rc.pkl'), 'rb')); x = np.full(len(d), np.nan)
        for name, f in [('ds_val', 'ds_sync_rc_val.csv'), ('mavos_val', 'sync_tracks_mavos_val.csv'), ('lavdf_dev', 'sync_tracks_lavdf_dev.csv')]:
            t = load(f, 'key'); s = pd.Series(predict(m3, t), index=t.key); i = ((d.set == name) & face).values
            assert s.index.is_unique and set(d.key[i]) == set(s.index), f'{f}: tap video khac combo_val_scores.csv'
            x[i] = s.loc[d.key[i]].values
        raw['m3'] = x
    if 'vb448' in d:   # V-B 448 lam thanh phan phu (protocol 2026-12-09 toi): logit nhu M1
        q = d.vb448.clip(1e-6, 1 - 1e-6); raw['vb448'] = np.log(q / (1 - q)).values
    if 'clip' in d:   # CLIP (protocol 2026-12-04): diem decision_function, khong co diem khi khong thay mat
        raw['clip'] = d['clip'].values.astype(float)
    ref = ((d.set == 'ds_val') & (d.yv == 0)).values
    z = {}
    for c, x in raw.items():
        r = x[ref]; assert np.isfinite(r).all() and r.std(ddof=1) > 1e-6, f'{c}: diem thieu hoac khong doi, khong chuan hoa duoc'
        z[c] = np.where(face, (x - r.mean()) / r.std(ddof=1), np.nan)
    return np.where(face & d.vb.notna(), d.vb, -np.inf), z


def combine(z, S, n):
    if not S:
        return np.full(n, -np.inf)
    m = np.stack([z[c] for c in S]); k = np.isfinite(m).sum(0)
    return np.where(k > 0, np.nansum(m, 0) / np.maximum(k, 1), -np.inf)


def evaluate(flag, d):
    y = d.yv.values; st = d.set.values
    fpr = {dom: float(flag[(st == src) & (y == 0)].mean()) for dom, src in DOMAINS.items()}
    return dict(fpr_gop=float(np.mean(list(fpr.values()))), bat_ds=float(flag[(st == 'ds_val') & (y == 1)].mean()),
                bat_vb=float(flag[(st == 'vb_val') & (y == 1)].mean()), **{f'fpr_{k}': v for k, v in fpr.items()})


def best(vb, new, d, min_vb):
    """Duyet T_vb; T_new nho nhat giu bao nham gop <= 5%. Tra ve cap tot nhat theo quy tac (None neu khong co)."""
    y = d.yv.values; st = d.set.values; w = np.zeros(len(d))
    for src in DOMAINS.values():
        i = (st == src) & (y == 0); w[i] += 1 / len(DOMAINS) / i.sum()
    R = np.where((y == 0) & (w > 0))[0]; R = R[np.argsort(-new[R], kind='stable')]
    dsf, vbf = (st == 'ds_val') & (y == 1), (st == 'vb_val') & (y == 1)
    fin = new[np.isfinite(new)]; top = None
    for tv in np.r_[np.unique(vb[np.isfinite(vb)]), np.inf]:
        fv = vb >= tv; used = w[fv].sum()
        if used > MAX_FPR + EPS:
            continue
        if len(fin):
            rest = R[~fv[R] & np.isfinite(new[R])]; over = np.where(used + np.cumsum(w[rest]) > MAX_FPR + EPS)[0]
            tn = float(np.nextafter(new[rest[over[0]]], np.inf)) if len(over) else float(fin.min())
        else:
            tn = np.inf
        flag = fv | (new >= tn); bv = flag[vbf].mean()
        if bv < min_vb - EPS:
            continue
        key = (round(float(flag[dsf].mean()), 12), -round(float(w[flag].sum()), 12), float(tv))
        if top is None or key > top[0]:
            top = (key, float(tv), tn, flag)
    return top


def run(d, use_m3, api_vb=None):
    """Quy tac B va C muc 30/11 tren bang diem d. Tra ve (bang cau hinh, cau hinh duoc chon). Khong ghi file (compare_m1v2.py dung lai).
    api_vb: diem V-B cua API hien tai khi cot vb la bien the khac (protocol 2026-12-09); mac dinh dung cot vb."""
    vb, z = scores(d, use_m3); comps = sorted(z); n = len(d)
    av = vb if api_vb is None else np.where((d.status == 'ok').values & pd.notna(api_vb), api_vb, -np.inf)
    api_flag = av >= API_THR; api = evaluate(api_flag, d); min_vb = api['bat_vb'] - MAX_DROP
    res = {}
    for k in range(len(comps) + 1):
        for S in itertools.combinations(comps, k):
            res[S] = best(vb, combine(z, S, n), d, min_vb)
    det = {S: (r[0][0] if r else api['bat_ds']) for S, r in res.items()}   # khong co cap nguong dat rang buoc: dung ti le bat cua API (protocol 30/11)

    def gain(S):
        return min((det[S] - det[tuple(c for c in S if c != x)] for x in S), default=np.nan) if res[S] else -np.inf

    kind = d.engine.map(KIND) if 'engine' in d else d.group.map(KIND); rows = []
    def row(name, flag, tv, tn, **kw):
        r = dict(config=name, T_vb=tv, T_new=tn, **evaluate(flag, d))
        for t in ('face-swap', 'lip-sync', 'avatar'):
            i = ((d.set == 'ds_val') & (d.yv == 1) & (kind == t)).values; r[f'bat_{t}'] = float(flag[i].mean())
        r.update(kw); rows.append(r)
    row('API (V-B 0,7976)', api_flag, API_THR, np.inf)
    valid = []
    for S, r in res.items():
        name = 'V-B' + ''.join(f'+{c}' for c in S)
        if r is None:
            rows.append(dict(config=name, hop_le=False, ghi_chu='khong co cap nguong dat rang buoc')); continue
        g = gain(S); ok = bool(S) and g >= MIN_GAIN - EPS
        row(name, r[3], r[1], r[2], tang_nho_nhat=g, hop_le=ok)
        if ok:
            valid.append(((-r[0][0], len(S), -r[0][1]), S))
    out = pd.DataFrame(rows)
    if valid:
        S = min(valid)[1]; ch = dict(components=list(S), T_vb=res[S][1], T_new=res[S][2])
    else:
        ch = dict(components=[], T_vb=API_THR, T_new=None, note='khong co tap con hop le, giu API hien tai')
    ref = ((d.set == 'ds_val') & (d.yv == 0)).values
    ch.update(m3_candidate=use_m3, n_video=n, n_khong_mat=int((d.status != 'ok').sum()), n_ref_real=int(ref.sum()), api_vb_val=api['bat_vb'])
    return out, ch


def main():
    d = pd.read_csv(os.path.join(IMP, 'combo_val_scores.csv'), dtype={'key': str})
    use_m3 = json.load(open(os.path.join(IMP, 'ds_m3_codec.json')))['m3_candidate']
    out, ch = run(d, use_m3)
    out.to_csv(os.path.join(IMP, 'combo_selection.csv'), index=False)
    json.dump(ch, open(os.path.join(IMP, 'combo_chosen.json'), 'w'), indent=1)
    print('khong thay mat:', d[d.status != 'ok'].groupby(['set', 'yv']).size().to_dict())
    print(out.round(4).T.to_string(header=False)); print('CHON:', json.dumps(ch))


if __name__ == '__main__':
    main()
